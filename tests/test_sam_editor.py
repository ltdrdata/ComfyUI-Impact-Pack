"""The SAM editor's endpoints, /impact/sam/models, /sam/prepare, /sam/detect and /sam/release.

Run with IMPACT_COMFY_ROOT set. The cases with real SAM, SAM2 and SAM3 models skip a model that is in no `sams` folder
(or `checkpoints` folder for SAM3); set IMPACT_EXTRA_MODEL_PATHS_CONFIG to an extra_model_paths.yaml to add folders.
"""
import asyncio
import io
import os
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 320, 256
CIRCLE = (230, 120, 50)
PROMPT = {"positive_points": [[230, 120]], "negative_points": [], "threshold": 0.95}


@pytest.fixture(scope="module")
def server():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        queue = SimpleNamespace(running=[])
        queue.get_current_queue_volatile = lambda: (list(queue.running), [])
        patch.setattr(PromptServer, "instance", SimpleNamespace(
            routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id=None, prompt_queue=queue), raising=False)
        from impact import impact_server
        if os.environ.get("IMPACT_EXTRA_MODEL_PATHS_CONFIG"):
            from utils.extra_config import load_extra_path_config
            load_extra_path_config(os.environ["IMPACT_EXTRA_MODEL_PATHS_CONFIG"])
        yield impact_server


@pytest.fixture
def editor(server, monkeypatch, tmp_path):
    """Calls the editor's endpoints as the dialog does. Each call to `prepare` opens a new picture of the shapes."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    (tmp_path / "input").mkdir()
    server.folder_paths.set_input_directory(str(tmp_path / "input"))
    monkeypatch.setattr(server.PromptServer.instance.prompt_queue, "running", [])
    thrown = []

    def use(model_name):
        monkeypatch.setattr(server.impact.config, "cached_config", {**server.impact.config.default_config(), "sam_editor_model": model_name})

    def call(method, path, data=None):
        async def send():
            app = web.Application()
            app.router.add_get("/impact/sam/models", server.sam_models)
            app.router.add_post("/sam/prepare", server.sam_prepare)
            app.router.add_post("/sam/detect", server.sam_detect)
            app.router.add_post("/sam/release", server.release_sam)
            async with TestClient(TestServer(app)) as client:
                response = await client.request(method, path, json=data)
                body = await response.read()
                return response.status, (await response.json() if response.content_type == "application/json" else body)
        return asyncio.run(send())

    def prepare(filename="shapes.png", **model):
        """The status of /sam/prepare and the guide it answers with. Without `model`, the dialog follows impact-pack.ini."""
        picture = Image.new("RGB", (WIDTH, HEIGHT), (224, 224, 220))
        draw = ImageDraw.Draw(picture)
        draw.rectangle((30, 60, 130, 180), fill=(60, 70, 160))
        x, y, r = CIRCLE
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(200, 40, 40))
        picture.save(tmp_path / "input" / filename)
        with monkeypatch.context() as patch:
            # what the server log shows of a preparation that failed
            patch.setattr(threading, "excepthook", lambda args: thrown.append(args.exc_value))
            status, body = call("POST", "/sam/prepare", {"sam_model_name": "auto", "filename": filename, "type": "input", "subfolder": "", **model})
            # /sam/prepare answers before its thread has loaded the model
            for thread in threading.enumerate():
                if thread.name.endswith("(async_prepare_sam)"):
                    thread.join()
        return status, body if isinstance(body, dict) else None

    def detect():
        status, body = call("POST", "/sam/detect", PROMPT)
        return status, (np.asarray(Image.open(io.BytesIO(body)).convert("L")) > 127 if status == 200 else None)

    def release():
        return call("POST", "/sam/release")[0]

    release()  # the model of the test before
    return SimpleNamespace(use=use, prepare=prepare, detect=detect, release=release, models=lambda: call("GET", "/impact/sam/models")[1], thrown=thrown)


def circle():
    x, y, r = CIRCLE
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    return (xx - x) ** 2 + (yy - y) ** 2 <= r ** 2


def skip_without(server, name):
    if server.folder_paths.get_full_path("sams", name) is None and server.folder_paths.get_full_path("checkpoints", name) is None:
        pytest.skip(f"{name} is in no sams or checkpoints folder")


@pytest.mark.parametrize("chosen_in", ["impact-pack.ini", "settings"])
@pytest.mark.parametrize("kind,model_name", [("sam", "sam_vit_b_01ec64.pth"), ("sam2", "sam2.1_hiera_tiny.pt"), ("sam3", "sam3.1_multiplex_fp16.safetensors")])
def test_the_editor_masks_the_clicked_object_with_the_chosen_model(server, editor, kind, model_name, chosen_in):
    skip_without(server, model_name)
    if kind == "sam2" and not server.core.is_sam2_available:
        pytest.skip("the sam2 package is not installed")
    assert model_name in editor.models()["models"][kind]

    if chosen_in == "settings":
        editor.use("sam_vit_b_01ec64.pth")
        assert editor.prepare(sam_model_name=model_name, sam_kind=kind) == (200, None)
    else:
        editor.use(model_name)
        assert editor.prepare() == (200, None)
    status, mask = editor.detect()

    assert editor.thrown == []
    assert status == 200
    assert mask.shape == (HEIGHT, WIDTH)
    assert mask[circle()].mean() > 0.97
    assert mask[~circle()].mean() < 0.02


@pytest.fixture(scope="module")
def mobile_sams(server, tmp_path_factory):
    """Two MobileSAM files with random weights, written once: the folders of each test link to them."""
    folder = tmp_path_factory.mktemp("mobile_sams")
    for seed in (0, 1):
        torch.manual_seed(seed)
        torch.save(server.core.build_mobile_sam().state_dict(), folder / f"{seed}.pt")
    return folder


@pytest.fixture
def folders(server, monkeypatch, tmp_path, mobile_sams):
    """Model folders of their own: MobileSAM files with random weights, files of each kind that are no model, files that the editor
    must not load, and a loadable MobileSAM file as an ordinary checkpoint and outside the folders."""
    sams, checkpoints, outside = tmp_path / "sams", tmp_path / "checkpoints", tmp_path / "outside"
    for folder in (sams, checkpoints, outside):
        folder.mkdir()
    loadable = [sams / "mobile_sam.pt", outside / "mobile_sam.pt", checkpoints / "ordinary.pt",
                *(sams / excluded for excluded in ("sam_hq_vit_b.pth", "sam2_unknown_config.pt", "notes.bin"))]
    for path in loadable:
        os.link(mobile_sams / "0.pt", path)
    os.link(mobile_sams / "1.pt", sams / "mobile_sam_other.pt")
    (sams / "sam_vit_b_broken.pth").write_bytes(b"no model")
    (sams / "sam2.1_hiera_tiny.pt").write_bytes(b"")
    (sams / "sam3_unavailable.safetensors").write_bytes(b"")
    (checkpoints / "sam3_in_checkpoints.safetensors").write_bytes(b"")
    for name, folder in (("sams", sams), ("checkpoints", checkpoints)):
        monkeypatch.setitem(server.folder_paths.folder_names_and_paths, name, ([str(folder)], server.folder_paths.folder_names_and_paths[name][1]))
    return SimpleNamespace(sams=sams, checkpoints=checkpoints, outside=outside)


def test_the_list_holds_the_files_of_each_kind_that_the_editor_can_load(editor, folders):
    editor.use("mobile_sam.pt")

    listed = editor.models()

    assert {kind: sorted(names) for kind, names in listed["models"].items()} == {
        "sam": ["mobile_sam.pt", "mobile_sam_other.pt", "sam_vit_b_broken.pth"],
        "sam2": ["sam2.1_hiera_tiny.pt"],
        "sam3": ["sam3_in_checkpoints.safetensors", "sam3_unavailable.safetensors"],
    }
    assert listed["ini"] == {"model": "mobile_sam.pt", "cpu": False}


@pytest.mark.parametrize("request_model", [
    {"sam_model_name": "missing.pt", "sam_kind": "sam"},
    {"sam_model_name": "../outside/mobile_sam.pt", "sam_kind": "sam"},
    {"sam_model_name": "ABSOLUTE", "sam_kind": "sam"},
    {"sam_model_name": "ordinary.pt", "sam_kind": "sam"},
    {"sam_model_name": "ordinary.pt", "sam_kind": "sam3"},
    {"sam_model_name": "sam_hq_vit_b.pth", "sam_kind": "sam"},
    {"sam_model_name": "sam2_unknown_config.pt", "sam_kind": "sam"},
    {"sam_model_name": "notes.bin", "sam_kind": "sam"},
    {"sam_model_name": "mobile_sam.pt", "sam_kind": "sam2"},
    {"sam_model_name": "mobile_sam.pt", "sam_kind": "sam3"},
    {"sam_model_name": "mobile_sam.pt", "sam_kind": "esam"},
    {"sam_model_name": "mobile_sam.pt"},
    {"sam_model_name": ["mobile_sam.pt"], "sam_kind": "sam"},
], ids=["not-listed", "parent-folder", "absolute-path", "ordinary-checkpoint", "ordinary-checkpoint-as-sam3", "hq", "sam2-without-config",
        "other-extension", "sam-as-sam2", "sam-as-sam3", "unknown-kind", "no-kind", "not-a-name"])
def test_a_model_that_is_not_listed_for_its_kind_is_refused_before_anything_is_loaded(editor, folders, request_model):
    if request_model["sam_model_name"] == "ABSOLUTE":
        request_model = {**request_model, "sam_model_name": str(folders.outside / "mobile_sam.pt")}
    editor.use("mobile_sam.pt")

    assert editor.prepare(**request_model)[0] == 400

    assert editor.thrown == []
    assert editor.detect() == (400, None)
    # the listed file of the same content is loaded
    assert editor.prepare(sam_model_name="mobile_sam.pt", sam_kind="sam") == (200, None)
    assert editor.detect()[0] == 200


def test_another_choice_loads_the_other_model(editor, folders):
    editor.use("sam_vit_b_broken.pth")
    masks = {}
    for name in ("mobile_sam.pt", "mobile_sam_other.pt"):
        editor.release()
        assert editor.prepare(sam_model_name=name, sam_kind="sam") == (200, None)
        status, masks[name] = editor.detect()
        assert status == 200
    assert not np.array_equal(masks["mobile_sam.pt"], masks["mobile_sam_other.pt"]), "the two random models must give two masks"

    for name in ("mobile_sam.pt", "mobile_sam_other.pt"):
        assert editor.prepare(sam_model_name=name, sam_kind="sam") == (200, None)
        np.testing.assert_array_equal(editor.detect()[1], masks[name])


def test_a_model_that_fails_to_load_leaves_no_mask_of_the_picture_before(editor, folders):
    editor.use("mobile_sam.pt")
    assert editor.prepare("first.png") == (200, None)
    assert editor.detect()[0] == 200

    editor.use("sam_vit_b_broken.pth")
    assert editor.prepare("second.png") == (200, None)

    assert len(editor.thrown) == 1
    assert editor.detect() == (400, None)


def test_a_detect_right_after_prepare_waits_for_the_new_model(server, editor, folders, monkeypatch):
    editor.use("mobile_sam.pt")
    assert editor.prepare("first.png") == (200, None)
    status, first = editor.detect()
    assert status == 200

    with monkeypatch.context() as patch:
        # /sam/prepare has answered and its thread gets the lock only later
        patch.setattr(server, "threading", SimpleNamespace(Thread=lambda target, args: threading.Timer(0.5, target, args)))
        assert editor.prepare("second.png", sam_model_name="mobile_sam_other.pt", sam_kind="sam") == (200, None)
        status, second = editor.detect()
    assert status == 200
    assert not np.array_equal(second, first)

    editor.release()
    assert editor.prepare("second.png", sam_model_name="mobile_sam_other.pt", sam_kind="sam") == (200, None)
    np.testing.assert_array_equal(second, editor.detect()[1])


def test_the_guide_names_what_is_missing_for_the_chosen_model(server, editor, folders, monkeypatch):
    editor.use("sam_vit_b_missing.pth")
    sams, checkpoints = [str(folders.sams)], [str(folders.checkpoints)]
    sources = server.sam_model_sources

    def guide(**request_model):
        status, body = editor.prepare(**request_model)
        assert status == 400 and editor.detect() == (400, None)
        return body

    assert guide() == {"kind": "sam", "missing": ["model_not_found"], "folders": sams, **sources["sam"]}
    assert guide(sam_model_name="gone.pt", sam_kind="sam") == {"kind": "sam", "missing": ["model_not_found"], "folders": sams, **sources["sam"]}
    assert guide(sam_model_name="", sam_kind="sam3") == {"kind": "sam3", "missing": ["model_not_found"], "folders": sams + checkpoints, **sources["sam3"]}

    (folders.sams / "sam2.1_hiera_tiny.pt").unlink()
    assert guide(sam_model_name="", sam_kind="sam2") == {"kind": "sam2", "missing": ["no_model_of_kind"], "folders": sams, **sources["sam2"]}

    monkeypatch.setattr(server.core, "is_sam2_available", None)
    assert guide(sam_model_name="sam2.1_hiera_tiny.pt", sam_kind="sam2") == {
        "kind": "sam2", "missing": ["no_model_of_kind", "sam2_package_missing"], "folders": sams, **sources["sam2"], "install": server.core.sam2_install_command}
    (folders.sams / "sam2.1_hiera_tiny.pt").write_bytes(b"")
    assert guide(sam_model_name="sam2.1_hiera_tiny.pt", sam_kind="sam2") == {"kind": "sam2", "missing": ["sam2_package_missing"], "install": server.core.sam2_install_command}

    monkeypatch.delattr(server.comfy.model_base, "SAM3", raising=False)
    assert guide(sam_model_name="sam3_in_checkpoints.safetensors", sam_kind="sam3") == {"kind": "sam3", "missing": ["sam3_unsupported"], "message": server.core.sam3_unavailable_message}
    assert editor.thrown == []


def test_release_drops_the_model_and_the_same_picture_can_be_opened_again(editor, folders):
    editor.use("mobile_sam.pt")
    assert editor.prepare() == (200, None)
    status, mask = editor.detect()
    assert status == 200

    assert editor.release() == 200
    assert editor.detect() == (400, None)

    assert editor.prepare() == (200, None)
    status, again = editor.detect()
    assert status == 200
    np.testing.assert_array_equal(again, mask)


def test_a_running_workflow_holds_the_preparation_until_the_user_accepts(server, editor, folders, monkeypatch):
    queue = server.PromptServer.instance.prompt_queue
    monkeypatch.setattr(queue, "running", [("number", "prompt id", {}, {}, [])])
    editor.use("mobile_sam.pt")

    assert editor.prepare() == (409, {"reason": "workflow_running"})
    assert editor.thrown == [] and editor.detect() == (400, None)
    assert editor.prepare(sam_model_name="gone.pt", sam_kind="sam")[0] == 400, "a model that is missing is told before the workflow"
    assert editor.prepare(accept_running_workflow=True) == (200, None)
    assert editor.detect()[0] == 200
    # the same picture with the same model loads nothing, so nothing is asked
    assert editor.prepare() == (200, None)

    monkeypatch.setattr(queue, "running", [])
    editor.release()
    assert editor.prepare() == (200, None)
    assert editor.detect()[0] == 200


@pytest.fixture
def held_by_a_workflow(server):
    """A model that ComfyUI's model management holds, as a workflow leaves one."""
    held = server.comfy.model_patcher.ModelPatcher(torch.nn.Linear(4, 4), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    server.comfy.model_management.load_models_gpu([held])
    yield held


def test_the_editor_leaves_the_model_management_of_the_workflow_as_it_was(server, editor, held_by_a_workflow):
    mm = server.comfy.model_management

    def loaded():
        return [(id(entry.model), entry.device, entry.currently_used) for entry in mm.current_loaded_models]

    before = loaded()
    assert (id(held_by_a_workflow), torch.device("cpu"), True) in before
    used = []
    editor.use("sam_vit_b_01ec64.pth")
    for kind, model_name in (("sam", "sam_vit_b_01ec64.pth"), ("sam2", "sam2.1_hiera_tiny.pt"), ("sam3", "sam3.1_multiplex_fp16.safetensors")):
        if model_name not in editor.models()["models"][kind] or kind == "sam2" and not server.core.is_sam2_available:
            continue
        # the model before is dropped by the editor itself when another is chosen
        assert editor.prepare(sam_model_name=model_name, sam_kind=kind) == (200, None)
        for _ in range(3):
            assert editor.detect()[0] == 200
        assert loaded() == before, kind
        used.append(kind)
    assert editor.release() == 200
    assert loaded() == before
    if not used:
        pytest.skip("no SAM, SAM2 or SAM3 model in the model folders")
