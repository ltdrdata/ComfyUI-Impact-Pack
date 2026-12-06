from argparse import Namespace
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import pytest

from e2e_ui import browser_session
from test_e2e_widget_catalog import export_workflow

BUTTON = "Impact: Preview in a window"
KSAMPLER, FIRST, SECOND = 5, 20, 21
STEPS = {FIRST: 12, SECOND: 18}
LAYOUT = {1: [0, 0], 2: [0, 180], 3: [0, 400], 4: [0, 620], 5: [460, 0], 6: [460, 330], 10: [460, 440], 11: [460, 620], 12: [0, 760], 13: [0, 940], 14: [460, 820],
          20: [860, 0], 21: [1660, 0], 22: [1660, 0], 30: [2460, 0]}
SIZE_WHERE_A_PREVIEW_SHARES_THE_HEIGHT_WITH_THE_WILDCARD_BOX = [360, 900]
BLANK, OTHER_BLANK = (1300, 1050), (1500, 1000)

READ = """(app, ids) => {
    const read = id => {
        const node = app.graph.getNodeById(id)
        const element = document.querySelector(`[data-node-id="${id}"]`)
        const text = element?.querySelector('textarea') ?? node.widgets.find(widget => widget.name === 'wildcard')?.element
        return {
            preview: LiteGraph.vueNodesMode ? String(id) in app.nodePreviewImages : node.widgets.some(widget => widget.name === '$$canvas-image-preview'),
            height: Math.round(element ? element.getBoundingClientRect().height / app.canvas.ds.scale : node.size[1]),
            wildcard: text ? Math.round(text.getBoundingClientRect().height / app.canvas.ds.scale) : null,
            window: node.properties.impact_preview_window ?? null,
        }
    }
    return {
        nodes: Object.fromEntries(ids.map(id => [id, read(id)])),
        previews: Object.keys(app.nodePreviewImages).sort(),
        selected: [...app.canvas.selectedItems].map(item => Number(item.id)),
        windows: [...document.querySelectorAll('.impact-preview-window')].map(box => ({
            title: box.querySelector('header span').textContent, box: [box.offsetLeft, box.offsetTop, box.offsetWidth, box.offsetHeight],
            picture: box.querySelector('img').clientWidth, size: box.querySelectorAll('header span')[1].textContent, previews: box.previews ?? 0, selected: box.classList.contains('selected'),
        })),
    }
}"""


SAMPLING = {"cfg": 6.0, "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}
CONDITIONED_MODEL = {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0]}
MODELS = {**CONDITIONED_MODEL, "clip": ["1", 1], "vae": ["1", 2]}
IMAGE, MASK, SEGS, BASIC_PIPE, FACE_DETECTOR, DETAILER_PIPE = ["6", 0], ["10", 0], ["11", 0], ["12", 0], ["13", 0], ["14", 0]
MASKING = {"feather": 5, "noise_mask": True, "force_inpaint": True}
FACE = {"bbox_threshold": 0.3, "bbox_dilation": 10, "bbox_crop_factor": 3.0, "sam_detection_hint": "center-1", "sam_dilation": 0, "sam_threshold": 0.93, "sam_bbox_expansion": 0,
        "sam_mask_hint_threshold": 0.7, "sam_mask_hint_use_negative": "False", "drop_size": 10}
INPUTS_OF_ITS_OWN = {
    "DetailerForEach": {"segs": SEGS, **MODELS, **MASKING, "wildcard": "", "cycle": 1},
    "DetailerForEachDebug": {"segs": SEGS, **MODELS, **MASKING, "wildcard": "", "cycle": 1},
    "DetailerForEachAutoRetry": {"segs": SEGS, **MODELS, **MASKING, "wildcard": "", "cycle": 1, "max_retries": 1},
    "DetailerForEachPipe": {"segs": SEGS, "basic_pipe": BASIC_PIPE, **MASKING, "wildcard": "", "refiner_ratio": 0.2, "cycle": 1},
    "DetailerForEachDebugPipe": {"segs": SEGS, "basic_pipe": BASIC_PIPE, **MASKING, "wildcard": "", "refiner_ratio": 0.2, "cycle": 1},
    "FaceDetailer": {**MODELS, **MASKING, **FACE, "bbox_detector": FACE_DETECTOR, "wildcard": "", "cycle": 1},
    "FaceDetailerPipe": {"detailer_pipe": DETAILER_PIPE, **MASKING, **FACE, "refiner_ratio": 0.2, "cycle": 1},
    "MaskDetailerPipe": {"mask": MASK, "basic_pipe": BASIC_PIPE, "mask_mode": True, "feather": 5, "crop_factor": 3.0, "drop_size": 10, "refiner_ratio": 0.2, "batch_size": 1, "cycle": 1},
    "SEGSDetailer": {"segs": SEGS, "basic_pipe": BASIC_PIPE, "noise_mask": True, "force_inpaint": True, "refiner_ratio": 0.2, "batch_size": 1, "cycle": 1},
    "SEGSDetailerForAnimateDiff": {"segs": SEGS, "basic_pipe": BASIC_PIPE, "refiner_ratio": 0.2},
    "DetailerForEachPipeForAnimateDiff": {"segs": SEGS, "basic_pipe": BASIC_PIPE, "feather": 5, "refiner_ratio": 0.2},
}
RETURN_SEGS = {"SEGSDetailer", "SEGSDetailerForAnimateDiff"}


def graph(detailers, class_type="DetailerForEach"):
    nodes = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": os.environ["IMPACT_E2E_CHECKPOINT"]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a portrait photo of a woman in a garden", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "worst quality", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 8, **SAMPLING, **CONDITIONED_MODEL, "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": 512, "height": 512}},
        "11": {"class_type": "MaskToSEGS", "inputs": {"mask": MASK, "combined": False, "crop_factor": 1.0, "bbox_fill": False, "drop_size": 10, "contour_fill": False}},
    }
    inputs = INPUTS_OF_ITS_OWN[class_type]
    if BASIC_PIPE in inputs.values() or DETAILER_PIPE in inputs.values():
        nodes["12"] = {"class_type": "ToBasicPipe", "inputs": MODELS}
    if FACE_DETECTOR in inputs.values() or DETAILER_PIPE in inputs.values():
        nodes["13"] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": os.environ["IMPACT_E2E_FACE_DETECTOR"]}}
    if DETAILER_PIPE in inputs.values():
        nodes["14"] = {"class_type": "BasicPipeToDetailerPipe", "inputs": {"basic_pipe": BASIC_PIPE, "bbox_detector": FACE_DETECTOR, "wildcard": "",
                                                                           "Select to add LoRA": "Select the LoRA to add to the text", "Select to add Wildcard": "Select the Wildcard to add to the text"}}
    image = IMAGE
    for node_id in (FIRST, SECOND)[:detailers]:
        picture = "image_frames" if class_type.endswith("ForAnimateDiff") else "image"
        nodes[str(node_id)] = {"class_type": class_type, "inputs": {picture: image, "guide_size": 512, "guide_size_for": True, "max_size": 512, "seed": 1, "steps": STEPS[node_id], **SAMPLING, **inputs}}
        image = [str(node_id), 0]
    if class_type in RETURN_SEGS:
        nodes["22"] = {"class_type": "SEGSPaste", "inputs": {"image": IMAGE, "segs": image, "feather": 5, "alpha": 255}}
        image = ["22", 0]
    nodes["30"] = {"class_type": "PreviewImage", "inputs": {"images": image}}
    return nodes


@pytest.fixture(params=["canvas", "vue"])
def ui(tmp_path, request):
    args = Namespace(base_url=os.environ.get("IMPACT_E2E_BASE_URL", "http://127.0.0.1:18188"), browser_channel="chrome", headed=False, timeout=300,
                     artifacts=Path(os.environ.get("IMPACT_E2E_ARTIFACTS", str(tmp_path))) / request.node.name)
    with browser_session(args) as ui:
        ui.page.set_viewport_size({"width": 2200, "height": 1100})
        ui.app.evaluate("""async (app, vue) => {
            await app.extensionManager.setting.set('Comfy.VueNodes.Enabled', vue)
            await app.extensionManager.setting.set('Comfy.Execution.PreviewMethod', 'latent2rgb')
        }""", request.param == "vue")
        yield ui


def load(ui, detailers=1, class_type="DetailerForEach"):
    ui.new_workflow()
    ui.app.evaluate("""async (app, [nodes, layout, detailers, size]) => {
        await app.loadApiJson(nodes, 'preview-window')
        for (const node of app.graph._nodes) {
            node.pos = layout[node.id]
            if (detailers.includes(Number(node.id))) node.setSize(size)
        }
        app.canvas.ds.scale = 0.6
        app.canvas.ds.offset = [140, 420]
        app.canvas.setDirty(true, true)
    }""", [graph(detailers, class_type), {str(node_id): place for node_id, place in LAYOUT.items()}, [FIRST, SECOND], SIZE_WHERE_A_PREVIEW_SHARES_THE_HEIGHT_WITH_THE_WILDCARD_BOX])
    ui.page.wait_for_timeout(1000)


def read(ui, *ids):
    return ui.app.evaluate(READ, list(ids))


def title_of(ui, node_id):
    return ui.app.evaluate("(app, id) => { const node = app.graph.getNodeById(id); return app.canvasPosToClientPos([node.pos[0] + 100, node.pos[1] - 14]) }", node_id)


def select(ui, *ids):
    ui.page.mouse.click(*BLANK)
    for index, node_id in enumerate(ids):
        if index:
            ui.page.keyboard.down("Shift")
        ui.page.mouse.click(*title_of(ui, node_id))
    ui.page.keyboard.up("Shift")
    return ui.page.get_by_test_id("selection-toolbox")


def press_button(ui, *ids):
    select(ui, *ids).get_by_role("button", name=BUTTON, exact=True).click()
    ui.page.wait_for_timeout(300)


def keep_the_server_from_answering_from_its_cache(ui):
    ui.app.evaluate("""(app, seed) => {
        for (const node of [app.graph, ...app.graph._nodes.flatMap(node => node.subgraph ?? [])].flatMap(graph => graph._nodes)) {
            const widget = node.widgets?.find(widget => widget.name === 'seed')
            if (widget) widget.value = seed
        }
    }""", time.time_ns() % 2 ** 40)


def count_the_previews_of_each_window(ui):
    ui.app.evaluate("""() => {
        for (const box of document.querySelectorAll('.impact-preview-window')) {
            box.previews = 0
            box.counted ??= new MutationObserver(changes => { box.previews += changes.length }).observe(box.querySelector('img'), { attributeFilter: ['src'] }) ?? true
        }
    }""")


def run(ui, *ids):
    keep_the_server_from_answering_from_its_cache(ui)
    count_the_previews_of_each_window(ui)
    ui.page.mouse.move(*BLANK)
    ui.page.wait_for_timeout(500)
    with ui.page.expect_response(lambda r: urlsplit(r.url).path in ("/prompt", "/api/prompt") and r.request.method == "POST") as submitted:
        ui.page.get_by_test_id("queue-button").click()
    prompt_id = submitted.value.json()["prompt_id"]
    readings, deadline = [], time.monotonic() + ui.timeout
    while time.monotonic() < deadline:
        readings.append(read(ui, KSAMPLER, *ids))
        if len(readings) % 5 == 0:
            entry = ui.page.request.get(f"{ui.base_url}/history/{prompt_id}").json().get(prompt_id)
            if entry:
                assert entry["status"]["status_str"] == "success", entry["status"]
                ui.page.wait_for_timeout(800)
                readings.append(read(ui, KSAMPLER, *ids))
                in_window = [reading for reading in readings if any(box["previews"] for box in reading["windows"])]
                return readings, in_window
        ui.page.wait_for_timeout(50)
    raise TimeoutError(prompt_id)


def test_a_detailer_shows_its_preview_in_a_window_and_keeps_its_size(ui, tmp_path):
    load(ui)
    assert select(ui, KSAMPLER).get_by_role("button", name=BUTTON, exact=True).count() == 0
    before = read(ui, FIRST)["nodes"][str(FIRST)]

    readings, _ = run(ui, FIRST)
    on_node = readings[-1]["nodes"][str(FIRST)]
    assert on_node["preview"] and (on_node["wildcard"], on_node["height"]) != (before["wildcard"], before["height"])

    press_button(ui, FIRST)
    opened = read(ui, FIRST)
    assert [box["title"] for box in opened["windows"]] == [f"Detailer (SEGS) #{FIRST}"]
    assert opened["nodes"][str(FIRST)]["window"] == dict(zip("xywh", opened["windows"][0]["box"]))

    readings, in_window = run(ui, FIRST)
    assert any(reading["nodes"][str(KSAMPLER)]["preview"] for reading in readings)
    assert in_window[-1]["windows"][0]["previews"] == STEPS[FIRST]
    for reading in [opened, *readings]:
        node = reading["nodes"][str(FIRST)]
        assert (node["preview"], node["wildcard"], node["height"]) == (False, before["wildcard"], before["height"]), node

    left, top, width, height = in_window[-1]["windows"][0]["box"]
    picture = in_window[-1]["windows"][0]["picture"]
    ui.page.mouse.move(left + width - 4, top + height - 4)
    ui.page.mouse.down()
    ui.page.mouse.move(left + width + 196, top + height + 156, steps=8)
    ui.page.mouse.up()
    ui.page.mouse.move(left + 60, top + 12)
    ui.page.mouse.down()
    ui.page.mouse.move(left - 240, top + 92, steps=8)
    ui.page.mouse.up()
    ui.page.wait_for_timeout(300)
    placed = read(ui, FIRST)
    assert placed["windows"][0]["box"] == [left - 300, top + 80, width + 200, height + 160]
    assert placed["windows"][0]["picture"] == picture + 200
    assert placed["nodes"][str(FIRST)]["window"] == dict(zip("xywh", placed["windows"][0]["box"]))

    saved = tmp_path / "preview-window.json"
    export_workflow(ui, saved)
    assert next(node for node in json.loads(saved.read_text())["nodes"] if node["id"] == FIRST)["properties"]["impact_preview_window"] == placed["nodes"][str(FIRST)]["window"]
    ui.new_workflow()
    ui.page.wait_for_timeout(500)
    assert ui.page.locator(".impact-preview-window").count() == 0
    ui.load_workflow(saved, len(graph(1)))
    assert read(ui, FIRST)["windows"][0]["box"] == placed["windows"][0]["box"]

    ui.app.evaluate("app => { app.canvas.ds.scale = 0.6; app.canvas.ds.offset = [140, 420]; app.canvas.setDirty(true, true) }")
    ui.page.wait_for_timeout(500)
    press_button(ui, FIRST)
    closed = read(ui, FIRST)
    assert closed["windows"] == [] and closed["nodes"][str(FIRST)]["window"] is None
    readings, _ = run(ui, FIRST)
    assert readings[-1]["nodes"][str(FIRST)]["preview"]


def test_each_of_two_detailers_shows_its_own_preview_in_its_own_window(ui):
    load(ui, detailers=2)
    press_button(ui, FIRST, SECOND)
    assert [box["title"] for box in read(ui)["windows"]] == [f"Detailer (SEGS) #{FIRST}", f"Detailer (SEGS) #{SECOND}"]
    readings, _ = run(ui, FIRST, SECOND)
    assert [box["previews"] for box in readings[-1]["windows"]] == [STEPS[FIRST], STEPS[SECOND]]
    assert not any(reading["nodes"][str(node_id)]["preview"] for reading in readings for node_id in (FIRST, SECOND))

    select(ui, SECOND)
    assert [box["selected"] for box in read(ui)["windows"]] == [False, True]
    ui.page.mouse.click(*OTHER_BLANK)
    assert [box["selected"] for box in read(ui)["windows"]] == [False, False]
    ui.page.locator(".impact-preview-window").first.locator("img").click()
    picked = read(ui)
    assert picked["selected"] == [FIRST] and [box["selected"] for box in picked["windows"]] == [True, False]
    assert ui.page.get_by_test_id("selection-toolbox").get_by_role("button", name=BUTTON, exact=True).is_visible()

    ui.page.locator(".impact-preview-window").first.get_by_role("button").click()
    assert [box["title"] for box in read(ui)["windows"]] == [f"Detailer (SEGS) #{SECOND}"]
    readings, _ = run(ui, FIRST, SECOND)
    last = readings[-1]
    assert last["nodes"][str(FIRST)]["preview"] and not last["nodes"][str(SECOND)]["preview"] and last["windows"][0]["previews"] == STEPS[SECOND]


def test_a_detailer_in_a_subgraph_shows_its_preview_in_its_window(ui):
    load(ui)
    press_button(ui, FIRST)
    select(ui, FIRST).get_by_role("button", name="Convert Selection to Subgraph", exact=True).click()
    ui.page.wait_for_function("app => app.graph._nodes.some(node => node.subgraph)", arg=ui.app)
    ui.page.wait_for_timeout(500)
    assert [box["title"] for box in read(ui)["windows"]] == [f"Detailer (SEGS) #{FIRST}"]
    readings, _ = run(ui)
    assert readings[-1]["windows"][0]["previews"] == STEPS[FIRST]
    assert all(set(reading["previews"]) <= {str(KSAMPLER), "impact_preview_window"} for reading in readings), {key for reading in readings for key in reading["previews"]}


@pytest.mark.parametrize("class_type", INPUTS_OF_ITS_OWN)
def test_every_detailer_previews_in_its_window(ui, class_type):
    load(ui, class_type=class_type)
    readings, _ = run(ui, FIRST)
    assert readings[-1]["nodes"][str(FIRST)]["preview"]

    press_button(ui, FIRST)
    opened = read(ui, FIRST)
    assert [box["title"] for box in opened["windows"]] == [ui.app.evaluate("(app, id) => `${app.graph.getNodeById(id).title} #${id}`", FIRST)]
    readings, _ = run(ui, FIRST)
    previews = readings[-1]["windows"][0]["previews"]
    assert previews and previews % STEPS[FIRST] == 0, previews
    assert readings[-1]["windows"][0]["size"]
    for reading in readings:
        assert reading["nodes"][str(FIRST)] == opened["nodes"][str(FIRST)]

