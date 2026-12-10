from argparse import Namespace
import io
import json
import os
from pathlib import Path
import time

import pytest
from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, expect

from e2e_ui import ComfyUI, browser_session


def slots(ui):
    # The frontend restores schema-declared ANY types on load. Compare slot
    # identities and typed links, rather than transient labels/type narrowing.
    return ui.app.evaluate("""app => ({
        nodes: Object.fromEntries(app.graph._nodes.map(node => [node.id, {
            type: node.type,
            inputs: node.inputs.map(slot => ({name: slot.name, link: slot.link ?? null})),
            outputs: node.outputs.map(slot => slot.links ?? []),
            select: node.widgets?.find(widget => widget.name === 'select')?.value,
        }])),
        links: app.graph.serialize().links,
    })""")


def delete_node(ui, node_id):
    x, y = ui.app.evaluate("""(app, id) => {
        const node = app.graph.getNodeById(id);
        return app.canvasPosToClientPos([node.pos[0] + node.size[0] / 2, node.pos[1] - 10]);
    }""", node_id)
    ui.page.mouse.click(x, y)
    ui.page.keyboard.press("Delete")
    ui.page.wait_for_function("({app, id}) => !app.graph.getNodeById(id)", arg={"app": ui.app, "id": node_id})
    return x, y + 60


@pytest.fixture
def ui(tmp_path, request):
    artifacts = Path(os.environ.get("IMPACT_E2E_ARTIFACTS", str(tmp_path))) / request.node.name
    args = Namespace(base_url=os.environ.get("IMPACT_E2E_BASE_URL", "http://127.0.0.1:18188"),
                     browser_channel="chrome", headed=False, timeout=30, artifacts=artifacts)
    with browser_session(args) as browser:
        # Fresh ComfyUI profiles open the template browser on startup.
        browser.page.keyboard.press("Escape")
        browser.page.set_default_timeout(10000)
        yield browser, args


CASES = [
    ("Switch (Any)", "ImpactSwitch"),
    ("Make List (Any)", "ImpactMakeAnyList"),
    ("Inversed Switch (Any)", "ImpactInversedSwitch"),
]

WORKFLOWS = {
    "ImpactSwitch": ("switch-inputs.json", {"20": ["second"]}),
    "ImpactMakeAnyList": ("list-inputs.json", {"20": ["first", "second", "third"]}),
    "ImpactInversedSwitch": ("inversed-switch-outputs.json", {"21": ["routed"]}),
}


def fixture_slots(workflow):
    nodes = {}
    for node in workflow["nodes"]:
        state = {
            "type": node["type"],
            "inputs": [{"name": slot["name"], "link": slot.get("link")} for slot in node["inputs"]],
            "outputs": [slot.get("links") or [] for slot in node["outputs"]],
            "select": node.get("widgets_values_named", {}).get("select"),
        }
        nodes[str(node["id"])] = state
    return {"nodes": nodes, "links": workflow["links"]}


def load_example(browser, node_type):
    filename, expected_text = WORKFLOWS[node_type]
    path = Path(__file__).parent / "workflows" / filename
    workflow = json.loads(path.read_text())
    browser.new_workflow()
    browser.load_workflow(path, len(workflow["nodes"]))
    assert slots(browser) == fixture_slots(workflow)
    return expected_text


def text_outputs(browser):
    return {node: output["text"] for node, output in browser.run()["outputs"].items() if "text" in output}


def create_workflow(ui, title, node_type):
    ui.new_workflow()
    source = ui.add_node("ImpactWildcardProcessor", "ImpactWildcardProcessor", 220, 230)
    ui.page.get_by_placeholder("Wildcard Prompt (User input)", exact=True).fill("switch-e2e")
    target = ui.add_node(title, node_type, 750, 230)
    preview = ui.add_node("Preview as Text", "PreviewAny", 1200, 520)
    ui.connect("ImpactWildcardProcessor", node_type)
    ui.connect(node_type, "PreviewAny")
    assert ui.run()["outputs"][preview]["text"] == ["switch-e2e"]
    workflow = ui.app.evaluate("app => app.graph.serialize()")
    return source, target, preview, {"name": f"{node_type}.json", "mimeType": "application/json",
                                     "buffer": json.dumps(workflow).encode("utf-8")}


@pytest.mark.parametrize("node_type", WORKFLOWS)
def test_workflow_import_and_browser_reload(ui, node_type):
    browser, args = ui
    expected = load_example(browser, node_type)
    before = slots(browser)
    assert text_outputs(browser) == expected

    browser.page.reload(wait_until="domcontentloaded")
    expect(browser.page.get_by_test_id("queue-button")).to_be_visible(timeout=60000)
    browser = ComfyUI(browser.page, args)
    browser.page.wait_for_function("""({app, count}) => app.graph._nodes.length === count && !app.configuringGraph""",
                                   arg={"app": browser.app, "count": len(before["nodes"])})
    assert slots(browser) == before
    assert text_outputs(browser) == expected


@pytest.mark.parametrize("title,node_type", CASES, ids=[case[1] for case in CASES])
def test_disconnect_and_reconnect_after_loading(ui, title, node_type):
    browser, _ = ui
    source, target, preview, payload = create_workflow(browser, title, node_type)
    before = slots(browser)
    browser.new_workflow()
    browser.load_workflow(payload, 3)
    assert slots(browser) == before
    before = before["nodes"][target]
    if node_type == "ImpactInversedSwitch":
        position = delete_node(browser, preview)
        assert len(slots(browser)["nodes"][target]["outputs"]) == len(before["outputs"]) - 1
        preview = browser.add_node("Preview as Text", "PreviewAny", *position)
        browser.connect(node_type, "PreviewAny")
    else:
        position = delete_node(browser, source)
        assert len(slots(browser)["nodes"][target]["inputs"]) == len(before["inputs"]) - 1
        browser.add_node("ImpactWildcardProcessor", "ImpactWildcardProcessor", *position)
        target_slot = browser.app.evaluate("""(app, type) => app.graph._nodes.find(node => node.type === type)
            .inputs.findIndex(slot => slot.name === (type === 'ImpactSwitch' ? 'input1' : 'value1'))""", node_type)
        browser.connect("ImpactWildcardProcessor", node_type, target_slot)
    browser.page.get_by_placeholder("Wildcard Prompt (User input)", exact=True).fill("reconnected-e2e")
    assert browser.run()["outputs"][preview]["text"] == ["reconnected-e2e"]


@pytest.mark.parametrize("title,node_type", CASES, ids=[case[1] for case in CASES])
@pytest.mark.parametrize("output_first", [False, True], ids=["input_first", "output_first"])
def test_wildcard_output_connections_in_native_workflow(ui, title, node_type, output_first):
    browser, _ = ui
    browser.new_workflow()
    source = browser.add_node("ImpactValueReceiver", "ImpactValueReceiver", 220, 230)
    target = browser.add_node(title, node_type, 750, 230)
    preview = browser.add_node("Preview as Text", "PreviewAny", 1200, 520)
    browser.choose("ImpactValueReceiver", "typ", "BOOLEAN")
    target_slot = browser.app.evaluate("""(app, id) => app.graph.getNodeById(id).inputs.findIndex(
        slot => ['input', 'input1', 'value1'].includes(slot.name))""", target)
    if output_first:
        browser.connect(node_type, "PreviewAny")
    browser.connect("ImpactValueReceiver", node_type, target_slot)
    if not output_first:
        browser.connect(node_type, "PreviewAny")
    assert text_outputs(browser) == {preview: ["False"]}
    before = slots(browser)
    widget_names = {source: ["typ", "value", "link_id"], target: [] if node_type == "ImpactMakeAnyList" else ["select", "sel_mode"]}
    widgets = browser.app.evaluate("""(app, ids) => Object.fromEntries(ids.map(id =>
        [id, (app.graph.getNodeById(id).widgets ?? []).map(widget => widget.name)]))""", [source, target])
    assert widgets == widget_names
    saved = browser.app.evaluate("app => app.graph.serialize()")
    browser.new_workflow()
    browser.load_workflow({"name": "wildcard-output-native.json", "mimeType": "application/json",
                           "buffer": json.dumps(saved).encode()}, 3)
    assert slots(browser) == before
    after = browser.app.evaluate("app => app.graph.serialize()")
    for node_id in (source, target):
        original = next(node for node in saved["nodes"] if str(node["id"]) == node_id)
        restored = next(node for node in after["nodes"] if str(node["id"]) == node_id)
        assert restored.get("widgets_values", []) == original.get("widgets_values", [])
    assert browser.app.evaluate("""(app, ids) => Object.fromEntries(ids.map(id =>
        [id, (app.graph.getNodeById(id).widgets ?? []).map(widget => widget.name)]))""", [source, target]) == widget_names
    assert text_outputs(browser) == {preview: ["False"]}
    browser.choose("ImpactValueReceiver", "typ", "STRING")
    assert text_outputs(browser) == {preview: [""]}


@pytest.mark.parametrize("node_type,removed,side", [
    ("ImpactSwitch", 3, "inputs"),
    ("ImpactInversedSwitch", 22, "outputs"),
])
def test_keep_selection_when_removing_another_connection(ui, node_type, removed, side):
    browser, _ = ui
    expected = load_example(browser, node_type)
    assert text_outputs(browser) == expected
    before = slots(browser)["nodes"]["10"]
    delete_node(browser, removed)
    after = slots(browser)["nodes"]["10"]
    assert len(after[side]) == len(before[side]) - 1
    assert after["select"] == 2
    assert text_outputs(browser) == expected


def test_inversed_switch_keeps_other_outputs_when_reroute_disconnects_during_load(ui):
    browser, _ = ui
    path = Path(__file__).parent / "workflows" / "inversed-switch-outputs.json"
    workflow = json.loads(path.read_text())
    reroute = next(node for node in workflow["nodes"] if node["id"] == 20)
    reroute.update(type="Reroute", size=[100, 26], widgets_values=[],
                   inputs=[{"name": "", "type": "*", "link": 2}],
                   outputs=[{"name": "", "type": "STRING", "links": None}])
    expected = fixture_slots(workflow)
    expected["links"] = [[1, 1, 0, 10, 0, "STRING"], [3, 10, 0, 21, 0, "STRING"], [4, 10, 1, 22, 0, "STRING"]]
    expected["nodes"]["10"]["outputs"] = [[3], [4], []]
    expected["nodes"]["10"]["select"] = 1
    expected["nodes"]["20"]["inputs"][0]["link"] = None
    browser.new_workflow()
    payload = {"name": "inversed-switch-reroute.json", "mimeType": "application/json",
               "buffer": json.dumps(workflow).encode("utf-8")}
    browser.load_workflow(payload, len(workflow["nodes"]))
    assert slots(browser) == expected
    assert text_outputs(browser) == {"21": ["routed"]}


@pytest.mark.parametrize("node_type", ["ImpactSwitch", "ImpactInversedSwitch", "LatentSwitch", "SEGSSwitch"])
@pytest.mark.parametrize("select_on_prompt", [False, True], ids=["on_execution", "on_prompt"])
def test_switch_selection_modes_and_legacy_names(ui, node_type, select_on_prompt):
    browser, _ = ui
    original_type = "ImpactInversedSwitch" if node_type == "ImpactInversedSwitch" else "ImpactSwitch"
    filename, expected = WORKFLOWS[original_type]
    workflow = json.loads((Path(__file__).parent / "workflows" / filename).read_text())
    target = next(node for node in workflow["nodes"] if node["id"] == 10)
    target["type"] = node_type
    target["widgets_values"][1] = select_on_prompt
    target["widgets_values_named"]["sel_mode"] = select_on_prompt
    browser.new_workflow()
    browser.load_workflow({"name": f"{node_type}-{select_on_prompt}.json", "mimeType": "application/json",
                           "buffer": json.dumps(workflow).encode("utf-8")}, len(workflow["nodes"]))
    assert slots(browser) == fixture_slots(workflow)
    assert text_outputs(browser) == expected


@pytest.mark.parametrize("node_type", ["ImpactSwitch", "LatentSwitch", "SEGSSwitch"])
@pytest.mark.parametrize("select_on_prompt", [False, True], ids=["on_execution", "on_prompt"])
def test_inversed_switch_branches_rejoin(ui, node_type, select_on_prompt):
    browser, _ = ui
    prompt = {
        "source": {"class_type": "EmptyImage", "inputs": {"width": 16, "height": 16, "batch_size": 1, "color": 0xFF0000}},
        "select": {"class_type": "ImpactInt", "inputs": {"value": 2}},
        "inverse": {"class_type": "ImpactInversedSwitch", "inputs": {
            "input": ["source", 0], "select": ["select", 0], "sel_mode": select_on_prompt}},
        "branch1": {"class_type": "ImageInvert", "inputs": {"image": ["inverse", 0]}},
        "branch2": {"class_type": "ImageToMask", "inputs": {"image": ["inverse", 1], "channel": "red"}},
        "branch3": {"class_type": "ImageToMask", "inputs": {"image": ["inverse", 2], "channel": "green"}},
        "white": {"class_type": "MaskToImage", "inputs": {"mask": ["branch2", 0]}},
        "black": {"class_type": "MaskToImage", "inputs": {"mask": ["branch3", 0]}},
        "switch": {"class_type": node_type, "inputs": {
            "input1": ["branch1", 0], "input2": ["white", 0], "input3": ["black", 0],
            "select": ["select", 0], "sel_mode": select_on_prompt}},
        "preview": {"class_type": "PreviewImage", "inputs": {"images": ["switch", 0]}},
    }
    if select_on_prompt:
        for index in (1, 2, 3):
            prompt[f"side{index}"] = {"class_type": "PreviewImage", "inputs": {"images": ["inverse", index - 1]}}
    else:
        prompt["choice"] = prompt.pop("select")
        prompt["selector_image"] = {"class_type": "EmptyImage", "inputs": {
            "width": 16, "height": 16, "batch_size": ["choice", 0], "color": 0}}
        prompt["select"] = {"class_type": "GetImageSize", "inputs": {"image": ["selector_image", 0]}}
        for node in ("inverse", "switch"):
            prompt[node]["inputs"]["select"] = ["select", 2]
    browser.new_workflow()
    browser.load_workflow({"name": "switch-branches-api.json", "mimeType": "application/json",
                           "buffer": json.dumps(prompt).encode()}, len(prompt))
    before = slots(browser)
    for value in (2, 1, 3, 2, None):
        if value is None:
            saved = browser.app.evaluate("app => app.graph.serialize()")
            browser.new_workflow()
            browser.load_workflow({"name": "switch-branches.json", "mimeType": "application/json",
                                   "buffer": json.dumps(saved).encode()}, len(prompt))
            assert slots(browser) == before
            value = 2
        else:
            browser.set_number("ImpactInt", "value", value)
        entry = browser.run()
        outputs = browser.images(entry)
        expected = {"preview": {1: (0, 255, 255), 2: (255, 255, 255), 3: (0, 0, 0)}[value]}
        if select_on_prompt:
            expected[f"side{value}"] = (255, 0, 0)
            executed_prompt = entry["prompt"][2]
            for index in (1, 2, 3):
                link = ["inverse", index - 1] if index == value else None
                assert executed_prompt[f"branch{index}"]["inputs"].get("image") == link
                assert executed_prompt[f"side{index}"]["inputs"].get("images") == link
            assert {name for name in executed_prompt["switch"]["inputs"] if name.startswith("input")} == {f"input{value}"}
        assert outputs.keys() == expected.keys()
        for node, color in expected.items():
            assert len(outputs[node]) == 1
            image = outputs[node][0]
            assert image.size == (16, 16)
            assert image.getextrema() == tuple((v, v) for v in color)


@pytest.mark.parametrize("select_on_prompt", [False, True], ids=["on_execution", "on_prompt"])
def test_switch_does_not_execute_unselected_input(ui, select_on_prompt):
    browser, _ = ui
    prompt = {
        "select": {"class_type": "ImpactInt", "inputs": {"value": 1}},
        "safe": {"class_type": "PrimitiveInt", "inputs": {"value": 7}},
        "poison": {"class_type": "ImpactValueReceiver", "inputs": {"typ": "INT", "value": "not-an-integer", "link_id": 0}},
        "poison_int": {"class_type": "ImpactConvertDataType", "inputs": {"value": ["poison", 0]}},
        "switch": {"class_type": "ImpactSwitch", "inputs": {
            "select": ["select", 0], "sel_mode": select_on_prompt, "input1": ["safe", 0], "input2": ["poison_int", 2]}},
        "preview": {"class_type": "PreviewAny", "inputs": {"source": ["switch", 0]}},
    }
    browser.new_workflow()
    browser.load_workflow({"name": "unselected-input.json", "mimeType": "application/json",
                           "buffer": json.dumps(prompt).encode()}, len(prompt))
    inputs = slots(browser)["nodes"]["switch"]["inputs"]
    assert {slot["name"] for slot in inputs if slot["link"] is not None} == {"select", "input1", "input2"}
    assert text_outputs(browser) == {"preview": ["7"]}
    saved = browser.app.evaluate("app => app.graph.serialize()")
    browser.new_workflow()
    browser.load_workflow({"name": "unselected-input-saved.json", "mimeType": "application/json",
                           "buffer": json.dumps(saved).encode()}, len(prompt))
    assert text_outputs(browser) == {"preview": ["7"]}
    browser.set_number("ImpactInt", "value", 2)
    with pytest.raises(AssertionError, match="invalid literal for int"):
        browser.run()
    browser.page.keyboard.press("Escape")
    browser.set_number("ImpactInt", "value", 1)
    assert text_outputs(browser) == {"preview": ["7"]}


def test_inversed_switch_disconnected_chain_on_prompt(ui):
    browser, _ = ui
    prompt = {
        "source": {"class_type": "EmptyImage", "inputs": {"width": 16, "height": 16, "batch_size": 1, "color": 0xFF0000}},
        "select": {"class_type": "ImpactInt", "inputs": {"value": 1}},
        "first": {"class_type": "ImpactInversedSwitch", "inputs": {
            "input": ["source", 0], "select": ["select", 0], "sel_mode": True}},
        "second": {"class_type": "ImpactInversedSwitch", "inputs": {
            "input": ["first", 0], "select": ["select", 0], "sel_mode": True}},
        "preview": {"class_type": "PreviewImage", "inputs": {"images": ["second", 0]}},
        "control": {"class_type": "PreviewImage", "inputs": {"images": ["source", 0]}},
    }
    def load_with_select_saved_as(value):
        prompt["select"]["inputs"]["value"] = value
        browser.new_workflow()
        browser.load_workflow({"name": "inversed-switch-chain.json", "mimeType": "application/json",
                               "buffer": json.dumps(prompt).encode()}, len(prompt))

    for value in (1, 2, 1):
        load_with_select_saved_as(value)
        entry = browser.run()
        outputs = set(browser.images(entry))
        assert outputs == ({"control", "preview"} if value == 1 else {"control"})
        executed_prompt = entry["prompt"][2]
        assert ("input" in executed_prompt["first"]["inputs"]) == (value == 1)
        assert ("input" in executed_prompt["second"]["inputs"]) == (value == 1)


@pytest.mark.parametrize("failure", [None, "blocked", "stale"], ids=["updated", "blocked", "stale"])
def test_image_previews_follow_current_execution(ui, failure):
    browser, _ = ui
    prompt = {
        "color": {"class_type": "ImpactInt", "inputs": {"value": 0xFF0000}},
        "source": {"class_type": "EmptyImage", "inputs": {
            "width": 16, "height": 16, "batch_size": 1, "color": ["color", 0]}},
        "preview": {"class_type": "PreviewImage", "inputs": {"images": ["source", 0]}},
    }
    browser.new_workflow()
    browser.load_workflow({"name": "preview-update.json", "mimeType": "application/json",
                           "buffer": json.dumps(prompt).encode()}, len(prompt))
    entry = browser.run()
    assert browser.images(entry)["preview"][0].getextrema() == ((255, 255), (0, 0), (0, 0))
    if failure == "stale":
        meta = entry["outputs"]["preview"]["images"][0]
        old_image = browser.page.request.get(f"{browser.base_url}/view", params={
            key: meta[key] for key in ("filename", "subfolder", "type")
        }).body()
    intercepted = []

    def intercept(route):
        if route.request.resource_type != "image":
            route.continue_()
        else:
            intercepted.append(route.request.url)
            if failure == "blocked":
                route.abort()
            else:
                route.fulfill(content_type="image/png", body=old_image)

    if failure:
        browser.page.route("**/view?**", intercept)
    browser.set_number("ImpactInt", "value", 0x0000FF)
    entry = browser.run()
    if failure == "blocked":
        browser.page.set_default_timeout(1000)
        with pytest.raises(PlaywrightTimeoutError, match="Page.wait_for_function"):
            browser.images(entry)
    elif failure == "stale":
        with pytest.raises(AssertionError, match=r"Preview preview\[0\] pixels differ"):
            browser.images(entry)
    else:
        assert browser.images(entry)["preview"][0].getextrema() == ((0, 0), (0, 0), (255, 255))
    if failure:
        assert intercepted


@pytest.mark.parametrize("node_type,second_size", [
    ("ImpactMakeImageList", 32), ("ImpactMakeImageBatch", 32), ("ImpactMakeMaskList", 32),
    ("ImpactMakeMaskBatch", 16), ("ImpactMakeMaskBatch", 32),
])
def test_image_and_mask_combine_after_loading(ui, node_type, second_size):
    browser, _ = ui
    is_mask = "Mask" in node_type
    prefix = "mask" if is_mask else "image"
    prompt = {
        "first": {"class_type": "SolidMask" if is_mask else "EmptyImage",
                  "inputs": {"width": 16, "height": 16,
                             **({"value": 0.0} if is_mask else {"batch_size": 1, "color": 0xFF0000})}},
        "second": {"class_type": "SolidMask" if is_mask else "EmptyImage",
                   "inputs": {"width": second_size, "height": second_size,
                              **({"value": 1.0} if is_mask else {"batch_size": 1, "color": 0x0000FF})}},
        "combine": {"class_type": node_type, "inputs": {f"{prefix}1": ["first", 0], f"{prefix}2": ["second", 0]}},
        "preview": {"class_type": "PreviewImage", "inputs": {"images": ["to_image" if is_mask else "combine", 0]}},
    }
    if is_mask:
        prompt["to_image"] = {"class_type": "MaskToImage", "inputs": {"mask": ["combine", 0]}}
    browser.new_workflow()
    browser.load_workflow({"name": f"{node_type}-api.json", "mimeType": "application/json",
                           "buffer": json.dumps(prompt).encode("utf-8")}, len(prompt))
    before = slots(browser)
    assert [slot["name"] for slot in before["nodes"]["combine"]["inputs"]] == [f"{prefix}{i}" for i in (1, 2, 3)]
    saved = browser.app.evaluate("app => app.graph.serialize()")
    colors = [(0, 0, 0), (255, 255, 255)] if is_mask else [(255, 0, 0), (0, 0, 255)]
    sizes = [(16, 16), (16, 16) if node_type.endswith("Batch") else (second_size, second_size)]
    for reload_workflow in (False, True):
        if reload_workflow:
            browser.new_workflow()
            browser.load_workflow({"name": f"{node_type}.json", "mimeType": "application/json",
                                   "buffer": json.dumps(saved).encode("utf-8")}, len(prompt))
            assert slots(browser) == before
        images = browser.images(browser.run())["preview"]
        assert len(images) == 2
        for image, color, size in zip(images, colors, sizes):
            assert image.size == size
            assert image.getextrema() == tuple((value, value) for value in color)


@pytest.mark.parametrize("sizes,crops", [
    ([(12, 8)], [None]),
    ([(12, 8), (12, 8)], [None, None]),
    ([(12, 8), (48, 16), (12, 8)], [None, (12, 0, 36, 16), None]),
    ([(24, 16), (6, 8)], [None, (0, 2, 6, 6)]),
    ([(8, 1), (16, 4)], [None, (0, 1, 16, 3)]),
    ([(1, 8), (4, 16)], [None, (1, 0, 3, 16)]),
], ids=["single", "same_size", "downscale_crop", "upscale_crop", "height_one", "width_one"])
def test_mask_batch_preserves_patterns_and_order(ui, sizes, crops):
    browser, _ = ui
    prompt = {}
    inputs = {}
    expected = []
    for index, ((width, height), crop) in enumerate(zip(sizes, crops), 1):
        prefix = f"source{index}"
        value = index / 4
        x, y = width // 4, 0
        patch_width, patch_height = max(1, width // 2), max(1, height // 2)
        prompt.update({
            f"{prefix}_base": {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": width, "height": height}},
            f"{prefix}_patch": {"class_type": "SolidMask", "inputs": {
                "value": value, "width": patch_width, "height": patch_height}},
            f"{prefix}_pattern": {"class_type": "MaskComposite", "inputs": {
                "destination": [f"{prefix}_base", 0], "source": [f"{prefix}_patch", 0],
                "x": x, "y": y, "operation": "add"}},
            f"{prefix}_inverse": {"class_type": "InvertMask", "inputs": {"mask": [f"{prefix}_pattern", 0]}},
            f"{prefix}_image": {"class_type": "MaskToImage", "inputs": {"mask": [f"{prefix}_pattern", 0]}},
            f"{prefix}_inverse_image": {"class_type": "MaskToImage", "inputs": {"mask": [f"{prefix}_inverse", 0]}},
            f"{prefix}_batch": {"class_type": "ImageBatch", "inputs": {
                "image1": [f"{prefix}_image", 0], "image2": [f"{prefix}_inverse_image", 0]}},
            prefix: {"class_type": "ImageToMask", "inputs": {"image": [f"{prefix}_batch", 0], "channel": "red"}},
        })
        inputs[f"mask{index}"] = [prefix, 0]
        for background, foreground in ((0, value), (255, 1 - value)):
            image = Image.new("L", (width, height), background)
            image.paste(int(foreground * 255), (x, y, x + patch_width, y + patch_height))
            if crop is not None:
                image = image.crop(crop).resize(sizes[0], Image.Resampling.LANCZOS)
            expected.append(image.convert("RGB"))
    prompt.update({
        "combine": {"class_type": "ImpactMakeMaskBatch", "inputs": inputs},
        "to_image": {"class_type": "MaskToImage", "inputs": {"mask": ["combine", 0]}},
        "preview": {"class_type": "PreviewImage", "inputs": {"images": ["to_image", 0]}},
    })
    browser.new_workflow()
    browser.load_workflow({"name": "mask-batch-patterns-api.json", "mimeType": "application/json",
                           "buffer": json.dumps(prompt).encode("utf-8")}, len(prompt))
    before = slots(browser)
    assert [slot["name"] for slot in before["nodes"]["combine"]["inputs"]] == [
        f"mask{i}" for i in range(1, len(sizes) + 2)
    ]
    saved = browser.app.evaluate("app => app.graph.serialize()")
    for reload_workflow in (False, True):
        if reload_workflow:
            browser.new_workflow()
            browser.load_workflow({"name": "mask-batch-patterns.json", "mimeType": "application/json",
                                   "buffer": json.dumps(saved).encode("utf-8")}, len(prompt))
            assert slots(browser) == before
        images = browser.images(browser.run())["preview"]
        assert len(images) == len(expected)
        for index, (image, expected_image) in enumerate(zip(images, expected)):
            assert image.size == sizes[0]
            assert image.tobytes() == expected_image.tobytes(), f"Mask {index} pixels differ"


def test_segs_concat_after_loading(ui):
    browser, _ = ui
    prompt = {
        "mask": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": 32, "height": 32}},
        "segs": {"class_type": "MaskToSEGS", "inputs": {"mask": ["mask", 0], "combined": False,
                 "crop_factor": 1.0, "bbox_fill": False, "drop_size": 1, "contour_fill": False}},
        "combine": {"class_type": "ImpactSEGSConcat", "inputs": {"segs1": ["segs", 0], "segs2": ["segs", 0]}},
        "count": {"class_type": "ImpactCount_Elts_in_SEGS", "inputs": {"segs": ["combine", 0]}},
        "preview": {"class_type": "PreviewAny", "inputs": {"source": ["count", 0]}},
    }
    browser.new_workflow()
    browser.load_workflow({"name": "segs-concat-api.json", "mimeType": "application/json",
                           "buffer": json.dumps(prompt).encode("utf-8")}, len(prompt))
    before = slots(browser)
    assert [slot["name"] for slot in before["nodes"]["combine"]["inputs"]] == ["segs1", "segs2", "segs3"]
    assert text_outputs(browser) == {"preview": ["2"]}
    saved = browser.app.evaluate("app => app.graph.serialize()")
    browser.new_workflow()
    browser.load_workflow({"name": "segs-concat.json", "mimeType": "application/json",
                           "buffer": json.dumps(saved).encode("utf-8")}, len(prompt))
    assert slots(browser) == before
    assert text_outputs(browser) == {"preview": ["2"]}


NODES_2 = "Comfy.VueNodes.Enabled"


def marked_slots(browser, node_id, side):
    if browser.app.evaluate(f"app => app.extensionManager.setting.get('{NODES_2}')"):
        return browser.page.evaluate("""([id, side]) => [...document.querySelectorAll(`[data-node-id="${id}"] .lg-slot--${side}:not(.lg-slot--dot-only)`)]
            .map(row => [row, getComputedStyle(row, '::after')])
            .filter(([row, bar]) => bar.content !== 'none' && getComputedStyle(row).backgroundColor !== 'rgba(0, 0, 0, 0)')
            .map(([row, bar]) => [row.textContent.trim(), Number(bar.opacity) < 1 ? 'weak' : 'solid'])""", [node_id, side])
    rows = browser.app.evaluate("""(app, [id, side]) => {
        const node = app.graph.getNodeById(id);
        const ctx = document.createElement('canvas').getContext('2d');
        ctx.font = app.canvas.inner_text_font;
        const sends = side === 'output', inward = sends ? -1 : 1;
        const pos = (slots, index) => slots === 'inputs' ? node.getInputPos(index) : node.getOutputPos(index);
        const [own, facing] = sends ? ['outputs', 'inputs'] : ['inputs', 'outputs'];
        const slots = node[own].map((slot, index) => [slot, index]).filter(([slot]) => sends || /^input\\d+$/.test(slot.name));
        const label = slot => slot.label || slot.localized_name || slot.name;
        const longest = Math.max(...slots.map(([slot]) => ctx.measureText(label(slot)).width));
        const area = (x, from, to, y) => [...app.canvasPosToClientPos([x + Math.min(from, to), y - 6]), ...app.canvasPosToClientPos([x + Math.max(from, to), y + 6])];
        return slots.map(([slot, index]) => {
            const [x, y] = pos(own, index);
            const other = node[facing].findIndex((_, k) => Math.abs(pos(facing, k)[1] - y) < 1);
            const room = other < 0 ? Infinity : inward * (pos(facing, other)[0] - x) - 10 - ctx.measureText(label(node[facing][other])).width - 11;
            const column = x + inward * Math.min(longest + 16, room);
            return [label(slot), ...area(column, inward * 1.5, inward * 3.5, y), ...area(column, -inward * 4, -inward, y)];
        });
    }""", [node_id, side])
    with Image.open(io.BytesIO(browser.page.screenshot())) as shot:
        shot = shot.convert("RGB")
    def middle(left, top, right, bottom):
        values = sorted(min(shot.getpixel((x, y))) for x in range(round(left), round(right)) for y in range(round(top), round(bottom)))
        return values[len(values) // 2]

    marked = []
    for label, *bar_area in rows:
        bar, tint = middle(*bar_area[:4]), middle(*bar_area[4:])
        row_is_tinted = 62 <= tint < 120
        if row_is_tinted and bar >= 200:
            marked.append([label, "solid"])
        elif row_is_tinted and bar >= 120:
            marked.append([label, "weak"])
    return marked


def expect_marked(browser, node_id, expected, side="input"):
    deadline = time.monotonic() + 5
    while (marked := marked_slots(browser, node_id, side)) != expected and time.monotonic() < deadline:
        browser.page.wait_for_timeout(100)
    assert marked == expected


def clear_execution_cache(browser):
    browser.app.evaluate("app => app.extensionManager.command.execute('Comfy.Memory.UnloadModelsAndExecutionCache')")
    browser.page.wait_for_timeout(1500)


def set_value(browser, nodes_2, node_type, widget, value):
    if nodes_2:
        node_id = browser.app.evaluate("(app, type) => String(app.graph._nodes.find(n => n.type === type).id)", node_type)
        box = browser.page.locator(f'[data-node-id="{node_id}"] [data-widget-name="{widget}"] input')
        box.fill(str(value))
        box.press("Enter")
    else:
        browser.set_number(node_type, widget, value)


@pytest.fixture(params=[False, True], ids=["canvas", "nodes_2"])
def renderer(ui, request):
    browser, _ = ui
    before = browser.app.evaluate(f"app => app.extensionManager.setting.get('{NODES_2}')")
    browser.app.evaluate(f"app => app.extensionManager.setting.set('{NODES_2}', {json.dumps(request.param)})")
    yield browser, request.param
    browser.app.evaluate(f"app => app.extensionManager.setting.set('{NODES_2}', {json.dumps(bool(before))})")


def rename_slot(browser, nodes_2, node_id, name, text, side="input"):
    x, y = browser.app.evaluate("""(app, [id, name, side]) => { const n = app.graph.getNodeById(id);
        if (side === 'input') return app.canvasPosToClientPos(n.getInputPos(n.inputs.findIndex(i => i.name === name)));
        return app.canvasPosToClientPos(n.getOutputPos(n.outputs.findIndex(o => o.name === name))); }""", [node_id, name, side])
    if nodes_2:
        browser.page.mouse.dblclick(x + 25, y)
        box = browser.page.locator(f'[data-node-id="{node_id}"] .lg-slot--input input')
    else:
        browser.page.mouse.click(x, y, button="right")
        browser.page.get_by_text("Rename Slot", exact=True).click()
        box = browser.page.locator(".graphdialog input")
    box.fill(text)
    box.press("Enter")
    browser.page.mouse.move(1500, 950)


def test_switch_marks_selected_input(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    expect_marked(browser, "10", [["input2", "solid"]])
    saved = browser.app.evaluate("app => app.graph.serialize()")
    set_value(browser, nodes_2, "ImpactSwitch", "select", 3)
    expect_marked(browser, "10", [["input3", "solid"]])
    set_value(browser, nodes_2, "ImpactSwitch", "select", 2)
    expect_marked(browser, "10", [["input2", "solid"]])
    assert browser.app.evaluate("app => app.graph.serialize()") == saved
    rename_slot(browser, nodes_2, "10", "input1", "1️⃣ the longest label ✅")
    expect_marked(browser, "10", [["input2", "solid"]])


def test_switch_marks_input_taken_by_the_run_when_select_is_linked(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    browser.add_node("Int", "PrimitiveInt", 700, 850)
    browser.connect("PrimitiveInt", "ImpactSwitch", 1)
    set_value(browser, nodes_2, "PrimitiveInt", "value", 2)
    expect_marked(browser, "10", [])
    clear_execution_cache(browser)
    saved = browser.app.evaluate("app => app.graph.serialize()")
    assert text_outputs(browser) == {"20": ["second"]}
    expect_marked(browser, "10", [["input2", "weak"]])
    assert browser.app.evaluate("app => app.graph.serialize()") == saved
    set_value(browser, nodes_2, "PrimitiveInt", "value", 3)
    expect_marked(browser, "10", [["input2", "weak"]])
    assert text_outputs(browser) == {"20": ["third"]}
    expect_marked(browser, "10", [["input3", "weak"]])
    entry = browser.run()
    assert "10" in next(detail["nodes"] for kind, detail in entry["status"]["messages"] if kind == "execution_cached")
    expect_marked(browser, "10", [["input3", "weak"]])
    delete_node(browser, browser.app.evaluate("app => app.graph._nodes.find(n => n.type === 'PrimitiveInt').id"))
    expect_marked(browser, "10", [["input2", "solid"]])


def test_switch_marks_nothing_when_the_run_took_an_input_it_does_not_have(renderer):
    browser, nodes_2 = renderer
    console = []
    browser.page.on("console", lambda message: console.append(message.text) if message.type == "error" else None)
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    browser.add_node("Int", "PrimitiveInt", 700, 850)
    browser.connect("PrimitiveInt", "ImpactSwitch", 1)
    set_value(browser, nodes_2, "PrimitiveInt", "value", 7)
    clear_execution_cache(browser)
    assert text_outputs(browser) == {"20": ["None"]}
    browser.page.wait_for_timeout(500)
    expect_marked(browser, "10", [])
    assert not console, console


INVERSED = Path(__file__).parent / "workflows" / "inversed-switch-outputs.json"


def test_inversed_switch_marks_selected_output(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(INVERSED, 5)
    expect_marked(browser, "10", [["output2", "solid"]], side="output")
    saved = browser.app.evaluate("app => app.graph.serialize()")
    set_value(browser, nodes_2, "ImpactInversedSwitch", "select", 3)
    expect_marked(browser, "10", [["output3", "solid"]], side="output")
    set_value(browser, nodes_2, "ImpactInversedSwitch", "select", 2)
    expect_marked(browser, "10", [["output2", "solid"]], side="output")
    assert browser.app.evaluate("app => app.graph.serialize()") == saved
    # Nodes 2.0 of frontend 1.59.15 renames no output slot.
    if not nodes_2:
        rename_slot(browser, nodes_2, "10", "output1", "1️⃣ the longest label ✅", side="output")
        expect_marked(browser, "10", [["output2", "solid"]], side="output")


def test_inversed_switch_marks_output_sent_to_by_the_run_when_select_is_linked(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(INVERSED, 5)
    browser.add_node("Int", "PrimitiveInt", 700, 850)
    browser.connect("PrimitiveInt", "ImpactInversedSwitch", 1)
    set_value(browser, nodes_2, "PrimitiveInt", "value", 1)
    expect_marked(browser, "10", [], side="output")
    clear_execution_cache(browser)
    saved = browser.app.evaluate("app => app.graph.serialize()")
    assert text_outputs(browser) == {"20": ["routed"]}
    expect_marked(browser, "10", [["output1", "weak"]], side="output")
    assert browser.app.evaluate("app => app.graph.serialize()") == saved
    set_value(browser, nodes_2, "PrimitiveInt", "value", 3)
    expect_marked(browser, "10", [["output1", "weak"]], side="output")
    assert text_outputs(browser) == {"22": ["routed"]}
    expect_marked(browser, "10", [["output3", "weak"]], side="output")
    entry = browser.run()
    assert "10" in next(detail["nodes"] for kind, detail in entry["status"]["messages"] if kind == "execution_cached")
    expect_marked(browser, "10", [["output3", "weak"]], side="output")
    delete_node(browser, browser.app.evaluate("app => app.graph._nodes.find(n => n.type === 'PrimitiveInt').id"))
    expect_marked(browser, "10", [["output2", "solid"]], side="output")


PICK = '[data-testid="selection-toolbox"] button[aria-label="Impact: Select in the linked switches"]'
MENU_ROWS = ".litecontextmenu .litemenu-entry"


def click_title(browser, node_id):
    browser.page.mouse.click(*browser.app.evaluate("""(app, id) => {
        const header = document.querySelector(`[data-node-id="${id}"] .lg-node-header`)?.getBoundingClientRect();
        if (header) return [header.left + 60, header.top + header.height / 2];
        const node = app.graph.getNodeById(id);
        return app.canvasPosToClientPos([node.pos[0] + 60, node.pos[1] - 15]);
    }""", node_id))
    expect(browser.page.locator('[data-testid="selection-toolbox"]')).to_be_visible()


def selects(browser):
    return browser.app.evaluate("""app => Object.fromEntries(app.graph._nodes.filter(n => ['ImpactSwitch', 'ImpactInversedSwitch'].includes(n.type))
        .map(n => [n.id, n.widgets.find(w => w.name === 'select').value]))""")


def menu_rows(browser):
    return browser.page.locator(MENU_ROWS).evaluate_all("rows => rows.filter(row => row.textContent).map(row => [row.textContent, row.classList.contains('disabled')])")


def link(browser, source_id, target_id, name):
    points = browser.app.evaluate("""(app, [source, target, name]) => { const to = app.graph.getNodeById(target);
        return [app.graph.getNodeById(source).getConnectionPos(false, 0), to.getConnectionPos(true, to.inputs.findIndex(i => i.name === name))]
            .map(point => app.canvasPosToClientPos(point)); }""", [source_id, target_id, name])
    browser.page.mouse.move(*points[0])
    browser.page.mouse.down()
    browser.page.mouse.move(*points[1], steps=12)
    browser.page.mouse.up()
    browser.page.wait_for_function("""({app, target, name}) => app.graph.getNodeById(target).inputs.find(i => i.name === name).link != null""",
                                   arg={"app": browser.app, "target": target_id, "name": name})


def test_switch_pick_button_of_the_toolbox_selects_the_node(renderer):
    browser, nodes_2 = renderer
    button = browser.page.locator(PICK)
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    click_title(browser, 10)
    expect(button).to_have_count(0)
    click_title(browser, 3)
    expect(button).to_be_visible()
    assert button.locator("i").evaluate("icon => getComputedStyle(icon).maskImage.startsWith('url') && icon.getBoundingClientRect().width") == 16
    assert selects(browser) == {"10": 2}

    button.click()
    assert selects(browser) == {"10": 3}
    expect(browser.page.locator(MENU_ROWS)).to_have_count(0)
    expect_marked(browser, "10", [["input3", "solid"]])
    if nodes_2:
        expect(browser.page.locator('[data-node-id="10"] [data-widget-name="select"] input')).to_have_value("3")
    browser.page.keyboard.press("Control+z")
    browser.page.wait_for_function("app => app.graph.getNodeById(10).widgets.find(w => w.name === 'select').value === 2", arg=browser.app)
    click_title(browser, 3)
    button.click()
    assert text_outputs(browser) == {"20": ["third"]}


def test_switch_pick_button_of_the_toolbox_lists_every_linked_switch(renderer):
    browser, _ = renderer
    button, rows = browser.page.locator(PICK), browser.page.locator(MENU_ROWS)
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    browser.add_node("Switch (Any)", "ImpactSwitch", 700, 850)
    other = browser.app.evaluate("app => app.graph._nodes.findLast(n => n.type === 'ImpactSwitch').id")
    link(browser, 1, other, "input1")
    link(browser, 3, other, "input2")

    click_title(browser, 3)
    button.click()
    pressed, menu = button.bounding_box(), browser.page.locator(".litecontextmenu").bounding_box()
    assert menu["x"] <= pressed["x"] + pressed["width"] / 2 <= menu["x"] + menu["width"]
    assert menu["y"] <= pressed["y"] + pressed["height"] / 2 <= menu["y"] + menu["height"]
    assert menu_rows(browser) == [["All", False], ["Switch (Any) #10: input3", False], [f"Switch (Any) #{other}: input2", False]]
    assert selects(browser) == {"10": 2, str(other): 1}
    rows.filter(has_text="All").click()
    assert selects(browser) == {"10": 3, str(other): 2}
    expect(rows).to_have_count(0)

    click_title(browser, 1)
    button.click()
    rows.filter(has_text=f"#{other}").click()
    assert selects(browser) == {"10": 3, str(other): 1}
    button.click()
    assert menu_rows(browser) == [["All", False], ["Switch (Any) #10: input1", False], [f"Switch (Any) #{other}: input1", True]]
    expect(rows.filter(has_text=f"#{other}")).to_be_disabled()
    browser.page.keyboard.press("Escape")

    browser.add_node("Int", "PrimitiveInt", 1100, 850)
    browser.connect("PrimitiveInt", "ImpactSwitch", 1)
    click_title(browser, 2)
    expect(button).to_have_count(0)
    click_title(browser, 3)
    button.click()
    assert selects(browser) == {"10": 3, str(other): 2}
    expect(rows).to_have_count(0)


def test_switch_pick_button_of_the_toolbox_selects_the_output_of_an_inversed_switch(renderer):
    browser, nodes_2 = renderer
    button = browser.page.locator(PICK)
    browser.new_workflow()
    browser.load_workflow(INVERSED, 5)
    click_title(browser, 10)
    expect(button).to_have_count(0)
    click_title(browser, 22)
    expect(button).to_be_visible()
    assert selects(browser) == {"10": 2}

    button.click()
    assert selects(browser) == {"10": 3}
    expect(browser.page.locator(MENU_ROWS)).to_have_count(0)
    expect_marked(browser, "10", [["output3", "solid"]], side="output")
    if nodes_2:
        expect(browser.page.locator('[data-node-id="10"] [data-widget-name="select"] input')).to_have_value("3")
    browser.page.keyboard.press("Control+z")
    browser.page.wait_for_function("app => app.graph.getNodeById(10).widgets.find(w => w.name === 'select').value === 2", arg=browser.app)
    expect_marked(browser, "10", [["output2", "solid"]], side="output")
    click_title(browser, 22)
    button.click()
    assert text_outputs(browser) == {"22": ["routed"]}


def test_switch_pick_button_of_the_toolbox_lists_an_inversed_switch_and_a_switch(renderer):
    browser, nodes_2 = renderer
    button, rows = browser.page.locator(PICK), browser.page.locator(MENU_ROWS)
    browser.new_workflow()
    browser.load_workflow(INVERSED, 5)
    browser.add_node("Switch (Any)", "ImpactSwitch", 300, 850)
    switch = browser.app.evaluate("app => app.graph._nodes.find(n => n.type === 'ImpactSwitch').id")
    link(browser, 1, switch, "input1")
    link(browser, 22, switch, "input2")
    set_value(browser, nodes_2, "ImpactInversedSwitch", "select", 1)

    click_title(browser, 22)
    button.click()
    assert menu_rows(browser) == [["All", False], ["Inversed Switch (Any): output3", False], ["Switch (Any): input2", False]]
    rows.filter(has_text="All").click()
    assert selects(browser) == {"10": 3, str(switch): 2}
    expect(rows).to_have_count(0)
    button.click()
    assert menu_rows(browser) == [["All", True], ["Inversed Switch (Any): output3", True], ["Switch (Any): input2", True]]
    browser.page.keyboard.press("Escape")
    browser.page.keyboard.press("Control+z")
    browser.page.wait_for_function("app => app.graph.getNodeById(10).widgets.find(w => w.name === 'select').value === 1", arg=browser.app)
    assert selects(browser) == {"10": 1, str(switch): 1}


INT_STATE = """(app, id) => { const widget = app.graph.getNodeById(id).widgets[0];
    const unlinked = LiteGraph.registered_node_types.ImpactInt.nodeData.input.required.value[1];
    return [widget.value, widget.options.min === unlinked.min && widget.options.max === unlinked.max ? 'unlinked' : [widget.options.min, widget.options.max]]; }"""


def add_int(browser):
    browser.add_node("ImpactInt", "ImpactInt", 700, 850)
    return browser.app.evaluate("app => app.graph._nodes.find(n => n.type === 'ImpactInt').id")


def type_int(browser, nodes_2, node_id, text):
    if nodes_2:
        box = browser.page.locator(f'[data-node-id="{node_id}"] [data-widget-name="value"] input')
    else:
        browser.page.mouse.dblclick(*browser.point("ImpactInt", widget="value"), delay=100)
        box = browser.page.locator("input.value:visible")
    box.fill(str(text))
    box.press("Enter")


def expect_int(browser, nodes_2, node_id, value, limits):
    try:
        browser.page.wait_for_function(f"({{app, id, expected}}) => JSON.stringify(({INT_STATE})(app, id)) === expected",
                                       arg={"app": browser.app, "id": node_id, "expected": json.dumps([value, limits], separators=(",", ":"))})
    except PlaywrightTimeoutError:
        assert browser.app.evaluate(INT_STATE, node_id) == [value, limits]
    if nodes_2:
        expect(browser.page.locator(f'[data-node-id="{node_id}"] [data-widget-name="value"] input')).to_have_value(str(value))


def test_int_linked_to_the_select_of_a_switch_takes_its_range(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    number = add_int(browser)
    type_int(browser, nodes_2, number, 9)
    expect_int(browser, nodes_2, number, 9, "unlinked")
    type_int(browser, nodes_2, number, 0)
    expect_int(browser, nodes_2, number, 0, "unlinked")

    link(browser, number, 10, "select")
    expect_int(browser, nodes_2, number, 1, [1, 3])
    browser.page.mouse.click(1250, 650)
    browser.page.keyboard.press("Control+z")
    expect_int(browser, nodes_2, number, 0, "unlinked")
    browser.page.keyboard.press("Control+y")
    expect_int(browser, nodes_2, number, 1, [1, 3])
    type_int(browser, nodes_2, number, 9)
    expect_int(browser, nodes_2, number, 3, [1, 3])
    assert text_outputs(browser) == {"20": ["third"]}
    type_int(browser, nodes_2, number, 0)
    expect_int(browser, nodes_2, number, 1, [1, 3])
    link(browser, number, 1, "seed")
    type_int(browser, nodes_2, number, 9)
    expect_int(browser, nodes_2, number, 3, [1, 3])

    delete_node(browser, 3)
    expect_int(browser, nodes_2, number, 2, [1, 2])
    while not browser.app.evaluate("app => !!app.graph.getNodeById(3)"):
        browser.page.keyboard.press("Control+z")
        browser.page.wait_for_timeout(500)
    expect_int(browser, nodes_2, number, 3, [1, 3])
    delete_node(browser, 10)
    expect_int(browser, nodes_2, number, 3, "unlinked")
    type_int(browser, nodes_2, number, 9)
    expect_int(browser, nodes_2, number, 9, "unlinked")


def test_int_linked_to_the_selects_of_several_switches_takes_the_smallest_range(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    number = add_int(browser)
    browser.add_node("Switch (Any)", "ImpactSwitch", 1050, 150)
    small = browser.app.evaluate("app => app.graph._nodes.findLast(n => n.type === 'ImpactSwitch').id")
    link(browser, 1, small, "input1")
    link(browser, number, 10, "select")
    type_int(browser, nodes_2, number, 3)
    expect_int(browser, nodes_2, number, 3, [1, 3])

    link(browser, number, small, "select")
    expect_int(browser, nodes_2, number, 1, [1, 1])
    link(browser, 2, small, "input2")
    expect_int(browser, nodes_2, number, 1, [1, 2])
    type_int(browser, nodes_2, number, 9)
    expect_int(browser, nodes_2, number, 2, [1, 2])

    small = browser.app.evaluate("app => app.graph._nodes.findLast(n => n.type === 'ImpactSwitch').id")
    delete_node(browser, small)
    expect_int(browser, nodes_2, number, 2, [1, 3])
    delete_node(browser, 10)
    expect_int(browser, nodes_2, number, 2, "unlinked")


def test_int_linked_to_another_input_of_a_switch_keeps_its_range(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    number = add_int(browser)
    browser.add_node("Switch (Any)", "ImpactSwitch", 1050, 300)
    switch = browser.app.evaluate("app => app.graph._nodes.find(n => n.type === 'ImpactSwitch').id")
    link(browser, number, switch, "input1")
    link(browser, number, switch, "input2")
    expect_int(browser, nodes_2, number, 0, "unlinked")
    type_int(browser, nodes_2, number, 9)
    expect_int(browser, nodes_2, number, 9, "unlinked")
    link(browser, number, switch, "select")
    expect_int(browser, nodes_2, number, 2, [1, 2])


def test_int_linked_to_the_select_of_an_inversed_switch_takes_its_range(renderer):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(INVERSED, 5)
    number = add_int(browser)
    link(browser, number, 10, "select")
    expect_int(browser, nodes_2, number, 1, [1, 3])
    type_int(browser, nodes_2, number, 9)
    expect_int(browser, nodes_2, number, 3, [1, 3])
    assert text_outputs(browser) == {"22": ["routed"]}
    delete_node(browser, 22)
    expect_int(browser, nodes_2, number, 2, [1, 2])


def test_int_keeps_the_value_a_workflow_saved_and_takes_the_range_of_the_loaded_switch(renderer, tmp_path):
    browser, nodes_2 = renderer
    browser.new_workflow()
    browser.load_workflow(Path(__file__).parent / "workflows" / "switch-inputs.json", 5)
    number = add_int(browser)
    link(browser, number, 10, "select")
    expect_int(browser, nodes_2, number, 1, [1, 3])

    saved = browser.app.evaluate("app => app.graph.serialize()")
    widget = next(node for node in saved["nodes"] if node["type"] == "ImpactInt")
    assert widget["widgets_values"] == [1]
    # The frontend restores from one or the other, by its setting for named values.
    widget["widgets_values"] = [5]
    widget["widgets_values_named"] = {"value": 5}
    path = tmp_path / "saved.json"
    path.write_text(json.dumps(saved))
    browser.new_workflow()
    browser.load_workflow(path, 6)
    browser.page.wait_for_timeout(500)
    expect_int(browser, nodes_2, number, 5, [1, 3])
    assert browser.run()["outputs"]["20"]["text"] == ["None"]
    type_int(browser, nodes_2, number, 4)
    expect_int(browser, nodes_2, number, 3, [1, 3])
    assert text_outputs(browser) == {"20": ["third"]}
