import json
from pathlib import Path

import pytest
from playwright.sync_api import expect

from test_e2e_switches import delete_node, text_outputs, ui as ui


NAME_INPUTS = "Impact.Switch.NameInputs"


@pytest.fixture
def setting(ui):
    browser, _ = ui
    saved = {}

    def change(setting_id, value):
        saved.setdefault(setting_id, browser.app.evaluate("(app, id) => app.extensionManager.setting.get(id)", setting_id))
        browser.app.evaluate("(app, [id, value]) => app.extensionManager.setting.set(id, value)", [setting_id, value])
        browser.page.wait_for_timeout(1000)

    yield change
    for setting_id, value in saved.items():
        browser.app.evaluate("(app, [id, value]) => app.extensionManager.setting.set(id, value)", [setting_id, value])


def slot_point(browser, node_id, name, is_input):
    return browser.app.evaluate("""(app, [id, name, isInput]) => {
        const node = app.graph.getNodeById(id);
        const slots = isInput ? node.inputs : node.outputs;
        return app.canvasPosToClientPos(node.getConnectionPos(isInput, typeof name === 'number' ? name : slots.findIndex(slot => slot.name === name)));
    }""", [node_id, name, is_input])


def add_text(browser, title, x, y):
    before = browser.app.evaluate("app => app.graph._nodes.map(node => String(node.id))")
    browser.add_node("Text", "PrimitiveString", x, y)
    node_id = browser.app.evaluate("(app, before) => app.graph._nodes.map(node => String(node.id)).find(id => !before.includes(id))", before)
    x, y = browser.app.evaluate("""(app, id) => {
        const node = app.graph.getNodeById(id);
        return app.canvasPosToClientPos([node.pos[0] + 60, node.pos[1] - 15]);
    }""", node_id)
    browser.page.mouse.dblclick(x, y, delay=100)
    browser.page.keyboard.press("Control+A")
    browser.page.keyboard.type(title)
    browser.page.keyboard.press("Enter")
    browser.page.wait_for_function("({app, id, title}) => app.graph.getNodeById(id).title === title && document.activeElement?.tagName !== 'INPUT'",
                                   arg={"app": browser.app, "id": node_id, "title": title})
    return node_id


def link(browser, source, target, input_name):
    browser.page.mouse.move(*slot_point(browser, source, 0, False))
    browser.page.mouse.down()
    browser.page.mouse.move(*slot_point(browser, target, input_name, True), steps=12)
    browser.page.mouse.up()
    browser.page.wait_for_function("""({app, source, target, name}) => {
        const node = app.graph.getNodeById(target);
        return String(node.getInputNode(node.inputs.findIndex(slot => slot.name === name))?.id) === source;
    }""", arg={"app": browser.app, "source": source, "target": target, "name": input_name})


def rename_slot(browser, node_id, input_name, label, nodes_2):
    x, y = slot_point(browser, node_id, input_name, True)
    if nodes_2:
        browser.page.mouse.dblclick(x + 25, y, delay=100)
    else:
        browser.page.mouse.click(x, y, button="right")
        browser.page.get_by_text("Rename Slot", exact=True).click()
    browser.page.keyboard.press("Control+A")
    browser.page.keyboard.type(label)
    browser.page.keyboard.press("Enter")
    browser.page.wait_for_function("({app, id, name, label}) => app.graph.getNodeById(id).inputs.find(slot => slot.name === name).label === label",
                                   arg={"app": browser.app, "id": node_id, "name": input_name, "label": label})


def assert_input_names(browser, node_id, expected, nodes_2):
    """What each input of the switch shows: its label, or its name when it has none."""
    shown = browser.app.evaluate("""(app, id) => app.graph.getNodeById(id).inputs
        .filter(slot => slot.name.startsWith('input')).map(slot => slot.label || slot.name)""", node_id)
    assert shown == expected
    if nodes_2:
        expect(browser.page.locator(f'[data-testid="node-body-{node_id}"] > div:first-child .lg-slot--input')).to_have_text(expected)


def set_select(browser, node_id, value, nodes_2):
    if nodes_2:
        spin = browser.page.locator(f'[data-node-id="{node_id}"] [data-widget-name="select"] input[role="spinbutton"]')
        spin.fill(str(value))
        spin.press("Enter")
        browser.page.wait_for_function("({app, id, value}) => app.graph.getNodeById(id).widgets[0].value === value",
                                       arg={"app": browser.app, "id": node_id, "value": value})
    else:
        browser.set_number("ImpactSwitch", "select", value)


@pytest.mark.parametrize("nodes_2", [False, True], ids=["classic", "nodes_2"])
def test_switch_input_names_setting_off(ui, setting, nodes_2):
    browser, _ = ui
    setting("Comfy.VueNodes.Enabled", nodes_2)
    setting(NAME_INPUTS, False)
    browser.new_workflow()
    red = add_text(browser, "Red", 220, 150)
    green = add_text(browser, "Green", 220, 300)
    switch = browser.add_node("Switch (Any)", "ImpactSwitch", 750, 230)
    preview = browser.add_node("Preview as Text", "PreviewAny", 1200, 520)
    link(browser, red, switch, "input1")
    link(browser, green, switch, "input2")
    browser.connect("ImpactSwitch", "PreviewAny", source_slot=1)
    delete_node(browser, red)
    assert_input_names(browser, switch, ["input1", "input2"], nodes_2)
    saved = browser.app.evaluate("app => JSON.parse(JSON.stringify(app.graph.serialize()))")
    assert not any("label" in slot for node in saved["nodes"] for slot in node.get("inputs", []))
    assert text_outputs(browser) == {preview: ["input1"]}


@pytest.mark.parametrize("nodes_2", [False, True], ids=["classic", "nodes_2"])
def test_switch_input_names_follow_linked_nodes(ui, setting, nodes_2):
    browser, _ = ui
    setting("Comfy.VueNodes.Enabled", nodes_2)
    setting(NAME_INPUTS, True)

    path = Path(__file__).parent / "workflows" / "switch-inputs.json"
    workflow = json.loads(path.read_text())
    browser.new_workflow()
    browser.load_workflow(path, len(workflow["nodes"]))
    assert_input_names(browser, "10", ["input1", "input2", "input3", "input4"], nodes_2)

    browser.new_workflow()
    titles = ["Red", "Green", "Blue", "Gray"]
    sources = {title: add_text(browser, title, 220, 120 + index * 130) for index, title in enumerate(titles + ["Purple"])}
    switch = browser.add_node("Switch (Any)", "ImpactSwitch", 750, 230)
    for index, title in enumerate(titles, 1):
        link(browser, sources[title], switch, f"input{index}")
    assert_input_names(browser, switch, ["1 - Red", "2 - Green", "3 - Blue", "4 - Gray", "input5"], nodes_2)

    # A label typed by hand stays, also when it looks like one of the setting's.
    rename_slot(browser, switch, "input3", "5 - Sky", nodes_2)
    delete_node(browser, sources["Green"])
    assert_input_names(browser, switch, ["1 - Red", "5 - Sky", "3 - Gray", "input4"], nodes_2)

    link(browser, sources["Purple"], switch, "input4")
    names = ["1 - Red", "5 - Sky", "3 - Gray", "4 - Purple", "input5"]
    assert_input_names(browser, switch, names, nodes_2)

    preview = browser.add_node("Preview as Text", "PreviewAny", 1200, 520)
    browser.connect("ImpactSwitch", "PreviewAny", source_slot=1)
    set_select(browser, switch, 3, nodes_2)
    assert text_outputs(browser) == {preview: ["3 - Gray"]}

    saved = browser.app.evaluate("app => app.graph.serialize()")
    browser.new_workflow()
    browser.load_workflow({"name": "switch-input-names.json", "mimeType": "application/json",
                           "buffer": json.dumps(saved).encode()}, len(saved["nodes"]))
    assert_input_names(browser, switch, names, nodes_2)
    assert text_outputs(browser) == {preview: ["3 - Gray"]}
