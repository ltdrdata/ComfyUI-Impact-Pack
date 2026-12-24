import pytest
from playwright.sync_api import expect

from test_e2e_switch_input_names import setting as setting
from test_e2e_switches import ui as ui


COMBO = "Select to add Wildcard"
LABEL = "Select Wildcard 🟢 Full Cache"
NODES = [("ImpactWildcardEncode", "ImpactWildcardEncode"), ("ToDetailerPipe", "ToDetailerPipe")]


@pytest.fixture
def wildcards(ui):
    browser, _ = ui
    names = browser.page.request.get(f"{browser.base_url}/impact/wildcards/list").json()["data"]
    assert {"__samples/flower__", "__samples/jewel__"} <= set(names)
    return names


def text(browser, node_type):
    return browser.app.evaluate("(app, type) => app.graph._nodes.find(node => node.type === type).widgets[0].value", node_type)


def saved_combo(browser, node_type):
    return browser.app.evaluate("""(app, [type, combo]) => {
        const node = app.graph._nodes.find(node => node.type === type);
        return node.serialize().widgets_values[node.widgets.findIndex(widget => widget.name === combo)];
    }""", [node_type, COMBO])


def folder_rows(names, *folder):
    paths = [name[2:-2].split("/") for name in names]
    inside = [path[len(folder):] for path in paths if path[:len(folder)] == list(folder) and len(path) > len(folder)]
    return [f"Folder: {name}" for name in dict.fromkeys(path[0] for path in inside if len(path) > 1)] + [f"{path[0]}.txt" for path in inside if len(path) == 1]


@pytest.mark.parametrize("title, node_type", NODES, ids=[node_type for _, node_type in NODES])
def test_nodes_2_opens_the_wildcards_as_folders(ui, setting, wildcards, title, node_type):
    browser, _ = ui
    page = browser.page
    setting("Comfy.VueNodes.Enabled", True)
    browser.new_workflow()
    node_id = browser.add_node(title, node_type, 600, 150)
    combo = page.locator(f'[data-node-id="{node_id}"]').get_by_role("combobox", name=COMBO, exact=True)
    options = page.get_by_test_id("widget-select-default-overlay").get_by_role("option")

    def shows_the_hint():
        expect(combo).to_have_text(LABEL)
        expect(combo).not_to_have_attribute("aria-invalid", "true")

    def listed():
        expect(options.first).to_be_visible()
        return [option.get_attribute("aria-label") for option in options.all()]

    combo.click()
    top = listed()
    assert top == folder_rows(wildcards)[:len(top)]
    options.and_(page.get_by_role("option", name="Folder: samples", exact=True)).click()
    expect(options).to_have_count(2)
    assert listed() == folder_rows(wildcards, "samples")
    page.get_by_role("button", name="Back: samples", exact=True).click()
    expect(options.first).to_have_attribute("aria-label", top[0])
    assert listed() == top
    page.keyboard.press("Escape")
    expect(options).to_have_count(0)
    shows_the_hint()

    combo.click()
    for expected in ("__samples/flower__", "__samples/flower__, __samples/flower__"):
        options.and_(page.get_by_role("option", name="Folder: samples", exact=True)).click()
        options.and_(page.get_by_role("option", name="flower.txt", exact=True)).click()
        expect(options).to_have_count(0)
        assert text(browser, node_type) == expected
        shows_the_hint()
        combo.click()
        assert listed() == top
    assert saved_combo(browser, node_type) == LABEL


@pytest.mark.parametrize("title, node_type", NODES, ids=[node_type for _, node_type in NODES])
def test_the_canvas_lists_every_wildcard_by_name(ui, setting, wildcards, title, node_type):
    browser, _ = ui
    page = browser.page
    setting("Comfy.VueNodes.Enabled", False)
    browser.new_workflow()
    browser.add_node(title, node_type, 600, 150)
    page.mouse.click(*browser.point(node_type, widget=COMBO))
    entries = page.get_by_role("menuitem")
    expect(entries.first).to_be_visible()
    assert entries.all_text_contents() == wildcards
    entries.and_(page.get_by_role("menuitem", name="__samples/flower__", exact=True)).click()
    assert text(browser, node_type) == "__samples/flower__"
    assert saved_combo(browser, node_type) == LABEL


def reload(browser):
    browser.page.reload(wait_until="domcontentloaded")
    expect(browser.page.get_by_test_id("queue-button")).to_be_visible(timeout=60000)
    browser.page.keyboard.press("Escape")
    browser.app = browser.page.evaluate_handle("async () => (await import('/scripts/app.js')).app")


@pytest.fixture
def on_demand(ui):
    browser, _ = ui
    loaded = ["__samples/flower__"]
    browser.page.route("**/impact/wildcards/list", lambda route: route.fulfill(json={"data": loaded}))
    browser.page.route("**/impact/wildcards/list/loaded", lambda route: route.fulfill(json={"data": loaded, "on_demand_mode": True, "total_available": 2}))
    reload(browser)
    return loaded


def test_nodes_2_shows_a_wildcard_that_a_run_loads_on_demand(ui, setting, on_demand):
    browser, _ = ui
    page = browser.page
    setting("Comfy.VueNodes.Enabled", False)
    browser.new_workflow()
    node_id = browser.add_node("ImpactWildcardProcessor", "ImpactWildcardProcessor", 300, 150)
    browser.add_node("Preview as Text", "PreviewAny", 1100, 300)
    browser.connect("ImpactWildcardProcessor", "PreviewAny")
    setting("Comfy.VueNodes.Enabled", True)
    node = page.locator(f'[data-node-id="{node_id}"]')
    combo = node.get_by_role("combobox", name=COMBO, exact=True)
    options = page.get_by_test_id("widget-select-default-overlay").get_by_role("option")
    expect(combo).to_have_text("Select Wildcard 🔵 On-Demand: 1 loaded")

    node.get_by_role("textbox").first.fill("__samples/jewel__")
    on_demand.append("__samples/jewel__")
    browser.run()
    expect(combo).to_have_text("Select Wildcard 🔵 On-Demand: 2 loaded")
    combo.click()
    options.and_(page.get_by_role("option", name="Folder: samples", exact=True)).click()
    expect(options).to_have_count(2)
    options.and_(page.get_by_role("option", name="jewel.txt", exact=True)).click()
    assert text(browser, "ImpactWildcardProcessor") == "__samples/jewel__, __samples/jewel__"
    expect(combo).to_have_text("Select Wildcard 🔵 On-Demand: 2 loaded")


def test_nodes_2_fills_the_list_of_a_node_drawn_before_the_server_answers(ui, setting, wildcards):
    browser, _ = ui
    page = browser.page
    setting("Comfy.VueNodes.Enabled", True)
    held = []
    page.route("**/impact/wildcards/list", lambda route: held.append(route))
    reload(browser)
    browser.new_workflow()
    node_id = browser.add_node("ToDetailerPipe", "ToDetailerPipe", 600, 150)
    combo = page.locator(f'[data-node-id="{node_id}"]').get_by_role("combobox", name=COMBO, exact=True)
    expect(combo).to_be_visible()
    options = page.get_by_test_id("widget-select-default-overlay").get_by_role("option")
    combo.click()
    expect(page.get_by_text("No Results Found")).to_be_visible()

    held.pop().continue_()
    expect(options.first).to_be_visible()
    listed = [option.get_attribute("aria-label") for option in options.all()]
    assert listed == folder_rows(wildcards)[:len(listed)]
