import json

import pytest

from e2e_ui import ui  # noqa: F401 - fixture
from test_e2e_widget_catalog import export_workflow, full_zoom, rendered, setting, widget_state


NODE = "LoraWildcardSelector"


def entry(ui):
    return ui.app.evaluate("""(app, type) => app.graph._nodes.find(n => n.type === type)
        .widgets.find(w => w.name === 'lora_wildcard').value""", NODE)


def queue(ui, control=None):
    """Queue through the UI with the server call answered by the test; return the entry that was sent."""
    if control:
        ui.choose(NODE, "control_after_generate", control)
    sent = []

    def accept(route):
        prompt = json.loads(route.request.post_data)["prompt"]
        sent.append(next(node for node in prompt.values() if node["class_type"] == NODE)["inputs"]["lora_wildcard"])
        route.fulfill(json={"prompt_id": f"selector-{len(sent)}", "number": 0, "node_errors": {}})

    ui.page.route("**/prompt", accept)
    before_queue = entry(ui)
    with ui.page.expect_response("**/prompt"):
        ui.page.get_by_test_id("queue-button").click()
    rendered(ui)
    ui.page.unroute("**/prompt")
    assert sent == [before_queue]
    return sent[0]


def add_selector(ui):
    ui.page.keyboard.press("Escape")
    definition = ui.page.request.get(f"{ui.base_url}/object_info/{NODE}").json()[NODE]
    assert definition["input"]["required"]["category"][0] == ["aaa", "ink"], (
        "Configure the isolated server's custom_wildcards as tests/wildcards/lora_samples")
    ui.new_workflow()
    full_zoom(ui)
    node_id = ui.add_node("Lora Wildcard Selector", NODE, 450, 180)
    ui.choose(NODE, "category", "ink")
    ui.page.wait_for_function("""({app, type}) => app.graph._nodes.find(n => n.type === type)
        .widgets.find(w => w.name === 'lora_wildcard').options.values.includes('Ink second')""",
        arg={"app": ui.app, "type": NODE})
    assert entry(ui) == "Ink first"
    return node_id


@pytest.mark.parametrize("restore_by_name", [False, True], ids=["positional", "named"])
def test_saved_values_survive_export_and_reload(ui, restore_by_name):
    browser, artifacts = ui
    browser.page.keyboard.press("Escape")
    setting(browser, "Restore widget values", "Comfy.Workflow.NamedValuesRestore", restore_by_name)
    node_id = add_selector(browser)
    browser.choose(NODE, "lora_wildcard", "Ink second")
    browser.choose(NODE, "control_after_generate", "increment-wrap")
    browser.page.locator("textarea").fill("saved prompt")
    rendered(browser)
    before = widget_state(browser, node_id)
    assert [widget["name"] for widget in before["widgets"]] == [
        "category", "lora_wildcard", "control_after_generate", "control_filter_list",
        "all_entries", "strength", "base_prompt",
    ]
    path = artifacts / "selector.json"
    export_workflow(browser, path)
    browser.new_workflow()
    with browser.page.expect_response("**/impact/get_items?category=ink"):
        browser.load_workflow(path, 1)
    full_zoom(browser)
    rendered(browser)
    assert widget_state(browser, node_id) == before


def test_control_steps_through_the_entries_of_the_category(ui):
    browser, _ = ui
    add_selector(browser)
    assert queue(browser) == "Ink first"
    assert entry(browser) == "Ink first", "fixed is the default"
    queue(browser, "increment")
    assert entry(browser) == "Ink second"
    queue(browser)
    assert entry(browser) == "Ink second", "increment stays on the last entry"
    queue(browser, "increment-wrap")
    assert entry(browser) == "Ink first"
    queue(browser)
    assert entry(browser) == "Ink second"
    queue(browser, "decrement")
    assert entry(browser) == "Ink first"
    browser.choose(NODE, "control_after_generate", "randomize")
    seen = set()
    for _ in range(40):
        queue(browser)
        seen.add(entry(browser))
        if len(seen) == 2:
            break
    assert seen == {"Ink first", "Ink second"}


def test_control_keeps_the_category_after_refreshing_the_node_definitions(ui):
    browser, _ = ui
    add_selector(browser)
    with browser.page.expect_response("**/impact/get_items?category=ink"):
        browser.app.evaluate("app => app.refreshComboInNodes()")
    rendered(browser)
    queue(browser, "increment")
    assert entry(browser) == "Ink second"
