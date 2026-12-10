import json
from pathlib import Path

import pytest

from test_e2e_switches import ui as ui
from test_e2e_widget_catalog import export_workflow, full_zoom, setting, show_node, widget_state


WORKFLOWS = Path(__file__).parent / "workflows"
SWITCH_TYPES = {"ImpactSwitch", "LatentSwitch", "SEGSSwitch"}


def assert_same_values(actual, expected):
    # Unlike Python equality, JSON distinguishes True from 1 and False from 0.
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


@pytest.mark.parametrize("restore_by_name", [False, True], ids=["positional", "named"])
def test_unconnected_switch_widgets_survive_native_round_trip(ui, restore_by_name):
    browser, args = ui
    path = WORKFLOWS / "all-impact-nodes.json"
    workflow = json.loads(path.read_text())
    snapshot = json.loads((WORKFLOWS / "all-impact-nodes.widgets.json").read_text())
    expected = [node for node in snapshot["nodes"] if node["type"] in SWITCH_TYPES]
    assert {node["type"] for node in expected} == SWITCH_TYPES
    original = {str(node["id"]): node["widgets_values"] for node in workflow["nodes"]
                if node["type"] in SWITCH_TYPES}
    setting(browser, "Restore widget values", "Comfy.Workflow.NamedValuesRestore", restore_by_name)
    exported_path = args.artifacts / "exported.json"
    observations = []
    for source in (path, exported_path):
        browser.new_workflow()
        browser.load_workflow(source, len(workflow["nodes"]), check_node_errors=False)
        full_zoom(browser)
        actual = []
        for node in expected:
            show_node(browser, node["id"])
            actual.append(widget_state(browser, node["id"]))
        observations.append(actual)
        if source == path:
            export_workflow(browser, exported_path)
    (args.artifacts / "observations.json").write_text(json.dumps(observations, indent=2) + "\n")
    exported = json.loads(exported_path.read_text())
    saved = {str(node["id"]): node["widgets_values"] for node in exported["nodes"]
             if node["type"] in SWITCH_TYPES}
    assert_same_values(observations, [expected, expected])
    assert_same_values(saved, original)


def saved_switch(fixture, select, inputs=16, node_type="ImpactSwitch", link_input4=False, unlink=False):
    workflow = json.loads((WORKFLOWS / fixture).read_text())
    switch = next(node for node in workflow["nodes"] if node["type"] == "ImpactSwitch")
    switch["type"] = switch["properties"]["Node name for S&R"] = node_type
    switch["inputs"] = switch["inputs"][:inputs]
    switch["widgets_values"] = [select, False]
    switch["widgets_values_named"] = {"select": select, "sel_mode": False}
    sources = {node["id"]: node for node in workflow["nodes"] if node["id"] in (1, 2, 3)}
    if link_input4:
        workflow["links"].append([5, 2, 0, switch["id"], 3, "STRING"])
        workflow["last_link_id"] = 5
        sources[2]["outputs"][0]["links"] = [5]
        switch["inputs"][3]["link"] = 5
    if unlink:
        workflow["links"] = [link for link in workflow["links"] if link[3] != switch["id"]]
        for source in sources.values():
            source["outputs"][0]["links"] = []
        for slot in switch["inputs"]:
            slot["link"] = None
    return workflow


LINKED_THREE = [["input1", 1], ["input2", 2], ["input3", 3], ["input4", None]]
FIRST_AND_THIRD = [["input1", 1], ["input2", 3], ["input3", None]]
LINKED = "switch-unused-inputs-linked.json"
TAIL = "switch-unused-inputs-selected-tail.json"
MIDDLE = "switch-unused-inputs-selected-middle.json"
LOADS = {
    "linked": (saved_switch(LINKED, 2), 2, 3, LINKED_THREE, ["second"]),
    "selected_empty_after_links_16_inputs": (saved_switch(LINKED, 4), 3, 3, LINKED_THREE, ["third"]),
    "selected_empty_tail_16_inputs": (saved_switch(TAIL, 5), 3, 3, LINKED_THREE, ["third"]),
    "selected_past_end_99_16_inputs": (saved_switch(LINKED, 99), 3, 3, LINKED_THREE, ["third"]),
    "selected_empty_last_4_inputs": (saved_switch(LINKED, 4, inputs=4), 3, 3, LINKED_THREE, ["third"]),
    "selected_past_end_5_4_inputs": (saved_switch(LINKED, 5, inputs=4), 3, 3, LINKED_THREE, ["third"]),
    "selected_past_end_99_4_inputs": (saved_switch(LINKED, 99, inputs=4), 3, 3, LINKED_THREE, ["third"]),
    "selected_link_after_empty": (saved_switch(MIDDLE, 3, link_input4=True), 2, 3,
                                  [["input1", 1], ["input2", 3], ["input3", 5], ["input4", None]], ["third"]),
    "selected_empty_middle": (saved_switch(MIDDLE, 2), 1, 2, FIRST_AND_THIRD, ["first"]),
    "latent_switch_selected_empty_tail": (saved_switch(TAIL, 5, node_type="LatentSwitch"), 3, 3, LINKED_THREE, ["third"]),
    "segs_switch_selected_past_end": (saved_switch(MIDDLE, 99, node_type="SEGSSwitch"), 2, 2, FIRST_AND_THIRD, ["third"]),
    "unconnected": (saved_switch(TAIL, 3, unlink=True), 3, 999999, [["input1", None]], ["None"]),
}


def switch_state(browser, node_id):
    show_node(browser, str(node_id))
    state = widget_state(browser, str(node_id))
    state.update(browser.app.evaluate("""(app, id) => {
        const node = app.graph.getNodeById(id);
        return {max: node.widgets[0].options.max, inputs: node.inputs
            .filter(slot => slot.name != 'select' && slot.name != 'sel_mode').map(slot => [slot.name, slot.link ?? null])};
    }""", node_id))
    return state


@pytest.mark.parametrize("case", LOADS)
@pytest.mark.parametrize("restore_by_name", [False, True], ids=["positional", "named"])
def test_a_loaded_switch_has_its_linked_inputs_then_one_empty_input(ui, case, restore_by_name):
    browser, args = ui
    workflow, select, limit, inputs, text = LOADS[case]
    target = next(node for node in workflow["nodes"] if node["type"] in SWITCH_TYPES)
    path = args.artifacts / "saved.json"
    path.write_text(json.dumps(workflow))
    setting(browser, "Restore widget values", "Comfy.Workflow.NamedValuesRestore", restore_by_name)
    exported_path = args.artifacts / "exported.json"
    observations = []
    for source in (path, exported_path):
        browser.new_workflow()
        browser.load_workflow(source, len(workflow["nodes"]))
        state = switch_state(browser, target["id"])
        state["text"] = browser.run()["outputs"]["20"]["text"]
        observations.append(state)
        if source == path:
            export_workflow(browser, exported_path)
    (args.artifacts / "observations.json").write_text(json.dumps(observations, indent=2) + "\n")
    exported = next(node for node in json.loads(exported_path.read_text())["nodes"] if node["id"] == target["id"])
    for state in observations:
        assert_same_values(state["widgets"], [{"name": "select", "value": select}, {"name": "sel_mode", "value": False}])
        assert state["max"] == limit
        assert state["inputs"] == inputs
        assert state["text"] == text
    assert_same_values(exported["widgets_values"], [select, False])
    assert [[slot["name"], slot.get("link")] for slot in exported["inputs"] if slot["name"] not in ("select", "sel_mode")] == inputs


def saved_inversed_switch(select, linked, outputs):
    workflow = json.loads((WORKFLOWS / "inversed-switch-outputs.json").read_text())
    nodes = {node["id"]: node for node in workflow["nodes"]}
    switch, preview = nodes[10], nodes[20]
    switch["outputs"] = [{**switch["outputs"][-1], "name": f"output{i + 1}", "slot_index": i} for i in range(outputs)]
    switch["widgets_values"] = [select, False]
    switch["widgets_values_named"] = {"select": select, "sel_mode": False}
    workflow["nodes"], workflow["links"] = [nodes[1], switch], workflow["links"][:1]
    for k, number in enumerate(linked):
        link = 2 + k
        switch["outputs"][number - 1]["links"] = [link]
        workflow["links"].append([link, 10, number - 1, 20 + k, 0, "STRING"])
        workflow["nodes"].append({**preview, "id": 20 + k, "title": f"saved on output{number}", "pos": [1100, 100 + 250 * k],
                                  "inputs": [{**preview["inputs"][0], "link": link}]})
    workflow["last_link_id"] = 1 + len(linked)
    return workflow


SENT_THREE = [["output1", ["saved on output1"]], ["output2", ["saved on output2"]], ["output3", ["saved on output3"]], ["output4", []]]
INVERSED_LOADS = {
    "selected_empty_after_links_16_outputs": (saved_inversed_switch(5, [1, 2, 3], 16), 3, 3, SENT_THREE, ["saved on output3"]),
    "selected_past_end_99_16_outputs": (saved_inversed_switch(99, [1, 2, 3], 16), 3, 3, SENT_THREE, ["saved on output3"]),
    "selected_empty_last_4_outputs": (saved_inversed_switch(4, [1, 2, 3], 4), 3, 3, SENT_THREE, ["saved on output3"]),
    "selected_link_after_empty": (saved_inversed_switch(3, [1, 3, 4], 16), 2, 3,
                                  [["output1", ["saved on output1"]], ["output2", ["saved on output3"]], ["output3", ["saved on output4"]],
                                   ["output4", []]], ["saved on output3"]),
    "selected_empty_middle": (saved_inversed_switch(2, [1, 3], 16), 1, 2,
                              [["output1", ["saved on output1"]], ["output2", ["saved on output3"]], ["output3", []]], ["saved on output1"]),
    "editor_shape": (saved_inversed_switch(2, [1, 2, 3], 4), 2, 3, SENT_THREE, ["saved on output2"]),
    "no_empty_output": (saved_inversed_switch(3, [1, 2, 3], 3), 3, 3, SENT_THREE, ["saved on output3"]),
    "no_linked_output": (saved_inversed_switch(3, [], 16), 3, 999999, [["output1", []]], None),
}


@pytest.mark.parametrize("case", INVERSED_LOADS)
@pytest.mark.parametrize("restore_by_name", [False, True], ids=["positional", "named"])
def test_a_loaded_inversed_switch_has_its_linked_outputs_then_one_empty_output(ui, case, restore_by_name):
    browser, args = ui
    workflow, select, limit, outputs, gets = INVERSED_LOADS[case]
    titles = {str(node["id"]): node.get("title") for node in workflow["nodes"]}
    path = args.artifacts / "saved.json"
    path.write_text(json.dumps(workflow))
    setting(browser, "Restore widget values", "Comfy.Workflow.NamedValuesRestore", restore_by_name)
    exported_path = args.artifacts / "exported.json"
    observations = []
    for source in (path, exported_path):
        browser.new_workflow()
        browser.load_workflow(source, len(workflow["nodes"]))
        show_node(browser, "10")
        state = widget_state(browser, "10")
        state.update(browser.app.evaluate("""app => {
            const node = app.graph.getNodeById(10);
            return {max: node.widgets[0].options.max, outputs: node.outputs.map(slot => [slot.name,
                (slot.links ?? []).map(id => app.graph.getNodeById(app.graph.getLink(id).target_id).title)])};
        }"""))
        # With no linked output the graph has no output node to run.
        state["gets"] = sorted(titles[node] for node in browser.run()["outputs"]) if gets else None
        observations.append(state)
        if source == path:
            export_workflow(browser, exported_path)
    (args.artifacts / "observations.json").write_text(json.dumps(observations, indent=2) + "\n")
    exported = json.loads(exported_path.read_text())
    targets = {link[0]: titles[str(link[3])] for link in exported["links"]}
    switch = next(node for node in exported["nodes"] if node["id"] == 10)
    for state in observations:
        assert_same_values(state["widgets"], [{"name": "select", "value": select}, {"name": "sel_mode", "value": False}])
        assert state["max"] == limit
        assert state["outputs"] == outputs
        assert state["gets"] == gets
    assert_same_values(switch["widgets_values"], [select, False])
    assert [[slot["name"], [targets[link] for link in slot.get("links") or []]] for slot in switch["outputs"]] == outputs
