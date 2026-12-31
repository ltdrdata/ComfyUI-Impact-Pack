import io
import time

import numpy as np
from PIL import Image
import pytest

from e2e_ui import ui as ui

RENDERER = "Comfy.VueNodes.Enabled"
MARKED = 5
TEXT = "returned mask1 unchanged: mask1 is a batch of 2 and mask2 a batch of 3"
LAYOUT = {1: [0, 0], 2: [0, 260], 3: [340, 0], 4: [340, 260], 5: [680, 100], 6: [1000, 100], 7: [1000, 260], 8: [0, 420], 9: [340, 420], 10: [340, 560]}

READ = """(app, id) => {
    const node = app.canvas.graph.getNodeById(id)
    const element = document.querySelector(`.lg-node[data-node-id="${id}"]`)
    let box = null
    if (element) {
        const { left, top, width, height } = element.getBoundingClientRect()
        box = [left, top, width, height]
    } else if (node) {
        const [x, y, width, height] = node.getBounding()
        box = [...app.canvasPosToClientPos([x, y]), width * app.canvas.ds.scale, height * app.canvas.ds.scale]
    }
    const bubbles = [...document.querySelectorAll('.impact-none-bubble')].filter(bubble => bubble.checkVisibility()).map(bubble => {
        const { left, bottom } = bubble.getBoundingClientRect()
        return { text: bubble.textContent, left, bottom }
    })
    return { box, scale: app.canvas.ds.scale, bubbles }
}"""


def orange_on_screen(page):
    red, green, blue = np.moveaxis(np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB")), 2, 0)
    return (red > 180) & (green > 120) & (green < 180) & (blue < 60)


def assert_marked(browser, text=TEXT, node=MARKED):
    browser.page.wait_for_timeout(700)
    seen = browser.app.evaluate(READ, node)
    left, top, width, height = seen["box"]
    assert [bubble["text"] for bubble in seen["bubbles"]] == [text]
    assert seen["bubbles"][0]["left"] == pytest.approx(left, abs=2)
    assert seen["bubbles"][0]["bottom"] == pytest.approx(top - 14, abs=2)
    away = 4.5 * seen["scale"]
    orange = orange_on_screen(browser.page)
    sides = {"left": (left - away, top + height / 2), "right": (left + width + away, top + height / 2), "bottom": (left + width / 2, top + height + away)}
    assert [side for side, (x, y) in sides.items() if not orange[round(y) - 2:round(y) + 3, round(x) - 2:round(x) + 3].any()] == [], seen
    return seen


def assert_not_marked(browser):
    browser.page.wait_for_timeout(700)
    assert browser.app.evaluate(READ, MARKED)["bubbles"] == []
    assert not orange_on_screen(browser.page).any()


def set_renderer(browser, vue):
    browser.app.evaluate(f"(app, vue) => app.extensionManager.setting.set('{RENDERER}', vue)", vue)
    browser.page.wait_for_timeout(1500)


def color_not_in_the_cache():
    return time.time_ns() % 0xFFFF


def masks_of_two_lengths():
    picture = {"width": 64, "height": 64, "color": color_not_in_the_cache()}
    return {
        "1": {"class_type": "EmptyImage", "inputs": {**picture, "batch_size": 2}},
        "2": {"class_type": "EmptyImage", "inputs": {**picture, "batch_size": 3}},
        "3": {"class_type": "ImageToMask", "inputs": {"image": ["1", 0], "channel": "red"}},
        "4": {"class_type": "ImageToMask", "inputs": {"image": ["2", 0], "channel": "red"}},
        "5": {"class_type": "AddMask", "inputs": {"mask1": ["3", 0], "mask2": ["4", 0]}},
        "6": {"class_type": "MaskToImage", "inputs": {"mask": ["5", 0]}},
        "7": {"class_type": "PreviewImage", "inputs": {"images": ["6", 0]}},
    }


def load(browser, nodes, name="node-marks"):
    browser.new_workflow()
    browser.app.evaluate("""async (app, [nodes, layout, name]) => {
        await app.loadApiJson(nodes, name)
        for (const node of app.graph._nodes) node.pos = layout[node.id]
        app.canvas.ds.scale = 1
        app.canvas.ds.offset = [100, 250]
        app.canvas.setDirty(true, true)
    }""", [nodes, {str(node): place for node, place in LAYOUT.items()}, name])
    browser.page.wait_for_timeout(1000)
    assert_not_marked(browser)


@pytest.fixture(params=["canvas", "vue"])
def comfy(ui, request):
    browser, _ = ui
    before = browser.app.evaluate(f"app => app.extensionManager.setting.get('{RENDERER}')")
    set_renderer(browser, request.param == "vue")
    later = browser.page.get_by_role("button", name="Later", exact=True)
    if later.count():
        later.click()
    yield browser
    set_renderer(browser, before)


@pytest.fixture
def marked(comfy):
    load(comfy, masks_of_two_lengths())
    comfy.run()
    return comfy


def test_the_frame_and_the_bubble_follow_the_node(marked):
    page = marked.page
    start = assert_marked(marked)["box"]

    page.mouse.move(1300, 850)
    page.mouse.wheel(0, 300)
    zoomed = assert_marked(marked)["box"]
    assert zoomed[2] < start[2]

    page.keyboard.down("Space")
    page.mouse.move(1300, 850)
    page.mouse.down()
    page.mouse.move(1200, 900, steps=8)
    page.mouse.up()
    page.keyboard.up("Space")
    panned = assert_marked(marked)["box"]
    assert panned[:2] == pytest.approx([zoomed[0] - 100, zoomed[1] + 50], abs=3)

    x, y = panned[0] + panned[2] * 0.6, panned[1] + 10
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 60, y + 160, steps=8)
    page.mouse.up()
    page.mouse.move(1300, 850)
    dragged = assert_marked(marked)["box"]
    assert dragged[:2] == pytest.approx([panned[0] - 60, panned[1] + 160], abs=12)

    marked.app.evaluate("(app, id) => app.graph.getNodeById(id).collapse()", MARKED)
    collapsed = assert_marked(marked)["box"]
    assert collapsed[3] < dragged[3]


def test_the_x_and_the_next_run_take_the_mark_away(marked):
    assert_marked(marked)
    marked.page.get_by_role("button", name="Remove this mark").click()
    assert_not_marked(marked)

    marked.run()
    assert_marked(marked)
    marked.run()
    assert_marked(marked)


def test_a_mark_in_a_subgraph_shows_only_there(marked):
    marked.app.evaluate("(app, id) => { app.graph.convertToSubgraph(new Set([app.graph.getNodeById(id)])) }", MARKED)
    marked.app.evaluate("(app, color) => { app.graph.getNodeById(1).widgets.find(widget => widget.name === 'color').value = color }", color_not_in_the_cache())
    marked.run()
    assert_not_marked(marked)

    marked.app.evaluate("app => app.canvas.setGraph(app.graph._nodes.find(node => node.subgraph).subgraph)")
    assert_marked(marked)
    marked.app.evaluate("app => app.canvas.setGraph(app.rootGraph)")
    assert_not_marked(marked)


def test_the_mark_stays_on_the_node_when_the_renderer_is_switched(marked):
    assert_marked(marked)
    vue = marked.app.evaluate(f"app => app.extensionManager.setting.get('{RENDERER}')")
    for renderer in (not vue, vue):
        set_renderer(marked, renderer)
        assert_marked(marked)
    set_renderer(marked, not vue)
    marked.page.get_by_role("button", name="Remove this mark").click()
    assert_not_marked(marked)
    set_renderer(marked, vue)
    assert_not_marked(marked)


def test_the_mark_stays_on_the_node_after_an_undo(marked):
    assert_marked(marked)
    marked.app.evaluate("""async app => {
        const tracker = app.extensionManager.workflow.activeWorkflow.changeTracker
        tracker.checkState()
        app.graph.add(LiteGraph.createNode('Note'))
        tracker.checkState()
        await app.extensionManager.command.execute('Comfy.Undo')
    }""")
    assert marked.app.evaluate("app => app.graph._nodes.length") == 7
    assert_marked(marked)


def test_a_node_that_warns_for_each_item_of_a_list_gets_one_mark_with_each_text_once(comfy):
    nodes = masks_of_two_lengths()
    nodes["8"] = {"class_type": "EmptyImage", "inputs": {**nodes["1"]["inputs"], "batch_size": 4}}
    nodes["9"] = {"class_type": "ImageToMask", "inputs": {"image": ["8", 0], "channel": "red"}}
    nodes["10"] = {"class_type": "ImpactMakeMaskList", "inputs": {"mask1": ["4", 0], "mask2": ["9", 0], "mask3": ["4", 0], "mask4": ["9", 0]}}
    nodes["5"]["inputs"]["mask2"] = ["10", 0]
    both = f"{TEXT}\n{TEXT[:-1]}4"
    load(comfy, nodes)
    comfy.run()
    assert_marked(comfy, both)
    comfy.run()
    assert_marked(comfy, both)
    comfy.page.get_by_role("button", name="Remove this mark").click()
    assert_not_marked(comfy)


def cached(entry):
    return next(detail["nodes"] for kind, detail in entry["status"]["messages"] if kind == "execution_cached")


def test_another_workflow_has_the_warned_node_under_another_id_and_takes_it_from_the_cache(comfy):
    warned = masks_of_two_lengths()
    load(comfy, warned)
    comfy.run()
    assert_marked(comfy)

    under_another_id = {
        **warned,
        "5": warned["3"],
        "3": {"class_type": "AddMask", "inputs": {"mask1": ["5", 0], "mask2": ["4", 0]}},
        "6": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
    }
    load(comfy, under_another_id)
    assert {"3", "5"} <= set(cached(comfy.run()))
    assert_marked(comfy, node=3)


def test_a_warned_node_behind_a_wildcard_node_with_a_new_seed_is_taken_from_the_cache_and_keeps_its_mark(comfy):
    """The pack sets the seed of a wildcard node whose text has no wildcard to 0 when the prompt is queued, so the server runs the same prompt whatever seed the page sent."""
    text = f"a cat {color_not_in_the_cache()}"
    behind_a_wildcard = {
        **masks_of_two_lengths(),
        "8": {"class_type": "ImpactWildcardProcessor", "inputs": {"wildcard_text": text, "populated_text": text, "mode": "fixed", "seed": 7, "Select to add Wildcard": "Select the Wildcard to add to the text"}},
        "9": {"class_type": "ImpactExecutionOrderController", "inputs": {"signal": ["8", 0], "value": ["3", 0]}},
    }
    behind_a_wildcard["5"] = {"class_type": "AddMask", "inputs": {"mask1": ["9", 1], "mask2": ["4", 0]}}
    load(comfy, behind_a_wildcard)
    comfy.run()
    assert_marked(comfy)

    for seed in (8, 9):
        comfy.app.evaluate("(app, seed) => { app.graph.getNodeById(8).widgets.find(widget => widget.name === 'seed').value = seed }", seed)
        assert {"5", "8"} <= set(cached(comfy.run()))
        assert_marked(comfy)


def test_an_equal_node_of_the_same_graph_takes_the_result_of_the_warned_node_from_the_cache_and_is_marked_too(comfy):
    with_a_twin = masks_of_two_lengths()
    with_a_twin |= {"8": dict(with_a_twin["5"]), "9": {"class_type": "MaskToImage", "inputs": {"mask": ["8", 0]}}, "10": {"class_type": "PreviewImage", "inputs": {"images": ["9", 0]}}}
    load(comfy, with_a_twin)
    comfy.run()
    comfy.page.wait_for_timeout(700)

    seen = {node: comfy.app.evaluate(READ, node) for node in (5, 8)}
    assert [bubble["text"] for bubble in seen[5]["bubbles"]] == [TEXT, TEXT]
    assert sorted(bubble["left"] for bubble in seen[5]["bubbles"]) == pytest.approx(sorted(seen[node]["box"][0] for node in (5, 8)), abs=2)


NO_LINK = "returned None: select is 2, input2 has no link"
WAITS = "8"
FOLLOW = """app => {
    window.impactSeen = []
    for (const name of ['executing', 'impact-node-warning', 'execution_success', 'execution_error']) {
        app.api.addEventListener(name, ({ detail }) => window.impactSeen.push([name, detail?.node_id ?? detail, app.rootGraph.id]))
    }
}"""


def wait_between(node, seconds=6):
    # Another number of seconds each time, so that the server does not take the node from its cache.
    return {"class_type": "ImpactSleep", "inputs": {"signal": [node, 0], "seconds": seconds + time.time_ns() % 1000 / 1000}}


def without_a_warning(nodes):
    return {**nodes, "5": {"class_type": "AddMask", "inputs": {"mask1": ["3", 0], "mask2": ["3", 0]}}}


def finished(browser, prompt_id):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        entry = browser.page.request.get(f"{browser.base_url}/history/{prompt_id}").json().get(prompt_id)
        if entry is not None:
            return entry
        time.sleep(0.25)
    raise TimeoutError(prompt_id)


def open_tab(browser, name):
    browser.page.get_by_test_id("workflow-tab").filter(has_text=name).click()
    browser.page.wait_for_function("([app, name]) => app.extensionManager.workflow.activeWorkflow.filename === name", arg=[browser.app, name])


def arrived_on_the_other_tab(browser, waiting, other, until):
    load(browser, other, "shown")
    load(browser, waiting, "queued")
    browser.app.evaluate(FOLLOW)
    browser.page.get_by_test_id("queue-button").click()
    browser.page.wait_for_function("waits => window.impactSeen.some(([name, id]) => name === 'executing' && id === waits)", arg=WAITS)
    open_tab(browser, "shown")
    shown = browser.app.evaluate("app => app.rootGraph.id")
    browser.page.wait_for_function("until => window.impactSeen.some(([name]) => name === until)", arg=until)
    seen = browser.page.evaluate("window.impactSeen")
    began_to_wait = next(index for index, (name, node, _) in enumerate(seen) if (name, node) == ("executing", WAITS))
    return [name for name, _, workflow in seen[began_to_wait + 1:] if workflow == shown]


@pytest.fixture
def tab_changed(comfy):
    waiting = masks_of_two_lengths()
    other = without_a_warning(waiting)
    waiting[WAITS] = wait_between("3")
    waiting["5"] = {"class_type": "AddMask", "inputs": {"mask1": [WAITS, 0], "mask2": ["4", 0]}}
    assert "impact-node-warning" in arrived_on_the_other_tab(comfy, waiting, other, until="execution_success")
    return comfy


def test_a_warning_does_not_mark_the_workflow_that_is_shown_instead_of_the_one_that_runs(tab_changed):
    assert_not_marked(tab_changed)
    tab_changed.run()
    assert "5" in cached(tab_changed.run())
    assert_not_marked(tab_changed)


def test_the_workflow_that_ran_shows_its_warning_when_its_tab_is_opened_again(tab_changed):
    tab_changed.run()
    open_tab(tab_changed, "queued")
    assert_marked(tab_changed)


def test_the_workflow_that_ran_shows_its_warning_when_it_runs_from_the_cache(tab_changed):
    open_tab(tab_changed, "queued")
    assert "5" in cached(tab_changed.run())
    assert_marked(tab_changed)


def test_a_none_of_a_switch_marks_the_workflow_that_ran(comfy):
    waiting = masks_of_two_lengths()
    other = {**waiting}
    waiting["9"] = {"class_type": "ImpactInt", "inputs": {"value": 2}}
    waiting[WAITS] = wait_between("9")
    waiting["5"] = {"class_type": "ImpactSwitch", "inputs": {"select": [WAITS, 0], "sel_mode": False, "input1": ["3", 0]}}
    assert "execution_error" in arrived_on_the_other_tab(comfy, waiting, other, until="execution_error")
    assert_not_marked(comfy)
    open_tab(comfy, "queued")
    assert_marked(comfy, NO_LINK)


def test_a_prompt_that_no_page_queued_marks_no_workflow_of_the_page(comfy):
    load(comfy, without_a_warning(masks_of_two_lengths()), "mine")
    comfy.run()

    of_a_script = comfy.page.request.post(f"{comfy.base_url}/prompt", data={"prompt": masks_of_two_lengths()})
    assert finished(comfy, of_a_script.json()["prompt_id"])["status"]["status_str"] == "success"
    comfy.page.wait_for_timeout(1500)

    assert_not_marked(comfy)


def test_a_prompt_that_no_page_queued_leaves_what_the_page_keeps_of_its_node_with_the_same_id(marked):
    # The prompt of the script has the nodes of the page under other ids, so that the server keeps them in its cache, and under the id of the marked node one that runs.
    def under_another_id(node):
        return str(int(node) + 10)

    of_the_page = marked.app.evaluate("async app => (await app.graphToPrompt()).output")
    of_a_script = {under_another_id(node): {**about, "inputs": {name: [under_another_id(value[0]), value[1]] if isinstance(value, list) else value for name, value in about["inputs"].items()}}
                   for node, about in of_the_page.items()}
    of_a_script[str(MARKED)] = {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": color_not_in_the_cache()}}
    of_a_script["6"] = {"class_type": "PreviewImage", "inputs": {"images": [str(MARKED), 0]}}
    posted = marked.page.request.post(f"{marked.base_url}/prompt", data={"prompt": of_a_script})
    assert str(MARKED) not in cached(finished(marked, posted.json()["prompt_id"]))

    assert str(MARKED) in cached(marked.run())
    assert_marked(marked)


def load_the_page_anew_while_it_waits(comfy, waiting, other):
    """Leaves the tab "shown" open, after the prompt of the tab "queued" has ended."""
    load(comfy, other, "shown")
    load(comfy, waiting, "queued")
    with comfy.page.expect_response(lambda response: response.url.endswith("/prompt") and response.request.method == "POST") as queued:
        comfy.page.get_by_test_id("queue-button").click()
    open_tab(comfy, "shown")

    comfy.page.reload(wait_until="domcontentloaded")
    comfy.page.get_by_test_id("queue-button").wait_for()
    comfy.app = comfy.page.evaluate_handle("async () => (await import('/scripts/app.js')).app")
    finished(comfy, queued.value.json()["prompt_id"])
    comfy.page.wait_for_timeout(1500)


def test_a_page_loaded_anew_during_the_run_shows_the_warning_in_the_workflow_that_ran(comfy):
    waiting = masks_of_two_lengths()
    other = without_a_warning(waiting)
    waiting[WAITS] = wait_between("3", seconds=20)
    waiting["5"] = {"class_type": "AddMask", "inputs": {"mask1": [WAITS, 0], "mask2": ["4", 0]}}
    load_the_page_anew_while_it_waits(comfy, waiting, other)

    assert_not_marked(comfy)
    open_tab(comfy, "queued")
    assert_marked(comfy)
    assert "5" in cached(comfy.run())
    assert_marked(comfy)


def test_a_page_loaded_anew_during_the_run_tells_why_the_prompt_failed_on_the_none_of_a_switch(comfy):
    waiting = masks_of_two_lengths()
    other = {**waiting}
    waiting["9"] = {"class_type": "ImpactInt", "inputs": {"value": 2}}
    waiting[WAITS] = wait_between("9", seconds=20)
    waiting["5"] = {"class_type": "ImpactSwitch", "inputs": {"select": [WAITS, 0], "sel_mode": False, "input1": ["3", 0]}}
    load_the_page_anew_while_it_waits(comfy, waiting, other)

    assert_not_marked(comfy)
    open_tab(comfy, "queued")
    assert_marked(comfy, NO_LINK)


def test_a_copy_of_the_workflow_in_another_tab_gets_the_mark_of_the_node_that_it_takes_from_the_cache(comfy):
    warned = masks_of_two_lengths()
    load(comfy, warned, "first")
    comfy.run()
    assert_marked(comfy)

    load(comfy, warned, "a copy")
    assert "5" in cached(comfy.run())
    assert_marked(comfy)
