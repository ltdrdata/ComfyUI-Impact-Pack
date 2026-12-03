"""measure.py <base-url> <workflow.png>: when the page gets the previews of PreviewDetailerHookProvider.
Loads the workflow into the page, gives the Detailer a new seed so that it samples, clicks Run and records the time of each event the page receives."""
import sys

from playwright.sync_api import sync_playwright

BASE, WORKFLOW = sys.argv[1].rstrip("/"), sys.argv[2]
LISTEN = """() => { const detailer = window.app.graph.nodes.find(n => n.type === 'DetailerForEachPipe');
    detailer.widgets.find(w => w.name === 'seed').value = Math.floor(Math.random() * 1e9);
    window.events = []; const start = performance.now(), at = () => Math.round(performance.now() - start) / 1000;
    window.app.api.addEventListener('progress', e => { if (e.detail.value === e.detail.max && String(e.detail.node) === String(detailer.id)) window.events.push([at(), 'tile sampled']); });
    window.app.api.addEventListener('impact-preview', () => window.events.push([at(), 'preview']));
    window.app.api.addEventListener('execution_success', () => window.events.push([at(), 'run ended'])); }"""

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, channel="chrome")
    page = browser.new_context(viewport={"width": 1600, "height": 900}, locale="en-US").new_page()
    page.goto(BASE)
    page.wait_for_function("() => window.app?.graph && window.app.extensionManager && Object.keys(LiteGraph.registered_node_types).length > 100", timeout=120000)
    page.wait_for_timeout(2500)
    page.keyboard.press("Escape")
    page.locator("#comfy-file-input").set_input_files(WORKFLOW)
    page.wait_for_function("() => !window.app.configuringGraph && window.app.graph.nodes.some(n => n.type === 'PreviewDetailerHookProvider')", timeout=60000)
    page.wait_for_timeout(1500)
    page.evaluate(LISTEN)
    page.get_by_test_id("queue-button").click()
    page.wait_for_function("() => window.events.some(e => e[1] === 'run ended')", timeout=600000)
    page.wait_for_timeout(4000)
    events = page.evaluate("() => window.events")
    browser.close()

end = next(time for time, name in events if name == "run ended")
for time, name in events:
    print(f"{time:7.2f} s  {name}")
tiles = sum(name == "tile sampled" for _, name in events)
during = sum(name == "preview" and time < end for time, name in events)
after = sum(name == "preview" and time > end for time, name in events)
print(f"tiles sampled: {tiles}; previews while the run was going: {during}; previews after it ended: {after}")
