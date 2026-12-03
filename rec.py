"""rec: records the ComfyUI page while a script acts with the mouse and the keyboard. A headless Chrome records neither the pointer nor a
caption, so both are drawn into the page. finish() cuts the loading off and writes <name>.mp4 and <name>.gif."""
import json
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from shot import close_other_tabs

READY = "() => window.app?.graph && window.LiteGraph && window.app.extensionManager && Object.keys(LiteGraph.registered_node_types).length > 100"
OVERLAY = """() => {
    const style = document.createElement('style');
    style.textContent = `ol.z-toast, .p-toast, [data-testid="queue-notification-banner"] { display: none !important; }
        #demo-pointer { position: fixed; z-index: 30000; width: 20px; height: 26px; pointer-events: none;
            background: no-repeat url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 18 24'%3E%3Cpath d='M1 1v19l5-4.5 3.2 7.5 3-1.3-3.2-7.4H16z' fill='%23fff' stroke='%23000' stroke-width='1.3'/%3E%3C/svg%3E"); }
        #demo-caption { position: fixed; z-index: 30000; left: 50%; bottom: 22px; transform: translateX(-50%); padding: 9px 18px; border-radius: 10px;
            background: #000d; color: #fff; font: 600 19px sans-serif; white-space: nowrap; pointer-events: none; }`;
    const pointer = Object.assign(document.createElement('div'), {id: 'demo-pointer'}), caption = Object.assign(document.createElement('div'), {id: 'demo-caption'});
    document.head.append(style); document.body.append(pointer, caption);
    addEventListener('pointermove', e => { pointer.style.left = e.clientX + 'px'; pointer.style.top = e.clientY + 'px'; }, true);
    window.demoRuns = 0;
    window.app.api.addEventListener('execution_success', () => { window.demoRuns++; });
    window.app.api.addEventListener('execution_error', () => { window.demoRuns++; });
}"""
FIT = """([left, top, right, bottom, ids]) => { const app = window.app, nodes = app.graph.nodes.filter(n => !ids || ids.map(String).includes(String(n.id)));
    const x0 = Math.min(...nodes.map(n => n.pos[0])), y0 = Math.min(...nodes.map(n => n.pos[1] - 40));
    const x1 = Math.max(...nodes.map(n => n.pos[0] + n.size[0])), y1 = Math.max(...nodes.map(n => n.pos[1] + n.size[1]));
    const scale = Math.min((right - left) / (x1 - x0), (bottom - top) / (y1 - y0), 1);
    app.canvas.ds.scale = scale;
    app.canvas.ds.offset = [-x0 + (left + (right - left - (x1 - x0) * scale) / 2) / scale, -y0 + (top + (bottom - top - (y1 - y0) * scale) / 2) / scale];
    app.graph.setDirtyCanvas(true, true); return scale; }"""
TITLE = """(id) => { const app = window.app, n = app.graph.getNodeById(id); return app.canvasPosToClientPos([n.pos[0] + 70, n.pos[1] - 15]); }"""
WIDGET = """([id, name]) => { const app = window.app, n = app.graph.getNodeById(id), w = n.widgets.find(w => w.name === name);
    return app.canvasPosToClientPos([n.pos[0] + n.size[0] / 2, n.pos[1] + (w.last_y ?? w.y) + 10]); }"""
SLOT = """([id, name, isInput]) => { const app = window.app, n = app.graph.getNodeById(id);
    const index = typeof name === 'number' ? name : (isInput ? n.inputs : n.outputs).findIndex(s => s.name === name);
    return app.canvasPosToClientPos(n.getConnectionPos(isInput, index)); }"""
VALUE = """([id, name]) => window.app.graph.getNodeById(id).widgets.find(w => w.name === name).value"""


class Rec:
    def __init__(self, base, out, name, width=1280, height=720):
        self.base, self.out, self.name, self.size = base.rstrip("/"), Path(out), name, (width, height)
        self.raw = self.out / f"raw-{name}"
        self.states = []

    def __enter__(self):
        self.play = sync_playwright().start()
        self.browser = self.play.chromium.launch(headless=True, channel="chrome")
        size = {"width": self.size[0], "height": self.size[1]}
        self.context = self.browser.new_context(viewport=size, locale="en-US", record_video_dir=str(self.raw), record_video_size=size)
        self.page = self.context.new_page()
        self.opened = time.monotonic()
        self.page.goto(self.base, wait_until="domcontentloaded")
        self.page.wait_for_function(READY, timeout=120000)
        self.page.wait_for_timeout(2500)
        self.page.keyboard.press("Escape")
        self.page.evaluate("""async () => { const s = window.app.extensionManager.setting;
            for (const [k, v] of [['Comfy.Minimap.Visible', false], ['Comfy.Graph.CanvasInfo', false], ['Comfy.VueNodes.Enabled', false]]) try { await s.set(k, v); } catch (e) {} }""")
        self.page.evaluate(OVERLAY)
        self.away = [self.size[0] - 90, self.size[1] - 120]
        return self

    def __exit__(self, kind, value, trace):
        video = self.page.video
        self.context.close()
        webm = Path(video.path())
        self.browser.close()
        self.play.stop()
        if kind is None:
            self.convert(webm)
        (self.out / f"{self.name}.states.txt").write_text("\n".join(self.states) + "\n")

    def convert(self, webm):
        mp4, gif = self.out / f"{self.name}.mp4", self.out / f"{self.name}.gif"
        cut = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{self.starts:.2f}", "-i", str(webm)]
        subprocess.run(cut + ["-vf", "fps=25", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", "-an", str(mp4)], check=True)
        subprocess.run(cut + ["-vf", "fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                              str(gif)], check=True)
        print(self.name, "mp4", mp4.stat().st_size // 1024, "KiB, gif", gif.stat().st_size // 1024, "KiB")

    def load(self, file, area=(70, 115, 1265, 640), positions=None, sizes=None, only=None):
        file = Path(file)
        if file.suffix == ".png":
            from PIL import Image
            (self.out / "wf").mkdir(exist_ok=True)
            extracted = self.out / "wf" / f"{file.stem}.json"
            extracted.write_text(Image.open(file).text["workflow"])
            file = extracted
        count = len(json.loads(file.read_text())["nodes"])
        self.page.locator("#comfy-file-input").set_input_files(str(file))
        self.page.wait_for_function("count => !app.configuringGraph && app.graph._nodes.length === count && app.graph._nodes.every(n => !n.has_errors)", arg=count, timeout=60000)
        self.page.wait_for_timeout(1500)
        close_other_tabs(self.page, Path(file).name.split(".")[0])
        self.page.evaluate("""([positions, sizes]) => { for (const node of window.app.graph.nodes) { const id = String(node.id);
            if (positions[id]) node.pos = positions[id]; if (sizes[id]) node.setSize(sizes[id]); } }""", [positions or {}, sizes or {}])
        self.scale = self.page.evaluate(FIT, [*area, only])
        self.page.wait_for_timeout(1200)
        self.page.mouse.move(*self.away)
        self.page.wait_for_timeout(600)

    def start(self):
        self.starts = time.monotonic() - self.opened - 0.3

    def note(self, text):
        self.states.append(text)
        print(text, flush=True)

    def say(self, text, pause=1100):
        self.page.evaluate("text => { document.querySelector('#demo-caption').textContent = text; }", text)
        self.page.wait_for_timeout(pause)

    def to(self, point, pause=600):
        self.page.mouse.move(*point, steps=28)
        self.page.wait_for_timeout(pause)

    def over(self, locator, pause=900):
        box = locator.bounding_box()
        self.to([box["x"] + box["width"] / 2, box["y"] + box["height"] / 2], pause)

    def click(self, pause=900):
        self.page.mouse.down()
        self.page.mouse.up()
        self.page.wait_for_timeout(pause)

    def title(self, node):
        return self.page.evaluate(TITLE, node)

    def widget(self, node, name):
        return self.page.evaluate(WIDGET, [node, name])

    def slot(self, node, name, is_input):
        return self.page.evaluate(SLOT, [node, name, is_input])

    def value(self, node, name):
        return self.page.evaluate(VALUE, [node, name])

    def drag(self, start, end, pause=1500):
        self.to(start, 400)
        self.page.mouse.down()
        self.page.mouse.move(*end, steps=30)
        self.page.wait_for_timeout(300)
        self.page.mouse.up()
        self.page.wait_for_timeout(pause)

    def type_number(self, node, name, text, pause=1300):
        point = self.widget(node, name)
        self.to(point, 300)
        self.page.mouse.dblclick(*point, delay=100)
        box = self.page.locator("input.value:visible")
        box.wait_for()
        self.page.wait_for_timeout(400)
        box.focus()
        box.select_text()
        self.page.keyboard.type(str(text), delay=250)
        self.page.wait_for_timeout(700)
        box.press("Enter")
        self.page.wait_for_timeout(pause)

    def pick(self, node, name, entry, pause=1500):
        self.to(self.widget(node, name), 400)
        self.click(700)
        self.over(self.page.locator(".litecontextmenu .litemenu-entry").filter(has_text=entry).first, 700)
        self.click(pause)

    def setting(self, name, value):
        self.page.evaluate("async ([name, value]) => { await window.app.extensionManager.setting.set(name, value); }", [name, value])
        self.page.wait_for_timeout(600)

    def text(self, node):
        return self.page.evaluate("id => (window.app.nodeOutputs[id]?.text ?? []).join('')", node)

    def picture(self, node):
        return self.page.evaluate("""async id => { const image = window.app.graph.getNodeById(id).imgs?.[0]; if (!image) return 'none';
            const bitmap = await createImageBitmap(await (await fetch(image.src)).blob()), canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
            canvas.getContext('2d').drawImage(bitmap, 0, 0);
            const hash = await crypto.subtle.digest('SHA-1', canvas.getContext('2d').getImageData(0, 0, bitmap.width, bitmap.height).data);
            return [...new Uint8Array(hash)].slice(0, 5).map(b => b.toString(16).padStart(2, '0')).join(''); }""", node)

    def run(self, pause=1700, timeout=120000, times=1):
        runs = self.page.evaluate("() => window.demoRuns") + times - 1
        self.over(self.page.get_by_test_id("queue-button").first, 300)
        self.click(0)
        self.page.wait_for_function("runs => window.demoRuns > runs", arg=runs, timeout=timeout)
        self.page.wait_for_timeout(pause)
