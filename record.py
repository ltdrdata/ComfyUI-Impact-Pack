"""record.py <base-url>: records the Preview hook node while Detailer (SEGS/pipe) redraws the picture tile by tile."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "<recorder>")
from rec import Rec

with Rec(sys.argv[1], HERE / "video", "preview-detailer-hook") as r:
    page = r.page
    r.load("<tutorials>/ComfyUI-Impact-Pack/workflow/PreviewDetailerHookProvider-v2.png", only=[9, 10, 11, 12],
           positions={"9": (0, 0), "10": (360, 0), "11": (820, 0), "12": (1320, 0), "1": (0, 2000), "2": (400, 2000), "3": (800, 2000), "4": (1200, 2000), "5": (1600, 2000), "6": (2000, 2000), "7": (2400, 2000), "8": (2800, 2000)},
           sizes={"9": (320, 218), "10": (420, 660), "11": (464, 644), "12": (420, 660)})
    page.evaluate("() => { window.app.graph.getNodeById(11).widgets.find(w => w.name === 'seed').value = 12345; window.previews = []; const start = performance.now();"
                  " window.app.api.addEventListener('impact-preview', () => window.previews.push(Math.round(performance.now() - start) / 1000)); }")
    r.start()
    r.say("Detailer (SEGS/pipe) redraws the enlarged picture in 12 tiles. The Preview hook is at its detailer_hook", 2600)
    runs = page.evaluate("() => window.demoRuns")
    r.over(page.get_by_test_id("queue-button").first, 300); r.click(0)
    r.say("Run: KSampler (pipe) samples the picture and Upscale Image By enlarges it", 0)
    page.wait_for_function("() => window.previews.length > 0", timeout=300000)
    r.say("The hook node shows the image after each tile is pasted back", 0)
    page.wait_for_function("runs => window.demoRuns > runs", arg=runs, timeout=300000)
    during = page.evaluate("() => window.previews.length")
    r.say("After the last tile, the Detailer returns the same image at its output", 3500)
    r.note(f"previews the page had when the run ended: {during}; three seconds later: {page.evaluate('() => window.previews.length')}")
