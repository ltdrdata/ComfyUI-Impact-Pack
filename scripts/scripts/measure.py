"""measure.py <run dir>: results.json and results.txt from the pictures in <run dir>/before, base and change.
roughness: the mean absolute difference between a picture and its blur (gaussian, 2 px), 0 to 255, in the area of the base sampler ("rest") and in each region, 48 px away from a border between areas
and 16 px away from the edge of the picture. Noise raises it and a blur lowers it, but so does the content: read it beside the picture with every sigma_factor at 1.0.
sha256: of the pixels (RGB, 8 bit, row by row).
seen: what was counted by eye, from seen.json. It is filed under the sha256 of the pixels, so a picture that changes loses it."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import graphs

BORDER, EDGE = 48, 16
NAMES = {"before": "9.6.1", "base": "9.7", "change": "change"}


def rectangles(scene, name):
    """The regions of a scene: name -> x, y, width, height. Those of the example are the coloured areas of its mask."""
    if name != "example":
        return {region: rect for region, rect, _ in scene["regions"]}
    colours = np.asarray(Image.open(Path(__file__).resolve().parent.parent / "input/colour-mask.png").convert("RGB")).astype(int)
    found = {}
    for region, colour in (("head", (0, 255, 0)), ("shirt", (255, 0, 0)), ("lower body", (0, 0, 255))):
        ys, xs = np.nonzero((colours == colour).all(-1))
        found[region] = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    return found


def areas(scene, name):
    (w, h), masks = scene["size"], {}
    frame, rest = np.zeros((h, w), bool), np.ones((h, w), bool)
    frame[EDGE:h - EDGE, EDGE:w - EDGE] = True
    for region, (x, y, a, b) in rectangles(scene, name).items():
        rest[max(0, y - BORDER):y + b + BORDER, max(0, x - BORDER):x + a + BORDER] = False
        inside = np.zeros((h, w), bool)  # a side of the region on the edge of the picture is no border
        inside[0 if y == 0 else y + BORDER:h if y + b == h else y + b - BORDER, 0 if x == 0 else x + BORDER:w if x + a == w else x + a - BORDER] = True
        masks[region] = inside & frame
    return {"rest": rest & frame, **{region: mask for region, mask in masks.items() if mask.any()}}


def sha256(file):
    return hashlib.sha256(np.asarray(Image.open(file).convert("RGB")).tobytes()).hexdigest()


def measure(file, masks):
    picture = Image.open(file).convert("RGB")
    rough = np.abs(np.asarray(picture, float) - np.asarray(picture.filter(ImageFilter.GaussianBlur(2)), float)).mean(-1)
    return {"sha256": sha256(file), "roughness": {area: round(float(rough[mask].mean()), 2) for area, mask in masks.items()}}


if __name__ == "__main__":
    run, results, lines = Path(sys.argv[1]), {}, []
    seen = json.loads((Path(__file__).resolve().parent / "seen.json").read_text())
    for side in graphs.ALL:
        system = json.loads((run / side / "system.json").read_text())
        s = system["system"]
        lines.append(f"{NAMES[side]}: ComfyUI {s['comfyui_version']}, Python {s['python_version'].split()[0]}, PyTorch {s['pytorch_version']}, {system['devices'][0]['name'].split(' : ')[0]}")
    alike, ratios = {}, {}
    for name, scene in graphs.SCENES.items():
        masks = areas(scene, name)
        sources = {sha256(f) for side in graphs.ALL if (f := run / side / name / "source.png").exists()}
        lines += ["", f"{name}{', the picture it starts from is the same on every code: ' + str(len(sources) == 1) if sources else ''}", f"{'sigma_factor':>24} {'seed':>16} {'code':>7} | " + " ".join(f"{a:>10}" for a in masks) + " | pixels"]
        for label, variant in scene["variants"].items():
            for seed in scene["seeds"]:
                picture = f"{name}/{label}-seed{seed}"
                row = results[picture] = {side: measure(run / side / f"{picture}.png", masks) for side in variant["sides"]}
                for side, r in row.items():
                    twin = next(s for s in row if row[s]["sha256"] == r["sha256"])
                    if r["sha256"][:16] in seen["pictures"]:
                        r["seen"] = seen["pictures"][r["sha256"][:16]]
                    lines.append(f"{label:>24} {seed:>16} {NAMES[side]:>7} | " + " ".join(f"{v:10.2f}" for v in r["roughness"].values()) + f" | {r['sha256'][:16]}{'' if twin == side else ' the same as ' + NAMES[twin]}" + (f" | {r['seen']}" if "seen" in r else ""))
                if "base" in row and "change" in row:
                    alike.setdefault((name, label), []).append(row["base"]["sha256"] == row["change"]["sha256"])
                    for area in masks:
                        ratios.setdefault((name, label, area), []).append(row["change"]["roughness"][area] / row["base"]["roughness"][area])
    lines += ["", "the same pixels on 9.7 and on the change:"] + [f"  {name} {label}: {sum(v)} of {len(v)}" for (name, label), v in alike.items()]
    lines += ["", "roughness on the change / on 9.7, the mean over the seeds (lowest, highest), where the pictures differ:"]
    lines += [f"  {name} {label}, {area}: {np.mean(v):.2f} ({min(v):.2f}, {max(v):.2f})" for (name, label, area), v in ratios.items() if not all(alike[name, label])]
    counts = {}
    for picture, row in results.items():
        for side, r in row.items():
            for what, value in r.get("seen", {}).items():
                counts.setdefault((picture.split("-seed")[0], what), {}).setdefault(side, []).append(value)
    lines += ["", f"counted by eye ({seen['how']}):"]
    lines += [f"  {where}: {what}: " + ", ".join(f"{NAMES[side]} {sum(v)} of {len(v)}" for side, v in sides.items()) for (where, what), sides in counts.items()]
    levels = {side: json.loads((run / side / "levels.json").read_text()) for side in graphs.ALL}
    lines += ["", "noise given to a model / noise that its sigma names, with the exact denoiser of levels.py (1.00 is right)", f"{'':>104} {'9.6.1':>6} {'9.7':>6} {'change':>6}"]
    for title, rows in levels["base"].items():
        lines += [title] + [f"  {row:>102} " + " ".join("     -" if levels[side][title][row] is None else f"{levels[side][title][row]:6.2f}" for side in graphs.ALL) for row in rows]
    (run / "results.json").write_text(json.dumps({"pictures": results, "levels": levels}, indent=1) + "\n")
    (run / "results.txt").write_text(__doc__.split(": ", 1)[1].split("\n", 1)[1] + "\n\n" + "\n".join(lines) + "\n")
    print((run / "results.txt").read_text())
