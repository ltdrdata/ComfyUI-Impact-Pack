"""measure.py <run dir>: results.json and results.txt from the pictures in <run dir>/base and change and from the CPU outputs in <run dir>/tests.
roughness: the mean absolute difference between a picture and its blur (gaussian, 2 px), 0 to 255, in the area of the base sampler ("rest") and in each region, 48 px away from a border between areas
and 16 px away from the edge of the picture, and in the "border", 16 px on both sides of the edges of the regions. sha256: of the pixels (RGB, 8 bit, row by row).
seen: what was counted by eye, from seen.json. It is filed under the sha256 of the pixels, so a picture that changes loses it."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import graphs

BORDER, EDGE, BAND = 48, 16, 16


def rectangles(scene):
    """The regions of a scene: name -> x, y, width, height."""
    return {region: rect for region, rect, _ in scene["regions"]}


def off_the_edges(shape, rect, by):
    """The inside of a region, <by> px away from its edges. A side on the edge of the picture is no edge of the region."""
    (h, w), (x, y, a, b), inside = shape, rect, np.zeros(shape, bool)
    inside[0 if y == 0 else y + by:h if y + b == h else y + b - by, 0 if x == 0 else x + by:w if x + a == w else x + a - by] = True
    return inside


def areas(scene):
    (w, h), masks = scene["size"], {}
    frame, rest, border = np.zeros((h, w), bool), np.ones((h, w), bool), np.zeros((h, w), bool)
    frame[EDGE:h - EDGE, EDGE:w - EDGE] = True
    for region, (x, y, a, b) in rectangles(scene).items():
        rest[max(0, y - BORDER):y + b + BORDER, max(0, x - BORDER):x + a + BORDER] = False
        near = np.zeros((h, w), bool)
        near[max(0, y - BAND):y + b + BAND, max(0, x - BAND):x + a + BAND] = True
        border |= near & ~off_the_edges((h, w), (x, y, a, b), BAND)
        masks[region] = off_the_edges((h, w), (x, y, a, b), BORDER) & frame
    return {"rest": rest & frame, **{region: mask for region, mask in masks.items() if mask.any()}, "border": border & frame}


def sha256(file):
    return hashlib.sha256(np.asarray(Image.open(file).convert("RGB")).tobytes()).hexdigest()


def measure(file, masks):
    picture = Image.open(file).convert("RGB")
    rough = np.abs(np.asarray(picture, float) - np.asarray(picture.filter(ImageFilter.GaussianBlur(2)), float)).mean(-1)
    return {"sha256": sha256(file), "roughness": {area: round(float(rough[mask].mean()), 2) for area, mask in masks.items()}}


if __name__ == "__main__":
    run, results, lines = Path(sys.argv[1]), {}, []
    seen, code = json.loads((Path(__file__).resolve().parent / "seen.json").read_text()), json.loads((run / "code.json").read_text())
    lines += [f"9.7 = commit {code['base']['commit'][:8]} (Main). this PR = commit {code['change']['commit'][:8]}.", *([code["pictures"]] if "pictures" in code else [])]
    for side, name in (("base", "9.7"), ("change", "this PR")):
        system = json.loads((run / side / "system.json").read_text())
        s = system["system"]
        lines.append(f"{name}: ComfyUI {s['comfyui_version']}, Python {s['python_version'].split()[0]}, PyTorch {s['pytorch_version']}, {system['devices'][0]['name'].split(' : ')[0]}")
    lines += ["", "1. Roughness", "The mean absolute difference between a picture and its blur (gaussian, 2 px), 0 to 255, the mean over the seeds. Noise raises it and a blur lowers it, but so does the content: read it beside the picture.",
              "rest: the area of the base sampler. border: 16 px on both sides of the edges of the regions. The others are 48 px away from an edge.", f"{'':44} {'area':>11} {'9.7':>7} {'this PR':>8} {'this PR / 9.7, mean (lowest, highest)':>40}"]
    counts = {}
    for name, scene in graphs.SCENES.items():
        masks = areas(scene)
        for label in scene["variants"]:
            rows = [{side: measure(run / side / name / f"{label}-seed{seed}.png", masks) for side in ("base", "change")} for seed in scene["seeds"]]
            for seed, row in zip(scene["seeds"], rows):
                for side, r in row.items():
                    if (key := r["sha256"][:16]) in seen["pictures"]:
                        r["seen"] = seen["pictures"][key]
                        for what, value in r["seen"].items():
                            counts.setdefault((f"{name}/{label}", what), {}).setdefault(side, []).append(value)
                results[f"{name}/{label}-seed{seed}"] = row
            for i, area in enumerate(masks):
                old, new = ([row[side]["roughness"][area] for row in rows] for side in ("base", "change"))
                ratio = [b / max(a, 0.01) for a, b in zip(old, new)]
                lines.append(f"{(f'{name}/{label}, {len(rows)} seeds' if i == 0 else ''):44} {area:>11} {np.mean(old):7.2f} " + f"{np.mean(new):8.2f} {np.mean(ratio):24.2f} ({min(ratio):.2f}, {max(ratio):.2f})")
    lines += ["", "2. Counted by eye", *seen["how"], f"{'':44} {'':>32} {'9.7':>7} {'this PR':>8}"]
    for (where, what), sides in counts.items():
        lines.append(f"{where:44} {what:>32} " + " ".join(f"{(f'{sum(sides[s])} of {len(sides[s])}' if s in sides else '-'):>{w}}" for s, w in (("base", 7), ("change", 8))))
    levels = {side: json.loads((run / side / "levels.json").read_text()) for side in ("base", "change")}
    band = {side: float(next(line for line in (run / side / "band.txt").read_text().splitlines() if line.startswith("LEVELS")).split()[1]) for side in ("base", "change")}
    lines += ["", "3. What the model of the base sampler is given, as a multiple of the noise that it is told (exact denoiser, CPU, levels.py; 1.00 is right; the highest value over 20 steps)", f"{'':110} {'9.7':>7} {'this PR':>8}"]
    for title, rows in levels["base"].items():
        lines += [title] + [f"  {row:108} " + " ".join(f"{levels[s][title][row]:7.2f}" for s in ("base", "change")) for row in rows]
    lines += ["at the edge of a region, in the band that overlap_factor 10 adds, as beside the sofa (band_levels.py)", f"  {'RegionalSampler, a region at 4.5':108} {band['base']:7.2f} {band['change']:7.2f}"]
    lines += ["", "4. tests/test_node_inputs.py on the CPU (tests/)"]
    lines += [f"{words}: {(run / 'tests' / file).read_text().splitlines()[-1]}" for words, file in (("the file of 9.7 on 9.7", "own-tests-on-main.txt"), ("the file of this PR on the modules of 9.7", "new-tests-on-main.txt"), ("the file of this PR on this PR", "new-tests-on-pr.txt"))]
    (run / "results.json").write_text(json.dumps({"pictures": results, "levels": levels, "edge of a region at 4.5": band}, indent=1) + "\n")
    (run / "results.txt").write_text("\n".join(lines) + "\n")
    print((run / "results.txt").read_text())
