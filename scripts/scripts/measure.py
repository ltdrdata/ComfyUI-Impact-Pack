"""measure.py <run dir>: results.json and results.txt from the pictures in <run dir>/base, change and before (9.6.1, one scene) and from the CPU outputs in <run dir>/tests.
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


def off_the_edges(shape, rect, by):
    """The inside of a region, <by> px away from its edges. A side on the edge of the picture is no edge of the region."""
    (h, w), (x, y, a, b), inside = shape, rect, np.zeros(shape, bool)
    inside[0 if y == 0 else y + by:h if y + b == h else y + b - by, 0 if x == 0 else x + by:w if x + a == w else x + a - by] = True
    return inside


def areas(scene, name):
    (w, h), masks = scene["size"], {}
    frame, rest, border = np.zeros((h, w), bool), np.ones((h, w), bool), np.zeros((h, w), bool)
    frame[EDGE:h - EDGE, EDGE:w - EDGE] = True
    for region, (x, y, a, b) in rectangles(scene, name).items():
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


def band_table(file):
    """The lines of band_levels.py for the base sampler: what was run -> its first eight steps."""
    lines = [line[7:] for line in file.read_text().splitlines() if line.startswith("LEVELS") and "band: base" in line and "region 1.0" not in line]
    return {line.split(", band:")[0]: [float(v) for v in line.split("band: base")[1].split("highest")[0].split()] for line in lines}


if __name__ == "__main__":
    run, results, lines = Path(sys.argv[1]), {}, []
    seen, code = json.loads((Path(__file__).resolve().parent / "seen.json").read_text()), json.loads((run / "code.json").read_text())
    lines += [f"9.7 = commit {code['base']['commit'][:8]} (Main). this PR = commit {code['change']['commit'][:8]}. 9.6.1 = commit {code['before']['commit'][:8]}, in the scene with one person alone.", *([code["pictures"]] if "pictures" in code else [])]
    for side, name in (("before", "9.6.1"), ("base", "9.7"), ("change", "this PR")):
        system = json.loads((run / side / "system.json").read_text())
        s = system["system"]
        lines.append(f"{name}: ComfyUI {s['comfyui_version']}, Python {s['python_version'].split()[0]}, PyTorch {s['pytorch_version']}, {system['devices'][0]['name'].split(' : ')[0]}")
    lines += ["", "1. Roughness", "The mean absolute difference between a picture and its blur (gaussian, 2 px), 0 to 255, the mean over the seeds. Noise raises it and a blur lowers it, but so does the content: read it beside the row with every factor at 1.0.",
              "rest: the area of the base sampler. border: 16 px on both sides of the edges of the regions. The others are 48 px away from an edge.", f"{'':44} {'area':>11} {'9.7':>7} {'this PR':>8} {'this PR / 9.7, mean (lowest, highest)':>40}"]
    ones, counts = [], {}
    for name, scene in graphs.SCENES.items():
        masks = areas(scene, name)
        for label, variant in scene["variants"].items():
            rows = [{side: measure(run / side / name / f"{label}-seed{seed}.png", masks) for side in variant["sides"]} for seed in scene["seeds"]]
            for seed, row in zip(scene["seeds"], rows):
                for side, r in row.items():
                    if (key := r["sha256"][:16]) in seen["pictures"]:
                        r["seen"] = seen["pictures"][key]
                        for what, value in r["seen"].items():
                            counts.setdefault((f"{name}/{label}", what), {}).setdefault(side, []).append(value)
                results[f"{name}/{label}-seed{seed}"] = row
            if "base" not in rows[0]:
                continue
            same = [row["base"]["sha256"] == row["change"]["sha256"] for row in rows]
            if set(variant["factors"]) == {1.0}:
                ones += same
            for i, area in enumerate(masks):
                old, new = ([row[side]["roughness"][area] for row in rows] for side in ("base", "change"))
                ratio = [b / max(a, 0.01) for a, b in zip(old, new)]
                lines.append(f"{(f'{name}/{label}, {len(rows)} seeds' if i == 0 else ''):44} {area:>11} {np.mean(old):7.2f} {np.mean(new):8.2f} " + (f"{'the same pixels':>40}" if all(same) else f"{np.mean(ratio):24.2f} ({min(ratio):.2f}, {max(ratio):.2f})"))
    lines += ["", "2. The same pixels on both codes", f"every sampler of the node names the same noise (every factor 1.0, one scheduler): {sum(ones)} of {len(ones)} pictures"]
    lines += ["", "3. Counted by eye", *seen["how"], f"{'':44} {'':>32} {'9.6.1':>7} {'9.7':>7} {'this PR':>8}"]
    for (where, what), sides in counts.items():
        lines.append(f"{where:44} {what:>32} " + " ".join(f"{(f'{sum(sides[s])} of {len(sides[s])}' if s in sides else '-'):>{w}}" for s, w in (("before", 7), ("base", 7), ("change", 8))))
    levels = {side: json.loads((run / side / "levels.json").read_text()) for side in ("base", "change")}
    lines += ["", "4. What a model is given, as a multiple of the noise that it is told (exact denoiser, CPU, levels.py; 1.00 is right; the highest value over the steps where nothing else is said)", f"{'':110} {'9.7':>7} {'this PR':>8}"]
    for title, rows in levels["base"].items():
        lines += [title] + [f"  {row:108} " + " ".join("      -" if levels[s][title][row] is None else f"{levels[s][title][row]:7.2f}" for s in ("base", "change")) for row in rows]
    band = {side: band_table(run / "tests" / f"band-on-{name}.txt") for side, name in (("base", "main"), ("change", "pr"))}
    lines += ["", "5. The band that overlap_factor adds around a region: what the model of the base sampler is given there, as a multiple of what it is told, step by step",
              "Exact denoiser, CPU, band_levels.py, karras, 20 steps, one region. RegionalSampler with base_only_steps 2: from step 4 on the region has sampled. RegionalSamplerAdvanced with add_noise: from step 2 on.", f"{'':75} the first eight steps"]
    for what in band["base"]:
        for side, name in (("base", "9.7"), ("change", "this PR")):
            lines.append(f"{(what if side == 'base' else ''):66} {name:8} " + " ".join(f"{v:.2f}" for v in band[side][what]))
    lines += ["", "6. tests/test_node_inputs.py on the CPU (tests/)"]
    lines += [f"{words}: {(run / 'tests' / file).read_text().splitlines()[-1]}" for words, file in (("the file of 9.7 on 9.7", "own-tests-on-main.txt"), ("the file of this PR on the modules of 9.7", "new-tests-on-main.txt"), ("the file of this PR on this PR", "new-tests-on-pr.txt"))]
    (run / "results.json").write_text(json.dumps({"pictures": results, "levels": levels, "band": band}, indent=1) + "\n")
    (run / "results.txt").write_text("\n".join(lines) + "\n")
    print((run / "results.txt").read_text())
