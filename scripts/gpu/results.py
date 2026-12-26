"""results.py <out dir>: gpu-results.txt and the three sheets, from the pictures of <out dir>/main and <out dir>/pr.
difference: of the decoded PNGs, 8 bit RGB. A pixel differs when one of its channels does; its difference is the largest of its three channels.
roughness: the mean absolute difference between a picture and its blur (gaussian, 2 px), 0 to 255, 48 px away from the border of the region and 16 px away from the edge of the picture.
seen.json holds what was seen in a picture, under the first 16 digits of the sha256 of its pixels, so a picture that changes loses it."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

import graphs

out = Path(sys.argv[1])
SEEN = json.loads((Path(__file__).resolve().parent / "seen.json").read_text())
CABIN, STREET, ONES = ("cabin", (2.0,)), ("street", (1.0, 2.0)), ("cabin", (1.0,))
SPLITS = [("one node : two nodes", "one-node", "two-nodes"), ("one node : three nodes", "one-node", "three-nodes"), ("RegionalSampler : KSamplerAdvanced + RegionalSamplerAdvanced", "regional-sampler", "base-then-regional")]
SCENES = [(CABIN, 1), (CABIN, 2), (STREET, 1)]


def file_of(side, scene, way, seed, suffix="png"):
    return out / side / f"{graphs.name_of(*scene, way, seed)}.{suffix}"


def picture(*which):
    return Image.open(file_of(*which)).convert("RGB")


def difference(one, other):
    d = np.asarray(ImageChops.difference(one, other)).max(-1)
    return int(d.max()), int((d > 0).sum()), float(d.mean())


def shown(d):
    return f"{d[0]:7} {d[1]:9,} {d[2]:7.2f}"


def areas(scene):
    (w, h), ((_, (x, y, a, b), _),) = graphs.SIZE, scene["regions"]
    frame, rest, region = np.zeros((h, w), bool), np.ones((h, w), bool), np.zeros((h, w), bool)
    frame[16:h - 16, 16:w - 16] = True
    rest[max(0, y - 48):y + b + 48, max(0, x - 48):x + a + 48] = False
    region[y + 48:h if y + b == h else y + b - 48, x + 48:w if x + a == w else x + a - 48] = True
    return region & frame, rest & frame


def roughness(image):
    rough = np.abs(np.asarray(image, float) - np.asarray(image.filter(ImageFilter.GaussianBlur(2)), float)).mean(-1)
    return [rough[mask].mean() for mask in areas(graphs.SCENES["cabin"])]


def same_latents(scene, a, b, seed):
    files = [file_of("pr", scene, way, seed, "latent") for way in (a, b)]
    # the file ends with the values of the tensor; its head holds the graph, which differs
    values = [f.read_bytes()[8 + int.from_bytes(f.read_bytes()[:8], "little"):] for f in files]
    return "identical" if values[0] == values[1] else "differ"


def seen(image, otherwise=""):
    return SEEN.get(hashlib.sha256(np.asarray(image).tobytes()).hexdigest()[:16], otherwise)


def label(scene, seed):
    return f"{scene[0]} {', '.join(map(str, scene[1]))}, seed {seed}"


def results():
    code = {side: (out / side / "code.txt").read_text().split() for side in ("main", "pr")}
    system = json.loads((out / "pr" / "system.json").read_text())
    lines = [f"Main     commit {code['main'][0]}", f"this PR  commit {code['pr'][0]}",
             "Model: an SDXL 1.0 checkpoint, a photo finetune with the VAE baked in, named example-sdxl-checkpoint.safetensors in the graphs.",
             f"{graphs.SAMPLER['sampler_name']}, {graphs.SAMPLER['scheduler']}, cfg {graphs.SAMPLER['cfg']}, {graphs.STEPS} steps, {graphs.SIZE[0]} x {graphs.SIZE[1]}, overlap_factor 10, restore_latent on. Every other setting is in scripts/gpu/graphs.py.",
             f"ComfyUI {system['system']['comfyui_version']}, PyTorch {system['system']['pytorch_version']}, {system['devices'][0]['name'].split(' : ')[0].split(' ', 1)[1]}.",
             "The numbers after a scene are the sigma_factor of its regions. The base sampler has 1.0.", "",
             "Difference: the PNGs are decoded to 8 bit RGB. A pixel differs when one of its channels does. The difference of a pixel is the largest of its channels, 0 to 255.",
             f"largest: over the picture. pixels: how many of the {graphs.SIZE[0] * graphs.SIZE[1]:,} differ. mean: over all pixels.",
             "Roughness: the mean absolute difference between the picture and its blur (gaussian, 2 px), 0 to 255, 48 px away from the border of the region. Noise raises it and a blur lowers it, but so does the content.", "",
             "1. One sampling against the same sampling cut into nodes, each code against itself",
             "two nodes: RegionalSamplerAdvanced 0 to 8, 8 to 25. three nodes: 0 to 8, 8 to 16, 16 to 25.",
             "RegionalSampler has base_only_steps 3. Beside it: KSamplerAdvanced 0 to 3 with the settings of the base sampler, then RegionalSamplerAdvanced 3 to 25.",
             f"{'':30} {'Main':>25}   {'this PR':>25}   this PR,", f"{'':30}" + f" {'largest':>7} {'pixels':>9} {'mean':>7}  " * 2 + " final latents"]
    for title, a, b in SPLITS:
        lines.append(title)
        for scene, seed in SCENES if a == "one-node" else SCENES[:2]:
            numbers = [shown(difference(picture(side, scene, a, seed), picture(side, scene, b, seed))) for side in ("main", "pr")]
            lines.append(f"  {label(scene, seed):28} {numbers[0]}   {numbers[1]}   {same_latents(scene, a, b, seed)}")
    lines += ["", "2. Main against this PR, one node", "RegionalSampler with a region at 2.0 draws another picture on this PR: the noise that is added to the region after base_only_steps has another seed.",
              f"{'':30} {'largest':>7} {'pixels':>9} {'mean':>7}   seen on this PR"]
    for title, way, scenes in (("RegionalSamplerAdvanced, 0 to 25", "one-node", SCENES), ("RegionalSampler, base_only_steps 3", "regional-sampler", [*SCENES[:2], (ONES, 1)])):
        lines += [title] + [f"  {label(scene, seed):28} {shown(difference(picture('main', scene, way, seed), picture('pr', scene, way, seed)))}   {seen(picture('pr', scene, way, seed))}".rstrip() for scene, seed in scenes]
    lines += ["", "3. Handed over with leftover noise: RegionalSamplerAdvanced 0 to 10, then KSamplerAdvanced 10 to 25 with the settings of the base sampler",
              "Roughness, beside RegionalSamplerAdvanced 0 to 25 on the same code (one node). Seen: one reader, who knew the code.",
              f"{'':39} {'in the region':>21}   {'in the rest':>21}", f"{'':39}" + f" {'one node':>9} {'handed over':>11}  " * 2 + " seen"]
    for scene, seed in SCENES[:2]:
        for side, name in (("main", "Main"), ("pr", "this PR")):
            one, handed = picture(side, scene, "one-node", seed), picture(side, scene, "handover", seed)
            (a, c), (b, d) = roughness(one), roughness(handed)
            lines.append(f"  {label(scene, seed):28} {name:8} {a:9.2f} {b:11.2f}   {c:9.2f} {d:11.2f}   {seen(handed, 'not looked at')}")
    (out / "gpu-results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def sheet(name, title, under, columns, rows, width):
    """rows: (label, [(picture, the line under it)])"""
    gap, left, top, height = 10, 150, 104, round(width * graphs.SIZE[1] / graphs.SIZE[0])
    below = 26 if any(line for _, cells in rows for _, line in cells) else 0
    image = Image.new("RGB", (left + len(columns) * (width + gap), top + len(rows) * (height + below + gap)), "white")
    draw = ImageDraw.Draw(image)
    draw.text((10, 8), title, "black", font(21))
    draw.text((10, 42), under, "#333333", font(15))
    assert max(draw.textlength(title, font(21)), draw.textlength(under, font(15))) < image.width - 20
    for i, column in enumerate(columns):
        draw.text((left + i * (width + gap), 74), column, "black", font(19))
    for j, (words, cells) in enumerate(rows):
        y = top + j * (height + below + gap)
        draw.multiline_text((10, y + 6), words, "black", font(16))
        for i, (cell, line) in enumerate(cells):
            cell, corners = cell.copy(), None
            corners = ImageDraw.Draw(cell)
            for _, (x, t, a, b), _ in graphs.SCENES["cabin"]["regions"]:
                for cx, sx in ((x, 1), (x + a - 1, -1)):
                    for cy, sy in ((t, 1), (t + b - 1, -1)):
                        corners.line([(cx + sx * 40, cy), (cx, cy), (cx, cy + sy * 40)], fill="white", width=5)
            image.paste(cell.resize((width, height), Image.LANCZOS), (left + i * (width + gap), y))
            draw.text((left + i * (width + gap), y + height + 4), line, "#333333", font(15))
    image.save(out / f"{name}.png")


def sheets():
    commits = [(out / side / "code.txt").read_text()[:8] for side in ("main", "pr")]
    codes = f"Main: commit {commits[0]}. this PR: commit {commits[1]}."
    sheet("1-handover", "RegionalSamplerAdvanced for steps 0 to 10, then a plain KSamplerAdvanced for steps 10 to 25",
          f"The region has sigma_factor 2.0. White corners: the region. The last column is for comparison: RegionalSamplerAdvanced alone, steps 0 to 25. {codes}",
          ("Main, handed over", "this PR, handed over", "this PR, one node"),
          [(f"seed {seed}", [(picture("main", CABIN, "handover", seed), ""), (picture("pr", CABIN, "handover", seed), ""), (picture("pr", CABIN, "one-node", seed), "")]) for seed in (1, 2)], 600)
    for name, title, extra, a, b, words_a, words_b, factor in (
            ("2-split", "RegionalSamplerAdvanced in one node, and the same steps cut into three nodes", "", "one-node", "three-nodes", "one node\n0 to 25", "three nodes\n0 to 8\n8 to 16\n16 to 25", 8),
            ("3-base-then-regional", "RegionalSampler, and the same sampling as KSamplerAdvanced + RegionalSamplerAdvanced", "base_only_steps 3. ", "regional-sampler", "base-then-regional",
             "one node\nRegional\nSampler", "two nodes\nKSampler\nAdvanced\n0 to 3, then\nRegional\nSampler\nAdvanced\n3 to 25", 2)):
        pairs = [(picture(side, CABIN, a, 1), picture(side, CABIN, b, 1)) for side in ("main", "pr")]
        cells = []
        for pair in pairs:
            largest, pixels, _ = difference(*pair)
            cells.append((ImageChops.difference(*pair).point(lambda v: min(255, v * factor)), f"largest difference {largest} of 255, {pixels:,} of {graphs.SIZE[0] * graphs.SIZE[1]:,} pixels differ"))
        sheet(name, title, f"The region has sigma_factor 2.0, seed 1, {graphs.STEPS} steps. {extra}White corners: the region. Black: no difference. {codes}", ("Main", "this PR"),
              [(words_a, [(p[0], "") for p in pairs]), (words_b, [(p[1], "") for p in pairs]), (f"absolute\ndifference\nx {factor}", cells)], 700)


results()
sheets()
