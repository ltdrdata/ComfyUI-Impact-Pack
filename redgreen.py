"""Puts what measure.py measured on Main (red) and on the branch (green) side by side.

usage: python redgreen.py <folder of Main> <folder of the branch> <output folder>
"""
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

main, branch, out = (Path(p) for p in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
font = ImageFont.load_default(size=15)
small = ImageFont.load_default(size=13)
RED, GREEN, PAD, HEAD = (176, 46, 38), (30, 122, 68), 12, 30


def measured(folder):
    cases = {}
    for file in sorted(folder.glob("measured*.txt"), key=lambda f: f.stat().st_mtime):
        title = None
        for line in file.read_text().splitlines():
            if line.startswith("    "):
                cases[title] = re.sub(r"\\x1b\[[0-9;]*m", "", line.strip())
            elif line.strip():
                title = line.strip()
    return cases


def note(text, size):
    picture = Image.new("RGB", size, (45, 45, 45))
    ImageDraw.Draw(picture).multiline_text((8, 8), "\n".join(textwrap.wrap(text, max(14, (size[0] - 16) // 8))), font=small, fill=(255, 205, 150))
    return picture


def sheet(name, title, left_text, right_text, scale=1):
    left_file, right_file = main / name, branch / name
    pictures = [Image.open(f).convert("RGB") if f.exists() else None for f in (left_file, right_file)]
    size = next(p.size for p in pictures if p is not None)
    left, right = (p if p is not None else note(t, size) for p, t in zip(pictures, (left_text, right_text)))
    if scale != 1:
        left, right = (p.resize((p.width * scale, p.height * scale), Image.NEAREST) for p in (left, right))
    width = left.width + right.width + 3 * PAD
    canvas = Image.new("RGB", (max(width, 560), max(left.height, right.height) + 2 * HEAD + PAD), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((PAD, 6), title, font=font, fill=(255, 255, 255))
    for x, panel, color, label in ((PAD, left, RED, "RED: Main"), (left.width + 2 * PAD, right, GREEN, "GREEN: this branch")):
        draw.rectangle([x, HEAD, x + panel.width - 1, 2 * HEAD - 5], fill=color)
        draw.text((x + 6, HEAD + 3), label, font=small, fill=(255, 255, 255))
        canvas.paste(panel, (x, 2 * HEAD))
    canvas.save(out / name.replace(".png", "-red-green.png"))


on_main, on_branch = measured(main), measured(branch)
text = ""
for title in on_branch:
    red, green = on_main.get(title, "not measured"), on_branch[title]
    text += f"{title}\n    RED   (Main):   {red}\n    GREEN (branch): {green}\n    {'the same on both' if red == green else 'differs'}\n\n"
(out / "red-green.txt").write_text(text)


def of(key):
    title = next(t for t in on_branch if t.startswith(key))
    return title, on_main.get(title, ""), on_branch[title]


for name, key, scale in (("a1-video-detailer-without-a-model.png", "A-1", 1), ("a2-preview-of-segs-with-an-ipadapter.png", "A-2", 2), ("a7-segs-on-a-stretched-picture.png", "A-7", 1),
                         ("b1-first-frame-pivot-segs.png", "B-1 Simple", 1), ("b2-combine-neighboring-frames.png", "B-2", 2), ("b3-sam-outter.png", "B-3", 1),
                         ("b4-regional-512x768.png", "B-4", 1), ("b4-regional-512x512.png", "B-4", 1), ("b5-dilate-mask-batch.png", "B-5", 1)):
    if (branch / name).exists() or (main / name).exists():
        title, red, green = of(key)
        sheet(name, title[:90], red, green, scale)
for name in ("a7-segs-on-a-stretched-picture.png", "b4-regional-512x768.png", "b4-regional-512x512.png"):
    if (main / name).exists() and (branch / name).exists():
        a, b = (np.asarray(Image.open(f / name).convert("RGB"), dtype=np.float32) for f in (main, branch))
        difference = np.abs(a - b)
        if name.startswith("b4"):
            Image.fromarray(np.clip(difference * 4, 0, 255).astype(np.uint8)).save(out / name.replace(".png", "-difference-x4.png"))
        with open(out / "red-green.txt", "a") as file:
            file.write(f"{name}: mean absolute difference between Main and the branch {difference.mean():.3f} of 255, {100 * (difference.max(2) > 8).mean():.1f}% of the pixels differ by more than 8\n")
