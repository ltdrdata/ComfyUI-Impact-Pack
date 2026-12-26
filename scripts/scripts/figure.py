"""figure.py <run dir>: the sheets of the pull request, drawn from the pictures as the server saved them. Outlines and captions lie on copies, no pixel of a result is changed.
White corners are the regions. In a sheet with one seed the numbered boxes are cut out below: red is a fault, green is right, on that code. The words of a sheet are in sheets.py."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import graphs
import sheets
from measure import rectangles

run = Path(sys.argv[1])
pictures = json.loads((run / "results.json").read_text())["pictures"]
code = json.loads((run / "code.json").read_text())
BIG, BOLD, TEXT = (ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc", s, index=1) for w, s in (("Bold", 26), ("Bold", 21), ("Medium", 18)))
BG, LIGHT, MUTED, RED, GREEN = (24, 26, 32), (236, 238, 242), (178, 184, 196), (255, 84, 72), (64, 214, 112)
GAP = 18
LABEL = {"before": ("9.6.1", LIGHT), "base": ("RED   base, 9.7", RED), "change": ("GREEN   change", GREEN)}


def label(side, plain):
    name, colour = LABEL[side]
    name = f"{name}   {code[side]['commit'][:8]}"
    return (name.replace("RED   ", "").replace("GREEN   ", ""), LIGHT) if plain else (name, colour)


def lines_of(draw, text, font, width):
    """The text broken into lines that fit the width."""
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if draw.textlength(longer, font=font) > width and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines


def write(draw, at, text, font, fill, width):
    for i, line in enumerate(lines_of(draw, text, font, width)):
        draw.text((at[0], at[1] + i * (font.size + 6)), line, font=font, fill=fill)


def outlined(picture, scale, scene, name, boxes=()):
    copy = picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(copy)
    for x, y, w, h in rectangles(scene, name).values():  # a region: the corners alone, so that its border can be seen
        left, top, right, bottom = (min(max(round(v * scale), 2), limit - 3) for v, limit in ((x, copy.width), (y, copy.height), (x + w, copy.width), (y + h, copy.height)))
        arm = max(8, min(right - left, bottom - top) // 7)
        for cx, dx in ((left, 1), (right, -1)):
            for cy, dy in ((top, 1), (bottom, -1)):
                for fill, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                    draw.line([(cx + dx * arm, cy), (cx, cy), (cx, cy + dy * arm)], fill=fill, width=thick)
    for number, (x, y, w, h), colour in boxes:
        box = [round(v * scale) for v in (x, y, x + w, y + h)]
        draw.rectangle([box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1], outline=(0, 0, 0), width=6)
        draw.rectangle(box, outline=colour, width=4)
        draw.rectangle([box[0], box[1], box[0] + 26, box[1] + 28], fill=colour)
        draw.text((box[0] + 13, box[1] + 13), str(number), font=BOLD, fill=(0, 0, 0), anchor="mm")
    return copy


def opened(side, name, variant, seed):
    return Image.open(run / side / name / f"{variant}-seed{seed}.png").convert("RGB")


def one_seed(file, sheet):
    """One seed on two or three codes, side by side, and the boxes at a larger scale below."""
    name, variant, seed, sides, boxes = (sheet[k] for k in ("scene", "variant", "seed", "sides", "boxes"))
    scene, w = graphs.SCENES[name], sheet["width"]
    scale = w / scene["size"][0]
    h = round(scene["size"][1] * scale)
    cw = (w - GAP * (len(boxes) - 1)) // len(boxes)
    ch = round(cw * boxes[0][3] / boxes[0][2])
    total = len(sides) * (w + GAP) + GAP
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    under = len(lines_of(draw, sheet["under"], TEXT, total - 2 * GAP))
    notes = max(len(lines_of(draw, text, TEXT, cw)) for side in sides for _, text in sheet["notes"][side])
    top = 58 + under * 24 + 44
    canvas = Image.new("RGB", (total, top + h + GAP + ch + 12 + notes * 24 + 10), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((GAP, 10), sheet["title"], font=BIG, fill=LIGHT)
    write(draw, (GAP, 50), sheet["under"], TEXT, MUTED, total - 2 * GAP)
    for column, side in enumerate(sides):
        x0, picture = GAP + column * (w + GAP), opened(side, name, variant, seed)
        text, colour = label(side, False)
        draw.text((x0, top - 36), text, font=BOLD, fill=colour)
        colours = [GREEN if good else RED for good, _ in sheet["notes"][side]]
        canvas.paste(outlined(picture, scale, scene, name, [(i + 1, box, c) for i, (box, c) in enumerate(zip(boxes, colours))]), (x0, top))
        for i, ((x, y, a, b), c, (_, note)) in enumerate(zip(boxes, colours, sheet["notes"][side])):
            cx, cy = x0 + i * (cw + GAP), top + h + GAP
            canvas.paste(picture.crop((x, y, x + a, y + b)).resize((cw, ch), Image.LANCZOS), (cx, cy))
            draw.rectangle([cx, cy, cx + cw - 1, cy + ch - 1], outline=c, width=4)
            write(draw, (cx, cy + ch + 8), f"{i + 1}  {note}", TEXT, c, cw)
    canvas.save(run / f"{file}.png", optimize=True)
    print(file, canvas.size)


def table(file, sheet):
    """A picture for each column (code and variant) and row (seed, or variant and seed), with what was counted by eye."""
    w = sheet["width"]
    rows, columns = sheet["rows"], sheet["columns"]
    scenes = [graphs.SCENES[name] for name, *_ in rows]
    heights = [round(s["size"][1] * w / s["size"][0]) for s in scenes]
    total = len(columns) * (w + GAP) + GAP
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    under = len(lines_of(draw, sheet["under"], TEXT, total - 2 * GAP))
    top = 58 + under * 24 + 66
    foot = 24 * sheet.get("note_lines", 1) + 16
    canvas = Image.new("RGB", (total, top + sum(h + foot for h in heights)), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((GAP, 10), sheet["title"], font=BIG, fill=LIGHT)
    write(draw, (GAP, 50), sheet["under"], TEXT, MUTED, total - 2 * GAP)
    for column, (side, variant, caption) in enumerate(columns):
        x0, y0 = GAP + column * (w + GAP), top
        text, colour = label(side, sheet.get("plain", False) or caption.startswith("reference"))
        draw.text((x0, top - 62), text, font=BOLD, fill=colour)
        draw.text((x0, top - 34), caption, font=TEXT, fill=LIGHT)
        for (name, row_variant, seed), scene, h in zip(rows, scenes, heights):
            key = f"{name}/{variant or row_variant}-seed{seed}"
            if side in graphs.SCENES[name]["variants"][variant or row_variant]["sides"]:
                canvas.paste(outlined(opened(side, name, variant or row_variant, seed), w / scene["size"][0], scene, name), (x0, y0))
                note = f"seed {seed}" + (f", {sheet['names'][row_variant]}" if "names" in sheet else "")
                for what, value in pictures[key][side].get("seen", {}).items():
                    good = value == sheet.get("wanted", {}).get(what, True)
                    note += f", {what}: {'yes' if value is True else 'no' if value is False else value}"
                    if what in sheet.get("wanted", {}) and not good:
                        draw.rectangle([x0, y0, x0 + w - 1, y0 + h - 1], outline=RED, width=4)
                write(draw, (x0, y0 + h + 6), note, TEXT, MUTED, w)
            y0 += h + foot
    canvas.save(run / f"{file}.png", optimize=True)
    print(file, canvas.size)


for file, sheet in sheets.SHEETS.items():
    (one_seed if "boxes" in sheet else table)(file, sheet)
