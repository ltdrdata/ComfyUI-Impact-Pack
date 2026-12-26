"""figure.py <run dir>: the sheets of the pull request, 9.7 beside it, drawn from the pictures as the server saved them. Outlines and captions lie on copies, no pixel of a result is changed.
White corners are the regions. Red is a fault, green is right, on that code. The words are in sheets.py."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import sheets
from graphs import SCENES
from measure import rectangles, sha256

run = Path(sys.argv[1])
CODE = json.loads((run / "code.json").read_text())
SEEN = json.loads((Path(__file__).resolve().parent / "seen.json").read_text())["pictures"]
BIG, BOLD, TEXT = (ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc", s, index=1) for w, s in (("Bold", 26), ("Bold", 21), ("Medium", 18)))
BG, LIGHT, MUTED, RED, GREEN, GOLD = (24, 26, 32), (236, 238, 242), (178, 184, 196), (255, 84, 72), (64, 214, 112), (255, 210, 60)
GAP = 18
PAIR = ("base", "change")
LABEL = {"before": (f"RED   9.6.1   {CODE['before']['commit'][:8]}", RED), "base": (f"RED   9.7   {CODE['base']['commit'][:8]}", RED), "change": (f"GREEN   this PR   {CODE['change']['commit'][:8]}", GREEN)}


def label(side, plain):
    name, colour = LABEL[side]
    return (name.replace("RED   ", "").replace("GREEN   ", ""), LIGHT) if plain else (name, colour)


def lines_of(text, font, width):
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if font.getlength(longer) > width and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines


def write(draw, at, text, font, fill, width):
    for i, line in enumerate(lines_of(text, font, width)):
        draw.text((at[0], at[1] + i * (font.size + 6)), line, font=font, fill=fill)


def picture_file(side, name, variant, seed):
    return run / side / name / f"{variant}-seed{seed}.png"


def opened(*picture):
    return Image.open(picture_file(*picture)).convert("RGB")


def outlined(picture, scale, name, boxes=()):
    scene, copy = SCENES[name], picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(copy)
    for x, y, w, h in rectangles(scene, name).values():  # the corners alone, so that the border can be seen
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
        draw.rectangle([box[0], box[1] - 28, box[0] + 26, box[1]] if box[1] > 40 else [box[0], box[1], box[0] + 26, box[1] + 28], fill=colour)
        draw.text((box[0] + 13, box[1] + (-15 if box[1] > 40 else 13)), str(number), font=BOLD, fill=(0, 0, 0), anchor="mm")
    return copy


def head(sheet, total, extra):
    under = lines_of(sheet["under"], TEXT, total - 2 * GAP)
    top = 58 + len(under) * 24 + extra
    return top


def start(sheet, size):
    canvas = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((GAP, 10), sheet["title"], font=BIG, fill=LIGHT)
    write(draw, (GAP, 50), sheet["under"], TEXT, MUTED, size[0] - 2 * GAP)
    return canvas, draw


def save(canvas, file):
    canvas.save(run / f"{file}.png", optimize=True)
    print(file, canvas.size)


def one_seed(file, sheet):
    """One seed on both codes, and the numbered boxes at a larger scale below."""
    name, w, boxes = sheet["scene"], sheet["width"], sheet["boxes"]
    size = SCENES[name]["size"]
    h, cw = round(size[1] * w / size[0]), (w - GAP * (len(boxes) - 1)) // len(boxes)
    ch = round(cw * boxes[0][3] / boxes[0][2])
    total = 2 * (w + GAP) + GAP
    top = head(sheet, total, 44)
    notes = max(len(lines_of(f"0  {text}", TEXT, cw)) for side in PAIR for _, text in sheet["notes"][side])
    canvas, draw = start(sheet, (total, top + h + GAP + ch + 12 + notes * 24 + 10))
    for column, side in enumerate(PAIR):
        x0, picture = GAP + column * (w + GAP), opened(side, name, sheet["variant"], sheet["seed"])
        text, colour = label(side, False)
        draw.text((x0, top - 36), text, font=BOLD, fill=colour)
        colours = [GREEN if good else RED for good, _ in sheet["notes"][side]]
        canvas.paste(outlined(picture, w / size[0], name, [(i + 1, box, c) for i, (box, c) in enumerate(zip(boxes, colours))]), (x0, top))
        for i, ((x, y, a, b), c, (_, note)) in enumerate(zip(boxes, colours, sheet["notes"][side])):
            cx, cy = x0 + i * (cw + GAP), top + h + GAP
            canvas.paste(picture.crop((x, y, x + a, y + b)).resize((cw, ch), Image.LANCZOS), (cx, cy))
            draw.rectangle([cx, cy, cx + cw - 1, cy + ch - 1], outline=c, width=4)
            write(draw, (cx, cy + ch + 8), f"{i + 1}  {note}", TEXT, c, cw)
    save(canvas, file)


def band(file, sheet):
    """One seed on both codes, and below, for each place at the edge of a region, both codes and the reference at one scale."""
    name, w = sheet["scene"], sheet["width"]
    size = SCENES[name]["size"]
    h, total = round(size[1] * w / size[0]), 2 * (w + GAP) + GAP
    cw = (total - 4 * GAP) // 3
    highs = [round(cw * box[3] / box[2]) for _, box, *_ in sheet["places"]]
    top = head(sheet, total, 44)
    canvas, draw = start(sheet, (total, top + h + 58 + sum(high + 66 for high in highs)))
    for column, side in enumerate(PAIR):
        x0 = GAP + column * (w + GAP)
        text, colour = label(side, False)
        draw.text((x0, top - 36), f"{text}   seed {sheet['seed']}", font=BOLD, fill=colour)
        canvas.paste(outlined(opened(side, name, sheet["variant"], sheet["seed"]), w / size[0], name, [(i + 1, box, colour) for i, (seed, box, *_) in enumerate(sheet["places"]) if seed == sheet["seed"]]), (x0, top))
    y0 = top + h + 50
    for i, (text, colour) in enumerate((label("base", False), label("change", False), (sheet["reference_words"], LIGHT))):
        draw.text((GAP + i * (cw + GAP), y0 - 34), text, font=BOLD, fill=colour)
    for number, ((seed, (x, y, a, b), what, base_note, change_note), high) in enumerate(zip(sheet["places"], highs), 1):
        for i, (side, variant, note, colour) in enumerate((("base", sheet["variant"], base_note, RED), ("change", sheet["variant"], change_note, GREEN), ("change", sheet["reference"], f"{number}  {what}, seed {seed}", MUTED))):
            x0 = GAP + i * (cw + GAP)
            canvas.paste(opened(side, name, variant, seed).crop((x, y, x + a, y + b)).resize((cw, high), Image.LANCZOS), (x0, y0))
            for p, q, r, s in rectangles(SCENES[name], name).values():
                for line in {p, p + r}:
                    if x < line < x + a and q < y + b and y < q + s:
                        at = x0 + round((line - x) * cw / a)
                        draw.line([(at, y0 + high), (at, y0 + high + 8)], fill=GOLD, width=3)
                for line in {q, q + s}:
                    if y < line < y + b and p < x + a and x < p + r:
                        at = y0 + round((line - y) * cw / a)
                        draw.line([(x0 - 9, at), (x0, at)], fill=GOLD, width=3)
            write(draw, (x0, y0 + high + 9), note if i == 2 else f"{number}  {note}", TEXT, colour, cw)
        y0 += high + 66
    save(canvas, file)


def table(file, sheet):
    """A picture for each column (code and variant) and row (variant and seed), with what was counted by eye."""
    w, rows, columns = sheet["width"], sheet["rows"], sheet["columns"]
    heights = [round(SCENES[name]["size"][1] * w / SCENES[name]["size"][0]) for name, *_ in rows]
    total, foot = len(columns) * (w + GAP) + GAP, 24 * sheet.get("note_lines", 1) + 16
    top = head(sheet, total, 66)
    canvas, draw = start(sheet, (total, top + sum(h + foot for h in heights)))
    for column, (side, variant, caption) in enumerate(columns):
        x0, y0, reference = GAP + column * (w + GAP), top, caption.startswith("reference")
        text, colour = (sheet.get("reference_words", "both codes, the same pixels"), LIGHT) if reference else label(side, sheet.get("plain", False))
        draw.text((x0, top - 62), text, font=BOLD, fill=colour)
        draw.text((x0, top - 34), caption, font=TEXT, fill=LIGHT)
        for (name, row_variant, seed), h in zip(rows, heights):
            v = variant or row_variant
            file_of = picture_file(side, name, v, seed)
            if reference:
                assert sha256(file_of) == sha256(picture_file("base", name, v, seed)), file_of
            canvas.paste(outlined(opened(side, name, v, seed), w / SCENES[name]["size"][0], name), (x0, y0))
            note = f"seed {seed}" + (f", {sheet['names'][row_variant]}" if "names" in sheet else "")
            for what, value in SEEN.get(sha256(file_of)[:16], {}).items():
                if what not in sheet.get("counted", ()):
                    continue
                note += f", {what}: {'yes' if value else 'no'}"
                if sheet.get("wanted", {}).get(what, value) != value:
                    draw.rectangle([x0, y0, x0 + w - 1, y0 + h - 1], outline=RED, width=4)
            write(draw, (x0, y0 + h + 6), note, TEXT, MUTED, w)
            y0 += h + foot
    save(canvas, file)


for file, sheet in sheets.SHEETS.items():
    (band if "places" in sheet else one_seed if "boxes" in sheet else table)(file, sheet)
