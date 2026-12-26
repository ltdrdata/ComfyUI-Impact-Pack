"""sheets.py: what each sheet of figure.py shows, and its words. A sheet with boxes has one seed; the others are tables.
notes: for each code and box, whether it is right there, and what is seen. columns: code, variant (None: the one of the row), caption. rows: scene, variant (None: the one of the column), seed."""
RED_GREEN = ("base", "change")
ALL = ("before", "base", "change")
REST = "White corners: the regions. The rest is the area of the base sampler, sigma_factor 1.0."

SHEETS = {
    "1-cabin": dict(
        title="RegionalSampler, text to image: a cabin with sigma_factor 2.0 on a lake", under=f"One region, seed 1, the same graph on both codes. {REST}",
        scene="cabin", variant="2.0", seed=1, sides=RED_GREEN, width=800, boxes=[(130, 540, 300, 215), (800, 300, 300, 215)],
        notes={"base": [(False, "the lake of the base sampler is a pattern of shards"), (True, "the region is a picture")],
               "change": [(True, "the lake is a picture"), (True, "the region is still one")]}),
    "2-figure": dict(
        title="RegionalSampler: one person from two setups, head 1.5 and clothes 2.0",
        under=f"The head has its own prompt, euler and cfg 5. The clothes have theirs, dpmpp_2m and cfg 7. Seed 2, the same graph on every code. {REST}",
        scene="figure", variant="1.5-2.0", seed=2, sides=ALL, width=560, boxes=[(640, 880, 192, 230), (300, 60, 192, 230), (240, 740, 192, 230)],
        notes={"before": [(True, "the courtyard is a picture"), (False, "the head is flat"), (False, "the coat has no embroidery")],
               "base": [(False, "the courtyard breaks into shards"), (True, "the head is a picture"), (True, "so are the clothes")],
               "change": [(True, "the courtyard is a picture"), (True, "so is the head"), (True, "and so are the clothes")]}),
    "2-figure-seeds": dict(
        title="One person from two setups: every seed", under="At 1.0 and 1.0 the three codes make the same pixels. White corners: the head and the clothes, each with its own prompt, sampler and cfg.",
        width=290, columns=[("change", "1.0-1.0", "reference, both at 1.0"), ("before", "1.5-2.0", "head 1.5, clothes 2.0"), ("base", "1.5-2.0", "head 1.5, clothes 2.0"), ("change", "1.5-2.0", "head 1.5, clothes 2.0")],
        rows=[("figure", None, s) for s in (1, 2, 3)]),
    "1-cabin-seeds": dict(
        title="RegionalSampler, a cabin with sigma_factor 2.0: every seed", under=f"9.6.1 draws the region flat, which #1386 set out to fix. 9.7 keeps the region and breaks the rest. At 1.0 the base and the change make the same pixels. {REST}",
        width=370, columns=[("change", "1.0", "reference, 1.0"), ("before", "2.0", "2.0"), ("base", "2.0", "2.0"), ("change", "2.0", "2.0")], rows=[("cabin", None, s) for s in (1, 2, 3)]),
    "3-ways": dict(
        title="The other ways to the same fault, sigma_factor 2.0",
        under="Upper three rows: RegionalSamplerAdvanced with add_noise, broken since 9.7. Lower three: RegionalSampler with base_only_steps 0, broken in 9.6.1 already. The lake and the cabin of the first sheet. White corners: the region.",
        width=340, columns=[("before", None, "2.0"), ("base", None, "2.0"), ("change", None, "2.0")],
        rows=[("ways", v, s) for v in ("advanced-2.0", "base-only-0-2.0") for s in (1, 2, 3)], names={"advanced-2.0": "RegionalSamplerAdvanced", "base-only-0-2.0": "base_only_steps 0"}),
    "4-street": dict(
        title="RegionalSampler: a telephone box at 1.0 beside a taxi at 2.0", under=f"Two regions, each with its own prompt, seed 3, the same graph on every code. {REST}",
        scene="street", variant="1.0-2.0", seed=3, sides=ALL, width=640, boxes=[(30, 200, 240, 200), (380, 160, 240, 200), (700, 330, 240, 200)],
        notes={"before": [(True, "the wall is a picture"), (True, "so is the box, at 1.0"), (False, "the taxi, at 2.0, is not drawn")],
               "base": [(False, "the wall is a pattern"), (False, "the box, at 1.0, is made of shards"), (True, "the taxi, at 2.0, is a picture")],
               "change": [(True, "the wall is a picture"), (True, "so is the box, at 1.0"), (True, "and the taxi, at 2.0")]}),
    "4-street-seeds": dict(
        title="A telephone box at 1.0 beside a taxi at 2.0: six seeds", under="White corners: the two regions. The rest is the area of the base sampler, 1.0. At 1.0 and 1.0 the base and the change make the same pixels. A red frame: the box or the taxi is not a clean picture, by eye.",
        width=320, wanted={"box": True, "taxi": True},
        columns=[("change", "1.0-1.0", "reference, both at 1.0"), ("before", "1.0-2.0", "box 1.0, taxi 2.0"), ("base", "1.0-2.0", "box 1.0, taxi 2.0"), ("change", "1.0-2.0", "box 1.0, taxi 2.0")], rows=[("street", None, s) for s in (1, 2, 3, 4, 5, 6)]),
    "4-car-seeds": dict(
        title="SD 1.5: a car at 1.0 beside a horse at 2.0, six seeds", under="White corners: the car in the middle, the horse on the right. The rest is an apple on a table, by the base sampler. A red frame: the car is not drawn, by eye.",
        width=370, wanted={"car": True}, columns=[(side, "1.0-2.0", "car 1.0, horse 2.0") for side in ALL], rows=[("car", None, s) for s in (1, 2, 3, 4, 5, 6)]),
    "5-issue77": dict(
        title="The graph of Inspire Pack issue 77: sigma_factor 8, 6 and 8, denoise 0.70",
        under="Three regions, the settings of the report with other prompts and another model, seed 1. White corners: the regions. The change brings back the area of the base sampler. Inside of the regions both codes leave flat areas: such a factor names more noise than the model was trained with.",
        scene="issue77", variant="8-6-8", seed=1, sides=RED_GREEN, width=760, boxes=[(820, 30, 220, 160), (800, 420, 220, 160), (800, 720, 220, 160)],
        notes={"base": [(False, "the sky of the base sampler is noise"), (True, "the robots are drawn"), (False, "the road in the region is flat")],
               "change": [(True, "the sky is a picture"), (True, "the robots are drawn"), (False, "the road in the region is still flat")]}),
    "5-issue77-seeds": dict(
        title="The graph of issue 77: every seed", under="White corners: the regions.", width=340,
        columns=[("base", "1-1-1", "reference, 1, 1, 1"), ("change", "1-1-1", "reference, 1, 1, 1"), ("base", "8-6-8", "8, 6, 8"), ("change", "8-6-8", "8, 6, 8")], rows=[("issue77", None, s) for s in (1, 2, 3)]),
    "6-below": dict(
        title="RegionalSamplerAdvanced, SD 1.5: a car at 0.7 beside a horse at 1.0", under="A region that names less noise than its neighbour. White corners: the car in the middle, the horse on the right. A red frame: a noise pattern in the region of the car, by eye.",
        width=360, wanted={"pattern": False}, columns=[("change", "1.0-1.0", "reference, both at 1.0"), ("base", "0.7-1.0", "car 0.7, horse 1.0"), ("change", "0.7-1.0", "car 0.7, horse 1.0")], rows=[("below", None, s) for s in (1, 2, 3, 6)]),
    "7-sofa": dict(
        title="Image to image, denoise 0.40, the sofa with sigma_factor 4.5: what stays as it was", under="The use that the tutorial shows: the region alone is drawn anew. White corners: the region. At 1.0 the base and the change make the same pixels.", plain=True,
        width=380, columns=[("change", "1.0", "reference, 1.0"), ("base", "4.5", "4.5"), ("change", "4.5", "4.5")], rows=[("sofa", None, s) for s in (1, 2, 3)]),
    "8-example": dict(
        title="The sigma_factor example of the tutorial, SD 1.5, image to image, denoise 0.40",
        under="Its picture, mask, prompts and samplers. White corners: head, shirt (1.0) and lower body. Both regions were asked for \"1girl, holding bag\" as well. The last column asks each only for what it shows: \"red hair\" and \"yellow pencil skirt, sitting, bare legs\".",
        plain=True, width=280, note_lines=3, columns=[("change", "1.0-1.0", "reference, 1.0 and 1.0"), ("before", "4.5-6.5", "head 4.5, lower body 6.5"), ("base", "4.5-6.5", "head 4.5, lower body 6.5"), ("change", "4.5-6.5", "head 4.5, lower body 6.5"), ("change", "region-only-4.5-4.75", "other prompts, 4.5 and 4.75")],
        rows=[("example", None, s) for s in (485099143372646, 1, 2)]),
    "8-example-2m": dict(
        title="The same example with dpmpp_2m in the place of its SDE samplers", under="9.6.1 and the base differ here only by the noise that #1386 adds to a region. White corners: head, shirt (1.0) and lower body.",
        plain=True, width=280, note_lines=3, columns=[("change", "1.0-1.0-2m", "reference, 1.0 and 1.0"), ("before", "4.5-6.5-2m", "head 4.5, lower body 6.5"), ("base", "4.5-6.5-2m", "head 4.5, lower body 6.5"), ("change", "4.5-6.5-2m", "head 4.5, lower body 6.5"), ("change", "region-only-4.5-4.75-2m", "other prompts, 4.5 and 4.75")],
        rows=[("example", None, s) for s in (485099143372646, 1, 2)]),
    "9-limit-0.7": dict(
        title="Not changed: RegionalSampler, a region at 0.7", under="Text to image. The base sampler hands the region more noise than 0.7 names, and nothing takes it out. The same pixels on both codes.", plain=True,
        width=360, columns=[("base", "0.7", "0.7"), ("change", "0.7", "0.7")], rows=[("cabin", None, s) for s in (1, 2, 3)]),
}
ORIGINALS = {"cabin/2.0-seed1": RED_GREEN}
