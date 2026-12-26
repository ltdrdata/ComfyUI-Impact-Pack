"""sheets.py: what each sheet of figure.py shows, and its words. ORIGINALS: the pictures that are published as saved."""
REST = "White corners: the region. The rest is the area of the base sampler, sigma_factor 1.0."


def pair(variant, caption):
    return [("base", variant, caption), ("change", variant, caption)]


SHEETS = {
    "1-cabin": dict(title="RegionalSampler, text to image: a cabin with sigma_factor 2.0 on a lake", under=f"Look at the lake and the sky around the region. One region, seed 1, the same graph on both codes. {REST}",
        scene="cabin", variant="2.0", seed=1, width=800, boxes=[(130, 540, 300, 215), (800, 300, 300, 215)],
        notes={"base": [(False, "the lake of the base sampler is a pattern of shards"), (True, "the region is a picture")],
               "change": [(True, "the lake is a picture"), (True, "the region is still one")]}),
    "1-cabin-seeds": dict(title="RegionalSampler, a cabin with sigma_factor 2.0: every seed", under=f"Look at the area around the region: shards on 9.7, a picture on this PR. {REST}", width=420,
        columns=[("change", "1.0", "reference, 1.0"), *pair("2.0", "2.0")], rows=[("cabin", None, s) for s in (1, 2, 3)]),
    "2-figure": dict(title="RegionalSampler: one person from two setups, head 1.5 and clothes 2.0",
        under="Look at the courtyard around the person. The prompts of both regions describe one person in one coat. The setups differ in the sampler, the cfg and the sigma_factor: euler, 5 and 1.5 for the head, dpmpp_2m, 7 and 2.0 for the clothes. Seed 2, the same graph on both codes. White corners: the two regions. The rest is the area of the base sampler, 1.0.",
        scene="person", variant="1.5-2.0", seed=2, width=620, boxes=[(640, 880, 192, 230), (300, 60, 192, 230), (240, 740, 192, 230)],
        notes={"base": [(False, "the courtyard breaks into shards"), (True, "the head is a picture"), (True, "so are the clothes")],
               "change": [(True, "the courtyard is a picture"), (True, "so is the head"), (True, "and so are the clothes")]}),
    "2-figure-seeds": dict(title="One person from two setups: every seed", width=280, reference_words="9.7 and this PR",
        under="Look at the person on 9.6.1, which is flat, and at the area around the person on 9.7, which is shards. White corners: the head and the clothes. The prompts of both describe one person in one coat; sampler, cfg and sigma_factor differ.",
        columns=[("change", "1.0-1.0", "reference, at 1.0, the same pixels"), ("before", "1.5-2.0", "head 1.5, clothes 2.0"), *pair("1.5-2.0", "head 1.5, clothes 2.0")], rows=[("person", None, s) for s in (1, 2, 3)]),
    "3-ways": dict(title="The other ways to the same fault, sigma_factor 2.0", width=370,
        under="Look at the area around the region. Upper three rows: RegionalSamplerAdvanced with add_noise. Lower three: RegionalSampler with base_only_steps 0. White corners: the region.",
        columns=pair(None, "2.0"), rows=[("ways", v, s) for v in ("advanced-2.0", "base-only-0-2.0") for s in (1, 2, 3)], names={"advanced-2.0": "RegionalSamplerAdvanced", "base-only-0-2.0": "base_only_steps 0"}),
    "4-street": dict(title="RegionalSampler: a telephone box at 1.0 beside a taxi at 2.0", under="Look at the box, whose neighbour names more noise, and at the wall. Two regions, each with its own prompt, seed 3, the same graph on both codes. White corners: the two regions. The rest is the area of the base sampler, 1.0.",
        scene="street", variant="1.0-2.0", seed=3, width=800, boxes=[(30, 200, 240, 200), (380, 160, 240, 200), (700, 330, 240, 200)],
        notes={"base": [(False, "the wall is a pattern"), (False, "the box, at 1.0, is made of shards"), (True, "the taxi, at 2.0, is a picture")],
               "change": [(True, "the wall is a picture"), (True, "so is the box, at 1.0"), (True, "and the taxi, at 2.0")]}),
    "4-street-seeds": dict(title="A telephone box at 1.0 beside a taxi at 2.0: six seeds", width=340, counted=("box", "taxi"), wanted={"box": True, "taxi": True},
        under="Look at the box and the wall. White corners: the two regions. The rest is the area of the base sampler, 1.0. A red frame: the box or the taxi is not a clean picture, by eye. Not mended: seed 2, a vertical band like a post at the border of the two regions.",
        columns=[("change", "1.0-1.0", "reference, both at 1.0"), *pair("1.0-2.0", "box 1.0, taxi 2.0")], rows=[("street", None, s) for s in range(1, 7)]),
    "4-car-seeds": dict(title="SD 1.5: a car at 1.0 beside a horse at 2.0, six seeds", width=440, counted=("car",), wanted={"car": True},
        under="Look at the middle: is the car drawn? White corners: the car in the middle, the horse on the right. The rest is an apple on a table, by the base sampler. A red frame: no car can be recognised, by eye. On this PR seed 3 is a car in its upper half only and seed 5 an outline out of focus.",
        columns=pair("1.0-2.0", "car 1.0, horse 2.0"), rows=[("car", None, s) for s in range(1, 7)]),
    "6-below": dict(title="RegionalSamplerAdvanced, SD 1.5: a car at 0.7 beside a horse at 1.0", width=400, counted=("pattern",), wanted={"pattern": False},
        under="Look at the region of the car, in the middle. A region that names less noise than its neighbour. White corners: the car, and the horse on the right. A red frame: a noise pattern in the region of the car, by eye.",
        columns=[("change", "1.0-1.0", "reference, both at 1.0"), *pair("0.7-1.0", "car 0.7, horse 1.0")], rows=[("below", None, s) for s in (1, 2, 3, 6)]),
    "7-sofa": dict(title="Image to image, denoise 0.40, the sofa with sigma_factor 4.5: the band around the region", width=800, scene="sofa", variant="4.5", seed=2, reference="1.0", reference_words="the same place at 1.0, both codes",
        under="Look at the edge of the region: overlap_factor adds a band there that both samplers draw. The sofa is drawn anew on both codes. White corners: the region. Gold ticks: its edge.",
        places=[(1, (90, 750, 300, 72), "the rug at the lower edge", "smears and a broken edge of the rug", "the rug is whole"),
                (2, (430, 750, 300, 72), "the rug, further right", "a seam with coloured specks", "no seam"),
                (3, (640, 510, 160, 84), "the wall at the right edge", "a white blot beside the window sill", "the sill ends as at 1.0")]),
    "7-sofa-seeds": dict(title="The sofa with sigma_factor 4.5, denoise 0.40: every seed", width=500, counted=("marks in the band",), wanted={"marks in the band": False},
        under="Look at the rug below the table and at the wall beside the sofa. White corners: the region. A red frame: marks in the band at the edge of the region, by eye. At 1.0 both codes make the same pixels.",
        columns=[("change", "1.0", "reference, 1.0"), *pair("4.5", "4.5")], rows=[("sofa", None, s) for s in (1, 2, 3)]),
}
ORIGINALS = ("cabin/2.0-seed1",)
