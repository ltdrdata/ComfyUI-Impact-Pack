"""sheets.py: what each sheet of figure.py shows, and its words. ORIGINALS: the pictures that are published as saved."""


def pair(variant, caption):
    return [("base", variant, caption), ("change", variant, caption)]


SHEETS = {
    "1-cabin": dict(title="RegionalSampler, text to image: a cabin with sigma_factor 2.0 on a lake", width=560,
        under="Look at the lake and the sky around the region: shards on 9.7, a picture on this PR. White corners: the region. The rest is the area of the base sampler, sigma_factor 1.0.",
        columns=pair("2.0", "2.0"), rows=[("cabin", None, s) for s in (1, 2, 3)]),
    "2-figure": dict(title="RegionalSampler: one person, head 1.5 and clothes 2.0", width=440,
        under="Look at the courtyard around the person. The prompts of both regions describe one person in one coat. The setups differ in the sampler, the cfg and the sigma_factor. White corners: the two regions. The rest is the area of the base sampler, 1.0. Not better on this PR: the hands in seed 2.",
        columns=pair("1.5-2.0", "head 1.5, clothes 2.0"), rows=[("person", None, s) for s in (1, 2, 3)]),
    "4-street": dict(title="RegionalSampler: a telephone box at 1.0 beside a taxi at 2.0", width=800, scene="street", variant="1.0-2.0", seed=3, boxes=[(30, 200, 240, 170), (380, 160, 240, 170)],
        under="Look at the box, whose neighbour names more noise, and at the wall. Two regions, each with its own prompt, seed 3. White corners: the two regions. The rest is the area of the base sampler, 1.0.",
        notes={"base": [(False, "the wall is a pattern"), (False, "the box is made of shards")], "change": [(True, "the wall is a picture"), (True, "so is the box")]}),
    "4-street-seeds": dict(title="A telephone box at 1.0 beside a taxi at 2.0: six seeds", width=460, counted=("box", "taxi"), wanted={"box": True, "taxi": True},
        under="Look at the box and the wall. A red frame: the box or the taxi is not a clean picture, by eye. Not better on this PR: the blurred strip at the border of the two regions in seed 2.",
        columns=pair("1.0-2.0", "box 1.0, taxi 2.0"), rows=[("street", None, s) for s in range(1, 7)]),
    "7-sofa": dict(title="Image to image, denoise 0.40, the sofa with sigma_factor 4.5: the edge of the region", width=760, scene="sofa", variant="4.5", seed=2,
        under="Look at the edge of the region, where overlap_factor adds a band that both samplers draw. White corners: the region. Gold ticks: its edge. Not better on this PR: the pots on the window sill in seed 1 are blurred.",
        places=[(1, (90, 750, 330, 72), "the rug", "smears", "whole"), (2, (430, 750, 330, 72), "the rug", "a seam with coloured specks", "no seam"), (3, (640, 520, 200, 74), "the wall", "a white blot", "no blot")]),
}
ORIGINALS = ("cabin/2.0-seed1", "person/1.5-2.0-seed1", "street/1.0-2.0-seed3", "sofa/4.5-seed2")
