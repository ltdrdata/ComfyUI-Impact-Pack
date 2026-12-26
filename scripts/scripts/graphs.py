"""graphs.py: every scene of the evidence, as prompts for the API of ComfyUI. Every setting of a picture is in this file.
A scene has its size, its regions (name, rectangle in pixels as x, y, width, height, prompt), its seeds and its variants. The area of the base sampler is the rest of the picture.
A variant names the codes it is made on: base is 9.7, change is the pull request, before is 9.6.1, in the scene with one person alone."""
SDXL, SD15, SD15_EXAMPLE = "example-sdxl-checkpoint.safetensors", "example-sd15-checkpoint.safetensors", "example-sd15-tutorial-checkpoint.safetensors"
PAIR = ("base", "change")
WIDE = (1216, 832)


class Graph(dict):
    def __init__(self, checkpoint, negative):
        super().__init__()
        self.checkpoint = self.add("CheckpointLoaderSimple", ckpt_name=checkpoint)
        self.model, self.clip, self.vae = ([self.checkpoint, i] for i in range(3))
        self.negative = self.text(negative)

    def add(self, node_type, **inputs):
        self[str(len(self) + 1)] = {"class_type": node_type, "inputs": inputs}
        return str(len(self))

    def text(self, text):
        return [self.add("CLIPTextEncode", text=text, clip=self.clip), 0]

    def pipe(self, text):
        return [self.add("ToBasicPipe", model=self.model, clip=self.clip, vae=self.vae, positive=self.text(text), negative=self.negative), 0]

    def sampler(self, text, sigma_factor=1.0, name="dpmpp_2m", scheduler="karras", cfg=6.0):
        return [self.add("KSamplerAdvancedProvider", cfg=cfg, sampler_name=name, scheduler=scheduler, sigma_factor=sigma_factor, basic_pipe=self.pipe(text)), 0]

    def mask(self, size, rect):
        x, y, w, h = rect
        black, white = self.add("SolidMask", value=0.0, width=size[0], height=size[1]), self.add("SolidMask", value=1.0, width=w, height=h)
        return [self.add("MaskComposite", destination=[black, 0], source=[white, 0], x=x, y=y, operation="add"), 0]

    def empty(self, size):
        return [self.add("EmptyLatentImage", width=size[0], height=size[1], batch_size=1), 0]

    def save(self, latent, name="picture"):
        image = [self.add("VAEDecode", samples=latent, vae=self.vae), 0]
        self.add("SaveImage", images=image, filename_prefix=name)
        return image

    def regions(self, size, regions, factors, settings):
        prompts = [[self.add("RegionalPrompt", mask=self.mask(size, rect), advanced_sampler=self.sampler(text, factor, **own)), 0] for (_, rect, text), factor, own in zip(regions, factors, settings)]
        return prompts[0] if len(prompts) == 1 else [self.add("CombineRegionalPrompts", **{f"regional_prompts{i}": p for i, p in enumerate(prompts, 1)}), 0]

    def regional_sampler(self, seed, latent, base, regions, steps, denoise=1.0, base_only_steps=2, seed_2nd=0):
        return [self.add("RegionalSampler", seed=seed, seed_2nd=seed_2nd, seed_2nd_mode="ignore", steps=steps, base_only_steps=base_only_steps, denoise=denoise, samples=latent, base_sampler=base,
                         regional_prompts=regions, overlap_factor=10, restore_latent=True, additional_mode="ratio between", additional_sampler="AUTO", additional_sigma_ratio=0.3), 0]

    def regional_sampler_advanced(self, seed, latent, base, regions, steps):
        return [self.add("RegionalSamplerAdvanced", add_noise=True, noise_seed=seed, steps=steps, start_at_step=0, end_at_step=steps, overlap_factor=10, restore_latent=True, return_with_leftover_noise=False,
                         latent_image=latent, base_sampler=base, regional_prompts=regions, additional_mode="ratio between", additional_sampler="AUTO", additional_sigma_ratio=0.3), 0]


def text_to_image(scene, seed, factors, node="RegionalSampler", base_only_steps=None):
    """One node from an empty latent, with a region for each factor."""
    g = Graph(scene.get("checkpoint", SDXL), scene["negative"])
    cfg, steps = scene.get("cfg", 6.0), scene.get("steps", 25)
    base = g.sampler(scene["base"], cfg=cfg)
    regions = g.regions(scene["size"], scene["regions"], factors, scene.get("samplers", [dict(cfg=cfg)] * len(factors)))
    latent = g.empty(scene["size"])
    if node == "RegionalSamplerAdvanced":
        g.save(g.regional_sampler_advanced(seed, latent, base, regions, steps))
    else:
        g.save(g.regional_sampler(seed, latent, base, regions, steps, base_only_steps=scene.get("base_only_steps", 2) if base_only_steps is None else base_only_steps))
    return g


def made_first(g, scene, seed=7):
    """The picture that an image to image scene starts from, made in the same graph and encoded again."""
    latent = g.add("KSampler", model=g.model, seed=seed, steps=25, cfg=6.0, sampler_name="dpmpp_2m", scheduler="karras", positive=g.text(scene["source"]), negative=g.negative, latent_image=g.empty(scene["size"]), denoise=1.0)
    return [g.add("VAEEncode", pixels=g.save([latent, 0], "source"), vae=g.vae), 0]


def issue_77(scene, seed, factors, base_scheduler="normal"):
    """The graph of ltdrdata/ComfyUI-Inspire-Pack issue 77: three Regional Prompt By Color Mask, a base sampler with another sampler and scheduler, denoise 0.70.
    The answer that closed the issue names karras for the base sampler too, and 1.0 for every region."""
    g = Graph(SDXL, scene["negative"])
    latent = made_first(g, scene)
    base = g.sampler(scene["base"], name="euler", scheduler=base_scheduler)
    colours = g.add("EmptyImage", width=scene["size"][0], height=scene["size"][1], batch_size=1, color=0)
    for (_, (x, y, w, h), _), colour in zip(scene["regions"], (0x00FF00, 0xFF0000, 0x0000FF)):
        patch = g.add("EmptyImage", width=w, height=h, batch_size=1, color=colour)
        colours = g.add("ImageCompositeMasked", destination=[colours, 0], source=[patch, 0], x=x, y=y, resize_source=False)
    pipe = g.pipe(scene["base"])
    prompts = {f"regional_prompts{i}": [colour_region(g, pipe, [colours, 0], colour, text, factor, 6.0, "dpmpp_sde"), 0]
               for i, ((_, _, text), colour, factor) in enumerate(zip(scene["regions"], ("#00FF00", "#FF0000", "#0000FF"), factors), 1)}
    g.save(g.regional_sampler(seed, latent, base, [g.add("CombineRegionalPrompts", **prompts), 0], 25, denoise=0.7, base_only_steps=1))
    return g


def colour_region(g, pipe, colours, colour, text, factor, cfg, name):
    return g.add("RegionalPromptColorMask //Inspire", basic_pipe=pipe, color_mask=colours, mask_color=colour, cfg=cfg, sampler_name=name, scheduler="karras", wildcard_prompt=text, controlnet_in_pipe=False, sigma_factor=factor)


def image_to_image(scene, seed, factors):
    """RegionalSampler with one region on a finished picture, with the sampler, the steps and the denoise of the tutorial."""
    g = Graph(SDXL, scene["negative"])
    latent = made_first(g, scene)
    base = g.sampler(scene["base"], name="dpmpp_2m_sde")
    g.save(g.regional_sampler(seed, latent, base, g.regions(scene["size"], scene["regions"], factors, [dict(name="dpmpp_2m_sde")]), 20, denoise=0.4, base_only_steps=1))
    return g


def tutorial_example(scene, seed, factors, prompts=("red hair, 1girl, sit, holding bag", "1girl, simple yellow (pencil skirt:1.2), sit, holding bag"), sde=True):
    """The sigma_factor example of the tutorial: its picture, colour mask, prompts, cfg, samplers and steps. sde False puts dpmpp_2m in the place of every sampler."""
    g = Graph(SD15_EXAMPLE, scene["negative"])
    name = (lambda n: n) if sde else (lambda n: "dpmpp_2m")
    latent = [g.add("VAEEncode", pixels=[g.add("LoadImage", image="source.png"), 0], vae=g.vae), 0]
    colours, pipe = [g.add("LoadImage", image="colour-mask.png"), 0], g.pipe(scene["base"])
    head = colour_region(g, pipe, colours, "#00FF00", prompts[0], factors[0], 6.0, name("dpmpp_sde_gpu"))
    shirt = colour_region(g, pipe, colours, "#FF0000", "1girl, flower painting shirt, sit, holding bag", 1.0, 10.0, name("dpmpp_2m_sde_gpu"))
    lower = colour_region(g, pipe, colours, "#0000FF", prompts[1], factors[1], 6.5, name("dpmpp_2m_sde_gpu"))
    regions = [g.add("CombineRegionalPrompts", regional_prompts1=[head, 0], regional_prompts2=[shirt, 0], regional_prompts3=[lower, 0]), 0]
    g.save(g.regional_sampler(seed, latent, g.sampler(scene["base"], name=name("dpmpp_2m_sde_gpu"), cfg=8.0), regions, 20, denoise=0.4, base_only_steps=1, seed_2nd=2))
    return g


NEGATIVE = "blurry, lowres, text, watermark"
LAKE = dict(size=WIDE, seeds=(1, 2, 3), negative=NEGATIVE, base="photo of a calm mountain lake at sunset, pine forest on the far shore, mountains, clear sky",
            regions=[("cabin", (560, 160, 656, 672), "photo of a wooden cabin with lit windows on the shore of a mountain lake at sunset")])
TABLE = dict(checkpoint=SD15, size=(768, 512), negative="blurry, lowres, bad anatomy, deformed", cfg=7.0, steps=20, base="photo of a red apple on a wooden table",
             regions=[("car", (256, 0, 256, 512), "photo of a blue car on a road"), ("horse", (512, 0, 256, 512), "photo of a white horse standing in a meadow")])
ROOM = "photo of a living room with a grey sofa, a wooden table, a window, daylight"
COURTYARD = "standing in a stone courtyard, front view, centered, daylight"
COAT = "wearing a long dark green velvet coat with gold embroidery"
OUTFIT = f"{COAT} and a white sash"
REGION_ONLY = ("red hair", "yellow pencil skirt, sitting, bare legs")


def variant(factors, sides=PAIR, **settings):
    return dict(factors=factors, sides=sides, settings=settings)


SCENES = {
    "cabin": dict(LAKE, make=text_to_image, variants={"0.7": variant((0.7,)), "1.0": variant((1.0,)), "2.0": variant((2.0,))}),
    "ways": dict(LAKE, make=text_to_image, variants={"advanced-2.0": variant((2.0,), node="RegionalSamplerAdvanced"), "base-only-0-2.0": variant((2.0,), base_only_steps=0)}),
    "issue77": dict(make=issue_77, size=(1152, 896), seeds=(1, 2, 3), negative=NEGATIVE, source="photo of an empty highway road, asphalt with lane markings, power lines, flat land, cloudy sky",
                    base="comic book, an empty highway road through flat land, cloudy sky",
                    regions=[("robots", (645, 251, 507, 645), "comic book, a crowd of robots walking on a road"), ("truck", (0, 251, 426, 645), "comic book, a red pickup truck on a road"),
                             ("plane", (369, 63, 322, 107), "comic book, a military plane flying")],
                    variants={"8-6-8": variant((8.0, 6.0, 8.0)), "1-1-1-karras": variant((1.0, 1.0, 1.0), base_scheduler="karras")}),
    "street": dict(make=text_to_image, size=WIDE, seeds=(1, 2, 3, 4, 5, 6), negative=NEGATIVE, base="photo of a brick wall and a sidewalk, daylight",
                   regions=[("box", (304, 0, 304, 832), "photo of a red telephone box on a sidewalk, daylight"), ("taxi", (608, 0, 608, 832), "photo of a yellow taxi on a street, daylight")],
                   variants={"1.0-1.0": variant((1.0, 1.0)), "1.0-2.0": variant((1.0, 2.0))}),
    "person": dict(make=text_to_image, size=(832, 1216), seeds=(1, 2, 3), negative=NEGATIVE, base_only_steps=7,
                   base=f"photo of an adult woman, knees up, long curly red hair, {OUTFIT}, {COURTYARD}",
                   regions=[("head", (192, 48, 448, 368), f"photo of an adult woman, long curly red hair, freckles, smile, {COAT}, {COURTYARD}"),
                            ("clothes", (128, 416, 576, 800), f"photo of an adult woman, {OUTFIT}, {COURTYARD}")],
                   samplers=[dict(name="euler", cfg=5.0), dict(name="dpmpp_2m", cfg=7.0)],
                   variants={"1.0-1.0": variant((1.0, 1.0)), "1.5-2.0": variant((1.5, 2.0), ("before", *PAIR))}),
    "sofa": dict(make=image_to_image, size=WIDE, seeds=(1, 2, 3), negative=NEGATIVE, source=ROOM, base=ROOM,
                 regions=[("sofa", (32, 448, 688, 336), "photo of a red leather sofa and a wooden table in a living room, daylight")], variants={"1.0": variant((1.0,)), "4.5": variant((4.5,))}),
    "car": dict(TABLE, make=text_to_image, seeds=(1, 2, 3, 4, 5, 6), variants={"1.0-2.0": variant((1.0, 2.0))}),
    "below": dict(TABLE, make=text_to_image, seeds=(1, 2, 3, 6), variants={"1.0-1.0": variant((1.0, 1.0), node="RegionalSamplerAdvanced"), "0.7-1.0": variant((0.7, 1.0), node="RegionalSamplerAdvanced")}),
    # the regions of the example are the green, the red and the blue of its colour mask. The first seed is the one of the example.
    "example": dict(make=tutorial_example, size=(640, 864), seeds=(485099143372646, 1, 2), negative="deformed, blurry", base="photorealistic:1.4, 1girl, sit, holding bag", regions=[],
                    variants={f"{label}{'' if sde else '-2m'}": variant(factors, sides, sde=sde, **more) for sde in (True, False) for label, factors, sides, more in (
                        ("1.0-1.0", (1.0, 1.0), PAIR, {}), ("4.5-6.5", (4.5, 6.5), PAIR, {}), ("region-only-4.5-4.75", (4.5, 4.75), ("change",), dict(prompts=REGION_ONLY)))}),
}
GROUPS = {"sdxl": ("cabin", "person", "street", "ways", "issue77", "sofa"), "sd15": ("car", "below", "example")}  # each group has a server to itself, for its checkpoints


def runs(group, side):
    for name in GROUPS[group]:
        scene = SCENES[name]
        for label, v in scene["variants"].items():
            for seed in scene["seeds"] if side in v["sides"] else ():
                yield f"{name}/{label}-seed{seed}", scene["make"](scene, seed, v["factors"], **v["settings"])
