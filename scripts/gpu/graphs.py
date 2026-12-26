"""graphs.py: every picture of the measurement, as prompts for the API of ComfyUI. Every setting of a picture is in this file.
A scene has its size, the prompt of the base sampler and its regions (name, rectangle in pixels as x, y, width, height, prompt). The area of the base sampler is the rest of the picture."""
CHECKPOINT = "example-sdxl-checkpoint.safetensors"
STEPS = 25
SAMPLER = dict(cfg=6.0, sampler_name="dpmpp_2m", scheduler="karras")
RECOVERY = dict(additional_mode="ratio between", additional_sampler="AUTO", additional_sigma_ratio=0.3)
SIZE = (1216, 832)
NEGATIVE = "blurry, lowres, text, watermark"
SCENES = {
    "cabin": dict(base="photo of a calm mountain lake at sunset, pine forest on the far shore, mountains, clear sky",
                  regions=[("cabin", (560, 160, 656, 672), "photo of a wooden cabin with lit windows on the shore of a mountain lake at sunset")]),
    "street": dict(base="photo of a brick wall and a sidewalk, daylight",
                   regions=[("box", (304, 0, 304, 832), "photo of a red telephone box on a sidewalk, daylight"), ("taxi", (608, 0, 608, 832), "photo of a yellow taxi on a street, daylight")]),
}


class Graph(dict):
    def __init__(self, scene, factors, seed):
        super().__init__()
        self.seed = seed
        checkpoint = self.add("CheckpointLoaderSimple", ckpt_name=CHECKPOINT)
        self.model, self.clip, self.vae = ([checkpoint, i] for i in range(3))
        self.positive, self.negative = self.text(scene["base"]), self.text(NEGATIVE)
        self.base = self.sampler(self.positive, 1.0)
        regions = [[self.add("RegionalPrompt", mask=self.mask(rect), advanced_sampler=self.sampler(self.text(text), factor)), 0] for (_, rect, text), factor in zip(scene["regions"], factors)]
        self.regions = regions[0] if len(regions) == 1 else [self.add("CombineRegionalPrompts", **{f"regional_prompts{i}": r for i, r in enumerate(regions, 1)}), 0]
        self.empty = [self.add("EmptyLatentImage", width=SIZE[0], height=SIZE[1], batch_size=1), 0]

    def add(self, node_type, **inputs):
        self[str(len(self) + 1)] = {"class_type": node_type, "inputs": inputs}
        return str(len(self))

    def text(self, text):
        return [self.add("CLIPTextEncode", text=text, clip=self.clip), 0]

    def sampler(self, positive, sigma_factor):
        pipe = self.add("ToBasicPipe", model=self.model, clip=self.clip, vae=self.vae, positive=positive, negative=self.negative)
        return [self.add("KSamplerAdvancedProvider", sigma_factor=sigma_factor, basic_pipe=[pipe, 0], **SAMPLER), 0]

    def mask(self, rect):
        x, y, w, h = rect
        black, white = self.add("SolidMask", value=0.0, width=SIZE[0], height=SIZE[1]), self.add("SolidMask", value=1.0, width=w, height=h)
        return [self.add("MaskComposite", destination=[black, 0], source=[white, 0], x=x, y=y, operation="add"), 0]

    def regional(self, latent, start, end):
        """RegionalSamplerAdvanced for a range of the steps. It adds noise when it is the first and leaves noise unless it is the last."""
        return [self.add("RegionalSamplerAdvanced", add_noise=start == 0, noise_seed=self.seed, steps=STEPS, start_at_step=start, end_at_step=end, overlap_factor=10, restore_latent=True,
                         return_with_leftover_noise=end < STEPS, latent_image=latent, base_sampler=self.base, regional_prompts=self.regions, **RECOVERY), 0]

    def plain(self, latent, start, end):
        """KSamplerAdvanced of ComfyUI with the model, prompts and settings of the base sampler."""
        return [self.add("KSamplerAdvanced", model=self.model, add_noise="enable" if start == 0 else "disable", noise_seed=self.seed, steps=STEPS, positive=self.positive, negative=self.negative,
                         latent_image=latent, start_at_step=start, end_at_step=end, return_with_leftover_noise="enable" if end < STEPS else "disable", **SAMPLER), 0]

    def regional_sampler(self, base_only_steps):
        return [self.add("RegionalSampler", seed=self.seed, seed_2nd=0, seed_2nd_mode="ignore", steps=STEPS, base_only_steps=base_only_steps, denoise=1.0, samples=self.empty, base_sampler=self.base,
                         regional_prompts=self.regions, overlap_factor=10, restore_latent=True, **RECOVERY), 0]


WAYS = {
    "one-node": lambda g: g.regional(g.empty, 0, STEPS),
    "two-nodes": lambda g: g.regional(g.regional(g.empty, 0, 8), 8, STEPS),
    "three-nodes": lambda g: g.regional(g.regional(g.regional(g.empty, 0, 8), 8, 16), 16, STEPS),
    "regional-sampler": lambda g: g.regional_sampler(base_only_steps=3),
    "base-then-regional": lambda g: g.regional(g.plain(g.empty, 0, 3), 3, STEPS),
    "handover": lambda g: g.plain(g.regional(g.empty, 0, 10), 10, STEPS),
}
PLAN = (("cabin", (2.0,), 1, tuple(WAYS)), ("cabin", (2.0,), 2, tuple(WAYS)), ("street", (1.0, 2.0), 1, ("one-node", "two-nodes", "three-nodes")), ("cabin", (1.0,), 1, ("regional-sampler",)))


def name_of(scene, factors, way, seed):
    return f"{scene}-{'-'.join(map(str, factors))}_{way}_seed{seed}"


def runs():
    for scene, factors, seed, ways in PLAN:
        for way in ways:
            g = Graph(SCENES[scene], factors, seed)
            latent = WAYS[way](g)
            g.add("SaveImage", images=[g.add("VAEDecode", samples=latent, vae=g.vae), 0], filename_prefix="picture")
            g.add("SaveLatent", samples=latent, filename_prefix="latent")
            yield name_of(scene, factors, way, seed), g
