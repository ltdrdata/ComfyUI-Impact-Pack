"""levels.py <pack folder> <out.json>: how much noise the model of a sampler is given in the area of another sampler, against the noise that its sigma names. No GPU, no checkpoint.
The model is the exact denoiser of latents drawn from a unit Gaussian. A latent that carries the noise of sigma has the standard deviation sqrt(1 + sigma^2), so
given / named = the standard deviation of the area in the input of the model / sqrt(1 + sigma^2). 1.00 is right, 2.00 is twice the noise that the model is told.
The highest value over the steps of a run is kept. The latent is 64 x 64, 20 steps, karras, euler, denoise 1.0. IMPACT_COMFY_ROOT names a ComfyUI checkout."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

PACK, OUT = sys.argv[1:3]
sys.argv = sys.argv[:1]
sys.path[:0] = [os.environ["IMPACT_COMFY_ROOT"], os.path.join(PACK, "modules")]
from comfy.cli_args import args
args.cpu = True
import torch
from aiohttp import web
from server import PromptServer
PromptServer.instance = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock())
from impact import impact_server  # noqa: F401
from impact import core, impact_sampling, special_samplers
import comfy.latent_formats
import comfy.model_base
import comfy.model_patcher
import comfy.supported_models_base
from comfy_extras.nodes_mask import LatentCompositeMasked

core.update_node_status = lambda *a: None
core.nodes.NODE_CLASS_MAPPINGS["LatentCompositeMasked"] = LatentCompositeMasked
SIZE, STEPS, SCALE = 64, 20, 0.18215


class ExactDenoiser(torch.nn.Module):
    dtype = torch.float32

    def __init__(self, sigma):
        super().__init__()
        self.sigma = sigma

    def forward(self, x, timesteps, **kwargs):
        sigma = self.sigma(timesteps).reshape(-1, 1, 1, 1)
        return x * sigma / torch.sqrt(sigma ** 2 + 1)


config = comfy.supported_models_base.BASE({"disable_unet_model_creation": True})
config.latent_format = comfy.latent_formats.SD15()
MODEL = comfy.model_base.BaseModel(config, model_type=comfy.model_base.ModelType.EPS)
MODEL.diffusion_model = ExactDenoiser(MODEL.model_sampling.sigma)
MODEL = comfy.model_patcher.ModelPatcher(MODEL, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


class Sampler:
    """A sampler of the pack that writes down what its model is given: (latent, sigma) for each call."""
    def __init__(self, factor=1.0, scheduler="karras"):
        self.given, model, cond = [], MODEL.clone(), [[torch.zeros(1, 1, 8), {}]]

        def wrapper(apply_model, call):
            self.given.append((call["input"][0].clone(), call["timestep"][0].item()))
            return apply_model(call["input"], call["timestep"], **call["c"])
        model.set_model_unet_function_wrapper(wrapper)
        self.node = impact_sampling.KSamplerAdvancedWrapper(model, 7.0, "euler", scheduler, cond, cond, sigma_factor=factor)

    def levels(self, columns):
        """One value for each step: ComfyUI may give a step to the model in one call or, when memory is short, in two."""
        steps = {sigma: x for x, sigma in self.given}
        return [x[..., slice(*columns)].std().item() / (1 + sigma ** 2) ** 0.5 for sigma, x in steps.items()]


def region(columns, sampler):
    mask = torch.zeros(SIZE * 8, SIZE * 8)
    mask[:, columns[0] * 8:columns[1] * 8] = 1.0
    return core.REGIONAL_PROMPT(mask, sampler.node)


def regional(base, regions, base_only_steps=2, seed_2nd_mode="ignore", overlap=0):
    return special_samplers.RegionalSampler.doit(1, 5, seed_2nd_mode, STEPS, base_only_steps, 1.0, {"samples": torch.zeros(1, 4, SIZE, SIZE)}, base.node, regions, overlap, True, "ratio between", "AUTO", 0.3)[0]


def advanced(base, regions, start=0, end=STEPS, latent=None):
    return special_samplers.RegionalSamplerAdvanced.doit(latent is None, 1, STEPS, start, end, 0, True, end < STEPS, latent or {"samples": torch.zeros(1, 4, SIZE, SIZE)}, base.node, regions, "ratio between", "AUTO", 0.3, unique_id=None)[0]


def spread(latent, columns):
    return latent["samples"][..., slice(*columns)].std().item() * SCALE


HALF, FIRST, SECOND = (0, 32), (0, 16), (16, 32)
WAYS = {"RegionalSampler, as it comes": lambda b, r: regional(b, r), "RegionalSamplerAdvanced, add_noise": lambda b, r: advanced(b, r),
        "RegionalSampler, base_only_steps 0": lambda b, r: regional(b, r, base_only_steps=0), "RegionalSampler, seed_2nd_mode fixed": lambda b, r: regional(b, r, seed_2nd_mode="fixed")}
table = {"one region at 2.0: what the model of the base sampler is given in the region": {}, "two regions side by side: what the model of the lower one is given in the higher one, after its first step": {},
         "the same at its first step, when the higher one has not sampled yet": {},
         "a region at 0.7 beside one at 1.0 in a chain of RegionalSamplerAdvanced: what the model of the 0.7 is given in the 1.0, without the first step of the first node": {},
         "the band of overlap_factor beside a region at 2.0: what the model of the base sampler is given there, the mean over the steps": {},
         "one region at 0.7 in RegionalSampler, text to image: the spread of the result, 0.93 is a picture": {}}
one, two, first, chain, band, low = table.values()
for name, way in WAYS.items():
    base = Sampler()
    way(base, [region(HALF, Sampler(2.0))])
    one[name] = max(base.levels(HALF))
for scheduler in ("beta", "normal"):  # normal starts below the noise that the base sampler hands to the region: like a region at 0.7, it does not take all of it out, on every code
    base = Sampler()
    regional(base, [region(HALF, Sampler(1.0, scheduler))])
    one[f"RegionalSampler, both at 1.0, the region with the scheduler {scheduler}"] = max(base.levels(HALF))
for node, way in (("RegionalSampler", regional), ("RegionalSamplerAdvanced", advanced)):
    for lower, higher in ((1.0, 2.0), (1.5, 2.0), (0.7, 1.0)):
        sampler = Sampler(lower)
        way(Sampler(), [region(FIRST, sampler), region(SECOND, Sampler(higher))])
        levels = sampler.levels(SECOND)
        first[f"{node}, {lower} beside {higher}"], two[f"{node}, {lower} beside {higher}"] = levels[0], max(levels[1:])
for name, cuts in (("one node", (0, 20)), ("two nodes, cut at step 5", (0, 5, 20)), ("a node for each step", tuple(range(21)))):
    latent, highest = None, []
    for start, end in zip(cuts, cuts[1:]):
        sampler = Sampler(0.7)
        latent = advanced(Sampler(), [region(FIRST, sampler), region(SECOND, Sampler(1.0))], start, end, latent)
        highest += sampler.levels(SECOND)[1 if start == 0 else 0:]
    chain[name] = max(highest, default=None)  # None: 9.6.1 samples no region in a node of one step
for overlap in (0, 10, 32):
    base = Sampler()
    regional(base, [region(HALF, Sampler(2.0))], overlap=overlap)
    for columns in ((28, 32), (32, 33), (33, 34), (34, 40)):
        levels = base.levels(columns)
        band[f"overlap_factor {overlap}, columns {columns[0]} to {columns[1] - 1} (the region ends at 31)"] = sum(levels) / len(levels)
latent = regional(Sampler(), [region(HALF, Sampler(0.7))])
low["in the region"], low["in the rest"] = spread(latent, HALF), spread(latent, (32, 64))
Path(OUT).write_text(json.dumps({title: {k: None if v is None else round(v, 2) for k, v in rows.items()} for title, rows in table.items()}, indent=1) + "\n")
