import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def noise_masks():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        server = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id="page")
        patch.setattr(PromptServer, "instance", server, raising=False)
        from impact import core

        def given_to_the_samplers(mask, latent_size):
            seen = {}

            def sampler(name):
                def sample(latent, hook=None):
                    seen[name] = latent["noise_mask"].clone()
                    return latent
                return SimpleNamespace(sample=sample)

            upscaler = core.TwoSamplersForMaskUpscaler("nearest-exact", "none", False, sampler("base"), sampler("mask"), mask, vae=None)
            upscaler.do_samples((0, 3), sampler("base"), sampler("mask"), "none", mask, {"samples": torch.zeros(1, 4, *latent_size)})
            return seen

        yield given_to_the_samplers


def test_the_mask_sampler_gets_the_region_of_the_mask_and_the_base_sampler_the_rest(noise_masks):
    mask = torch.zeros(1, 64, 96)
    mask[:, 16:48, 48:] = 1.0
    seen = noise_masks(mask, (16, 24))
    region = torch.zeros(16, 24)
    region[4:12, 12:] = 1.0
    assert seen["mask"].shape == (1, 1, 16, 24)
    assert torch.equal(seen["mask"][0, 0] > 0.5, region > 0.5)
    assert torch.equal(seen["base"][0, 0], (seen["mask"][0, 0] != 1.0).float())


@pytest.fixture
def enlarging_hooks():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        server = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id="page")
        patch.setattr(PromptServer, "instance", server, raising=False)
        from impact import core, hooks

        class TwiceAsLarge:
            def execute(self, upscale_model, pixels):
                return (pixels.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2),)

        patch.setitem(core.nodes.NODE_CLASS_MAPPINGS, "ImageUpscaleWithModel", TwiceAsLarge)
        vae = SimpleNamespace(decode=lambda latent: torch.zeros(latent.shape[0], latent.shape[2] * 8, latent.shape[3] * 8, 3),
                              encode=lambda pixels: torch.zeros(pixels.shape[0], 4, pixels.shape[1] // 8, pixels.shape[2] // 8))
        sampler = SimpleNamespace(sample=lambda latent, hook=None: latent)

        def acted_while_enlarging(upscale_model, enlarge):
            acted = []

            class Recording(hooks.PixelKSampleHook):
                def __init__(self, name):
                    super().__init__()
                    self.name = name

                def post_encode(self, samples):
                    acted.append(self.name)
                    return samples

            upscaler = core.TwoSamplersForMaskUpscaler("nearest-exact", "none", False, sampler, sampler, torch.ones(1, 64, 64), vae,
                                                       upscale_model_opt=upscale_model, hook_base_opt=Recording("base"), hook_mask_opt=Recording("mask"))
            enlarge(upscaler, {"samples": torch.zeros(1, 4, 8, 8)})
            return acted

        yield acted_while_enlarging


@pytest.mark.parametrize("upscale_model", [None, "an upscale model"], ids=["no upscale model", "upscale model"])
@pytest.mark.parametrize("enlarge", [lambda upscaler, latent: upscaler.upscale((0, 3), latent, 1.5),
                                     lambda upscaler, latent: upscaler.upscale_shape((0, 3), latent, 96, 96)], ids=["by a factor", "to a size"])
def test_the_hook_of_the_base_sampler_acts_on_the_enlarged_latent_with_and_without_an_upscale_model(enlarging_hooks, upscale_model, enlarge):
    assert enlarging_hooks(upscale_model, enlarge) == ["base"]
