import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

MASK = torch.zeros(1, 64, 64)
MASK[:, 16:48, 8:40] = 1.0


@pytest.fixture
def masks_sampled():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        server = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id="page")
        patch.setattr(PromptServer, "instance", server, raising=False)
        from impact import impact_server  # noqa: F401
        from impact import core, impact_pack

        def enlarged_without_its_mask_by(samples, scale_method, factor, *args, **kwargs):
            h, w = samples["samples"].shape[-2:]
            return {"samples": torch.zeros(1, 4, int(h * factor), int(w * factor))}, None

        def enlarged_without_its_mask_to(samples, scale_method, w, h, *args, **kwargs):
            return {"samples": torch.zeros(1, 4, int(h) // 8, int(w) // 8)}, None

        patch.setattr(core, "latent_upscale_on_pixel_space2", enlarged_without_its_mask_by)
        patch.setattr(core, "latent_upscale_on_pixel_space_shape2", enlarged_without_its_mask_to)
        sampled = []

        def tiled(model, seed, tile_width, tile_height, tiling_strategy, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise):
            sampled.append(latent.get("noise_mask"))
            return (latent,)

        def plain(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise, scheduler_func=None):
            sampled.append(latent.get("noise_mask"))
            return latent

        patch.setattr(core.tiled_sampler, "sample", tiled)
        patch.setattr(core.impact_sampling, "impact_sample", plain)

        def provider(kind):
            common = ("nearest-exact", None, None, 0, 20, 8.0, "euler", "normal", [], [], 0.5)
            if kind == "tiled":
                return core.PixelTiledKSampleUpscaler(*common, 512, 512, "random")
            return core.PixelKSampleUpscaler(*common, False)

        def masks(kind, call):
            sampled.clear()
            latent = {"samples": torch.zeros(1, 4, 8, 8), "noise_mask": MASK}
            if call == "Iterative Upscale (Latent)":
                impact_pack.IterativeLatentUpscale().doit(latent, 2.0, 3, "", provider(kind))
            else:
                provider(kind).upscale_shape(None, latent, 128, 128)
            return sampled

        yield masks


@pytest.mark.parametrize("call,steps", [("Iterative Upscale (Latent)", 3), ("upscale_shape", 1)])
@pytest.mark.parametrize("kind", ["tiled", "plain"])
def test_the_sampler_of_every_step_gets_the_noise_mask_of_the_input_latent(masks_sampled, kind, call, steps):
    masks = masks_sampled(kind, call)

    assert len(masks) == steps
    for mask in masks:
        assert mask is not None and torch.equal(mask, MASK)
