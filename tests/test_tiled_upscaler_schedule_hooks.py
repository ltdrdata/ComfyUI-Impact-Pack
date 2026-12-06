import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def sampled_with():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        server = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id="page")
        patch.setattr(PromptServer, "instance", server, raising=False)
        from impact import core, hooks, impact_pack

        def same_size(samples, *args, **kwargs):
            return samples, torch.zeros(1, 8, 8, 3)

        patch.setattr(core, "latent_upscale_on_pixel_space_shape2", same_size)
        iterations = []

        def tiled(model, seed, tile_width, tile_height, tiling_strategy, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise):
            iterations.append((steps, cfg, round(denoise, 3)))
            return (latent,)

        def plain(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise, scheduler_func=None):
            iterations.append((steps, cfg, round(denoise, 3)))
            return latent

        patch.setattr(core.tiled_sampler, "sample", tiled)
        patch.setattr(core.impact_sampling, "impact_sample", plain)

        def of_iterative_upscale(upscaler, hook):
            iterations.clear()
            common = ("nearest-exact", None, None, 0, 20, 8.0, "euler", "normal", [], [], 1.0)
            if upscaler == "tiled":
                upscaler = core.PixelTiledKSampleUpscaler(*common, 512, 512, "random", hook_opt=hook and hook(hooks))
            else:
                upscaler = core.PixelKSampleUpscaler(*common, False, hook_opt=hook and hook(hooks))
            impact_pack.IterativeLatentUpscale().doit({"samples": torch.zeros(1, 4, 8, 8)}, 2.0, 3, "", upscaler)
            return list(iterations)

        yield of_iterative_upscale


@pytest.mark.parametrize("hook, expected", [
    (lambda hooks: hooks.SimpleDenoiseScheduleHook(0.2), [(20, 8.0, 1.0), (20, 8.0, 0.6), (20, 8.0, 0.2)]),
    (lambda hooks: hooks.SimpleCfgScheduleHook(3.0), [(20, 8, 1.0), (20, 5, 1.0), (20, 3, 1.0)]),
    (lambda hooks: hooks.SimpleStepsScheduleHook(5), [(20, 8.0, 1.0), (12, 8.0, 1.0), (5, 8.0, 1.0)]),
    (lambda hooks: hooks.PixelKSampleHookCombine(hooks.SimpleDenoiseScheduleHook(0.2), hooks.SimpleStepsScheduleHook(5)),
     [(20, 8.0, 1.0), (12, 8.0, 0.6), (5, 8.0, 0.2)]),
], ids=["denoise", "cfg", "steps", "denoise and steps combined"])
def test_the_tiled_upscaler_samples_each_iteration_with_the_values_of_its_schedule_hook(sampled_with, hook, expected):
    assert sampled_with("tiled", hook) == expected
    assert sampled_with("plain", hook) == expected


def test_the_tiled_upscaler_without_a_hook_samples_every_iteration_with_its_own_values(sampled_with):
    assert sampled_with("tiled", None) == [(20, 8.0, 1.0)] * 3
