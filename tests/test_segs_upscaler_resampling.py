import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

FILTERS = {"lanczos": Image.Resampling.LANCZOS, "nearest": Image.Resampling.NEAREST,
           "bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}


@pytest.fixture
def upscale():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import segs_nodes

        def upscale(image, resampling_method, supersample, pipe):
            settings = dict(rescale_factor=2.0, resampling_method=resampling_method, supersample=supersample, rounding_modulus=8,
                            seed=0, steps=20, cfg=8.0, sampler_name="euler", scheduler="normal", denoise=0.5, feather=5,
                            inpaint_model=False, noise_mask_feather=20)
            segs = (tuple(image.shape[1:3]), [])
            if pipe:
                return segs_nodes.SEGSUpscalerPipe.doit(image, segs, (None, None, None, [], []), **settings)[0]
            return segs_nodes.SEGSUpscaler.doit(image, segs, None, None, None, positive=[], negative=[], **settings)[0]
        yield upscale


@pytest.mark.parametrize("pipe", [False, True], ids=["plain", "pipe"])
@pytest.mark.parametrize("supersample", ["true", "false"])
@pytest.mark.parametrize("resampling_method", list(FILTERS))
def test_the_picture_is_enlarged_with_the_resampling_method(upscale, resampling_method, supersample, pipe):
    pixels = np.random.default_rng(0).integers(0, 256, (24, 40, 3), dtype=np.uint8)
    picture = Image.fromarray(pixels)
    if supersample == "true":
        picture = picture.resize((640, 384), FILTERS[resampling_method])
    expected = np.asarray(picture.resize((80, 48), FILTERS[resampling_method]))

    enlarged = upscale(torch.from_numpy(pixels).float().unsqueeze(0) / 255, resampling_method, supersample, pipe)

    assert np.array_equal(np.clip(enlarged[0].numpy() * 255, 0, 255).astype(np.uint8), expected)
