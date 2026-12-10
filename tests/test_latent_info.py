import os
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def latent_info():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import logics
        yield lambda samples: tuple(logics.ImpactLatentInfo.execute({"samples": samples}).result)


def test_an_image_latent_gives_its_batch_height_width_and_channels(latent_info):
    assert latent_info(torch.zeros(2, 4, 72, 128)) == (2, 576, 1024, 4)


def test_a_video_latent_gives_the_height_and_width_of_its_frames(latent_info):
    assert latent_info(torch.zeros(1, 16, 21, 60, 104)) == (1, 480, 832, 16)
