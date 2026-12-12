import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

POSITIVE = [[torch.ones(1, 77, 768), {"source": "positive"}]]


@pytest.fixture
def detail():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None,
                                                                 send_sync=Mock(), client_id="page"), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import core, impact_pack

        sampled = []

        def ksampler_wrapper(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, *args, **kwargs):
            sampled.append([(details.get("source", details.get("text")), int(cond[0, -1, 0])) for cond, details in positive])
            return latent

        patch.setattr(core.impact_sampling, "ksampler_wrapper", ksampler_wrapper)
        clip = SimpleNamespace(tokenize=lambda text: text,
                               encode_from_tokens_scheduled=lambda text: [[torch.full((1, 77, 768), len(text)), {"text": text}]])
        vae = SimpleNamespace(encode=lambda image: torch.zeros(len(image), 4, image.shape[1] // 8, image.shape[2] // 8),
                              decode=lambda samples: torch.zeros(len(samples), samples.shape[2] * 8, samples.shape[3] * 8, 3),
                              temporal_compression_decode=lambda: None, spacial_compression_decode=lambda: 8, spacial_compression_encode=lambda: 8)

        def seg(left):
            return core.SEG(None, np.ones((16, 16), np.float32), 1.0, [left, 8, left + 16, 24], [left, 8, left + 16, 24], "face")

        def detail(wildcard, node="DetailerForEach"):
            sampled.clear()
            right_then_left = [seg(40), seg(0)]
            getattr(impact_pack, node).do_detail(torch.full((1, 64, 64, 3), 0.5), ((64, 64), right_then_left), SimpleNamespace(model_options={}),
                                                  clip, vae, 64, True, 64, 0, 4, 6.0, "euler", "normal", POSITIVE, [], 0.5, 0, True, True,
                                                  wildcard_opt=wildcard)
            return sampled

        yield detail


@pytest.mark.parametrize("node", ["DetailerForEach", "DetailerForEachAutoRetry"])
@pytest.mark.parametrize("wildcard", ["[CONCAT][ASC]sun glasses[SEP]a hat", "[ASC][CONCAT]sun glasses[SEP]a hat"])
def test_concat_written_before_or_after_the_order_tag_adds_each_prompt_to_the_positive(detail, wildcard, node):
    assert detail(wildcard, node) == [[("positive", 11)], [("positive", 5)]]


def test_a_prompt_without_concat_replaces_the_positive(detail):
    assert detail("[ASC]sun glasses[SEP]a hat") == [[("sun glasses", 11)], [("a hat", 5)]]


@pytest.mark.parametrize("node", ["DetailerForEach", "DetailerForEachAutoRetry"])
@pytest.mark.parametrize("wildcard", ["[CONCAT][LAB][face] sun glasses", "[LAB][CONCAT][face] sun glasses"])
def test_concat_written_before_or_after_the_label_tag_adds_the_prompt_to_the_positive(detail, wildcard, node):
    assert detail(wildcard, node) == [[("positive", 11)], [("positive", 11)]]
