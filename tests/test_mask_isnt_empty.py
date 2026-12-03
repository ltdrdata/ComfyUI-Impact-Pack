import os
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def impact():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import impact_pack, logics
        yield SimpleNamespace(isnt_empty=lambda mask: logics.ImpactNotEmptyMask.execute(mask).result[0],
                              to_binary=lambda mask, threshold: impact_pack.ToBinaryMask.execute(mask, threshold).result[0])


def mask_with(*pixels, batch=1):
    mask = torch.zeros(batch, 64, 64)
    for index, value in pixels:
        mask[index, 10, 20] = value
    return mask


def test_a_black_mask_is_empty(impact):
    assert impact.isnt_empty(mask_with()) is False
    assert impact.isnt_empty(mask_with(batch=3)) is False


@pytest.mark.parametrize("value", [1.0, 0.001])
def test_a_mask_with_one_pixel_above_zero_is_not_empty(impact, value):
    assert impact.isnt_empty(mask_with((0, value))) is True


@pytest.mark.parametrize("index", [0, 2])
def test_a_batch_is_not_empty_when_one_of_its_masks_has_a_pixel(impact, index):
    assert impact.isnt_empty(mask_with((index, 1.0), batch=3)) is True


def test_a_faint_pixel_cut_by_to_binary_mask_leaves_the_mask_empty(impact):
    faint = mask_with((0, 0.05))
    assert impact.isnt_empty(faint) is True
    assert impact.isnt_empty(impact.to_binary(faint, 20)) is False
    assert impact.isnt_empty(impact.to_binary(mask_with((0, 0.5)), 20)) is True
