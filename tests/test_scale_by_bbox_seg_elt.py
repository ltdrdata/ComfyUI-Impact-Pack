import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def segs_nodes():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(
            routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import segs_nodes
        yield segs_nodes


def element(segs_nodes, node, mask):
    segs = node.execute(mask, False, 3.0, False, 10, False).result[0]
    return segs_nodes.DecomposeSEGS().doit(segs)[1][0]


def test_a_box_that_reaches_the_edge_of_the_crop_keeps_its_last_row_and_column(segs_nodes):
    mask = torch.zeros(1, 48, 64)
    mask[:, 28:48, 40:64] = 1.0
    elt = element(segs_nodes, segs_nodes.MaskToSEGS, mask)

    scaled = segs_nodes.SEG_ELT_BBOX_ScaleBy.execute(elt, 1.0).result[0]

    assert tuple(scaled.bbox) == tuple(elt.bbox) == (40, 28, 64, 48)
    np.testing.assert_array_equal(scaled.cropped_mask, elt.cropped_mask)


def test_a_mask_for_each_frame_is_cleared_outside_the_scaled_box_in_every_frame(segs_nodes):
    frames = torch.zeros(2, 96, 96)
    frames[0, 30:50, 30:50] = 1.0
    frames[1, 40:60, 40:60] = 1.0
    elt = element(segs_nodes, segs_nodes.MaskToSEGS_for_AnimateDiff, frames)
    before = elt.cropped_mask.clone()

    scaled = segs_nodes.SEG_ELT_BBOX_ScaleBy.execute(elt, 0.5).result[0]

    cx, cy = elt.crop_region[:2]
    x1, y1, x2, y2 = scaled.bbox
    expected = torch.zeros_like(before)
    expected[:, y1 - cy:y2 - cy, x1 - cx:x2 - cx] = before[:, y1 - cy:y2 - cy, x1 - cx:x2 - cx]
    assert torch.equal(scaled.cropped_mask, expected)
    assert torch.equal(elt.cropped_mask, before)
