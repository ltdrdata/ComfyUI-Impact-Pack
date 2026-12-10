import os
from types import SimpleNamespace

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


@pytest.mark.parametrize("dilation", [6, -6])
def test_a_mask_for_each_frame_is_dilated_frame_by_frame(segs_nodes, dilation):
    frames = torch.zeros(3, 96, 96)
    frames[0, 30:50, 30:50] = 1.0
    frames[1, 40:60, 40:60] = 1.0
    frames[2, 36:56, 30:50] = 1.0
    segs = segs_nodes.MaskToSEGS_for_AnimateDiff.execute(frames, False, 3.0, False, 10, False).result[0]
    elt = segs_nodes.DecomposeSEGS().doit(segs)[1][0]

    dilated = segs_nodes.Dilate_SEG_ELT.execute(elt, dilation).result[0]

    assert dilated.cropped_mask.shape == elt.cropped_mask.shape == (3, 90, 90)
    for frame, mask in zip(dilated.cropped_mask, elt.cropped_mask):
        assert torch.equal(frame, segs_nodes.DilateMask.execute(mask[None], dilation).result[0][0])


@pytest.mark.parametrize("dilation", [6, -6])
def test_dilate_mask_segs_dilates_a_mask_for_each_frame_frame_by_frame(segs_nodes, dilation):
    frames = torch.zeros(3, 96, 96)
    frames[0, 30:50, 30:50] = 1.0
    frames[1, 40:60, 40:60] = 1.0
    frames[2, 36:56, 30:50] = 1.0
    segs = segs_nodes.MaskToSEGS_for_AnimateDiff.execute(frames, False, 3.0, False, 10, False).result[0]

    dilated = segs_nodes.DilateMaskInSEGS.execute(segs, dilation).result[0]

    for seg, before in zip(dilated[1], segs[1]):
        assert seg.cropped_mask.shape == before.cropped_mask.shape == (3, 90, 90)
        for frame, mask in zip(seg.cropped_mask, before.cropped_mask):
            assert torch.equal(frame, segs_nodes.DilateMask.execute(mask[None], dilation).result[0][0])
