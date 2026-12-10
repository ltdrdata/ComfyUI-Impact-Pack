import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def impact():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(
            routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import impact_pack, segs_nodes
        yield SimpleNamespace(impact_pack=impact_pack, segs_nodes=segs_nodes)


def segs_of(impact, mask):
    return impact.segs_nodes.MaskToSEGS.execute(mask, False, 1.5, False, 10, False).result[0]


@pytest.mark.parametrize("node,second", [("SegsBitwiseAndMask", "mask"), ("SegsBitwiseAndMaskForEach", "masks"),
                                         ("BitwiseAndMaskForEach", "segs"), ("SubtractMaskForEach", "segs")])
def test_a_pixelwise_segs_node_keeps_the_controlnet_put_on_each_seg(impact, node, second):
    mask = torch.zeros(1, 64, 64)
    mask[:, 10:30, 10:30] = 1.0
    mask[:, 36:56, 34:58] = 1.0
    control_image = torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(3))
    segs = impact.segs_nodes.ControlNetApplyAdvancedSEGS.doit(segs_of(impact, mask), "controlnet", 0.8, 0.0, 1.0, control_image=control_image)[0]
    other = torch.zeros(1, 64, 64)
    other[:, 14:52, 14:52] = 1.0

    out = getattr(impact.impact_pack, node).execute(segs, {"mask": other, "masks": other.repeat(2, 1, 1), "segs": segs_of(impact, other)}[second]).result[0]

    assert [seg.control_net_wrapper for seg in out[1]] == [seg.control_net_wrapper for seg in segs[1]]
    assert [np.asarray(a.cropped_mask).sum() for a in out[1]] != [np.asarray(b.cropped_mask).sum() for b in segs[1]]
