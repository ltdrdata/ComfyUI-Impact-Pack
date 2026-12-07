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
        from impact import core, segs_nodes
        yield SimpleNamespace(core=core, segs_nodes=segs_nodes)


def test_a_seg_with_a_picture_is_shown_when_the_seg_before_it_has_none(impact, tmp_path):
    picture = torch.rand(2, 32, 28, 3, generator=torch.Generator().manual_seed(1))
    without_picture = impact.core.SEG(None, np.ones((24, 24), dtype=np.float32), 0.9, (4, 4, 28, 28), (4, 4, 28, 28), "face", None)
    with_picture = impact.core.SEG(picture.numpy(), np.ones((32, 28), dtype=np.float32), 0.9, (32, 30, 60, 62), (32, 30, 60, 62), "face", None)
    node = impact.segs_nodes.SEGSPreview()
    node.output_dir = str(tmp_path)

    result = node.doit(((64, 64), [without_picture, with_picture]))

    assert len(result["ui"]["images"]) == 2
    (shown,) = result["result"][0]
    assert torch.equal(shown, picture)
