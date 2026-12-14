import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_detailer_controlnet_crop import FACE, H, W, comfy as comfy, picture
from test_detailer_hooks import runtime as runtime, state as state


class Ones(torch.nn.Module):
    dtype = torch.float32

    def __init__(self, tokens=False):
        super().__init__()
        self.tokens = tokens

    def forward(self, x, **kwargs):
        b, _, h, w = x.shape
        if self.tokens:  # Flux gives its outputs as tuples
            return {"input": (torch.ones(b, math.ceil(h / 2) * math.ceil(w / 2), 3),)}
        return {"input": [torch.ones(b, 2, h, w), torch.ones(b, 2, h // 2, w // 2)], "middle": [torch.ones(b, 2, h // 2, w // 2)]}


def controlnet(comfy, **kwargs):
    cnet = comfy.controlnet.ControlNet(None)
    cnet.control_model, cnet.control_model_wrapped = Ones(**kwargs), None
    return cnet


def left_of(x):
    mask = torch.zeros(1, H, W)
    mask[:, :, :x] = 1
    return mask


CROP_MIDDLE_X = (FACE[0][0] + FACE[0][2]) // 2


def detailed(runtime, state, comfy, applications, positive=None):
    from impact.segs_nodes import ControlNetApplyAdvancedSEGS
    crop, bbox = FACE
    segs = ((H, W), [runtime.core.SEG(None, np.ones((crop[3] - crop[1], crop[2] - crop[0]), np.float32), 1., crop, bbox, "face")])
    for cnet, attn_mask in applications:
        segs, = ControlNetApplyAdvancedSEGS.doit(segs, cnet, 1., 0., 1., control_image=picture(H, W), attn_mask=attn_mask)
    plain = [[torch.zeros(1, 1, 8), {}]]
    comfy.segs_detailer.doit(image=picture(H, W), segs=segs, guide_size=64, guide_size_for=True, max_size=128, noise_mask=True,
                             force_inpaint=True, basic_pipe=(state.arguments["model"], None, state.vae, positive or plain, plain),
                             seed=1, steps=1, cfg=1., sampler_name="euler", scheduler="normal", denoise=.5)
    args = state.sampler.call_args.args
    return SimpleNamespace(positive=args[6], negative=args[7], latent=args[8]["samples"])


def control_outputs(conditioning, latent):
    control = conditioning[0][1]["control"]
    control.pre_run(SimpleNamespace(model_sampling=SimpleNamespace(timestep=lambda t: t, calculate_input=lambda t, x: x)),
                    lambda percent: 999 * (1 - percent))
    out = control.get_control(torch.zeros_like(latent), torch.tensor([500.]), {"c_crossattn": torch.zeros(1, 1, 8)}, [1], {})
    control.cleanup()
    return out


def left_and_right_mean(x):
    return x[..., :x.shape[-1] // 2].mean().item(), x[..., x.shape[-1] // 2:].mean().item()


def test_controlnet_acts_only_inside_the_mask(runtime, state, comfy):
    given = detailed(runtime, state, comfy, [(controlnet(comfy), left_of(CROP_MIDDLE_X))])
    for conditioning in (given.positive, given.negative):
        out = control_outputs(conditioning, given.latent)
        for x in out["input"] + out["middle"]:
            assert left_and_right_mean(x) == (1., 0.), x.shape


def test_without_mask_the_controlnet_acts_on_the_whole_crop(runtime, state, comfy):
    given = detailed(runtime, state, comfy, [(controlnet(comfy), None)])
    out = control_outputs(given.positive, given.latent)
    assert all(left_and_right_mean(x) == (1., 1.) for x in out["input"] + out["middle"])


def test_mask_of_another_size_is_fitted_to_the_picture(runtime, state, comfy):
    small = torch.nn.functional.interpolate(left_of(CROP_MIDDLE_X)[None], size=(H // 2, W // 2))[0, 0]
    given = detailed(runtime, state, comfy, [(controlnet(comfy), small)])
    assert left_and_right_mean(control_outputs(given.positive, given.latent)["input"][0]) == (1., 0.)


def test_other_controlnets_keep_their_whole_output(runtime, state, comfy):
    positive, _ = comfy.apply.apply_controlnet([[torch.zeros(1, 1, 8), {}]], [[torch.zeros(1, 1, 8), {}]], controlnet(comfy), picture(H, W), 1., 0., 1.)
    given = detailed(runtime, state, comfy, [(controlnet(comfy), None), (controlnet(comfy), left_of(CROP_MIDDLE_X))], positive=positive)
    assert left_and_right_mean(control_outputs(given.positive, given.latent)["input"][0]) == (3., 2.)
    assert left_and_right_mean(control_outputs(given.negative, given.latent)["input"][0]) == (2., 1.)


def test_mask_on_the_first_of_two_controlnets(runtime, state, comfy):
    given = detailed(runtime, state, comfy, [(controlnet(comfy), left_of(CROP_MIDDLE_X)), (controlnet(comfy), None)])
    assert left_and_right_mean(control_outputs(given.positive, given.latent)["input"][0]) == (2., 1.)


def test_outputs_of_a_transformer_controlnet_are_masked_by_patch(runtime, state, comfy):
    given = detailed(runtime, state, comfy, [(controlnet(comfy, tokens=True), left_of(CROP_MIDDLE_X))])
    rows, columns = math.ceil(given.latent.shape[-2] / 2), math.ceil(given.latent.shape[-1] / 2)
    tokens = control_outputs(given.positive, given.latent)["input"][0]
    assert left_and_right_mean(tokens.reshape(1, rows, columns, 3).movedim(-1, 1)) == (1., 0.)


def test_output_that_does_not_fit_the_latent_is_refused(runtime, state, comfy):
    cnet = controlnet(comfy, tokens=True)
    cnet.control_model.forward = lambda x, **kwargs: {"input": [torch.ones(1, 7, 3)]}
    given = detailed(runtime, state, comfy, [(cnet, left_of(CROP_MIDDLE_X))])
    with pytest.raises(ValueError, match="attn_mask"):
        control_outputs(given.positive, given.latent)


def advanced_controlnet_apply(seen, converted):
    """Advanced-ControlNet's Apply node: with the method it had before 1.6.0, or converted to the V3 schema as in 1.6.0."""
    from comfy_api.latest import io

    class Before:
        def apply_controlnet(self, positive, negative, **kwargs):
            seen.update(kwargs)
            return positive, negative, None

    class Converted:
        @classmethod
        def execute(cls, positive, negative, **kwargs):
            seen.update(kwargs)
            return io.NodeOutput(positive, negative, None)

    return Converted if converted else Before


@pytest.mark.parametrize("converted", [False, True], ids=["before-v3", "v3"])
def test_video_detailer_hands_the_mask_to_advanced_controlnet(runtime, monkeypatch, comfy, converted):
    seen = {}
    monkeypatch.setitem(runtime.nodes.NODE_CLASS_MAPPINGS, "ACN_AdvancedControlNetApply", advanced_controlnet_apply(seen, converted))
    crop = FACE[0]
    wrapper = runtime.core.ControlNetAdvancedWrapper(controlnet(comfy), 1., 0., 1., None, original_size=(H, W), crop_region=crop,
                                                     control_image=picture(H, W), attn_mask=left_of(CROP_MIDDLE_X))
    plain = [[torch.zeros(1, 1, 8), {}]]
    wrapper.apply(plain, plain, picture(crop[3] - crop[1], crop[2] - crop[0]), use_acn=True)
    assert seen["mask_optional"].shape == (1, crop[3] - crop[1], crop[2] - crop[0]) and left_and_right_mean(seen["mask_optional"]) == (1., 0.)


@pytest.mark.parametrize("converted", [False, True], ids=["before-v3", "v3"])
def test_video_detailer_hands_a_controlnet_without_mask_to_advanced_controlnet(runtime, monkeypatch, comfy, converted):
    seen = {}
    monkeypatch.setitem(runtime.nodes.NODE_CLASS_MAPPINGS, "ACN_AdvancedControlNetApply", advanced_controlnet_apply(seen, converted))
    crop = FACE[0]
    cnet = controlnet(comfy)
    wrapper = runtime.core.ControlNetWrapper(cnet, .5, None, original_size=(H, W), crop_region=crop, control_image=picture(H, W))
    plain = [[torch.zeros(1, 1, 8), {}]]
    wrapper.apply(plain, plain, picture(crop[3] - crop[1], crop[2] - crop[0]), use_acn=True)
    assert seen["control_net"] is cnet and seen["strength"] == .5
    assert seen["image"].shape == (1, crop[3] - crop[1], crop[2] - crop[0], 3)
