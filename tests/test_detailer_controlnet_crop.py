from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_detailer_hooks import runtime as runtime, state as state


H, W = 96, 128
FACE = (64, 8, 112, 56), (72, 16, 104, 48)  # crop region and bbox right of and above the middle of the picture
CORNER = (80, 48, 128, 96), (88, 56, 120, 88)
NODES = ["FaceDetailer", "MaskDetailerPipe", "DetailerForEachAutoRetry", "SEGSDetailer"]
UPSCALERS = ["SEGSUpscaler", "SEGSUpscalerPipe"]


class HintRecorder(torch.nn.Module):
    """Stands in for the model of a ControlNet and keeps the hint ComfyUI gives it."""
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.hints = []

    def forward(self, hint, **kwargs):
        self.hints.append(hint)
        return {}


@pytest.fixture(scope="module")
def comfy(runtime):
    import comfy.controlnet
    from comfy_extras.nodes_controlnet import ControlNetInpaintingAliMamaApply
    from impact.segs_nodes import SEGSDetailer, SEGSUpscaler, SEGSUpscalerPipe
    from impact.animatediff_nodes import DetailerForEachPipeForAnimateDiff, SEGSDetailerForAnimateDiff
    return SimpleNamespace(controlnet=comfy.controlnet, apply=runtime.nodes.ControlNetApplyAdvanced(),
                           apply_inpaint=ControlNetInpaintingAliMamaApply.execute, segs_detailer=SEGSDetailer(),
                           upscaler=SEGSUpscaler(), upscaler_pipe=SEGSUpscalerPipe(),
                           video_detailer=DetailerForEachPipeForAnimateDiff(), video_segs_detailer=SEGSDetailerForAnimateDiff())


def picture(h, w):
    """An IMAGE whose red and green are the x and y of each pixel as fractions of the width and height."""
    ys, xs = torch.meshgrid((torch.arange(h) + .5) / h, (torch.arange(w) + .5) / w, indexing="ij")
    return torch.stack((xs, ys, torch.zeros(h, w)), dim=-1).unsqueeze(0)


def controlnet(comfy, **kwargs):
    cnet = comfy.controlnet.ControlNet(None, **kwargs)
    cnet.control_model, cnet.control_model_wrapped = HintRecorder(), None
    return cnet


def controlled(comfy, hint_sizes):
    """Apply ControlNet once per hint size, each on the conditioning of the one before, as a user chains them."""
    positive = negative = [[torch.zeros(1, 1, 8), {}]]
    for h, w in hint_sizes:
        positive, negative = comfy.apply.apply_controlnet(positive, negative, controlnet(comfy), picture(h, w), 1., 0., 1.)
    return positive, negative


def hints_seen(conditioning, latent):
    """Run the ControlNet chain of a conditioning the way ComfyUI's sampler does and return the hint each model got."""
    control = conditioning[0][1]["control"]
    recorders = []
    while control is not None:
        recorders.insert(0, control.control_model)
        control = control.previous_controlnet
    control = conditioning[0][1]["control"]
    control.pre_run(SimpleNamespace(model_sampling=SimpleNamespace(timestep=lambda t: t, calculate_input=lambda t, x: x)),
                    lambda percent: 999 * (1 - percent))
    control.get_control(torch.zeros_like(latent), torch.tensor([500.]), {"c_crossattn": torch.zeros(1, 1, 8)}, [1], {})
    control.cleanup()
    return [recorder.hints[-1] for recorder in recorders]


def misalignment(hint, pixels):
    """Mean distance, in pixels of the picture, between the places the hint and the detailed pixels show."""
    pixels = torch.nn.functional.interpolate(pixels.movedim(-1, 1), size=hint.shape[-2:], mode="bilinear")
    return max(((hint[:, 0] - pixels[:, 0]).abs().mean() * W).item(), ((hint[:, 1] - pixels[:, 1]).abs().mean() * H).item())


def detail(runtime, state, comfy, node, positive, negative, region=FACE):
    """Run a detailer node on the picture with one SEG and return what its sampler was given."""
    crop, bbox = region
    segs = ((H, W), [runtime.core.SEG(None, np.ones((crop[3] - crop[1], crop[2] - crop[0]), np.float32), 1., crop, bbox, "face")])
    image, model, vae = picture(H, W), state.arguments["model"], state.vae
    sampling = dict(seed=1, steps=1, cfg=1., sampler_name="euler", scheduler="normal", denoise=.5)
    if node == "FaceDetailer":
        detector = SimpleNamespace(setAux=lambda aux: None, detect=lambda *args, **kwargs: segs)
        runtime.pack.FaceDetailer().doit(
            image=image, model=model, clip=None, vae=vae, guide_size=64, guide_size_for=True, max_size=128,
            positive=positive, negative=negative, feather=0, noise_mask=True, force_inpaint=True, bbox_threshold=.5,
            bbox_dilation=0, bbox_crop_factor=1.5, sam_detection_hint="center-1", sam_dilation=0, sam_threshold=.93,
            sam_bbox_expansion=0, sam_mask_hint_threshold=.7, sam_mask_hint_use_negative="False", drop_size=10,
            bbox_detector=detector, wildcard="", noise_mask_feather=0, **sampling)
    elif node == "MaskDetailerPipe":
        mask = torch.zeros(1, H, W)
        mask[:, bbox[1]:bbox[3], bbox[0]:bbox[2]] = 1
        runtime.pack.MaskDetailerPipe().doit(
            image=image, mask=mask, basic_pipe=(model, None, vae, positive, negative), guide_size=96, guide_size_for=False,
            max_size=128, mask_mode=True, feather=0, crop_factor=1.5, drop_size=10, refiner_ratio=.2, batch_size=1,
            noise_mask_feather=0, **sampling)
    elif node == "DetailerForEachAutoRetry":
        runtime.pack.DetailerForEachAutoRetry().doit(
            image=image, segs=segs, model=model, clip=None, vae=vae, guide_size=64, guide_size_for=True, max_size=128,
            positive=positive, negative=negative, feather=0, noise_mask=True, force_inpaint=True, wildcard="", **sampling)
    else:
        comfy.segs_detailer.doit(
            image=image, segs=segs, guide_size=64, guide_size_for=True, max_size=128, noise_mask=True, force_inpaint=True,
            basic_pipe=(model, None, vae, positive, negative), **sampling)
    assert state.sampler.call_count == 1
    args = state.sampler.call_args.args
    return SimpleNamespace(positive=args[6], negative=args[7], latent=args[8]["samples"], pixels=state.vae.encode.call_args.args[0])


def upscale(runtime, state, comfy, node, positive, negative, rescale_factor=2.):
    crop, bbox = FACE
    segs = ((H, W), [runtime.core.SEG(None, np.ones((crop[3] - crop[1], crop[2] - crop[0]), np.float32), 1., crop, bbox, "face")])
    image, model, vae = picture(H, W), state.arguments["model"], state.vae
    encode, encoded = vae.encode.side_effect, []
    vae.encode.side_effect = lambda pixels, **kwargs: encoded.append(pixels.clone()) or encode(pixels, **kwargs)
    settings = dict(rescale_factor=rescale_factor, resampling_method="bilinear", supersample="false", rounding_modulus=8,
                    seed=1, steps=1, cfg=1., sampler_name="euler", scheduler="normal", denoise=.5, feather=0,
                    inpaint_model=False, noise_mask_feather=0)
    if node == "SEGSUpscaler":
        comfy.upscaler.doit(image=image, segs=segs, model=model, clip=None, vae=vae, positive=positive, negative=negative, **settings)
    else:
        comfy.upscaler_pipe.doit(image=image, segs=segs, basic_pipe=(model, None, vae, positive, negative), **settings)
    assert state.sampler.call_count == 1
    args = state.sampler.call_args.args
    return SimpleNamespace(positive=args[6], negative=args[7], latent=args[8]["samples"], pixels=encoded[0])


@pytest.mark.parametrize("hint_sizes", [[(H, W)], [(H // 2, W // 2)], [(H, W), (H // 2, W // 2)]],
                         ids=["one", "smaller-hint", "chain-of-two"])
@pytest.mark.parametrize("node", NODES)
def test_hint_lines_up_with_the_detailed_crop(runtime, state, comfy, node, hint_sizes):
    positive, negative = controlled(comfy, hint_sizes)

    sampled = detail(runtime, state, comfy, node, positive, negative)

    errors = [misalignment(hint, sampled.pixels) for hint in hints_seen(sampled.positive, sampled.latent)]
    assert len(errors) == len(hint_sizes) and max(errors) < 1, errors
    assert sampled.positive[0][1]["control"] is sampled.negative[0][1]["control"]


@pytest.mark.parametrize("rescale_factor", [1., 1.5, 2.])
@pytest.mark.parametrize("node", UPSCALERS)
def test_hint_lines_up_with_the_upscaled_crop(runtime, state, comfy, node, rescale_factor):
    positive, negative = controlled(comfy, [(H, W), (H // 2, W // 2)])

    sampled = upscale(runtime, state, comfy, node, positive, negative, rescale_factor)

    errors = [misalignment(hint, sampled.pixels) for hint in hints_seen(sampled.positive, sampled.latent)]
    assert len(errors) == 2 and max(errors) < 1, errors
    assert sampled.positive[0][1]["control"] is sampled.negative[0][1]["control"]


@pytest.mark.parametrize("node", UPSCALERS)
def test_conditioning_mask_lines_up_with_the_upscaled_crop(runtime, state, comfy, node):
    cond = [[torch.zeros(1, 1, 8), {}]]
    set_mask = runtime.nodes.ConditioningSetMask().append
    x_of_each_pixel, y_of_each_pixel = picture(H, W)[..., 0], picture(H, W)[..., 1]
    positive, = set_mask(cond, x_of_each_pixel, "default", 1.)
    negative, = set_mask(cond, y_of_each_pixel, "default", 1.)

    sampled = upscale(runtime, state, comfy, node, positive, negative)

    xy_hint = torch.stack((sampled.positive[0][1]["mask"], sampled.negative[0][1]["mask"]), dim=1)
    assert misalignment(xy_hint, sampled.pixels) < 1


@pytest.mark.parametrize("region", [FACE, CORNER, ((8, 8, 56, 56), (16, 16, 48, 48))], ids=["face", "corner", "top-left"])
@pytest.mark.parametrize("node", ["DetailerForEachPipeForAnimateDiff", "SEGSDetailerForAnimateDiff"])
def test_conditioning_mask_lines_up_with_the_crop_of_each_frame(runtime, state, comfy, node, region):
    cond = [[torch.zeros(1, 1, 8), {}]]
    set_mask = runtime.nodes.ConditioningSetMask().append
    positive, = set_mask(cond, picture(H, W)[..., 0], "default", 1.)
    negative, = set_mask(cond, picture(H, W)[..., 1], "default", 1.)
    crop, bbox = region
    segs = ((H, W), [runtime.core.SEG(None, np.ones((crop[3] - crop[1], crop[2] - crop[0]), np.float32), 1., crop, bbox, "face")])
    settings = dict(image_frames=picture(H, W).repeat(2, 1, 1, 1), segs=segs, guide_size=64, guide_size_for=True, max_size=128,
                    seed=1, steps=1, cfg=1., sampler_name="euler", scheduler="normal", denoise=.5, refiner_ratio=.2,
                    basic_pipe=(state.arguments["model"], None, state.vae, positive, negative))
    if node == "DetailerForEachPipeForAnimateDiff":
        comfy.video_detailer.doit(feather=0, **settings)
    else:
        comfy.video_segs_detailer.doit(**settings)

    assert state.sampler.call_count == 1
    sampled = state.sampler.call_args.args
    xy_hint = torch.stack((sampled[6][0][1]["mask"], sampled[7][0][1]["mask"]), dim=1)
    assert misalignment(xy_hint, state.vae.encode.call_args.args[0]) < 1


def test_caller_conditioning_keeps_the_whole_hint(runtime, state, comfy):
    positive, negative = controlled(comfy, [(H, W), (H // 2, W // 2)])
    chain = [positive[0][1]["control"], positive[0][1]["control"].previous_controlnet]
    originals = [(control, control.cond_hint_original, control.previous_controlnet) for control in chain]

    detail(runtime, state, comfy, "FaceDetailer", positive, negative)

    assert [positive[0][1]["control"], positive[0][1]["control"].previous_controlnet] == chain
    for control, hint, previous in originals:
        assert control.cond_hint_original is hint and control.previous_controlnet is previous
    errors = [misalignment(hint, picture(H, W)) for hint in hints_seen(positive, torch.zeros(1, 4, H // 8, W // 8))]
    assert max(errors) < 1, errors


@pytest.mark.parametrize("node", NODES + UPSCALERS)
def test_conditioning_without_controlnet_is_given_as_it_is(runtime, state, comfy, node):
    pooled = torch.ones(1, 8)
    positive = [[torch.zeros(1, 1, 8), {"pooled_output": pooled, "guidance": 3.5}]]
    negative = [[torch.zeros(1, 1, 8), {}]]

    sampled = (upscale if node in UPSCALERS else detail)(runtime, state, comfy, node, positive, negative)

    assert sampled.positive[0][1] == {"pooled_output": pooled, "guidance": 3.5}
    assert sampled.positive[0][1]["pooled_output"] is pooled
    assert sampled.negative[0][1] == {}


def test_inpaint_controlnet_mask_lines_up_with_the_detailed_crop(runtime, state, comfy):
    cond = [[torch.zeros(1, 1, 8), {}]]
    # the node gives the model 1 - mask, so a mask of 1 - x/width reaches it as x/width
    mask = 1 - picture(H, W)[..., 0]
    positive, negative = comfy.apply_inpaint(cond, cond, controlnet(comfy, concat_mask=True), None, picture(H, W), mask, 1., 0., 1.).result

    sampled = detail(runtime, state, comfy, "FaceDetailer", positive, negative)

    hint, = hints_seen(sampled.positive, sampled.latent)
    error = misalignment(torch.cat((hint[:, 3:], hint[:, 1:2]), dim=1), sampled.pixels)
    assert error < 1, error


class Wrapped:
    """Like the hint of Advanced-ControlNet's ControlNet++ or RGB SparseCtrl: a wrapper that refuses every attribute."""
    def __getattr__(self, name):
        raise AttributeError("not an image")


@pytest.mark.parametrize("kind", ["reference", "wrapped", "none"])
def test_hint_that_is_not_a_picture_is_given_as_it_is(runtime, state, comfy, kind):
    class Reference(comfy.controlnet.ControlBase):
        """Like Advanced-ControlNet's Reference ControlNet: its hint is a latent of another picture."""
        def copy(self):
            c = Reference()
            self.copy_to(c)
            return c

    if kind == "reference":
        inner, hint = Reference(), torch.rand(1, 4, 40, 40)
    else:
        inner, hint = controlnet(comfy), Wrapped() if kind == "wrapped" else None
    inner.cond_hint_original = hint
    cond = [[torch.zeros(1, 1, 8), {"control": inner}]]
    positive, negative = comfy.apply.apply_controlnet(cond, cond, controlnet(comfy), picture(H, W), 1., 0., 1.)

    sampled = detail(runtime, state, comfy, "FaceDetailer", positive, negative)

    control = sampled.positive[0][1]["control"]
    assert control.cond_hint_original.shape == (1, 3, 48, 48)
    assert control.previous_controlnet.cond_hint_original is hint


def test_inpaint_controlnet_without_mask_keeps_its_default_mask(runtime, state, comfy):
    cond = [[torch.zeros(1, 1, 8), {}]]
    positive, negative = comfy.apply.apply_controlnet(cond, cond, controlnet(comfy, concat_mask=True), picture(H, W), 1., 0., 1.)

    sampled = detail(runtime, state, comfy, "FaceDetailer", positive, negative, region=CORNER)

    hint, = hints_seen(sampled.positive, sampled.latent)
    assert misalignment(hint, sampled.pixels) < 1
    assert hint.shape[1] == 4 and (hint[:, 3] == 1).all()
