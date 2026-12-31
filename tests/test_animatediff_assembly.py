import functools
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def core():
    comfy_root = Path(os.environ.get("COMFYUI_ROOT", ROOT.parents[1]))
    assert (comfy_root / "nodes.py").is_file(), "Set COMFYUI_ROOT to a ComfyUI checkout with dependencies installed"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(comfy_root))
        patch.syspath_prepend(str(ROOT / "modules"))
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        yield importlib.import_module("impact.core")


def case(core, monkeypatch, frames=4, mask=None, *, dtype=torch.float32, size=(48, 32)):
    width, height = size
    colors = np.arange(1, frames * 3 + 1, dtype=np.float32).reshape(frames, 1, 1, 3) * 4 / 255
    images = np.broadcast_to(colors, (frames, 16, 24, 3)).copy()
    latent_height, latent_width = height // 8, width // 8
    encoded = torch.arange(frames * 4 * latent_height * latent_width, dtype=dtype).reshape(frames, 4, latent_height, latent_width) / 512
    decoded = np.broadcast_to(colors[..., ::-1], (frames, height, width, 3)).copy()
    vae = SimpleNamespace(
        encode=Mock(side_effect=[frame[None].clone() for frame in encoded]),
        decode=Mock(side_effect=[torch.from_numpy(frame[None]).clone() for frame in decoded]),
        spacial_compression_encode=lambda: 8,
    )

    def sample(*args, **kwargs):
        latent = args[8]
        return dict(latent, samples=latent["samples"] + 0.25)

    sampler = Mock(side_effect=sample)
    monkeypatch.setattr(core.impact_sampling, "ksampler_wrapper", sampler)
    state = SimpleNamespace(images=images, encoded=encoded, decoded=decoded, vae=vae, sampler=sampler)
    state.arguments = dict(image_frames=images, model=SimpleNamespace(model_options={}),
                           clip=object(), vae=vae, guide_size=32, guide_size_for_bbox=False,
                           max_size=64, bbox=(0, 0, 24, 16), seed=632, steps=3, cfg=2.5,
                           sampler_name="euler", scheduler="normal", positive=[], negative=[],
                           denoise=0.4, noise_mask=mask if mask is not None else torch.ones(frames, 16, 24))
    return state


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("frames,mask_count,layout", [
    (1, 1, "2d"), (4, 1, "2d"), (4, 1, "batch"),
    (4, 4, "batch"), (4, 4, "nhwc"), (4, 2, "batch"), (4, 6, "batch"),
])
def test_pixels_shapes_order_and_inputs_are_preserved(core, monkeypatch, dtype, frames, mask_count, layout):
    masks = torch.zeros(mask_count, 16, 24, dtype=dtype)
    for index in range(mask_count):
        masks[index, 2:12, index * 4:index * 4 + 3] = 0.5
    if mask_count not in (1, frames):
        masks[0] = 0
    if layout == "2d":
        supplied = masks[0].numpy()
    elif layout == "nhwc":
        supplied = masks.transpose(1, 2).contiguous().transpose(1, 2)[..., None]
        assert not supplied.is_contiguous()
    else:
        supplied = masks
    before = torch.as_tensor(supplied).clone()
    state = case(core, monkeypatch, frames, supplied, dtype=dtype)
    original_images = state.images.copy()
    output, cnet_images = core.enhance_detail_for_animatediff(**state.arguments)

    expected_mask = torch.nn.functional.interpolate(masks[:, None], (32, 48), mode="bilinear", align_corners=False)[:, 0]
    if mask_count not in (1, frames):
        expected_mask = ((expected_mask[1:] * 255).to(torch.uint8).amax(dim=0) / 255 > 0.1).float()
        expected_mask = expected_mask.expand(frames, -1, -1)
    state.sampler.assert_called_once()
    latent = state.sampler.call_args.args[8]
    torch.testing.assert_close(latent["noise_mask"], expected_mask, rtol=0, atol=0)
    torch.testing.assert_close(latent["samples"], state.encoded, rtol=0, atol=0)
    expected_inputs = torch.from_numpy(original_images[:, :1, :1]).expand(-1, 32, 48, -1)
    assert state.vae.encode.call_count == state.vae.decode.call_count == frames
    for index in range(frames):
        torch.testing.assert_close(state.vae.encode.call_args_list[index].args[0], expected_inputs[index:index + 1], rtol=0, atol=0)
        torch.testing.assert_close(state.vae.decode.call_args_list[index].args[0], state.encoded[index:index + 1] + 0.25, rtol=0, atol=0)
    expected_output = torch.from_numpy(state.decoded[:, :1, :1]).expand(-1, 16, 24, -1)
    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    assert cnet_images is None
    torch.testing.assert_close(torch.as_tensor(supplied), before, rtol=0, atol=0)
    np.testing.assert_array_equal(state.images, original_images)


@pytest.mark.parametrize("batches,count", [("masks", 4), ("masks", 16), ("latents", 4), ("latents", 16), ("both", 4)])
def test_pre_sampling_concatenation_copies_at_most_one_batch(core, monkeypatch, count, batches):
    frames = 1 if batches == "masks" else count
    mask_count = 1 if batches == "latents" else count
    state = case(core, monkeypatch, frames, torch.ones(mask_count, 16, 24))

    class SamplingBoundary(Exception):
        pass

    def stop_before_sampling(*args, **kwargs):
        raise SamplingBoundary

    monkeypatch.setattr(core.impact_sampling, "ksampler_wrapper", stop_before_sampling)
    # Baseline: PyTorch 2.10 CPU. Verify profiler accounting after upgrades.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        with pytest.raises(SamplingBoundary):
            core.enhance_detail_for_animatediff(**state.arguments)
    copied_bytes = sum(event.cpu_memory_usage for event in profile.events() if event.name == "aten::cat")
    mask_elements = mask_count * 32 * 48 if mask_count > 1 else 0
    latent_elements = frames * 4 * 4 * 6 if frames > 1 else 0
    batch_bytes = (mask_elements + latent_elements) * state.encoded.element_size()
    assert copied_bytes <= batch_bytes, f"Pre-sampling concatenation copied {copied_bytes} bytes; one batch is {batch_bytes}"


def test_mismatched_soft_masks_keep_existing_bytewise_union(core, monkeypatch):
    masks = np.zeros((3, 16, 24), dtype=np.float32)
    masks[0, 2:6, 1:5] = 1.0
    masks[1, 2:6, 8:12] = 16.25 / 255
    masks[2, 2:6, 8:12] = 10.25 / 255
    masks[1, 8:12, 1:5] = 25.25 / 255
    masks[2, 8:12, 8:12] = 26.25 / 255
    original = masks.copy()
    state = case(core, monkeypatch, mask=masks, size=(24, 16))
    state.arguments["guide_size"] = 16
    core.enhance_detail_for_animatediff(**state.arguments)
    expected = torch.zeros(4, 16, 24)
    expected[:, 2:6, 8:12] = 1
    expected[:, 8:12, 8:12] = 1
    torch.testing.assert_close(state.sampler.call_args.args[8]["noise_mask"], expected, rtol=0, atol=0)
    np.testing.assert_array_equal(masks, original)


@pytest.mark.parametrize("already_patched", [False, True])
def test_default_feather_preserves_mask_pixels_and_model_selection(core, monkeypatch, already_patched):
    from torchvision.transforms.functional import gaussian_blur

    masks = torch.zeros(4, 16, 24)
    for index in range(4):
        masks[index, 2:12, index * 4:index * 4 + 3] = 0.75
    before = masks.clone()
    state = case(core, monkeypatch, mask=masks.numpy())
    state.arguments["noise_mask_feather"] = 20
    model = state.arguments["model"]
    if already_patched:
        model.model_options["denoise_mask_function"] = object()
    patched_model = SimpleNamespace(model_options={"denoise_mask_function": object()})
    apply_diffusion = Mock(return_value=patched_model)
    monkeypatch.setattr(core.utils, "apply_differential_diffusion", apply_diffusion)
    core.enhance_detail_for_animatediff(**state.arguments)
    blurred = gaussian_blur(before[:, None], [9, 9], [10.0, 10.0])
    expected = torch.nn.functional.interpolate(blurred, (32, 48), mode="bilinear", align_corners=False)[:, 0]
    torch.testing.assert_close(state.sampler.call_args.args[8]["noise_mask"], expected, rtol=0, atol=0)
    if already_patched:
        apply_diffusion.assert_not_called()
    else:
        apply_diffusion.assert_called_once_with(model)
    assert state.sampler.call_args.args[0] is (model if already_patched else patched_model)
    torch.testing.assert_close(masks, before, rtol=0, atol=0)


def test_callbacks_and_sampler_arguments_are_preserved(core, monkeypatch):
    state = case(core, monkeypatch, size=(40, 24))
    custom_sampler, scheduler_func = object(), object()
    refiner = [object() for _ in range(4)]
    conditioning = [object(), object()]
    control_images = [object()]

    class Hook:
        def touch_scaled_size(self, width, height):
            assert (width, height) == (48, 32)
            return 40, 24

        def get_custom_sampler(self):
            return custom_sampler

        def post_encode(self, latent):
            torch.testing.assert_close(latent["samples"], state.encoded, rtol=0, atol=0)
            assert latent["noise_mask"].shape == (4, 24, 40)
            return dict(latent, samples=latent["samples"] + 1)

        def pre_decode(self, latent):
            torch.testing.assert_close(latent["samples"], state.encoded + 1.25, rtol=0, atol=0)
            return dict(latent, samples=latent["samples"] + 2)

        def post_decode(self, images):
            torch.testing.assert_close(images, torch.from_numpy(state.decoded), rtol=0, atol=0)
            return images * 0.5

    class Control:
        def apply(self, positive, negative, images, mask, *, use_acn):
            assert positive is state.arguments["positive"] and negative is state.arguments["negative"]
            assert use_acn is True
            torch.testing.assert_close(images, torch.from_numpy(state.images))
            torch.testing.assert_close(mask, state.arguments["noise_mask"])
            return *conditioning, control_images

    state.arguments.update(detailer_hook=Hook(), control_net_wrapper=Control(),
                           refiner_ratio=0.3, refiner_model=refiner[0], refiner_clip=refiner[1],
                           refiner_positive=refiner[2], refiner_negative=refiner[3], scheduler_func=scheduler_func)
    output, images = core.enhance_detail_for_animatediff(**state.arguments)
    assert images is control_images
    state.sampler.assert_called_once()
    args, kwargs = state.sampler.call_args
    assert args[:8] == (state.arguments["model"], 632, 3, 2.5, "euler", "normal", *conditioning)
    assert args[9:] == (0.4, 0.3, *refiner)
    assert kwargs == dict(scheduler_func=scheduler_func, sampler_opt=custom_sampler)
    expected_inputs = torch.from_numpy(state.images[:, :1, :1]).expand(-1, 24, 40, -1)
    assert state.vae.encode.call_count == state.vae.decode.call_count == 4
    for index in range(4):
        torch.testing.assert_close(state.vae.encode.call_args_list[index].args[0], expected_inputs[index:index + 1], rtol=0, atol=0)
        torch.testing.assert_close(state.vae.decode.call_args_list[index].args[0], state.encoded[index:index + 1] + 3.25, rtol=0, atol=0)
    expected_output = torch.from_numpy(state.decoded[:, :1, :1]).expand(-1, 16, 24, -1) * 0.5
    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)


def test_encode_failure_never_samples_a_partial_batch(core, monkeypatch):
    state = case(core, monkeypatch)
    state.vae.encode.side_effect = [state.encoded[:1], RuntimeError("controlled VAE failure")]
    with pytest.raises(RuntimeError, match="controlled VAE failure"):
        core.enhance_detail_for_animatediff(**state.arguments)
    assert state.vae.encode.call_count == 2
    state.sampler.assert_not_called()
    state.vae.decode.assert_not_called()


@pytest.mark.parametrize("guide,max_size,size", [(16, 96, (48, 32)), (64, 72, (72, 48)), (4, 64, (24, 16))])
def test_bbox_guide_clamp_and_force_inpaint(core, monkeypatch, guide, max_size, size):
    state = case(core, monkeypatch, size=size)
    state.arguments.update(bbox=(8, 4, 16, 12), guide_size_for_bbox=True,
                           guide_size=guide, max_size=max_size)
    output, _ = core.enhance_detail_for_animatediff(**state.arguments)
    width, height = size
    assert state.sampler.call_args.args[8]["noise_mask"].shape == (4, height, width)
    expected = torch.from_numpy(state.images[:, :1, :1]).expand(-1, height, width, -1)
    for index, call in enumerate(state.vae.encode.call_args_list):
        torch.testing.assert_close(call.args[0], expected[index:index + 1], rtol=0, atol=0)
    assert output.shape == (4, 16, 24, 3)


@pytest.fixture(scope="module")
def detailer_nodes(core):
    from aiohttp import web
    from server import PromptServer

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PromptServer, "instance", SimpleNamespace(
            routes=web.RouteTableDef(), add_on_prompt_handler=Mock()), raising=False)
        from impact import animatediff_nodes, detectors, segs_nodes
        yield animatediff_nodes, detectors, segs_nodes


@pytest.mark.parametrize("source", ["mask", "Pivot SEGS", "Don't combine", "Combine neighboring frames", "tiles", "tiles-control"])
def test_tutorial_segs_to_detailer_to_paste(core, detailer_nodes, monkeypatch, source):
    from torchvision.transforms.functional import gaussian_blur

    animatediff, detectors, segs_nodes = detailer_nodes
    frames = torch.tensor([0.1, 0.2, 0.3]).reshape(3, 1, 1, 1).expand(3, 64, 96, 3).clone()
    frames[..., 0] = torch.arange(96) / 128
    frames[..., 1] = torch.arange(64)[:, None] / 128
    original = frames.clone()
    masks = torch.zeros(3, 64, 96)
    for index in range(3):
        masks[index, 16:40, 8 + index * 8:32 + index * 8] = 1
    tiled = source.startswith("tiles")
    if tiled:
        segs = segs_nodes.MakeTileSEGS.doit(frames, 64, 1.5, 8, 0)[0]
        assert len(segs[1]) == 2
    elif source == "mask":
        segs = segs_nodes.MaskToSEGS.doit(masks[:1], False, 1.5, False, 10)[0]
    else:
        detected = [segs_nodes.MaskToSEGS.doit(mask, False, 1.5, False, 10)[0] for mask in masks]
        detector = SimpleNamespace(detect=Mock(side_effect=detected))
        segs = detectors.SimpleDetectorForAnimateDiff.detect(
            detector, frames, 0.5, 0, 1.5, 10, 0.5, 0, 0, 0.7,
            masking_mode=source, segs_pivot="Combined mask")[0]
        assert detector.detect.call_count == 3
    assert segs[1]
    before_masks = [torch.as_tensor(seg.cropped_mask).clone() for seg in segs[1]]
    if source == "tiles-control":
        control = object()
        conditioning = [object(), object()]
        apply_control = Mock(return_value=(*conditioning, None))
        monkeypatch.setitem(core.nodes.NODE_CLASS_MAPPINGS, "ACN_AdvancedControlNetApply",
                            Mock(return_value=SimpleNamespace(apply_controlnet=apply_control)))
        control_image = torch.zeros_like(frames)
        control_image[:, :, ::2, 0] = 1
        control_image[:, ::2, :, 1] = 1
        control_before = control_image.clone()
        segs = segs_nodes.ControlNetApplySEGS.doit(segs, control, 1.0, control_image=control_image)[0]

    encoded_count = 0

    def encode(image):
        nonlocal encoded_count
        encoded_count += 1
        return torch.full((1, 4, image.shape[1] // 8, image.shape[2] // 8), encoded_count / 16)

    def decode(latent):
        color = latent[0, 0, 0, 0].item() * 16 * 16 / 255
        return torch.full((1, latent.shape[2] * 8, latent.shape[3] * 8, 3), color)

    vae = SimpleNamespace(encode=Mock(side_effect=encode), decode=Mock(side_effect=decode), spacial_compression_encode=lambda: 8)
    sampler = Mock(side_effect=lambda *args, **kwargs: dict(args[8], samples=args[8]["samples"] + 0.25))
    monkeypatch.setattr(core.impact_sampling, "ksampler_wrapper", sampler)
    enhance = Mock(wraps=core.enhance_detail_for_animatediff)
    monkeypatch.setattr(core, "enhance_detail_for_animatediff", enhance)
    model = SimpleNamespace(model_options={"denoise_mask_function": object()})
    pipe = model, object(), vae, [], []
    arguments = dict(image_frames=frames, segs=segs, guide_size=64, guide_size_for=True,
                     max_size=96, seed=632, steps=20, cfg=8, sampler_name="euler",
                     scheduler="normal", denoise=0.8, basic_pipe=pipe, refiner_ratio=0.2,
                     noise_mask_feather=20)
    if tiled:
        output, enhanced, returned_pipe, cnet_images = animatediff.DetailerForEachPipeForAnimateDiff.doit(**arguments, feather=5)
        assert returned_pipe is pipe
    else:
        enhanced, _ = animatediff.SEGSDetailerForAnimateDiff().doit(**arguments)
        output = segs_nodes.SEGSPaste.doit(frames, enhanced, feather=5)[0]

    expected = original.clone()
    assert len(enhanced[1]) == enhance.call_count == sampler.call_count == len(segs[1])
    assert vae.encode.call_count == vae.decode.call_count == 3 * len(segs[1])
    if source == "tiles-control":
        assert apply_control.call_count == len(cnet_images) == len(segs[1])
    for index, (seg, result, mask) in enumerate(zip(segs[1], enhanced[1], before_masks)):
        assert (result.crop_region, result.bbox, result.label, result.confidence) == (
            seg.crop_region, seg.bbox, seg.label, seg.confidence)
        torch.testing.assert_close(torch.as_tensor(result.cropped_mask), mask, rtol=0, atol=0)
        mask_batch = mask[None] if mask.ndim == 2 else mask
        height, width = vae.encode.call_args_list[index * 3].args[0].shape[1:3]
        kernel = 41 if tiled else 19
        blurred = gaussian_blur(mask_batch[:, None], [kernel, kernel], [10.0, 10.0])
        expected_noise = torch.nn.functional.interpolate(blurred, (height, width), mode="bilinear", align_corners=False)[:, 0]
        torch.testing.assert_close(sampler.call_args_list[index].args[8]["noise_mask"], expected_noise, rtol=0, atol=0)
        alpha = gaussian_blur(mask_batch[:, None], [11, 11], [10.0, 10.0]).movedim(1, -1)
        colors = torch.arange(index * 3 + 5, index * 3 + 8).float().reshape(3, 1, 1, 1) * 16 / 255
        x1, y1, x2, y2 = seg.crop_region
        np.testing.assert_array_equal(enhance.call_args_list[index].args[0],
                                      expected[:, y1:y2, x1:x2].numpy())
        if source == "tiles-control":
            kwargs = apply_control.call_args_list[index].kwargs
            assert kwargs["positive"] == kwargs["negative"] == []
            assert kwargs["control_net"] is control
            assert (kwargs["strength"], kwargs["start_percent"], kwargs["end_percent"]) == (1.0, 0.0, 1.0)
            torch.testing.assert_close(kwargs["image"], control_before[:, y1:y2, x1:x2], rtol=0, atol=0)
            assert sampler.call_args_list[index].args[6:8] == tuple(conditioning)
            torch.testing.assert_close(cnet_images[index], kwargs["image"], rtol=0, atol=0)
        torch.testing.assert_close(torch.from_numpy(result.cropped_image), colors.expand(3, y2 - y1, x2 - x1, 3), rtol=0, atol=0)
        expected[:, y1:y2, x1:x2] = colors * alpha + expected[:, y1:y2, x1:x2] * (1 - alpha)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(frames, original, rtol=0, atol=0)
    for seg, mask in zip(segs[1], before_masks):
        torch.testing.assert_close(torch.as_tensor(seg.cropped_mask), mask, rtol=0, atol=0)
    if source == "tiles-control":
        torch.testing.assert_close(control_image, control_before, rtol=0, atol=0)


class ExactDenoiserOfUnitGaussianLatents(torch.nn.Module):
    dtype = torch.float32

    def __init__(self, sigma):
        super().__init__()
        self.sigma = sigma

    def forward(self, x, timesteps, **kwargs):
        sigma = self.sigma(timesteps).reshape(-1, 1, 1, 1)
        return x * sigma / torch.sqrt(sigma ** 2 + 1)


class DenoiserThatLooksAround(ExactDenoiserOfUnitGaussianLatents):
    """What it makes of a place depends on the places around it, as it does with a diffusion model."""

    def forward(self, x, timesteps, **kwargs):
        return super().forward(torch.nn.functional.avg_pool2d(x, 3, 1, 1), timesteps, **kwargs)


@pytest.fixture
def video(core, detailer_nodes, monkeypatch, tmp_path):
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models_base
    from comfy_extras.nodes_mask import LatentCompositeMasked
    from impact import hooks
    from impact.impact_pack import DetailerForEachPipe
    from server import PromptServer

    monkeypatch.setitem(core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    monkeypatch.setattr(hooks.folder_paths, "get_temp_directory", lambda: str(tmp_path))
    shown = Mock()
    monkeypatch.setattr(PromptServer.instance, "send_sync", shown, raising=False)

    def model(denoiser=ExactDenoiserOfUnitGaussianLatents, kind="EPS", latent_format=comfy.latent_formats.LatentFormat):
        config = comfy.supported_models_base.BASE({"disable_unet_model_creation": True})
        config.latent_format = latent_format()
        base = comfy.model_base.BaseModel(config, model_type=comfy.model_base.ModelType[kind])
        base.diffusion_model = denoiser(base.model_sampling.sigma)
        return comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    vae = SimpleNamespace(encode=lambda image: torch.nn.functional.interpolate(image.movedim(-1, 1), scale_factor=1 / 8).repeat(1, 2, 1, 1)[:, :4],
                          decode=lambda latent: torch.nn.functional.interpolate(latent[:, :3], scale_factor=8).movedim(1, -1),
                          spacial_compression_encode=lambda: 8)
    cond = [[torch.zeros(1, 1, 8), {}]]
    whole, right_half = np.ones((64, 64), np.float32), np.repeat([0.0, 1.0], 32).astype(np.float32) * np.ones((64, 1), np.float32)

    def detail(hook=None, sampler_name="euler", refiner_ratio=None, picture=False, scheduler_func=None, mask=whole, noise_mask_feather=0, denoiser=ExactDenoiserOfUnitGaussianLatents,
               kind="EPS", models=None, steps=5, scheduler="normal", denoise=0.5):
        of_the_detailer, of_the_refiner = models or (model(denoiser, kind), model(denoiser, kind))
        pipe = of_the_detailer, object(), vae, cond, cond
        refiner = None if refiner_ratio is None else (of_the_refiner, object(), vae, cond, cond)
        regions = [core.SEG(None, mask, 1.0, box, box, "tile") for box in ((0, 0, 64, 64), (64, 0, 128, 64))]
        if picture:
            return DetailerForEachPipe().doit(
                torch.full((1, 64, 128, 3), 0.25), ((64, 128), regions), 64, True, 64, 1, steps, 1.0, sampler_name, scheduler, denoise, 0, True, True, pipe, "",
                refiner_ratio=refiner_ratio, detailer_hook=hook, refiner_basic_pipe_opt=refiner, noise_mask_feather=noise_mask_feather, scheduler_func_opt=scheduler_func)[0]
        return detailer_nodes[0].DetailerForEachPipeForAnimateDiff.doit(
            torch.full((3, 64, 128, 3), 0.25), ((64, 128), regions), 64, True, 64, 1, steps, 1.0, sampler_name, scheduler, denoise, 0, pipe,
            refiner_ratio=refiner_ratio, detailer_hook=hook, refiner_basic_pipe_opt=refiner, noise_mask_feather=noise_mask_feather, scheduler_func_opt=scheduler_func)[0]

    other_hooks = {"CoreML": hooks.CoreMLHook("512x512"), "Preview": hooks.PreviewDetailerHook("1", 95),
                   "VariationNoise": hooks.VariationNoiseDetailerHookProvider(3, 0.5)}
    return SimpleNamespace(detail=detail, model=model, cond=cond, hooks=hooks, other_hooks=other_hooks, shown=shown, whole=whole, right_half=right_half)


def painter(value):
    import comfy.samplers
    calls = []

    def paint(model, x, sigmas, **kwargs):
        calls.append(sigmas.tolist())
        return torch.full_like(x, value)

    return comfy.samplers.KSAMPLER(paint), calls


@pytest.mark.parametrize("before,after", [
    ([], []), ([], ["CoreML"]), (["CoreML"], []), ([], ["Preview"]), (["VariationNoise"], []), (["Preview", "CoreML"], ["VariationNoise"]),
], ids=["alone", "before CoreML", "after CoreML", "before Preview", "after VariationNoise", "between three"])
def test_the_video_detailer_draws_every_region_of_every_frame_with_the_sampler_of_its_hook(video, before, after):
    sampler, calls = painter(0.75)
    hook = video.hooks.CustomSamplerDetailerHookProvider(sampler)
    for name in before:
        hook = video.hooks.DetailerHookCombine(video.other_hooks[name], hook)
    for name in after:
        hook = video.hooks.DetailerHookCombine(hook, video.other_hooks[name])

    frames = video.detail(hook)

    torch.testing.assert_close(frames, torch.full((3, 64, 128, 3), 0.75), rtol=0, atol=1 / 255)
    assert len(calls) == 2
    assert video.shown.call_count == (2 if "Preview" in before + after else 0)


def test_the_refiner_of_the_video_detailer_samples_its_steps_with_the_sampler_of_the_hook_too(video):
    sampler, calls = painter(0.75)

    video.detail(video.hooks.CustomSamplerDetailerHookProvider(sampler), refiner_ratio=0.4)

    assert [len(sigmas) - 1 for sigmas in calls] == [3, 2, 3, 2]


def test_the_sampler_name_of_the_video_detailer_changes_nothing_with_a_sampler_in_the_hook(video):
    given = []
    for sampler_name in ("euler", "dpm_2"):
        sampler, calls = painter(0.75)
        video.detail(video.hooks.CustomSamplerDetailerHookProvider(sampler), sampler_name)
        given.append(calls)

    assert len(given[0]) == 2 and given[0] == given[1]


@pytest.mark.parametrize("name", ["CoreML", "Preview", "VariationNoise"])
def test_a_hook_without_a_sampler_leaves_the_frames_of_the_video_detailer_as_they_are_without_a_hook(video, name):
    assert torch.equal(video.detail(video.other_hooks[name]), video.detail())


SDE_SAMPLERS = ["dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu"]


def sampler_hook(video, sampler_name, **options):
    import comfy.samplers
    return video.hooks.CustomSamplerDetailerHookProvider(comfy.samplers.ksampler(sampler_name, options))


def hook_of_the_bare_sampler(video, sampler_name, **options):
    import comfy.samplers
    from comfy.k_diffusion import sampling
    return video.hooks.CustomSamplerDetailerHookProvider(
        comfy.samplers.KSAMPLER(lambda *args, **kwargs: getattr(sampling, f"sample_{sampler_name}")(*args, **options, **kwargs)))


@pytest.mark.parametrize("picture", [False, True], ids=["video", "picture"])
@pytest.mark.parametrize("refiner_ratio", [0.2, 0.4], ids=["refiner of 1 step", "refiner of 2 steps"])
@pytest.mark.parametrize("sampler_name", SDE_SAMPLERS)
def test_an_sde_sampler_in_the_hook_draws_with_a_refiner_what_it_draws_as_the_sampler_name(video, sampler_name, refiner_ratio, picture):
    by_name = video.detail(sampler_name=sampler_name, refiner_ratio=refiner_ratio, picture=picture)

    assert torch.equal(video.detail(sampler_hook(video, sampler_name), refiner_ratio=refiner_ratio, picture=picture), by_name)


def test_an_sde_sampler_in_the_hook_keeps_its_options_with_a_refiner(video):
    without_noise = video.detail(sampler_hook(video, "dpmpp_sde", eta=0.0), refiner_ratio=0.4)

    assert torch.equal(without_noise, video.detail(hook_of_the_bare_sampler(video, "dpmpp_sde", eta=0.0), refiner_ratio=0.4))


@pytest.mark.parametrize("picture", [False, True], ids=["video", "picture"])
@pytest.mark.parametrize("sampler_name", SDE_SAMPLERS)
def test_an_sde_sampler_in_the_hook_draws_without_a_refiner_as_the_sampler_itself_does(video, sampler_name, picture):
    frames = video.detail(sampler_hook(video, sampler_name), picture=picture)

    assert torch.equal(frames, video.detail(hook_of_the_bare_sampler(video, sampler_name), picture=picture))


@pytest.mark.parametrize("picture", [False, True], ids=["video", "picture"])
@pytest.mark.parametrize("refiner_ratio,steps_of_the_schedule", [(0.0, 10), (0.4, 8)], ids=["ratio 0", "schedule that ends before the refiner"])
@pytest.mark.parametrize("sampler_name", ["dpmpp_sde", "dpmpp_2m_sde", "dpmpp_3m_sde"])
def test_a_refiner_without_a_step_leaves_the_frames_of_an_sde_sampler_in_the_hook_as_they_are_without_a_refiner(video, sampler_name, refiner_ratio, steps_of_the_schedule, picture):
    def schedule(model, sampler_name, steps):
        import comfy.samplers
        return comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "normal", steps_of_the_schedule)

    frames = video.detail(sampler_hook(video, sampler_name), refiner_ratio=refiner_ratio, picture=picture, scheduler_func=schedule)

    assert torch.equal(frames, video.detail(sampler_hook(video, sampler_name), picture=picture, scheduler_func=schedule))


@pytest.mark.parametrize("around", [False, True], ids=["of its own", "around the one of ComfyUI"])
def test_a_function_of_another_pack_with_the_name_of_an_sde_sampler_is_called_with_a_refiner_and_given_no_noise(video, around):
    import comfy.samplers
    from comfy.k_diffusion import sampling
    calls = []

    def sample_dpmpp_2m_sde(model, x, sigmas, extra_args=None, callback=None, disable=None, **others):
        calls.append(others)
        return torch.full_like(x, 0.75)

    function = functools.wraps(sampling.sample_dpmpp_2m_sde)(sample_dpmpp_2m_sde) if around else sample_dpmpp_2m_sde
    frames = video.detail(video.hooks.CustomSamplerDetailerHookProvider(comfy.samplers.KSAMPLER(function)), refiner_ratio=0.4)

    assert calls == [{}] * 4
    torch.testing.assert_close(frames, torch.full((3, 64, 128, 3), 0.75), rtol=0, atol=1 / 255)


def test_a_sampler_class_of_another_pack_with_an_sde_sampler_samples_with_a_refiner_and_keeps_its_options(video):
    import comfy.samplers
    from comfy.k_diffusion import sampling
    seen = []

    class Sampler(comfy.samplers.KSAMPLER):
        def sample(self, *args, **kwargs):
            seen.append((self.extra_options, self.inpaint_options))
            return super().sample(*args, **kwargs)

    sampler = Sampler(sampling.sample_dpmpp_2m_sde, {"s_noise": 0.5}, {"random": True})
    frames = video.detail(video.hooks.CustomSamplerDetailerHookProvider(sampler), refiner_ratio=0.4)

    assert seen == [({"s_noise": 0.5}, {"random": True})] * 4
    assert torch.equal(frames, video.detail(sampler_hook(video, "dpmpp_2m_sde", s_noise=0.5), refiner_ratio=0.4))
    assert sampler.sampler_function is sampling.sample_dpmpp_2m_sde


def test_a_sampler_without_a_sampler_function_samples_with_a_refiner(video):
    import comfy.samplers

    class Sampler(comfy.samplers.Sampler):
        def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            return torch.full_like(noise, 0.75)

    frames = video.detail(video.hooks.CustomSamplerDetailerHookProvider(Sampler()), refiner_ratio=0.4)

    torch.testing.assert_close(frames, torch.full((3, 64, 128, 3), 0.75), rtol=0, atol=1 / 255)


@pytest.mark.parametrize("picture", [False, True], ids=["video", "picture"])
@pytest.mark.parametrize("kind", ["EPS", "FLOW"])
@pytest.mark.parametrize("noise_mask_feather", [0, 8], ids=["hard mask", "feathered mask"])
@pytest.mark.parametrize("refiner_ratio", [0.2, 0.4, 1.0], ids=["refiner of 1 step", "refiner of 2 steps", "refiner of every step"])
def test_a_refiner_that_is_the_model_of_the_detailer_draws_under_a_mask_what_the_detailer_draws_without_a_refiner(video, refiner_ratio, noise_mask_feather, kind, picture):
    drawing = dict(picture=picture, mask=video.right_half, noise_mask_feather=noise_mask_feather, denoiser=DenoiserThatLooksAround, kind=kind)

    torch.testing.assert_close(video.detail(refiner_ratio=refiner_ratio, **drawing), video.detail(**drawing), rtol=0, atol=1e-5)


def test_a_refiner_that_is_the_model_of_the_detailer_keeps_under_a_mask_the_noise_that_a_hook_gave_the_detailer(video):
    drawing = dict(hook=video.other_hooks["VariationNoise"], picture=True, mask=video.right_half, denoiser=DenoiserThatLooksAround)

    assert torch.equal(video.detail(refiner_ratio=0.4, **drawing), video.detail(**drawing))


@pytest.mark.parametrize("refiner_ratio", [0.0, 0.5], ids=["refiner without a step", "refiner of 3 steps"])
def test_a_refiner_stops_at_the_step_that_the_detailer_stops_at_without_a_refiner_in_a_schedule_of_more_steps_than_asked(video, refiner_ratio):
    drawing = dict(picture=True, scheduler="ddim_uniform", steps=6, denoise=0.4, denoiser=DenoiserThatLooksAround)

    assert torch.equal(video.detail(refiner_ratio=refiner_ratio, **drawing), video.detail(**drawing))


@pytest.mark.parametrize("kinds", [("EPS", "FLOW"), ("FLOW", "EPS")], ids=["EPS then FLOW", "FLOW then EPS"])
def test_without_a_mask_a_refiner_of_another_kind_of_model_goes_on_as_ksampler_advanced_of_comfyui_does_without_added_noise(core, video, kinds):
    import comfy.latent_formats
    import nodes
    model, refiner = (video.model(kind=kind, latent_format=comfy.latent_formats.SDXL) for kind in kinds)
    picture = {"samples": torch.linspace(-1, 1, 4 * 8 * 8).reshape(1, 4, 8, 8)}

    detailed = core.impact_sampling.ksampler_wrapper(model, 1, 10, 1.0, "euler", "normal", video.cond, video.cond, picture, 1.0, refiner_ratio=0.4,
                                                     refiner_model=refiner, refiner_clip=object(), refiner_positive=video.cond, refiner_negative=video.cond)

    advanced = nodes.KSamplerAdvanced()
    with_noise = advanced.sample(model, "enable", 1, 10, 1.0, "euler", "normal", video.cond, video.cond, picture, 0, 6, "enable")[0]
    expected = advanced.sample(refiner, "disable", 1, 10, 1.0, "euler", "normal", video.cond, video.cond, with_noise, 6, 10, "disable")[0]
    torch.testing.assert_close(detailed["samples"], expected["samples"], rtol=0, atol=1e-5)


@pytest.mark.parametrize("noise_mask_feather", [0, 8], ids=["hard mask", "feathered mask"])
def test_the_mask_function_of_each_model_is_told_the_sigmas_of_both_parts_in_the_schedule_of_its_own_model_and_stays_on_the_model(core, video, noise_mask_feather):
    told = {}

    def model(kind):
        model = video.model(kind=kind)
        model.set_model_denoise_mask_function(lambda sigma, denoise_mask, extra_options: told.setdefault(kind, extra_options["sigmas"]) is None or denoise_mask)
        return model

    models = model("EPS"), model("FLOW")
    of_the_user = [of_the_kind.model_options["denoise_mask_function"] for of_the_kind in models]
    video.detail(refiner_ratio=0.4, picture=True, mask=video.right_half, noise_mask_feather=noise_mask_feather, models=models)

    for kind, of_the_kind, mask_function in zip(("EPS", "FLOW"), models, of_the_user):
        torch.testing.assert_close(told[kind], core.impact_sampling.calculate_sigmas(of_the_kind, "euler", "normal", 10)[5:], rtol=0, atol=0)
        assert of_the_kind.model_options["denoise_mask_function"] is mask_function


def test_a_sampler_of_the_hook_without_noise_of_its_own_keeps_its_sampler_function_after_a_refiner(video):
    import comfy.samplers
    sampler = comfy.samplers.sampler_object("euler")
    of_the_sampler = sampler.sampler_function
    drawing = dict(picture=True, mask=video.right_half, denoiser=DenoiserThatLooksAround)

    detailed = video.detail(video.hooks.CustomSamplerDetailerHookProvider(sampler), refiner_ratio=0.4, **drawing)

    assert sampler.sampler_function is of_the_sampler
    assert torch.equal(detailed, video.detail(**drawing))


@pytest.mark.parametrize("mask", ["whole", "right_half"])
def test_a_sampler_without_a_sampler_function_goes_on_in_the_refiner_from_what_it_returned_under_the_mask_and_is_given_no_noise(video, mask):
    import comfy.samplers
    given = []

    class Sampler(comfy.samplers.Sampler):
        def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            given.append((noise, latent_image, denoise_mask))
            return latent_image + 0.25

    video.detail(video.hooks.CustomSamplerDetailerHookProvider(Sampler()), refiner_ratio=0.4, picture=True, mask=getattr(video, mask))

    for (_, clean, _), (noise, gone_on_from, under_the_mask) in zip(given[0::2], given[1::2]):
        assert torch.equal(gone_on_from, clean + 0.25 * under_the_mask) and not noise.any()
