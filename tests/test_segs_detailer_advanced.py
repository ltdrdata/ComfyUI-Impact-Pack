"""SEGSDetailer (Advanced) and Set Images of SEGS: what a node samples of the latent of each SEG, how nodes in a row go on with one sampling,
and how the pictures come back to the SEGS.

The model is a small function on the CPU, so that every step is the same number each time. Run with IMPACT_COMFY_ROOT set.
"""
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


class DenoiserThatLooksAround(torch.nn.Module):
    """What it makes of a place depends on the places around it, as it does with a diffusion model, and on the conditioning."""
    dtype = torch.float32

    def __init__(self, sigma, strength):
        super().__init__()
        self.sigma = sigma
        self.strength = strength

    def forward(self, x, timesteps, context=None, **kwargs):
        each = (-1, *[1] * (x.ndim - 1))
        sigma = self.sigma(timesteps).reshape(each)
        around = torch.nn.functional.avg_pool2d(x.flatten(0, -3).unsqueeze(1), 3, 1, 1).reshape(x.shape)
        return self.strength * (1 + 0.2 * context.mean(dim=(1, 2)).reshape(each)) * around * sigma / torch.sqrt(sigma ** 2 + 1)


@pytest.fixture(scope="module")
def pack():
    comfy_root = Path(os.environ.get("IMPACT_COMFY_ROOT", ROOT.parents[1]))
    assert (comfy_root / "nodes.py").is_file(), "Set IMPACT_COMFY_ROOT to a ComfyUI checkout with dependencies installed"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(comfy_root))
        patch.syspath_prepend(str(ROOT / "modules"))
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=Mock(), send_sync=Mock(), client_id=None), raising=False)
        core = importlib.import_module("impact.core")
        from impact import impact_sampling, segs_nodes, utils
        import nodes
        yield SimpleNamespace(core=core, nodes=segs_nodes, sampling=impact_sampling, utils=utils, comfy=nodes)


@pytest.fixture
def detail(pack):
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models_base

    def model(strength=1.0, differential=False, latent_format=None):
        config = comfy.supported_models_base.BASE({"disable_unet_model_creation": True})
        config.latent_format = latent_format or comfy.latent_formats.LatentFormat()
        base = comfy.model_base.BaseModel(config, model_type=comfy.model_base.ModelType.EPS)
        base.diffusion_model = DenoiserThatLooksAround(base.model_sampling.sigma, strength)
        patcher = comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        return pack.utils.apply_differential_diffusion(patcher) if differential else patcher

    def pipe(strength=1.0, differential=False, positive=None, negative=None, of_the_model=None):
        return of_the_model or model(strength, differential), object(), vae, positive or wanted, negative or unwanted

    vae = SimpleNamespace(encode=lambda image: torch.nn.functional.interpolate(image.movedim(-1, 1), scale_factor=1 / 8).repeat(1, 2, 1, 1)[:, :4],
                          decode=lambda latent: torch.nn.functional.interpolate(latent[:, :3], scale_factor=8).movedim(1, -1),
                          spacial_compression_encode=lambda: 8, spacial_compression_decode=lambda: 8)
    wanted, unwanted = [[torch.ones(1, 1, 8), {}]], [[torch.zeros(1, 1, 8), {}]]
    samples = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(3))
    right_half = (torch.arange(8) >= 4).float().expand(1, 1, 8, 8)
    to_the_right = (torch.arange(8) / 7).expand(1, 1, 8, 8)

    def seg(crop_region, image=None, control_net_wrapper=None):
        x1, y1, x2, y2 = crop_region
        return pack.core.SEG(image, np.ones((y2 - y1, x2 - x1), np.float32), 1.0, crop_region, crop_region, "face", control_net_wrapper)

    def latent(mask=None, of=samples):
        return {"samples": of.clone()} if mask is None else {"samples": of.clone(), "noise_mask": mask.clone()}

    def part(latents, start_at_step=5, end_at_step=10000, leftover=False, add_noise=True, segs=None, pipes=None, **values):
        """Runs the node as ComfyUI does: every input is a list, and a list that is shorter than the latents gives its last value to the rest."""
        values = {"noise_seed": 7, "steps": 10, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "start_at_step": start_at_step, "end_at_step": end_at_step,
                  "return_with_leftover_noise": leftover, "add_noise": add_noise, "noise_mask": False, **values}
        segs = segs or [((64, 64), [seg((0, 0, 64, 64)) for _ in latents])]
        return pack.nodes.SEGSDetailerAdvanced.execute(segs, latents, pipes or [pipe()], **{name: value if isinstance(value, list) else [value] for name, value in values.items()}).result[0]

    return SimpleNamespace(part=part, pipe=pipe, model=model, seg=seg, latent=latent, samples=samples, right_half=right_half, to_the_right=to_the_right, wanted=wanted, unwanted=unwanted)


def close(one, other):
    return torch.allclose(one, other, atol=1e-5)


def without_the_sampling(pack, latent):
    return {key: value for key, value in latent.items() if key != pack.sampling.SAMPLING_IN_PARTS}


MASKS = pytest.mark.parametrize("mask, differential", [("right_half", False), ("to_the_right", True)], ids=["hard mask", "feathered mask with Differential Diffusion"])


@pytest.mark.parametrize("sampler_name, scheduler, steps, cfg", [("euler", "normal", 10, 1.0), ("dpmpp_2m", "karras", 12, 3.0), ("euler_ancestral", "simple", 10, 2.0)])
def test_one_node_samples_the_steps_that_ksampler_advanced_of_comfyui_samples(detail, pack, sampler_name, scheduler, steps, cfg):
    model, _, _, positive, negative = detail.pipe()
    by_comfyui, = pack.comfy.KSamplerAdvanced().sample(model, "enable", 7, steps, cfg, sampler_name, scheduler, positive, negative, detail.latent(), 5, 9, "disable")

    by_the_node, = detail.part([detail.latent()], 5, 9, False, sampler_name=sampler_name, scheduler=scheduler, steps=steps, cfg=cfg)

    assert close(by_the_node["samples"], by_comfyui["samples"])
    assert not close(by_the_node["samples"], detail.part([detail.latent()], 5, 9, False)[0]["samples"]) or (sampler_name, cfg) == ("euler", 1.0)


@MASKS
@pytest.mark.parametrize("cuts", [(7,), (9,), (6, 8)], ids=["cut at 7", "cut at 9", "cut at 6 and 8"])
def test_nodes_in_a_row_with_one_model_sample_under_a_noise_mask_what_one_node_samples(detail, cuts, mask, differential):
    pipes = [detail.pipe(differential=differential)]
    start = detail.latent(getattr(detail, mask))
    whole, = detail.part([start], 5, 10000, False, pipes=pipes)

    latents, begin = [start], 5
    for cut in cuts:
        latents = detail.part(latents, begin, cut, True, add_noise=begin == 5, pipes=pipes)
        begin = cut
    in_parts, = detail.part(latents, begin, 10000, False, add_noise=False, pipes=pipes)

    assert close(in_parts["samples"], whole["samples"])
    assert not close(whole["samples"][..., 4:], detail.samples[..., 4:])
    if mask == "right_half":
        assert close(whole["samples"][..., :4], detail.samples[..., :4])


def test_a_node_that_goes_on_draws_the_noise_of_its_steps_from_its_own_seed_as_ksampler_advanced_of_comfyui_does(detail, pack):
    model, _, _, positive, negative = detail.pipe()
    sample = pack.comfy.KSamplerAdvanced().sample
    left, = sample(model, "enable", 7, 10, 1.0, "euler_ancestral", "normal", positive, negative, detail.latent(), 2, 6, "enable")
    by_comfyui, = sample(model, "disable", 8, 10, 1.0, "euler_ancestral", "normal", positive, negative, left, 6, 10000, "disable")

    by_the_nodes, = detail.part(detail.part([detail.latent()], 2, 6, True, sampler_name="euler_ancestral"), 6, 10000, False, add_noise=False, sampler_name="euler_ancestral", noise_seed=8)

    assert close(by_the_nodes["samples"], by_comfyui["samples"])


def test_a_latent_without_a_noise_mask_gets_the_mask_of_its_seg_and_one_with_a_mask_keeps_it(detail, pack):
    upper_left = np.zeros((64, 64), np.float32)
    upper_left[:32, :32] = 1.0
    segs = [((128, 128), [pack.core.SEG(None, upper_left, 1.0, (32, 32, 96, 96), (32, 32, 64, 64), "face", None)])]

    with_the_mask_of_the_seg, = detail.part([detail.latent()], segs=segs, noise_mask=True)
    with_its_own_mask, = detail.part([detail.latent(detail.right_half)], segs=segs, noise_mask=True)
    as_it_comes, = detail.part([detail.latent()], segs=segs, noise_mask=False)

    kept = torch.ones(8, 8, dtype=torch.bool)
    kept[:4, :4] = False
    assert close(with_the_mask_of_the_seg["samples"][..., kept], detail.samples[..., kept]) and not close(with_the_mask_of_the_seg["samples"][..., :4, :4], detail.samples[..., :4, :4])
    assert torch.equal(with_its_own_mask["samples"], detail.part([detail.latent(detail.right_half)], segs=segs)[0]["samples"])
    assert not close(as_it_comes["samples"][..., 4:, 4:], detail.samples[..., 4:, 4:])


def test_the_masks_of_the_frames_of_a_seg_are_the_masks_of_the_frames_of_its_latent(detail, pack):
    frames = torch.cat([detail.samples * scale for scale in (1.0, 0.8, 0.6)])
    masks = torch.cat([torch.roll(detail.right_half, shift, dims=-1) for shift in (0, 1, 2)])
    of_the_seg = torch.nn.functional.interpolate(masks, scale_factor=8)[:, 0].numpy()
    segs = [((64, 64), [pack.core.SEG(None, of_the_seg, 1.0, (0, 0, 64, 64), (0, 0, 64, 64), "face", None)])]

    with_the_masks_of_the_seg, = detail.part([{"samples": frames}], segs=segs, noise_mask=True)

    assert torch.equal(with_the_masks_of_the_seg["samples"], detail.part([{"samples": frames, "noise_mask": masks}])[0]["samples"])
    assert not torch.equal(with_the_masks_of_the_seg["samples"], detail.part([{"samples": frames, "noise_mask": masks[:1]}])[0]["samples"])


SDE_SAMPLERS = ["dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu"]


@pytest.mark.parametrize("sampler_name", ["euler", *SDE_SAMPLERS])
def test_two_models_in_a_row_with_one_seed_sample_what_a_detailer_samples_with_a_refiner(detail, pack, sampler_name):
    first, _, _, positive, negative = detail.pipe()
    refiner = detail.model(strength=0.5)
    start = detail.latent(detail.right_half)
    by_the_detailer = pack.sampling.ksampler_wrapper(first, 7, 5, 1.0, sampler_name, "normal", positive, negative, start, 0.5, 0.4, refiner, object(), positive, negative)

    left = detail.part([start], 5, 8, True, sampler_name=sampler_name)
    by_the_nodes, = detail.part(left, 8, 10000, False, add_noise=False, pipes=[detail.pipe(strength=0.5)], sampler_name=sampler_name)

    assert torch.equal(by_the_nodes["samples"], by_the_detailer["samples"])
    one_model, = detail.part([start], 5, 10000, False, sampler_name=sampler_name)
    assert not close(by_the_nodes["samples"], one_model["samples"])


@pytest.mark.parametrize("sampler_name", ["dpmpp_sde", "dpmpp_sde_gpu"])
def test_an_sde_sampler_draws_in_nodes_with_one_seed_the_noise_that_it_draws_in_one_node(detail, sampler_name):
    whole, = detail.part([detail.latent()], 5, 10000, False, sampler_name=sampler_name)

    left = detail.part([detail.latent()], 5, 7, True, sampler_name=sampler_name)
    in_parts, = detail.part(left, 7, 10000, False, add_noise=False, sampler_name=sampler_name)
    with_another_seed, = detail.part(left, 7, 10000, False, add_noise=False, sampler_name=sampler_name, noise_seed=8)

    assert close(in_parts["samples"], whole["samples"]) and not close(with_another_seed["samples"], whole["samples"])


def test_the_frames_of_a_batch_are_sampled_in_parts_as_by_one_node(detail):
    frames = torch.cat([detail.samples * scale for scale in (1.0, 0.8, 0.6)])
    masks = torch.cat([torch.roll(detail.right_half, shift, dims=-1) for shift in (0, 1, 2)])
    start = {"samples": frames, "noise_mask": masks}

    whole, = detail.part([start], 5, 10000, False)
    in_parts, = detail.part(detail.part([start], 5, 7, True), 7, 10000, False, add_noise=False)

    assert whole["samples"].shape == frames.shape and close(in_parts["samples"], whole["samples"])
    for frame, mask in enumerate(masks):
        assert close(whole["samples"][frame][:, mask[0] == 0], frames[frame][:, mask[0] == 0])
        assert not close(whole["samples"][frame][:, mask[0] == 1], frames[frame][:, mask[0] == 1])


def test_a_latent_with_leftover_noise_goes_on_the_same_way_each_time(detail, pack):
    left = detail.part([detail.latent(detail.right_half)], 5, 7, True)
    as_it_was = {key: value for key, value in left[0].items()}

    first, = detail.part(left, 7, 10000, False, add_noise=False)
    again, = detail.part(left, 7, 10000, False, add_noise=False)

    assert torch.equal(first["samples"], again["samples"])
    assert left[0].keys() == as_it_was.keys() and all(left[0][key] is as_it_was[key] for key in as_it_was)
    assert pack.sampling.SAMPLING_IN_PARTS in left[0] and pack.sampling.SAMPLING_IN_PARTS not in first


def test_the_noise_mask_of_the_latent_that_a_node_goes_on_with_says_what_it_keeps(detail):
    lower_half = (torch.arange(8) >= 4).float().reshape(1, 1, 8, 1).expand(1, 1, 8, 8)
    left, = detail.part([detail.latent(detail.right_half)], 5, 7, True)

    with_another_mask, = detail.part([{**left, "noise_mask": lower_half}], 7, 10000, False, add_noise=False)
    without_a_mask, = detail.part([{key: value for key, value in left.items() if key != "noise_mask"}], 7, 10000, False, add_noise=False)

    assert close(with_another_mask["samples"][..., :4, :], detail.samples[..., :4, :])
    assert not close(with_another_mask["samples"][..., 4:, :4], detail.samples[..., 4:, :4])
    assert not close(without_a_mask["samples"][..., :4, :4], detail.samples[..., :4, :4])


@pytest.mark.parametrize("steps, start_at_step", [(10, 5), (10, 0), (5, 3)], ids=["the step that the sampling began at", "the first step", "a schedule of fewer steps"])
def test_a_node_that_goes_on_adds_no_noise_whatever_step_it_starts_at(detail, steps, start_at_step):
    left = detail.part([detail.latent(detail.right_half)], 5, 7, True)

    gone_on, = detail.part(left, start_at_step, 10000, False, add_noise=False, steps=steps)

    assert close(gone_on["samples"][..., :4], detail.samples[..., :4])
    assert not close(gone_on["samples"], detail.part(left, start_at_step, 10000, False, add_noise=True, steps=steps)[0]["samples"])


@pytest.mark.parametrize("scheduler, steps, start_at_step", [("normal", 10, 7), ("normal", 5, 3), ("karras", 40, 30)],
                         ids=["the same schedule", "half the steps", "another scheduler with four times the steps"])
def test_the_mask_function_of_a_node_that_goes_on_is_told_the_sigma_that_the_sampling_began_at_whatever_its_own_schedule_is(detail, pack, scheduler, steps, start_at_step):
    told = []
    model = detail.model()
    model.set_model_denoise_mask_function(lambda sigma, denoise_mask, extra_options: told.append(extra_options["sigmas"]) or denoise_mask)
    left = detail.part([detail.latent(detail.to_the_right)], 5, 7, True)
    began_at = pack.sampling.calculate_sigmas(model, "euler", "normal", 10)[5]

    detail.part(left, start_at_step, 10000, False, add_noise=False, steps=steps, scheduler=scheduler, pipes=[detail.pipe(of_the_model=model)])

    of_the_node = pack.sampling.calculate_sigmas(model, "euler", scheduler, steps)
    assert torch.equal(told[0], torch.cat([began_at.reshape(1), of_the_node[of_the_node < began_at]]))


def test_the_sigma_that_a_sampling_began_at_is_the_one_of_the_sigmas_that_its_node_was_given(detail, pack):
    told = []
    model = detail.model()
    model.set_model_denoise_mask_function(lambda sigma, denoise_mask, extra_options: told.append(extra_options["sigmas"]) or denoise_mask)
    given = pack.sampling.GivenSigmas(pack.sampling.calculate_sigmas(model, "euler", "normal", 12), silent=True)
    left = detail.part([detail.latent(detail.to_the_right)], 6, 8, True, steps=33, scheduler_func_opt=given)

    detail.part(left, 7, 10000, False, add_noise=False, pipes=[detail.pipe(of_the_model=model)])

    assert told[0][0] == given.sigmas[6]


@pytest.mark.parametrize("leftover", [True, False], ids=["noise is left", "no noise is left"])
def test_the_mask_function_of_a_node_with_the_first_sigmas_alone_is_told_where_the_sampling_ends(detail, pack, leftover):
    told = []
    model = detail.model()
    model.set_model_denoise_mask_function(lambda sigma, denoise_mask, extra_options: told.append(extra_options["sigmas"]) or denoise_mask)
    sigmas = pack.sampling.calculate_sigmas(model, "euler", "normal", 10)[5:8]

    detail.part([detail.latent(detail.to_the_right)], 0, 10000, leftover, pipes=[detail.pipe(of_the_model=model)], scheduler_func_opt=pack.sampling.GivenSigmas(sigmas, silent=True))

    assert told[0][0] == sigmas[0] and told[0][-1] == (0 if leftover else sigmas[-1])


@pytest.mark.parametrize("the_first_node_has", ["the whole schedule", "the first sigmas alone"])
def test_nodes_with_parts_of_the_sigmas_as_their_own_schedules_sample_under_a_feathered_mask_what_one_node_samples(detail, pack, the_first_node_has):
    pipes = [detail.pipe(differential=True)]
    start = detail.latent(detail.to_the_right)
    whole, = detail.part([start], 5, 10000, False, pipes=pipes)
    sigmas = pack.sampling.calculate_sigmas(pipes[0][0], "euler", "normal", 10)

    if the_first_node_has == "the whole schedule":
        left = detail.part([start], 5, 7, True, pipes=pipes)
    else:
        left = detail.part([start], 0, 10000, True, pipes=pipes, scheduler_func_opt=pack.sampling.GivenSigmas(sigmas[5:8], silent=True))
    in_parts, = detail.part(left, 0, 10000, False, add_noise=False, pipes=pipes, scheduler_func_opt=pack.sampling.GivenSigmas(sigmas[7:], silent=True))

    assert close(in_parts["samples"], whole["samples"])


def test_a_latent_that_was_resized_goes_on_as_a_latent_of_another_sampler(detail, pack):
    left, = detail.part([detail.latent(detail.right_half)], 5, 7, True)
    resized = {**left, "samples": torch.nn.functional.interpolate(left["samples"], size=(12, 12), mode="bilinear")}

    by_the_node, = detail.part([resized], 7, 10000, False, add_noise=False)

    assert torch.equal(by_the_node["samples"], detail.part([without_the_sampling(pack, resized)], 7, 10000, False, add_noise=False)[0]["samples"])


def test_a_node_without_a_step_to_sample_returns_the_latent_as_it_got_it_and_with_noise_mask_the_mask_of_its_seg_on_it(detail):
    left = detail.part([detail.latent(detail.right_half)], 5, 7, True)

    passed_on = detail.part(left, 7, 7, True, add_noise=False)

    assert passed_on[0] is left[0]
    unsampled = detail.latent()
    assert detail.part([unsampled], 10, 10000, False)[0] is unsampled
    with_the_mask, = detail.part([unsampled], 10, 10000, False, noise_mask=True)
    assert with_the_mask["samples"] is unsampled["samples"] and with_the_mask["noise_mask"].shape == (1, 1, 64, 64)


def test_an_empty_latent_gets_the_channels_of_the_model_where_a_sampling_begins(detail, pack):
    import comfy.latent_formats
    of_16_channels = [detail.pipe(of_the_model=detail.model(latent_format=comfy.latent_formats.Flux()))]

    left = detail.part([{"samples": torch.zeros(1, 4, 8, 8)}], 5, 7, True, pipes=of_16_channels)
    sampled, = detail.part(left, 7, 10000, False, add_noise=False, pipes=of_16_channels)
    with_noise_opt = detail.part([{"samples": torch.zeros(1, 4, 8, 8)}], 5, 7, True, pipes=of_16_channels, noise_opt=pack.sampling.Noise_RandomNoise(7))

    assert left[0]["samples"].shape == sampled["samples"].shape == (1, 16, 8, 8)
    assert torch.equal(with_noise_opt[0]["samples"], left[0]["samples"])


def test_a_latent_of_another_sampler_goes_on_as_in_ksampler_advanced_of_comfyui(detail, pack):
    model, _, _, positive, negative = detail.pipe()
    left, = pack.comfy.KSamplerAdvanced().sample(model, "enable", 7, 10, 1.0, "euler", "normal", positive, negative, detail.latent(), 5, 7, "enable")
    by_comfyui, = pack.comfy.KSamplerAdvanced().sample(model, "disable", 0, 10, 1.0, "euler", "normal", positive, negative, left, 7, 10000, "disable")

    by_the_node, = detail.part([left], 7, 10000, False, add_noise=False)

    assert close(by_the_node["samples"], by_comfyui["samples"])


def test_add_noise_begins_a_sampling_also_on_a_latent_that_was_left_by_another(detail):
    left = detail.part([detail.latent()], 5, 7, True)
    as_a_new_latent = [{"samples": left[0]["samples"]}]

    begun_again, = detail.part(left, 6, 10000, False, noise_seed=8)

    assert torch.equal(begun_again["samples"], detail.part(as_a_new_latent, 6, 10000, False, noise_seed=8)[0]["samples"])


def test_the_noise_and_the_sampler_of_the_optional_inputs_take_the_place_of_the_widgets(detail, pack):
    import comfy.samplers
    with_the_widgets, = detail.part([detail.latent()], 5, 10000, False, noise_seed=9, sampler_name="euler_ancestral")

    with_the_inputs, = detail.part([detail.latent()], 5, 10000, False, noise_seed=7, sampler_name="dpmpp_2m",
                                   noise_opt=pack.sampling.Noise_RandomNoise(9), sampler_opt=comfy.samplers.sampler_object("euler_ancestral"))

    assert torch.equal(with_the_inputs["samples"], with_the_widgets["samples"])
    assert not torch.equal(with_the_widgets["samples"], detail.part([detail.latent()], 5, 10000, False, sampler_name="euler_ancestral")[0]["samples"])


def test_the_noise_of_noise_opt_and_not_its_seed_alone_is_what_a_sampling_begins_with(detail):
    def noise(value):
        return SimpleNamespace(seed=9, generate_noise=lambda latent: torch.full_like(latent["samples"], value))

    weak, = detail.part([detail.latent()], 5, 10000, False, noise_opt=noise(0.1))
    strong, = detail.part([detail.latent()], 5, 10000, False, noise_opt=noise(0.9))

    assert not close(weak["samples"], strong["samples"])


def test_noise_opt_is_not_read_by_a_node_that_adds_no_noise(detail):
    def read(latent):
        raise AssertionError("noise_opt was read")

    without, = detail.part([detail.latent()], 5, 10000, False, add_noise=False)
    with_noise_opt, = detail.part([detail.latent()], 5, 10000, False, add_noise=False, noise_opt=SimpleNamespace(seed=9, generate_noise=read))

    assert torch.equal(with_noise_opt["samples"], without["samples"])


def test_the_sigmas_of_the_scheduler_func_take_the_place_of_the_scheduler_and_the_steps(detail, pack, monkeypatch):
    said = []
    monkeypatch.setattr(pack.sampling, "warn_on_node", lambda name, text: said.append(text))
    model = detail.model()
    given = pack.sampling.GivenSigmas(pack.sampling.calculate_sigmas(model, "euler", "karras", 12))

    with_the_sigmas, = detail.part([detail.latent()], 5, 10000, False, scheduler="normal", steps=33, scheduler_func_opt=given)

    assert torch.equal(with_the_sigmas["samples"], detail.part([detail.latent()], 5, 10000, False, scheduler="karras", steps=12)[0]["samples"])
    assert said == ["steps is ignored: the given sigmas have 12 steps"]


def test_each_latent_is_sampled_with_the_values_of_its_place_in_the_lists(detail):
    import comfy.samplers
    other = torch.flip(detail.samples, dims=[-1])
    strong, weak = detail.pipe(), detail.pipe(strength=0.5)
    of_the_first = dict(noise_seed=7, cfg=1.0, steps=10, scheduler="normal", start_at_step=5, end_at_step=10000, sampler_opt=comfy.samplers.sampler_object("euler"))
    of_the_second = dict(noise_seed=8, cfg=3.0, steps=12, scheduler="karras", start_at_step=4, end_at_step=9, sampler_opt=comfy.samplers.sampler_object("dpmpp_2m"))

    together = detail.part([detail.latent(), detail.latent(of=other)], pipes=[strong, weak], **{name: [of_the_first[name], of_the_second[name]] for name in of_the_first})

    alone = lambda samples, pipe, values: detail.part([detail.latent(of=samples)], pipes=[pipe], **values)[0]["samples"]  # noqa: E731
    assert torch.equal(together[0]["samples"], alone(detail.samples, strong, of_the_first))
    assert torch.equal(together[1]["samples"], alone(other, weak, of_the_second))
    assert not close(together[1]["samples"], alone(other, weak, {**of_the_second, "cfg": 1.0}))


def test_a_list_that_is_shorter_than_the_latents_gives_its_last_value_to_the_rest(detail):
    def alone(cfg):
        return detail.part([detail.latent()], cfg=cfg)[0]["samples"]

    three = detail.part([detail.latent() for _ in range(3)], cfg=[1.0, 3.0])

    assert torch.equal(three[2]["samples"], alone(3.0)) and torch.equal(three[0]["samples"], alone(1.0)) and not close(alone(3.0), alone(1.0))


def test_the_conditioning_of_each_seg_is_cropped_to_its_area(detail, pack, monkeypatch):
    left_of_the_picture = torch.zeros(1, 48, 64)
    left_of_the_picture[:, :, :32] = 1.0
    hint = torch.arange(64.0).expand(1, 3, 48, 64)
    control = Mock(spec=["copy", "cond_hint_original", "extra_concat_orig", "previous_controlnet"], cond_hint_original=hint, extra_concat_orig=[], previous_controlnet=None)
    control.__class__ = pack.core.comfy.controlnet.ControlNet
    control.copy = lambda: SimpleNamespace(cond_hint_original=None, extra_concat_orig=None)
    positive = [[torch.ones(1, 1, 8), {"mask": left_of_the_picture, "control": control, "strength": 0.7}]]
    negative = [[torch.zeros(1, 1, 8), {"mask": 1 - left_of_the_picture, "control": control}]]
    given = []
    monkeypatch.setattr(pack.sampling, "sample_a_part", lambda model, add_noise, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, *rest, **more: given.append((positive, negative)) or latent_image)
    segs = [((48, 64), [detail.seg((0, 0, 32, 48)), detail.seg((24, 16, 56, 48))])]

    detail.part([detail.latent(), detail.latent()], 5, 10000, False, segs=segs, pipes=[detail.pipe(positive=positive, negative=negative)])

    ((_, wanted_at_the_left),), ((_, unwanted_at_the_left),) = given[0]
    ((_, wanted_in_the_middle),), ((_, unwanted_in_the_middle),) = given[1]
    assert wanted_at_the_left["mask"].shape == (1, 48, 32) and wanted_at_the_left["mask"].min() == 1 and unwanted_at_the_left["mask"].max() == 0
    assert wanted_in_the_middle["mask"].shape == (1, 32, 32) and torch.equal(wanted_in_the_middle["mask"][0, 0], (torch.arange(24, 56) < 32).float())
    assert torch.equal(unwanted_in_the_middle["mask"], 1 - wanted_in_the_middle["mask"])
    assert torch.equal(wanted_in_the_middle["control"].cond_hint_original, hint[..., 16:48, 24:56])
    assert unwanted_in_the_middle["control"] is wanted_in_the_middle["control"] and wanted_at_the_left["control"] is not wanted_in_the_middle["control"]
    assert wanted_at_the_left["strength"] == 0.7 and positive[0][1]["mask"] is left_of_the_picture


def test_a_pipe_with_the_placeholder_for_the_negative_is_sampled_with_the_positive_alone(detail):
    with_the_placeholder, = detail.part([detail.latent()], 5, 10000, False, cfg=3.0, pipes=[detail.pipe(negative="NegativePlaceholder")])

    assert close(with_the_placeholder["samples"], detail.part([detail.latent()], 5, 10000, False, cfg=1.0)[0]["samples"])


def test_segs_without_a_seg_stand_for_one_latent_that_is_returned_as_it_is(detail):
    of_no_seg = detail.latent()
    segs = [((64, 64), []), ((64, 64), [detail.seg((0, 0, 64, 64))])]

    returned = detail.part([of_no_seg, detail.latent()], 5, 10000, False, segs=segs)

    assert returned[0] is of_no_seg
    assert torch.equal(returned[1]["samples"], detail.part([detail.latent()], 5, 10000, False)[0]["samples"])


def test_another_number_of_latents_than_of_segs_is_refused(detail):
    with pytest.raises(ValueError, match="2 latents for 1 SEGs"):
        detail.part([detail.latent(), detail.latent()], 5, 10000, False, segs=[((64, 64), [detail.seg((0, 0, 64, 64))])])


@pytest.mark.parametrize("video", [False, True], ids=["a picture", "a video latent with a mask for each frame"])
def test_a_sampler_without_a_sampler_function_goes_on_from_what_the_node_before_it_returned_under_the_mask_of_each_frame(detail, video):
    import comfy.samplers
    given = []

    class Sampler(comfy.samplers.Sampler):
        def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            given.append((noise, latent_image, denoise_mask))
            return latent_image + 0.25

    if video:
        frames = torch.stack([detail.samples[0] * scale for scale in (1.0, 0.8, 0.6)], dim=1)[None]
        start = {"samples": frames, "noise_mask": torch.cat([torch.roll(detail.right_half, shift, dims=-1) for shift in (0, 2, 4)])}
    else:
        start = detail.latent(detail.right_half)

    left = detail.part([start], 5, 7, True, sampler_opt=Sampler())
    detail.part(left, 7, 10000, False, add_noise=False, sampler_opt=Sampler())

    (_, clean, _), (noise, gone_on_from, under_the_mask) = given
    assert torch.equal(gone_on_from, clean + 0.25 * under_the_mask) and not noise.any()
    assert under_the_mask.shape == start["samples"].shape and (not video or not torch.equal(under_the_mask[:, :, 0], under_the_mask[:, :, 2]))


def test_the_refiner_of_a_detailer_goes_on_with_a_sampler_without_a_sampler_function_under_the_mask_of_each_frame_of_a_video(detail, pack):
    import comfy.samplers
    given = []

    class Sampler(comfy.samplers.Sampler):
        def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            given.append((latent_image, denoise_mask))
            return latent_image + 0.25

    frames = torch.stack([detail.samples[0] * scale for scale in (1.0, 0.8, 0.6)], dim=1)[None]
    start = {"samples": frames, "noise_mask": torch.cat([torch.roll(detail.right_half, shift, dims=-1) for shift in (0, 2, 4)])}
    model, _, _, positive, negative = detail.pipe()

    pack.sampling.ksampler_wrapper(model, 7, 6, 1.0, "euler", "normal", positive, negative, start, 0.5, refiner_ratio=0.5, refiner_model=detail.model(), refiner_clip=object(),
                                   refiner_positive=positive, refiner_negative=negative, sampler_opt=Sampler())

    (clean, _), (gone_on_from, under_the_mask) = given
    assert torch.equal(gone_on_from, clean + 0.25 * under_the_mask) and not torch.equal(under_the_mask[:, :, 0], under_the_mask[:, :, 2])


class Preprocessor:
    def __init__(self):
        self.read = []

    def apply(self, image, mask=None):
        self.read.append((image, mask))
        return image


@pytest.fixture
def control_net_of_a_seg(detail, pack, monkeypatch):
    applied = []
    monkeypatch.setattr(pack.sampling, "sample_a_part", lambda model, add_noise, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, *rest, **more: applied.append(positive) or latent_image)
    control_net = Mock()
    control_net.copy.return_value.set_cond_hint.side_effect = lambda hint, strength, *rest, **more: SimpleNamespace(hint=hint, strength=strength)

    def sample(wrapper, image, latent=None):
        detail.part([latent or detail.latent(detail.right_half)], 5, 10000, False, segs=[((64, 64), [detail.seg((0, 0, 32, 48), image, wrapper)])])
        return applied[-1][0][1]["control"]

    return SimpleNamespace(control_net=control_net, sample=sample)


def test_a_controlnet_of_a_seg_reads_the_picture_of_the_seg_in_the_size_of_its_latent(control_net_of_a_seg, pack):
    preprocessor = Preprocessor()
    picture = torch.rand(1, 48, 32, 3)

    control = control_net_of_a_seg.sample(pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, preprocessor), picture.numpy())

    (read, mask), = preprocessor.read
    assert read.shape == (1, 64, 64, 3) and mask.shape == (1, 8, 8)
    assert control.strength == 0.6 and control.hint.shape == (1, 3, 64, 64)


def test_the_preprocessor_of_a_controlnet_of_a_seg_reads_the_frames_with_the_mask_of_each(control_net_of_a_seg, pack, detail):
    preprocessor = Preprocessor()
    frames = {"samples": detail.samples.repeat(3, 1, 1, 1), "noise_mask": torch.cat([torch.roll(detail.right_half, shift, dims=-1) for shift in (0, 2, 4)])}

    control_net_of_a_seg.sample(pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, preprocessor), torch.rand(3, 48, 32, 3).numpy(), frames)

    (read, mask), = preprocessor.read
    assert read.shape == (3, 64, 64, 3) and mask.shape == (3, 8, 8) and not torch.equal(mask[0], mask[2])


def test_a_controlnet_of_a_seg_with_a_picture_of_its_own_needs_none_of_the_seg(control_net_of_a_seg, pack):
    wrapper = pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, None, original_size=(64, 64), crop_region=(0, 0, 32, 48), control_image=torch.rand(1, 64, 64, 3))

    control = control_net_of_a_seg.sample(wrapper, None)

    assert control.hint.shape == (1, 3, 48, 32)


@pytest.mark.parametrize("wrapper", ["ControlNetWrapper", "ControlNetAdvancedWrapper", "behind an IPAdapter", "behind a ControlNetWrapper with a picture of its own",
                                     "behind a ControlNetAdvancedWrapper with a picture of its own"])
def test_a_controlnet_of_a_seg_that_reads_the_picture_says_what_segs_without_pictures_need(control_net_of_a_seg, pack, wrapper):
    of_its_own = dict(original_size=(64, 64), crop_region=(0, 0, 32, 48), control_image=torch.rand(1, 64, 64, 3))
    if wrapper == "ControlNetWrapper":
        of_the_seg = pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, Preprocessor())
    elif wrapper == "ControlNetAdvancedWrapper":
        of_the_seg = pack.core.ControlNetAdvancedWrapper(control_net_of_a_seg.control_net, 0.6, 0.0, 1.0, None)
    elif wrapper == "behind a ControlNetWrapper with a picture of its own":
        of_the_seg = pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, None, pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, None), **of_its_own)
    elif wrapper == "behind a ControlNetAdvancedWrapper with a picture of its own":
        of_the_seg = pack.core.ControlNetAdvancedWrapper(control_net_of_a_seg.control_net, 0.6, 0.0, 1.0, None, pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, None), **of_its_own)
    else:
        of_the_seg = pack.core.IPAdapterWrapper(None, 1.0, 0.0, "original", 0.0, 1.0, False, None, torch.rand(1, 8, 8, 3),
                                                prev_control_net=pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, None))

    with pytest.raises(ValueError, match="Set Default Image for SEGS"):
        control_net_of_a_seg.sample(of_the_seg, None)


def test_a_controlnet_of_a_seg_is_applied_to_the_positive_of_a_pipe_with_the_placeholder_for_the_negative(detail, pack, monkeypatch):
    given = []
    monkeypatch.setattr(pack.sampling, "sample_a_part", lambda model, add_noise, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, *rest, **more: given.append((positive, negative)) or latent_image)
    control_net = Mock()
    of_the_seg = pack.core.ControlNetAdvancedWrapper(control_net, 0.6, 0.0, 1.0, None)
    segs = [((64, 64), [detail.seg((0, 0, 32, 48), torch.rand(1, 48, 32, 3).numpy(), of_the_seg)])]

    detail.part([detail.latent()], 5, 10000, False, segs=segs, pipes=[detail.pipe(negative="NegativePlaceholder")])

    (positive, negative), = given
    assert positive[0][1]["control"] is control_net.copy.return_value.set_cond_hint.return_value and negative == "NegativePlaceholder"


def test_the_ipadapter_of_a_seg_is_applied_to_the_model_of_its_latent(detail):
    weak = detail.model(strength=0.5)
    of_the_seg = SimpleNamespace(apply=lambda positive, negative, image, mask: (positive, negative, []), doit_ipadapter=lambda model: (weak, []), reads_the_picture=lambda: False)
    segs = [((64, 64), [detail.seg((0, 0, 64, 64), control_net_wrapper=of_the_seg), detail.seg((0, 0, 64, 64))])]

    with_it, without_it = detail.part([detail.latent(), detail.latent()], 5, 10000, False, segs=segs)

    assert torch.equal(with_it["samples"], detail.part([detail.latent()], 5, 10000, False, pipes=[detail.pipe(of_the_model=weak)])[0]["samples"])
    assert torch.equal(without_it["samples"], detail.part([detail.latent()], 5, 10000, False)[0]["samples"])


@pytest.fixture
def pictures(detail, pack):
    def segs_of(*crop_regions):
        return (64, 64), [detail.seg(crop_region) for crop_region in crop_regions]

    def picture(value, height, width):
        return torch.full((1, height, width, 3), value)

    return SimpleNamespace(segs_of=segs_of, picture=picture, set=lambda segs, images: pack.nodes.SetImagesOfSEGS.execute(segs, images).result[0], paste=pack.nodes.SEGSPaste.execute)


def test_each_seg_gets_its_picture_in_the_size_of_its_area_and_segs_paste_pastes_it(pictures):
    segs = pictures.segs_of((0, 0, 32, 48), (40, 8, 56, 40))

    with_pictures, = pictures.set([segs], [pictures.picture(0.2, 96, 64), pictures.picture(0.8, 32, 16)])

    assert [seg.cropped_image.shape for seg in with_pictures[1]] == [(1, 48, 32, 3), (1, 32, 16, 3)]
    assert with_pictures[0] == (64, 64) and [seg[1:] for seg in with_pictures[1]] == [seg[1:] for seg in segs[1]]
    pasted = pictures.paste(torch.zeros(1, 64, 64, 3), with_pictures, 0).result[0]
    assert torch.allclose(pasted[0, :48, :32], torch.tensor(0.2), atol=1 / 255) and torch.allclose(pasted[0, 8:40, 40:56], torch.tensor(0.8), atol=1 / 255)
    assert pasted[0, 48:].max() == 0 and pasted[0, :8, 32:].max() == 0


def test_the_pictures_of_a_list_of_segs_go_to_the_segs_that_they_are_of(pictures):
    first, none, last = pictures.segs_of((0, 0, 32, 32), (32, 0, 64, 32)), pictures.segs_of(), pictures.segs_of((0, 32, 16, 64))
    values = [0.1, 0.2, 0.3, 0.4]

    with_pictures = pictures.set([first, none, last], [pictures.picture(value, 16, 16) for value in values])

    assert [[round(float(seg.cropped_image.mean()), 1) for seg in segs[1]] for segs in with_pictures] == [[0.1, 0.2], [], [0.4]]
    assert with_pictures[2][1][0].cropped_image.shape == (1, 32, 16, 3)


def test_the_frames_of_a_seg_are_given_and_pasted_frame_by_frame(pictures):
    segs = pictures.segs_of((8, 8, 40, 40))
    frames = torch.cat([pictures.picture(value, 64, 64) for value in (0.2, 0.5, 0.8)])

    with_pictures, = pictures.set([segs], [frames])

    assert with_pictures[1][0].cropped_image.shape == (3, 32, 32, 3)
    pasted = pictures.paste(torch.zeros(3, 64, 64, 3), with_pictures, 0).result[0]
    for frame, value in enumerate((0.2, 0.5, 0.8)):
        assert torch.allclose(pasted[frame, 8:40, 8:40], torch.tensor(value), atol=1 / 255) and pasted[frame, 40:].max() == 0


def test_another_number_of_pictures_than_of_segs_is_refused(pictures):
    with pytest.raises(ValueError, match="1 pictures for 2 SEGs"):
        pictures.set([pictures.segs_of((0, 0, 32, 32), (32, 0, 64, 32))], [pictures.picture(0.5, 16, 16)])


def test_segs_detailer_samples_with_the_placeholder_for_the_negative_as_detailer_segs_does(detail, pack):
    image = torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(5))
    segs = (64, 64), [detail.seg((0, 0, 64, 64))]

    detailed, _ = pack.nodes.SEGSDetailer.do_detail(image, segs, 64, True, 64, 6, 5, 3.0, "euler", "normal", 0.5, True, True, detail.pipe(negative="NegativePlaceholder"))

    assert not torch.equal(torch.as_tensor(detailed[1][0].cropped_image), image)



def test_upscaler_segs_samples_with_the_placeholder_for_the_negative(detail, pack):
    image = torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(5))
    segs = (64, 64), [detail.seg((0, 0, 64, 64))]
    model, clip, vae, positive, _ = detail.pipe()

    upscaled, = pack.nodes.SEGSUpscaler.doit(image, segs, model, clip, vae, 1.0, "lanczos", "false", 8, 5, 6, 3.0, "euler", "normal", positive, "NegativePlaceholder", 0.5, 5, False, 0)

    assert upscaled.shape == image.shape and not torch.equal(upscaled, image)


@pytest.mark.parametrize("node", ["Detailer (SEGS)", "SEGSDetailer"])
def test_a_detailer_applies_a_controlnet_of_controlnet_apply_segs_to_the_positive_when_the_negative_is_the_placeholder(detail, pack, monkeypatch, node):
    given = []
    monkeypatch.setattr(pack.sampling, "ksampler_wrapper", lambda model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, *rest, **more: given.append((positive, negative)) or latent_image)
    image = torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(5))
    control_net = Mock()
    segs = (64, 64), [detail.seg((0, 0, 64, 64), control_net_wrapper=pack.core.ControlNetAdvancedWrapper(control_net, 0.6, 0.0, 1.0, None))]
    model, clip, vae, positive, _ = detail.pipe()

    if node == "SEGSDetailer":
        pack.nodes.SEGSDetailer.do_detail(image, segs, 64, True, 64, 6, 5, 3.0, "euler", "normal", 0.5, True, True, (model, clip, vae, positive, "NegativePlaceholder"))
    else:
        importlib.import_module("impact.impact_pack").DetailerForEach.do_detail(image, segs, model, clip, vae, 64, True, 64, 6, 5, 3.0, "euler", "normal", positive, "NegativePlaceholder", 0.5, 5, True, True)

    (positive, negative), = given
    assert positive[0][1]["control"] is control_net.copy.return_value.set_cond_hint.return_value and negative == "NegativePlaceholder"


@pytest.mark.parametrize("node", ["SEGSDetailer (Advanced)", "Detailer (SEGS)", "SEGSDetailer"])
def test_a_mask_of_the_conditioning_in_another_shape_than_the_picture_is_cropped_by_the_ratio_of_each_side(detail, pack, monkeypatch, node):
    left_of_the_picture = torch.zeros(1, 64, 64)
    left_of_the_picture[:, :, :32] = 1.0
    model, clip, vae, _, negative = detail.pipe()
    positive = [[torch.ones(1, 1, 8), {"mask": left_of_the_picture}]]
    given = []
    segs = (64, 128), [detail.seg((0, 0, 64, 64)), detail.seg((64, 0, 128, 64))]
    image = torch.rand(1, 64, 128, 3, generator=torch.Generator().manual_seed(5))

    if node == "SEGSDetailer (Advanced)":
        monkeypatch.setattr(pack.sampling, "sample_a_part", lambda model, add_noise, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, *rest, **more: given.append(positive) or latent_image)
        detail.part([detail.latent(), detail.latent()], segs=[segs], pipes=[(model, clip, vae, positive, negative)])
    else:
        monkeypatch.setattr(pack.sampling, "ksampler_wrapper", lambda model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, *rest, **more: given.append(positive) or latent_image)
        if node == "SEGSDetailer":
            pack.nodes.SEGSDetailer.do_detail(image, segs, 64, True, 64, 6, 5, 3.0, "euler", "normal", 0.5, True, True, (model, clip, vae, positive, negative))
        else:
            importlib.import_module("impact.impact_pack").DetailerForEach.do_detail(image, segs, model, clip, vae, 64, True, 64, 6, 5, 3.0, "euler", "normal", positive, negative, 0.5, 5, True, True)

    at_the_left, at_the_right = (wanted[0][1]["mask"] for wanted in given)
    assert at_the_left.shape == at_the_right.shape == (1, 64, 32) and at_the_left.min() == 1 and at_the_right.max() == 0


def test_both_nodes_take_their_inputs_as_lists_and_return_a_list(pack):
    for node in (pack.nodes.SEGSDetailerAdvanced, pack.nodes.SetImagesOfSEGS):
        schema = node.define_schema()
        assert schema.is_input_list and all(output.is_output_list for output in schema.outputs)
