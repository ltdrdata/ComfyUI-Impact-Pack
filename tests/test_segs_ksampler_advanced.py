"""The model is a small function on the CPU, so that every step is the same number each time. Run with IMPACT_COMFY_ROOT set.
"""
import importlib
import logging
import os
import sys
import types
from collections import namedtuple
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

    def decode(latent):
        frames = latent if latent.ndim == 4 else latent.movedim(2, 1).flatten(0, 1)
        return torch.nn.functional.interpolate(frames[:, :3], scale_factor=8).movedim(1, -1).clamp(0, 1)

    vae = SimpleNamespace(encode=lambda image: torch.nn.functional.interpolate(image.movedim(-1, 1), scale_factor=1 / 8).repeat(1, 2, 1, 1)[:, :4],
                          decode=decode, spacial_compression_encode=lambda: 8, spacial_compression_decode=lambda: 8)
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
        values = {"noise_seed": 7, "steps": 10, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "start_at_step": start_at_step, "end_at_step": end_at_step,
                  "return_with_leftover_noise": leftover, "add_noise": add_noise, **values}
        size, items = segs[0] if segs else ((64, 64), [seg((0, 0, 64, 64)) for _ in latents])
        carrying = [item._replace(cropped_image=picture if item.cropped_image is None else item.cropped_image, latent=latent) for item, latent in zip(items, latents, strict=True)]
        return [item.latent for item in pack.nodes.KSamplerAdvancedSEGS.execute((size, carrying), (pipes or [pipe()])[0], **values).result[0][1]]

    picture = np.zeros((1, 64, 64, 3), np.float32)
    return SimpleNamespace(part=part, pipe=pipe, model=model, vae=vae, seg=seg, latent=latent, samples=samples, right_half=right_half, to_the_right=to_the_right, wanted=wanted, unwanted=unwanted)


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


def test_a_node_without_a_step_to_sample_returns_the_latent_as_it_got_it(detail):
    left = detail.part([detail.latent(detail.right_half)], 5, 7, True)

    passed_on = detail.part(left, 7, 7, True, add_noise=False)

    assert passed_on[0] is left[0]
    unsampled = detail.latent()
    assert detail.part([unsampled], 10, 10000, False)[0] is unsampled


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


@pytest.fixture
def as_comfyui_loads_it(monkeypatch):
    """A module of the pack under the package of the pack, as ComfyUI imports it from `__init__.py`. What such a module imports with `from . import` is a copy of its own,
    beside the module that `import impact` gives."""
    package = "the_pack_as_a_custom_node"
    for name, folder in ((package, ROOT), (f"{package}.modules", ROOT / "modules"), (f"{package}.modules.impact", ROOT / "modules" / "impact")):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules[name].__path__ = [str(folder)]
    yield lambda module: importlib.import_module(f"{package}.modules.impact.{module}")
    for name in [name for name in sys.modules if name.startswith(f"{package}.modules.impact.")]:
        del sys.modules[name]


@pytest.mark.parametrize("steps", [33, 12], ids=["steps of another number", "steps of the number of the given sigmas"])
def test_the_sampler_takes_the_sigmas_of_the_provider_node_as_given_sigmas_when_comfyui_loads_the_pack(detail, pack, as_comfyui_loads_it, monkeypatch, steps):
    said = []
    monkeypatch.setattr(pack.sampling, "warn_on_node", lambda name, text: said.append(text))
    given = as_comfyui_loads_it("special_samplers").SigmasSchedulerFuncProvider.execute(pack.sampling.calculate_sigmas(detail.model(), "euler", "karras", 12)).result[0]
    segs = (64, 64), [detail.seg((0, 0, 64, 64), np.zeros((1, 64, 64, 3), np.float32))._replace(latent=detail.latent())]

    as_comfyui_loads_it("segs_nodes").KSamplerAdvancedSEGS.execute(segs, detail.pipe(), True, 7, steps, 1.0, "euler", "normal", 5, 10000, False, scheduler_func_opt=given)

    assert said == ["steps is ignored: the given sigmas have 12 steps"]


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


def test_a_controlnet_of_a_seg_reads_the_scaled_picture_and_the_noise_mask_of_the_seg(control_net_of_a_seg, pack):
    preprocessor = Preprocessor()
    picture = torch.rand(1, 64, 64, 3)

    control = control_net_of_a_seg.sample(pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, preprocessor), picture.numpy())

    (read, mask), = preprocessor.read
    assert read.shape == (1, 64, 64, 3) and mask.shape == (1, 8, 8)
    assert control.strength == 0.6 and control.hint.shape == (1, 3, 64, 64)


def test_the_preprocessor_of_a_controlnet_of_a_seg_reads_the_frames_with_the_mask_of_each(control_net_of_a_seg, pack, detail):
    preprocessor = Preprocessor()
    frames = {"samples": detail.samples.repeat(3, 1, 1, 1), "noise_mask": torch.cat([torch.roll(detail.right_half, shift, dims=-1) for shift in (0, 2, 4)])}

    control_net_of_a_seg.sample(pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, preprocessor), torch.rand(3, 64, 64, 3).numpy(), frames)

    (read, mask), = preprocessor.read
    assert read.shape == (3, 64, 64, 3) and mask.shape == (3, 8, 8) and not torch.equal(mask[0], mask[2])


def test_a_controlnet_of_a_seg_with_a_picture_of_its_own_needs_none_of_the_seg(control_net_of_a_seg, pack):
    wrapper = pack.core.ControlNetWrapper(control_net_of_a_seg.control_net, 0.6, None, original_size=(64, 64), crop_region=(0, 0, 32, 48), control_image=torch.rand(1, 64, 64, 3))

    control = control_net_of_a_seg.sample(wrapper, None)

    assert control.hint.shape == (1, 3, 48, 32)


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
    of_the_seg = SimpleNamespace(apply=lambda positive, negative, image, mask: (positive, negative, []), doit_ipadapter=lambda model: (weak, []))
    segs = [((64, 64), [detail.seg((0, 0, 64, 64), control_net_wrapper=of_the_seg), detail.seg((0, 0, 64, 64))])]

    with_it, without_it = detail.part([detail.latent(), detail.latent()], 5, 10000, False, segs=segs)

    assert torch.equal(with_it["samples"], detail.part([detail.latent()], 5, 10000, False, pipes=[detail.pipe(of_the_model=weak)])[0]["samples"])
    assert torch.equal(without_it["samples"], detail.part([detail.latent()], 5, 10000, False)[0]["samples"])


SEGS_DETAILER_BLENDS_A_SKIPPED_CROP_WITH_ITSELF = 1e-6
SEGS_DETAILER_CUTS_A_PICTURE_OF_THE_SIZE_OF_ITS_AREA_TO_8_BITS = 1 / 255 + 1e-6
SEVEN_FIELDS = namedtuple("SEG", ['cropped_image', 'cropped_mask', 'confidence', 'crop_region', 'bbox', 'label', 'control_net_wrapper'], defaults=[None])


@pytest.fixture
def start(detail, pack):
    image = torch.rand(1, 128, 128, 3, generator=torch.Generator().manual_seed(5))

    def seg(crop_region, bbox, label="face"):
        x1, y1, x2, y2 = crop_region
        mask = np.zeros((y2 - y1, x2 - x1), np.float32)
        mask[bbox[1] - y1:bbox[3] - y1, bbox[0] - x1:bbox[2] - x1] = 1.0
        return SEVEN_FIELDS(None, mask, 1.0, crop_region, bbox, label)

    left, right = seg((0, 32, 64, 96), (16, 40, 48, 88)), seg((64, 0, 128, 64), (80, 16, 112, 48), "hand")
    wide = seg((64, 64, 128, 96), (80, 72, 112, 88), "mouth")

    def prepare(items, guide_size=96, guide_size_for=True, max_size=768, force_inpaint=True, noise_mask=True, feather=0, resolutions=""):
        return pack.nodes.PrepareSEGSForSampling.execute(image, ((128, 128), list(items)), detail.vae, guide_size, guide_size_for, max_size, force_inpaint, noise_mask, feather, resolutions).result[0]

    def sample(segs, start_at_step=10, end_at_step=10000, leftover=False, add_noise=True, pipe=None, **values):
        values = {"noise_seed": 7, "steps": 20, "cfg": 2.0, "sampler_name": "euler", "scheduler": "normal", **values}
        return pack.nodes.KSamplerAdvancedSEGS.execute(segs, pipe or detail.pipe(), add_noise, start_at_step=start_at_step, end_at_step=end_at_step, return_with_leftover_noise=leftover, **values).result[0]

    def paste(segs, feather=5, onto=image):
        return pack.nodes.SEGSPaste.execute(onto, segs, feather).result[0]

    return SimpleNamespace(image=image, left=left, right=right, wide=wide, prepare=prepare, sample=sample, paste=paste, vae=detail.vae)


@pytest.mark.parametrize("feather", [0, 4], ids=["hard mask", "feathered mask"])
@pytest.mark.parametrize("guide_size, guide_size_for, max_size, force_inpaint",
                         [(96, True, 768, True), (96, False, 768, True), (96, True, 96, True), (96, True, 768, False), (24, True, 768, True), (24, True, 768, False)],
                         ids=["for the bbox", "for the crop region", "stopped by max_size", "without force_inpaint", "large enough, with force_inpaint", "large enough, skipped"])
def test_prepare_and_one_sampler_and_segs_paste_detail_what_segs_detailer_details(detail, pack, start, feather, guide_size, guide_size_for, max_size, force_inpaint):
    pipe, segs = detail.pipe(), ((128, 128), [start.left, start.right])
    by_segs_detailer, _ = pack.nodes.SEGSDetailer.do_detail(start.image, segs, guide_size, guide_size_for, max_size, 6, 10, 2.0, "euler", "normal", 0.5, True, force_inpaint, pipe,
                                                            noise_mask_feather=feather)

    prepared = start.prepare(segs[1], guide_size, guide_size_for, max_size, force_inpaint, feather=feather)
    sampled = start.sample(prepared, pipe=pipe)

    skipped = guide_size == 24 and not force_inpaint
    if skipped:
        assert torch.allclose(start.paste(sampled), start.paste(by_segs_detailer), atol=SEGS_DETAILER_BLENDS_A_SKIPPED_CROP_WITH_ITSELF)
    elif guide_size == 24:
        assert torch.allclose(start.paste(sampled), start.paste(by_segs_detailer), atol=SEGS_DETAILER_CUTS_A_PICTURE_OF_THE_SIZE_OF_ITS_AREA_TO_8_BITS)
    else:
        assert torch.equal(start.paste(sampled), start.paste(by_segs_detailer))
    assert torch.equal(start.paste(sampled), start.image) == skipped
    assert [seg.latent is pack.core.LEFT_OUT_OF_SAMPLING for seg in prepared[1]] == [skipped, skipped]
    if not skipped:
        assert [seg.cropped_image.shape for seg in sampled[1]] == [seg.cropped_image.shape for seg in prepared[1]] != [(1, 64, 64, 3)] * 2 or guide_size == 24


def test_what_is_prepared_of_a_seg_is_its_scaled_picture_its_latent_and_its_noise_mask(detail, pack, start):
    hard, feathered, unmasked = (start.prepare([start.left], feather=feather, noise_mask=noise_mask)[1][0] for feather, noise_mask in ((0, True), (4, True), (4, False)))

    assert hard.cropped_image.shape == (1, 192, 192, 3) and hard.latent["samples"].shape == (1, 4, 24, 24)
    assert torch.equal(hard.latent["samples"], detail.vae.encode(torch.from_numpy(hard.cropped_image)))
    assert torch.equal(hard.latent["noise_mask"], torch.from_numpy(start.left.cropped_mask)[None]) and pack.core.feather_of(hard.latent) == 0
    assert torch.equal(feathered.latent["noise_mask"], pack.utils.tensor_gaussian_blur_mask(start.left.cropped_mask, 4).squeeze(3)) and pack.core.feather_of(feathered.latent) == 4
    assert not torch.equal(feathered.latent["noise_mask"], hard.latent["noise_mask"])
    assert "noise_mask" not in unmasked.latent and pack.core.feather_of(unmasked.latent) is None
    assert (hard.crop_region, hard.bbox, hard.label, hard.confidence) == (start.left.crop_region, start.left.bbox, "face", 1.0) and hard.cropped_mask is start.left.cropped_mask


def test_a_seg_with_an_empty_mask_is_not_sampled(pack, start):
    empty = start.left._replace(cropped_mask=np.zeros((64, 64), np.float32))

    prepared = start.prepare([empty, start.right])

    assert prepared[1][0].latent is pack.core.LEFT_OUT_OF_SAMPLING and "samples" in prepared[1][1].latent
    sampled = start.sample(prepared)
    assert sampled[1][0] is prepared[1][0] and sampled[1][1] is not prepared[1][1]


def test_resolutions_give_each_seg_the_crop_region_and_the_size_that_the_sampling_size_hook_gives(pack, start):
    hooks = importlib.import_module("impact.hooks")
    by_the_hook = pack.nodes.SEGSApplyCropRegionHook.execute(((128, 128), [start.left]), hooks.SamplingSizeHook([(64, 96), (128, 64)])).result[0][1][0]

    seg = start.prepare([start.left], resolutions="64x96, 128x64")[1][0]

    assert list(seg.crop_region) == list(by_the_hook.crop_region) != list(start.left.crop_region)
    assert (seg.cropped_mask == by_the_hook.cropped_mask).all() and seg.cropped_mask.shape != start.left.cropped_mask.shape
    assert seg.cropped_image.shape == (1, 96, 64, 3) and seg.latent["samples"].shape == (1, 4, 12, 8) and seg.latent["noise_mask"].shape[1:] == seg.cropped_mask.shape
    with pytest.raises(ValueError, match="Prepare SEGS for Sampling: '64by96' is not a resolution"):
        start.prepare([start.left], resolutions="64by96")


def test_a_node_that_ends_decodes_the_latents_into_the_pictures_and_one_that_leaves_noise_keeps_them(detail, start):
    prepared = start.prepare([start.left])

    left_with_noise = start.sample(prepared, 10, 15, True)
    ended = start.sample(left_with_noise, 15, 10000, False, add_noise=False)

    assert left_with_noise[1][0].cropped_image is prepared[1][0].cropped_image
    assert not torch.equal(left_with_noise[1][0].latent["samples"], prepared[1][0].latent["samples"])
    assert np.array_equal(ended[1][0].cropped_image, detail.vae.decode(ended[1][0].latent["samples"]).numpy()) and ended[1][0].cropped_image.shape == (1, 192, 192, 3)
    assert torch.equal(ended[1][0].latent["samples"], start.sample(prepared)[1][0].latent["samples"])
    assert prepared[1][0].latent["samples"].shape == (1, 4, 24, 24) and "noise_mask" in ended[1][0].latent


def test_a_feathered_mask_is_sampled_with_differential_diffusion_in_every_node_of_a_row(detail, start):
    feathered, hard = start.prepare([start.left], feather=4), start.prepare([start.left], feather=0)

    in_parts = start.sample(start.sample(feathered, 10, 15, True), 15, 10000, False, add_noise=False)

    assert close(in_parts[1][0].latent["samples"], start.sample(feathered)[1][0].latent["samples"])
    given_differential_diffusion = start.sample(feathered, pipe=detail.pipe(differential=True))
    assert torch.equal(given_differential_diffusion[1][0].latent["samples"], start.sample(feathered)[1][0].latent["samples"])
    with_a_copy_of_the_feathered_mask = [seg._replace(latent={**seg.latent, "noise_mask": seg.latent["noise_mask"].clone()}) for seg in feathered[1]]
    assert not close(start.sample(((128, 128), with_a_copy_of_the_feathered_mask))[1][0].latent["samples"], start.sample(feathered)[1][0].latent["samples"])
    assert not close(start.sample(hard)[1][0].latent["samples"], start.sample(feathered)[1][0].latent["samples"])


def test_segs_that_are_prepared_with_other_settings_are_joined_and_sampled_as_each_alone(pack, start):
    small, large = start.prepare([start.left], guide_size=64, feather=4), start.prepare([start.right], guide_size=96)

    joined, = pack.nodes.SEGSConcat().doit(segs1=small, segs2=large)
    together = start.sample(joined)

    assert [seg.cropped_image.shape[1] for seg in together[1]] == [128, 192]
    for seg, alone in zip(together[1], (small, large)):
        assert torch.equal(seg.latent["samples"], start.sample(alone)[1][0].latent["samples"])
    picked, rest = pack.nodes.SEGSLabelFilter.filter(joined, ["hand"])
    assert picked[1][0] is large[1][0] and rest[1][0] is small[1][0]


CHANGES_OF_A_SEG_THAT_LEAVE_ITS_PICTURE = {
    "Dilate Mask (SEGS)": lambda pack, segs: pack.nodes.DilateMaskInSEGS.execute(segs, 2).result[0][1][0],
    "Gaussian Blur Mask (SEGS)": lambda pack, segs: pack.nodes.GaussianBlurMaskInSEGS.execute(segs, 3, 1.0).result[0][1][0],
    "Dilate Mask (SEG_ELT)": lambda pack, segs: pack.nodes.Dilate_SEG_ELT.execute(segs[1][0], 2).result[0],
    "ScaleBy BBOX (SEG_ELT)": lambda pack, segs: pack.nodes.SEG_ELT_BBOX_ScaleBy.execute(segs[1][0], 1.5).result[0],
    "ControlNetApply (SEGS)": lambda pack, segs: pack.nodes.ControlNetApplySEGS.doit(segs, object(), 1.0)[0][1][0],
    "ControlNetApplyAdvanced (SEGS)": lambda pack, segs: pack.nodes.ControlNetApplyAdvancedSEGS.doit(segs, object(), 1.0, 0.0, 1.0)[0][1][0],
    "ControlNetClear (SEGS)": lambda pack, segs: pack.nodes.ControlNetClearSEGS.execute(segs).result[0][1][0],
    "IPAdapterApply (SEGS)": lambda pack, segs: pack.nodes.IPAdapterApplySEGS.doit(segs, (None,) * 5, 1.0, 0.0, "linear", 0.0, 1.0, False, False, 1.0, 1.2, torch.zeros(1, 128, 128, 3))[0][1][0],
    "SEGS & MASK": lambda pack, segs: pack.core.segs_bitwise_and_mask(segs, torch.ones(128, 128))[1][0],
    "SEGS - MASK": lambda pack, segs: pack.core.segs_bitwise_subtract_mask(segs, torch.zeros(128, 128))[1][0],
    "SEGS & MASKS ForEach": lambda pack, segs: pack.core.apply_mask_to_each_seg(segs, torch.ones(1, 1, 128, 128))[1][0],
    "dilation of a detector": lambda pack, segs: pack.core.dilate_segs(segs, 2)[1][0],
}


@pytest.mark.parametrize("change", CHANGES_OF_A_SEG_THAT_LEAVE_ITS_PICTURE.values(), ids=CHANGES_OF_A_SEG_THAT_LEAVE_ITS_PICTURE)
def test_a_node_that_changes_the_mask_the_bbox_or_the_controlnet_of_a_seg_keeps_its_latent_and_the_noise_mask_follows_the_mask(pack, start, change):
    prepared = start.prepare([start.left], feather=4)

    changed = change(pack, prepared)

    assert changed is not prepared[1][0] and changed.latent["samples"] is prepared[1][0].latent["samples"] and pack.core.feather_of(changed.latent) == 4
    assert torch.equal(changed.latent["noise_mask"], pack.utils.tensor_gaussian_blur_mask(changed.cropped_mask, 4).squeeze(3))


def test_a_mask_that_is_changed_after_the_segs_are_prepared_is_sampled_as_one_that_is_changed_before(pack, start):
    def dilated(segs):
        return pack.nodes.DilateMaskInSEGS.execute(segs, 6).result[0]

    as_it_is = start.sample(start.prepare([start.left], feather=4))
    before = start.sample(start.prepare(dilated(((128, 128), [start.left]))[1], feather=4))
    after = start.sample(dilated(start.prepare([start.left], feather=4)))
    unmasked = dilated(start.prepare([start.left], noise_mask=False))

    assert torch.equal(start.paste(after), start.paste(before)) and not torch.equal(after[1][0].latent["samples"], as_it_is[1][0].latent["samples"])
    assert "noise_mask" not in unmasked[1][0].latent


def test_a_mask_that_is_changed_between_two_samplers_is_what_the_second_keeps(pack, start):
    prepared = start.prepare([start.left])
    first = start.sample(prepared, end_at_step=15, leftover=True)

    emptied = pack.core.segs_bitwise_subtract_mask(first, torch.ones(128, 128))
    ended = start.sample(emptied, start_at_step=15, add_noise=False)

    assert close(ended[1][0].latent["samples"], prepared[1][0].latent["samples"])
    assert not close(start.sample(first, start_at_step=15, add_noise=False)[1][0].latent["samples"], prepared[1][0].latent["samples"])


def test_a_node_that_keeps_the_latent_can_stand_before_the_sampler_and_between_two_samplers(pack, start):
    def cleared(segs):
        return pack.nodes.ControlNetClearSEGS.execute(segs).result[0]

    prepared = start.prepare([start.left], feather=4)
    first = start.sample(prepared, end_at_step=15, leftover=True)

    assert torch.equal(start.paste(start.sample(cleared(prepared))), start.paste(start.sample(prepared)))
    assert torch.equal(start.paste(start.sample(cleared(first), start_at_step=15, add_noise=False)), start.paste(start.sample(first, start_at_step=15, add_noise=False)))


def test_a_node_that_gives_a_seg_another_picture_or_crop_region_drops_its_latent(detail, pack, start):
    prepared = start.prepare([start.left])
    another_region = SimpleNamespace(post_crop_region=lambda w, h, bbox, crop_region: (0, 0, 64, 128))
    the_same_region = SimpleNamespace(post_crop_region=lambda w, h, bbox, crop_region: crop_region)

    with_another_picture = pack.nodes.DefaultImageForSEGS.execute(prepared, start.image, True).result[0]
    without_picture = pack.nodes.RemoveImageFromSEGS.execute(prepared).result[0]
    recropped = pack.nodes.SEGSApplyCropRegionHook.execute(prepared, another_region).result[0]
    detailed, _ = pack.nodes.SEGSDetailer.do_detail(start.image, prepared, 96, True, 768, 6, 10, 2.0, "euler", "normal", 0.5, True, True, detail.pipe())

    assert [segs[1][0].latent for segs in (with_another_picture, without_picture, recropped, detailed)] == [None] * 4
    assert pack.nodes.SEGSApplyCropRegionHook.execute(prepared, the_same_region).result[0][1][0] is prepared[1][0]
    assert pack.nodes.DefaultImageForSEGS.execute(prepared, start.image, False).result[0][1][0] is prepared[1][0]
    with pytest.raises(ValueError, match="gives a SEG another picture or crop region"):
        start.sample(recropped)


def test_resolutions_is_the_one_advanced_input_of_the_node_that_prepares(pack):
    served = pack.nodes.PrepareSEGSForSampling.GET_NODE_INFO_V1()["input"]["required"]

    assert [name for name, spec in served.items() if len(spec) > 1 and spec[1].get("advanced")] == ["resolutions"]
    assert served["resolutions"][1]["multiline"] is True and served["resolutions"][1]["default"] == ""


def test_the_sampler_says_that_segs_are_not_prepared_before_it_samples_any(detail, pack, start, monkeypatch):
    of_this_pack = pack.core.SEG(*start.left)
    monkeypatch.setattr(pack.sampling, "sample_a_part", Mock(side_effect=AssertionError("a SEG was sampled before the SEGS were refused")))

    for seg in (start.left, of_this_pack):
        with pytest.raises(ValueError, match="is not prepared. Connect SEGS of 'Prepare SEGS for Sampling'"):
            start.sample(((128, 128), [start.prepare([start.right])[1][0], seg]))


def test_from_seg_elt_gives_the_latent_of_a_seg_and_edit_seg_elt_gives_the_seg_another(pack, start):
    prepared, left_out = start.prepare([start.left, start.right._replace(cropped_mask=np.zeros((64, 64), np.float32))], feather=4)[1]

    def latent_of(seg_elt):
        return pack.nodes.From_SEG_ELT.execute(seg_elt).result[8]

    def edited(seg_elt, **inputs):
        return pack.nodes.Edit_SEG_ELT().doit(seg_elt, **inputs)[0]

    latent = latent_of(prepared)
    another = {**latent, "samples": latent["samples"] * 2}

    assert latent is prepared.latent and latent["samples"].shape == (1, 4, 24, 24)
    assert latent_of(left_out) is None and latent_of(start.left) is None
    assert edited(prepared, latent_opt=another).latent is another and edited(start.left, latent_opt=another).latent is another
    assert edited(prepared, label_opt="eye").latent is prepared.latent and edited(left_out, label_opt="eye").latent is pack.core.LEFT_OUT_OF_SAMPLING
    another_picture, smaller = torch.ones(1, 192, 192, 3), torch.from_numpy(start.right.cropped_mask)
    assert edited(prepared, cropped_image_opt=another_picture).latent is None and edited(prepared, crop_region_opt=(0, 0, 64, 64)).latent is None
    assert edited(prepared, cropped_image_opt=another_picture, latent_opt=another).latent is another
    assert torch.equal(edited(prepared, cropped_mask_opt=smaller).latent["noise_mask"], pack.utils.tensor_gaussian_blur_mask(smaller, 4).squeeze(3))
    with_both = edited(prepared, cropped_mask_opt=smaller, latent_opt=another).latent
    assert with_both["samples"] is another["samples"] and torch.equal(with_both["noise_mask"], pack.utils.tensor_gaussian_blur_mask(smaller, 4).squeeze(3))
    assert edited(prepared, crop_region_opt=list(prepared.crop_region), cropped_image_opt=torch.from_numpy(prepared.cropped_image)).latent is prepared.latent
    with pytest.raises(ValueError, match="is not prepared"):
        start.sample(((128, 128), [edited(prepared, cropped_image_opt=another_picture)]))
    assert pack.nodes.From_SEG_ELT.define_schema().outputs[8].display_name == "latent"
    assert list(pack.nodes.Edit_SEG_ELT.INPUT_TYPES()["optional"])[-1] == "latent_opt"


def test_a_latent_without_a_noise_mask_keeps_the_one_that_its_seg_was_prepared_with(pack, start):
    prepared, unmasked = (start.prepare([start.left], feather=4, noise_mask=noise_mask)[1][0] for noise_mask in (True, False))
    as_vae_encode_returns_it = {"samples": prepared.latent["samples"] * 2}
    smaller = torch.from_numpy(start.right.cropped_mask)

    def edited(seg, **inputs):
        return pack.nodes.Edit_SEG_ELT().doit(seg, latent_opt=as_vae_encode_returns_it, **inputs)[0].latent

    assert edited(prepared)["samples"] is as_vae_encode_returns_it["samples"] and edited(prepared)["noise_mask"] is prepared.latent["noise_mask"]
    assert pack.core.feather_of(edited(prepared)) == 4
    assert torch.equal(edited(prepared, cropped_mask_opt=smaller)["noise_mask"], pack.utils.tensor_gaussian_blur_mask(smaller, 4).squeeze(3))
    assert "noise_mask" not in edited(unmasked) and "noise_mask" not in edited(unmasked, cropped_mask_opt=smaller) and "noise_mask" not in edited(start.left)


@pytest.mark.parametrize("of_the_seg", [False, True], ids=["a latent as VAE Encode returns it", "the prepared latent of the SEG"])
def test_a_noise_mask_that_set_latent_noise_mask_gives_a_latent_stays_and_takes_no_feather(pack, start, of_the_seg):
    prepared, unmasked = (start.prepare([start.left], feather=4, noise_mask=noise_mask)[1][0] for noise_mask in (True, False))
    given, = pack.comfy.SetLatentNoiseMask().set_mask(prepared.latent if of_the_seg else {"samples": prepared.latent["samples"]}, torch.zeros(1, 64, 64))
    smaller = torch.from_numpy(start.right.cropped_mask)
    sampled_with = []
    watches = SimpleNamespace(apply=lambda positive, negative, image, mask: (positive, negative, []), doit_ipadapter=lambda model: (sampled_with.append(model) or model, []))

    def edited(seg, **inputs):
        return pack.nodes.Edit_SEG_ELT().doit(seg, latent_opt=given, **inputs)[0]

    for seg in (prepared, unmasked):
        for changed in (edited(seg), edited(seg, cropped_mask_opt=smaller), pack.nodes.Dilate_SEG_ELT.execute(edited(seg), 2).result[0]):
            assert changed.latent["noise_mask"] is given["noise_mask"] and pack.core.feather_of(changed.latent) is None
    of_a_picture_that_was_changed, = pack.nodes.Edit_SEG_ELT().doit(edited(prepared), latent_opt={"samples": prepared.latent["samples"] * 2})
    assert of_a_picture_that_was_changed.latent["noise_mask"] is given["noise_mask"] and pack.core.feather_of(of_a_picture_that_was_changed.latent) is None
    start.sample(((128, 128), [edited(prepared)._replace(control_net_wrapper=watches), prepared._replace(control_net_wrapper=watches)]))
    assert "denoise_mask_function" not in sampled_with[0].model_options and "denoise_mask_function" in sampled_with[1].model_options


@pytest.mark.parametrize("of_segs_merge", [False, True], ids=["a mask of two dimensions", "a mask with a dimension of one frame, as SEGS Merge makes it"])
def test_a_mask_that_edit_seg_elt_gets_back_as_it_was_leaves_the_noise_mask_of_latent_opt(pack, start, of_segs_merge):
    prepared = start.prepare([start.left], feather=4)[1][0]
    if of_segs_merge:
        prepared = prepared._replace(cropped_mask=torch.from_numpy(prepared.cropped_mask)[None])
    as_it_was = pack.nodes.From_SEG_ELT.execute(prepared).result[2]
    with_a_mask_of_its_own = {**prepared.latent, "noise_mask": torch.zeros_like(prepared.latent["noise_mask"])}

    edited, = pack.nodes.Edit_SEG_ELT().doit(prepared, cropped_mask_opt=as_it_was, latent_opt=with_a_mask_of_its_own)

    assert edited.latent["noise_mask"] is with_a_mask_of_its_own["noise_mask"]


def test_a_mask_that_is_linked_makes_the_prepared_noise_mask_of_the_latent_of_another_seg_again_of_it(pack, start):
    of_the_seg, of_another = start.prepare([start.left, start.right], feather=4)[1]
    its_mask = pack.nodes.From_SEG_ELT.execute(of_the_seg).result[2]
    edit = pack.nodes.Edit_SEG_ELT().doit

    (not_linked,), (linked,) = edit(of_the_seg, latent_opt=of_another.latent), edit(of_the_seg, latent_opt=of_another.latent, cropped_mask_opt=its_mask)

    assert not_linked.latent is of_another.latent and not torch.equal(of_another.latent["noise_mask"], of_the_seg.latent["noise_mask"])
    assert linked.latent["samples"] is of_another.latent["samples"] and torch.equal(linked.latent["noise_mask"], of_the_seg.latent["noise_mask"]) and pack.core.feather_of(linked.latent) == 4


def test_edit_seg_elt_takes_a_seg_that_has_a_picture(pack):
    seg = pack.core.SEG(np.zeros((1, 8, 8, 3), np.float32), np.ones((8, 8), np.float32), 1.0, (0, 0, 8, 8), (0, 0, 8, 8), "face", None)

    edited, = pack.nodes.Edit_SEG_ELT().doit(seg, label_opt="eye")

    assert edited.label == "eye" and edited.cropped_image is seg.cropped_image


def test_a_seg_without_a_picture_that_got_its_latent_from_edit_seg_elt_is_sampled(detail, pack, start, monkeypatch):
    prepared = start.prepare([start.left])
    given, = pack.nodes.Edit_SEG_ELT().doit(start.left, latent_opt=prepared[1][0].latent)
    reads_the_picture = pack.core.ControlNetWrapper(Mock(), 1.0, None)
    has_its_own = pack.core.ControlNetWrapper(Mock(), 1.0, None, None, (128, 128), given.crop_region, torch.zeros(1, 128, 128, 3))
    reads_none = SimpleNamespace(apply=lambda positive, negative, image, mask: (positive, negative, []), doit_ipadapter=lambda model: (model, []), reads_the_picture=lambda: False)
    behind_an_ipadapter = pack.core.IPAdapterWrapper((None,) * 5, 1.0, 0.0, "linear", 0.0, 1.0, False, False, None, prev_control_net=reads_the_picture)

    sampled = start.sample(((128, 128), [given]))

    assert given.cropped_image is None and torch.equal(sampled[1][0].latent["samples"], start.sample(prepared)[1][0].latent["samples"])
    assert np.array_equal(sampled[1][0].cropped_image, start.sample(prepared)[1][0].cropped_image)
    assert not has_its_own.reads_the_picture() and start.sample(((128, 128), [given._replace(control_net_wrapper=reads_none)]))[1][0].cropped_image.shape == (1, 192, 192, 3)
    monkeypatch.setattr(pack.sampling, "sample_a_part", Mock(side_effect=AssertionError("a SEG was sampled before the SEGS were refused")))
    with pytest.raises(ValueError, match="has a latent but no picture"):
        start.sample(((128, 128), [prepared[1][0], given]), inpaint_model=True)
    for wrapper in (reads_the_picture, behind_an_ipadapter):
        with pytest.raises(ValueError, match="has a latent but no picture"):
            start.sample(((128, 128), [prepared[1][0], given._replace(control_net_wrapper=wrapper)]))


@pytest.fixture
def scaled(start):
    pictures = np.random.default_rng(5).random((2, 192, 384, 3), np.float32)
    return (128, 128), [start.left._replace(cropped_image=pictures[:1, :, :192]), start.wide._replace(cropped_image=pictures[1:])]


def the_preview_shows_the_pictures_under_their_masks(pack, segs, folder):
    preview = pack.nodes.SEGSPreview()
    preview.output_dir = str(folder)

    shown = preview.doit(segs, True, 0.2)["result"][0]

    assert [tuple(picture.shape) for picture in shown] == [(1, 192, 192, 3), (1, 192, 384, 3)]
    assert shown[0][0, 0, 0].max() == 0 and torch.equal(shown[0][0, 96, 96], torch.from_numpy(segs[1][0].cropped_image)[0, 96, 96])


def the_picker_shows_the_pictures_under_their_masks(pack, segs):
    picked, = pack.nodes.SEGSPicker.doit("2", segs, unique_id="picker")
    to_pick = importlib.import_module("impact.impact_server").segs_picker_map["picker"]

    assert [tuple(picture.shape) for picture in to_pick] == [(1, 192, 192, 3), (1, 192, 384, 3)]
    assert np.allclose(to_pick[0][0, 0, 0], segs[1][0].cropped_image[0, 0, 0] * 0.3) and np.array_equal(to_pick[0][0, 96, 96], segs[1][0].cropped_image[0, 96, 96])
    assert picked[1] == [segs[1][1]] and picked[1][0] is segs[1][1]


def both_detailers_take_the_picture_at_the_size_of_its_area(detail, pack, start, seg):
    animatediff = importlib.import_module("impact.animatediff_nodes")
    of_the_area = pack.core.SEG(pack.utils.tensor_resize(torch.from_numpy(seg.cropped_image), 64, 32).numpy(), *seg[1:7])

    def by_segs_detailer(one):
        return pack.nodes.SEGSDetailer.do_detail(start.image, ((128, 128), [one]), 96, True, 768, 6, 10, 2.0, "euler", "normal", 0.5, True, True, detail.pipe())[0][1][0].cropped_image

    def by_the_detailer_for_video(one):
        return animatediff.SEGSDetailerForAnimateDiff.do_detail(start.image, ((128, 128), [one]), 96, True, 768, 6, 10, 2.0, "euler", "normal", 0.5, detail.pipe())[0][1][0].cropped_image

    for detailed in (by_segs_detailer, by_the_detailer_for_video):
        assert detailed(seg).shape == (1, 32, 64, 3)
        assert np.array_equal(detailed(seg), detailed(of_the_area))


def test_segs_preview_takes_segs_whose_pictures_are_larger_than_their_areas(pack, scaled, tmp_path):
    the_preview_shows_the_pictures_under_their_masks(pack, scaled, tmp_path)


def test_picker_takes_segs_whose_pictures_are_larger_than_their_areas(pack, scaled):
    the_picker_shows_the_pictures_under_their_masks(pack, scaled)


def test_segs_detailer_and_the_detailer_for_video_take_a_picture_that_is_larger_than_its_area_at_the_size_of_its_area(detail, pack, start, scaled):
    both_detailers_take_the_picture_at_the_size_of_its_area(detail, pack, start, scaled[1][1])


def test_the_nodes_that_take_segs_take_them_as_they_are_prepared_and_as_they_are_sampled(detail, pack, start, tmp_path):
    prepared = start.prepare([start.left, start.wide])
    sampled = start.sample(prepared)

    for segs in (prepared, sampled):
        the_preview_shows_the_pictures_under_their_masks(pack, segs, tmp_path)
        the_picker_shows_the_pictures_under_their_masks(pack, segs)
    both_detailers_take_the_picture_at_the_size_of_its_area(detail, pack, start, sampled[1][1])


def test_a_second_prepare_scales_sampled_segs_from_their_areas_and_not_from_their_scaled_pictures(start):
    sampled = start.sample(start.prepare([start.wide]))

    again = start.prepare(sampled[1])

    assert sampled[1][0].cropped_image.shape == again[1][0].cropped_image.shape == (1, 192, 384, 3) and again[1][0].latent["samples"].shape == (1, 4, 24, 48)
    assert start.prepare(sampled[1], max_size=2048)[1][0].cropped_image.shape == (1, 192, 384, 3)


def test_inpaint_model_gives_the_conditioning_of_each_seg_its_scaled_picture_and_its_noise_mask(detail, pack, start, monkeypatch):
    given = []
    monkeypatch.setattr(pack.sampling, "sample_a_part", lambda model, add_noise, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, *rest, **more: given.append(positive[0][1]) or latent)
    of_the_seg = SimpleNamespace(apply=lambda positive, negative, image, mask: ([[positive[0][0], {**positive[0][1], "of the SEG": True}]], negative, []), doit_ipadapter=lambda model: (model, []))
    prepared = start.prepare([start.left._replace(control_net_wrapper=of_the_seg)])
    over_the_picture = detail.pipe(positive=[[torch.ones(1, 1, 8), {"mask": torch.ones(1, 128, 128)}]])

    start.sample(prepared, leftover=True, inpaint_model=True, pipe=over_the_picture)
    start.sample(prepared, leftover=True)
    start.sample(start.prepare([start.left], noise_mask=False), leftover=True, inpaint_model=True)

    with_it, without_it, without_a_mask = given
    scaled_mask = torch.nn.functional.interpolate(prepared[1][0].latent["noise_mask"][None], size=(192, 192), mode="bilinear")
    grey_under_the_mask = (torch.from_numpy(prepared[1][0].cropped_image) - 0.5) * (1 - scaled_mask.round())[0, ..., None] + 0.5
    assert torch.equal(with_it["concat_mask"], scaled_mask) and torch.allclose(with_it["concat_latent_image"], start.vae.encode(grey_under_the_mask))
    assert with_it["of the SEG"] and with_it["mask"].shape == (1, 64, 64)
    assert "concat_latent_image" not in without_it and "concat_latent_image" not in without_a_mask


def test_prepare_takes_segs_that_were_made_for_a_picture_of_another_size(pack, start):
    for_a_picture_of_half_the_size = SEVEN_FIELDS(None, np.ones((32, 32), np.float32), 1.0, (0, 16, 32, 48), (0, 16, 32, 48), "face")
    for_this_picture = SEVEN_FIELDS(None, np.ones((64, 64), np.float32), 1.0, (0, 32, 64, 96), (0, 32, 64, 96), "face")

    prepared = pack.nodes.PrepareSEGSForSampling.execute(start.image, ((64, 64), [for_a_picture_of_half_the_size]), start.vae, 96, True, 768, True, True, 0, "").result[0]

    assert prepared[0] == (128, 128) and tuple(prepared[1][0].crop_region) == (0, 32, 64, 96)
    assert torch.equal(prepared[1][0].latent["samples"], start.prepare([for_this_picture])[1][0].latent["samples"])


def test_prepare_takes_the_picture_that_a_seg_has_in_the_place_of_its_area_of_the_image(pack, start):
    white = start.left._replace(cropped_image=np.ones((1, 64, 64, 3), np.float32))

    prepared = start.prepare([white])[1][0]

    assert prepared.cropped_image.shape == (1, 192, 192, 3) and prepared.cropped_image.min() == 1.0
    assert torch.equal(prepared.latent["samples"], start.vae.encode(torch.ones(1, 192, 192, 3)))
    assert not torch.equal(prepared.latent["samples"], start.prepare([start.left])[1][0].latent["samples"])


def test_a_seg_that_is_left_out_of_the_sampling_stays_as_it_came_also_with_resolutions(pack, start):
    white = start.left._replace(cropped_image=np.ones((1, 64, 64, 3), np.float32))

    for resolutions in ("", "64x96"):
        left_out = start.prepare([white], guide_size=24, force_inpaint=False, resolutions=resolutions)

        assert left_out[1][0].latent is pack.core.LEFT_OUT_OF_SAMPLING and left_out[1][0].cropped_image is white.cropped_image
        assert tuple(left_out[1][0].crop_region) == white.crop_region and left_out[1][0].cropped_mask is white.cropped_mask
        assert start.paste(start.sample(left_out), 0)[0, 40:88, 16:48].min() == 1.0
    assert "samples" in start.prepare([white], guide_size=24, force_inpaint=True, resolutions="64x96")[1][0].latent


def test_resolutions_keep_the_picture_of_a_seg_in_its_place_when_its_crop_region_grows(pack, start):
    white = start.left._replace(cropped_image=np.ones((1, 64, 64, 3), np.float32))

    seg = start.prepare([white], resolutions="64x96")[1][0]

    assert tuple(seg.crop_region) == (0, 16, 64, 112) and seg.cropped_image.shape == (1, 96, 64, 3)
    assert seg.cropped_image[0, 16:80].min() == 1.0
    assert np.allclose(seg.cropped_image[0, :16], start.image[0, 16:32, :64].numpy(), atol=1 / 255)
    assert np.allclose(seg.cropped_image[0, 80:], start.image[0, 96:112, :64].numpy(), atol=1 / 255)


@pytest.mark.parametrize("of_the_image, of_the_seg", [((3, 3), (2, 3)), ((1, 3), (2, 3)), ((2, 3), (3, 3)), ((1, 4), (1, 3)), ((1, 3), (1, 4))],
                         ids=["the image has more frames", "the image is one picture", "the image has fewer frames", "the image has a fourth channel", "the picture of the SEG has a fourth channel"])
def test_resolutions_grow_the_picture_of_a_seg_with_the_image_of_each_frame_and_the_channels_that_both_have(pack, start, of_the_image, of_the_seg):
    (frames, channels), (own_frames, own_channels) = of_the_image, of_the_seg
    image = torch.stack([torch.full((128, 128, channels), 0.1 + 0.3 * frame) for frame in range(frames)])
    white = start.left._replace(cropped_image=np.ones((own_frames, 64, 64, own_channels), np.float32))

    seg = pack.nodes.PrepareSEGSForSampling.execute(image, ((128, 128), [white]), start.vae, 96, True, 768, True, True, 0, "64x96").result[0][1][0]

    assert seg.cropped_image.shape == (own_frames, 96, 64, 3) and seg.cropped_image[:, 16:80].min() == 1.0
    for frame in range(own_frames):
        of_the_image_there = 0.1 + 0.3 * min(frame, frames - 1)
        assert np.allclose(seg.cropped_image[frame, :16], of_the_image_there, atol=1 / 255) and np.allclose(seg.cropped_image[frame, 80:], of_the_image_there, atol=1 / 255)


def test_resolutions_keep_the_mask_of_each_frame_of_a_seg_in_its_place(start):
    of_two_frames = start.left._replace(cropped_mask=torch.stack([torch.from_numpy(start.left.cropped_mask), torch.ones(64, 64)]))

    seg = start.prepare([of_two_frames], resolutions="64x96")[1][0]

    assert tuple(seg.crop_region) == GROWN and torch.equal(seg.cropped_mask[:, 16:80], of_two_frames.cropped_mask)
    assert seg.cropped_mask[:, :16].max() == 0 and seg.cropped_mask[:, 80:].max() == 0


def test_segs_that_were_sampled_with_resolutions_are_prepared_again_with_their_sampled_pictures(pack, start):
    sampled = start.sample(start.prepare([start.left, start.wide], resolutions="64x96, 96x64"))

    again = start.prepare(sampled[1], resolutions="64x96, 96x64")

    for before, after in zip(sampled[1], again[1], strict=True):
        assert list(after.crop_region) == list(before.crop_region) and np.allclose(after.cropped_image, before.cropped_image, atol=1 / 255)
    assert not np.allclose(again[1][0].cropped_image, start.prepare([start.left], resolutions="64x96, 96x64")[1][0].cropped_image, atol=1 / 255)


ROWS_THAT_RISE = (torch.arange(128.) / 127).reshape(1, 128, 1)
CONTROL_IMAGE, ATTN_MASK = ROWS_THAT_RISE[..., None].expand(1, 128, 128, 3), ROWS_THAT_RISE.expand(1, 128, 128)
GROWN = (0, 16, 64, 112)
GROWS = SimpleNamespace(post_crop_region=lambda w, h, bbox, crop_region: GROWN)


WIDE = torch.rand(1, 128, 256, 3, generator=torch.Generator().manual_seed(5))
A_CONTROLNET_NODE = pytest.mark.parametrize("node", ["ControlNetApplyAdvancedSEGS", "ControlNetApplySEGS"])
SEGS_OF_A_SIZE = pytest.mark.parametrize("made_for", [128, 64], ids=["SEGS of the size of the picture", "SEGS of a picture of half the size"])


def segs_whose_controlnet_is_cut_out_again_for_the_grown_region(pack, start, node, made_for, grown):
    of_half_the_size = SEVEN_FIELDS(None, np.ones((32, 32), np.float32), 1.0, (0, 16, 32, 48), (8, 20, 24, 44), "face")
    segs = (made_for, 2 * made_for), [start.left if made_for == 128 else of_half_the_size]

    def with_a_controlnet(segs, control_image):
        if node == "ControlNetApplySEGS":
            return pack.nodes.ControlNetApplySEGS.doit(segs, Mock(), 1.0, control_image=control_image)[0]
        return pack.nodes.ControlNetApplyAdvancedSEGS.doit(segs, Mock(), 1.0, 0.0, 1.0, control_image=control_image, attn_mask=ATTN_MASK)[0]

    def is_cut_for_the_grown_region(wrapper, control_image=CONTROL_IMAGE):
        return (torch.allclose(wrapper.control_image, control_image[:, 16:112, :64], atol=1 / 255) and not wrapper.reads_the_picture()
                and (node == "ControlNetApplySEGS" or torch.allclose(wrapper.attn_mask, ATTN_MASK[:, 16:112, :64], atol=1 / 255)))

    one = with_a_controlnet(segs, CONTROL_IMAGE)
    of_one = one[1][0].control_net_wrapper
    behind_another = with_a_controlnet(one, 1 - CONTROL_IMAGE)
    behind_an_ipadapter = segs[0], [one[1][0]._replace(control_net_wrapper=pack.core.IPAdapterWrapper((None,) * 5, 1.0, 0.0, "linear", 0.0, 1.0, False, False, None, prev_control_net=of_one))]

    alone, second = grown(one), grown(behind_another).control_net_wrapper
    assert tuple(alone.crop_region) == GROWN
    assert alone.control_net_wrapper.control_image.shape == (1, 96, 64, 3)
    assert is_cut_for_the_grown_region(alone.control_net_wrapper) and alone.control_net_wrapper.control_net is of_one.control_net
    assert is_cut_for_the_grown_region(second, 1 - CONTROL_IMAGE) and is_cut_for_the_grown_region(second.prev_control_net)
    assert is_cut_for_the_grown_region(grown(behind_an_ipadapter).control_net_wrapper.prev_control_net)
    assert behind_an_ipadapter[1][0].control_net_wrapper.prev_control_net is of_one and of_one is one[1][0].control_net_wrapper
    return one


@SEGS_OF_A_SIZE
@A_CONTROLNET_NODE
def test_resolutions_cut_the_controlnet_that_a_seg_has_out_again_for_its_new_crop_region(pack, start, node, made_for):
    def prepared(segs, resolutions="64x96"):
        return pack.nodes.PrepareSEGSForSampling.execute(WIDE, segs, start.vae, 96, True, 768, True, True, 0, resolutions).result[0][1][0]

    one = segs_whose_controlnet_is_cut_out_again_for_the_grown_region(pack, start, node, made_for, prepared)

    assert prepared(one, resolutions="").control_net_wrapper is one[1][0].control_net_wrapper


@SEGS_OF_A_SIZE
@A_CONTROLNET_NODE
def test_apply_crop_region_hook_cuts_the_controlnet_that_a_seg_has_out_again_for_its_new_crop_region(pack, start, node, made_for):
    def by_the_hook_node(segs):
        return pack.nodes.SEGSApplyCropRegionHook.execute(pack.core.segs_scale_match(segs, WIDE.shape), GROWS).result[0][1][0]

    segs_whose_controlnet_is_cut_out_again_for_the_grown_region(pack, start, node, made_for, by_the_hook_node)


@pytest.mark.parametrize("advanced", [True, False], ids=["ControlNetAdvancedWrapper", "ControlNetWrapper"])
def test_a_controlnet_of_a_seg_keeps_its_strength_its_steps_its_preprocessor_and_its_vae_when_its_crop_region_changes(control_net_of_a_seg, pack, advanced):
    preprocessor, vae, control_net = Preprocessor(), object(), control_net_of_a_seg.control_net
    set_cond_hint = control_net.copy.return_value.set_cond_hint
    set_cond_hint.side_effect = None
    of_the_seg = pack.core.ControlNetAdvancedWrapper(control_net, 0.6, 0.2, 0.8, preprocessor, vae=vae) if advanced else pack.core.ControlNetWrapper(control_net, 0.6, preprocessor)

    control_net_of_a_seg.sample(of_the_seg.for_crop_region((0, 0, 32, 48), (64, 64)), torch.rand(1, 64, 64, 3).numpy())

    assert len(preprocessor.read) == 1 and set_cond_hint.call_args.args[1] == 0.6
    assert not advanced or (set_cond_hint.call_args.args[2] == (0.2, 0.8) and set_cond_hint.call_args.kwargs["vae"] is vae)


def test_a_controlnet_wrapper_of_another_pack_stays_with_its_seg_as_it_is(pack, start):
    of_another_pack = SimpleNamespace(apply=lambda positive, negative, image, mask: (positive, negative, []), doit_ipadapter=lambda model: (model, []))
    seg = start.left._replace(control_net_wrapper=of_another_pack)
    before_one_of_this_pack = pack.nodes.ControlNetApplyAdvancedSEGS.doit(((128, 128), [seg]), Mock(), 1.0, 0.0, 1.0, control_image=CONTROL_IMAGE)[0]

    by_the_hook_node = pack.nodes.SEGSApplyCropRegionHook.execute(((128, 128), [seg]), GROWS).result[0][1][0]
    prepared = start.prepare([seg], resolutions="64x96")
    chained = start.prepare(before_one_of_this_pack[1], resolutions="64x96")[1][0].control_net_wrapper

    assert tuple(by_the_hook_node.crop_region) == GROWN and by_the_hook_node.control_net_wrapper is of_another_pack
    assert prepared[1][0].control_net_wrapper is of_another_pack and chained.prev_control_net is of_another_pack and chained.reads_the_picture()
    assert start.sample(prepared)[1][0].cropped_image.shape == (1, 96, 64, 3)
    with pytest.raises(ValueError, match="has a latent but no picture"):
        start.sample(((128, 128), [prepared[1][0]._replace(cropped_image=None)]))


def test_the_ipadapter_of_a_seg_with_a_feathered_mask_gets_the_model_with_differential_diffusion(start):
    given = []
    of_the_seg = SimpleNamespace(apply=lambda positive, negative, image, mask: (positive, negative, []), doit_ipadapter=lambda model: (given.append(model) or model, []))

    for feather in (4, 0):
        start.sample(start.prepare([start.left._replace(control_net_wrapper=of_the_seg)], feather=feather))

    assert "denoise_mask_function" in given[0].model_options and "denoise_mask_function" not in given[1].model_options


@pytest.mark.parametrize("pictures, as_five", [(1, lambda decoded: decoded[None]), (2, lambda decoded: decoded[None]), (2, lambda decoded: decoded[:, None])],
                         ids=["one frame in the second dimension", "the frames in the second dimension", "a dimension of one frame for each picture"])
def test_a_vae_that_decodes_to_five_dimensions_gives_the_seg_a_picture_of_four(detail, pack, start, pictures, as_five):
    model, clip, vae, positive, negative = detail.pipe()
    of_five_dimensions = SimpleNamespace(**{**vars(vae), "decode": lambda latent: as_five(vae.decode(latent))})
    image = start.image.expand(pictures, -1, -1, -1)
    prepared = pack.nodes.PrepareSEGSForSampling.execute(image, ((128, 128), [start.left]), vae, 96, True, 768, True, True, 0, "").result[0]

    sampled = start.sample(prepared, pipe=(model, clip, of_five_dimensions, positive, negative))

    assert np.array_equal(sampled[1][0].cropped_image, start.sample(prepared, pipe=(model, clip, vae, positive, negative))[1][0].cropped_image)
    assert sampled[1][0].cropped_image.shape == (pictures, 192, 192, 3) and start.paste(sampled, onto=image).shape == image.shape


@pytest.mark.parametrize("guide_size", [24, 32, 96], ids=["not scaled", "scaled to the size of the whole crop region", "scaled beyond it"])
@pytest.mark.parametrize("side, border", [(24, 116), (32, 120)], ids=["a picture that was cut at the edge of the image", "a picture of the whole crop region"])
def test_prepare_cuts_a_crop_region_that_reaches_outside_the_image_to_the_image(start, side, border, guide_size):
    halves = np.concatenate([np.full((1, side, side // 2, 3), 0.2, np.float32), np.full((1, side, side // 2, 3), 0.8, np.float32)], axis=2)
    outside = SEVEN_FIELDS(halves, np.ones((32, 32), np.float32), 1.0, (104, 104, 136, 136), (104, 104, 136, 136), "face")

    prepared = start.prepare([outside], guide_size=guide_size, guide_size_for=False)
    pasted = start.paste(prepared, feather=0, onto=torch.zeros_like(start.image))

    seg = prepared[1][0]
    assert tuple(seg.crop_region) == (104, 104, 128, 128) and seg.cropped_mask.shape == (24, 24) and seg.cropped_image.shape == (1, guide_size, guide_size, 3)
    assert torch.allclose(pasted[0, 104:, 104:border - 4], torch.tensor(0.2), atol=0.02) and torch.allclose(pasted[0, 104:, border + 4:], torch.tensor(0.8), atol=0.02)
    assert pasted[0, :104].max() == 0 and pasted[0, :, :104].max() == 0


def test_picker_takes_a_seg_whose_mask_has_a_dimension_of_one_frame_as_segs_merge_makes_it(detail, pack):
    seg = detail.seg((8, 8, 56, 40), np.full((1, 32, 48, 3), 0.5, np.float32))
    seg.cropped_mask[:, :8] = 0
    of_segs_merge = seg._replace(cropped_mask=torch.from_numpy(seg.cropped_mask)[None])
    to_pick = importlib.import_module("impact.impact_server").segs_picker_map

    pack.nodes.SEGSPicker.doit("1", ((64, 64), [seg]), unique_id="a mask of two dimensions")
    pack.nodes.SEGSPicker.doit("1", ((64, 64), [of_segs_merge]), unique_id="a mask of three")

    assert to_pick["a mask of three"][0].shape == (1, 32, 48, 3) and np.array_equal(to_pick["a mask of three"][0], to_pick["a mask of two dimensions"][0])
    assert np.allclose(to_pick["a mask of three"][0][0, 0, 0], 0.5 * 0.3) and np.allclose(to_pick["a mask of three"][0][0, 0, 8], 0.5)


def test_picker_takes_a_seg_without_a_picture_when_it_has_no_fallback_image(detail, pack):
    seg = detail.seg((8, 8, 56, 40))

    picked, = pack.nodes.SEGSPicker.doit("1", ((64, 64), [seg]), unique_id="without a picture")

    assert picked[1] == [seg] and importlib.import_module("impact.impact_server").segs_picker_map["without a picture"][0].shape == (1, 64, 64, 3)


@pytest.mark.parametrize("side, border", [(24, 52), (32, 56)], ids=["a picture that was cut at the edge of the image", "a picture of the whole crop region"])
def test_segs_paste_pastes_the_picture_of_a_crop_region_that_reaches_outside_the_image_in_its_place(detail, pack, side, border):
    halves = np.concatenate([np.full((1, side, side // 2, 3), 0.2, np.float32), np.full((1, side, side // 2, 3), 0.8, np.float32)], axis=2)
    seg = detail.seg((40, 40, 72, 72))._replace(cropped_image=halves)

    pasted = pack.nodes.SEGSPaste.execute(torch.zeros(1, 64, 64, 3), ((64, 64), [seg]), 0).result[0]

    assert torch.allclose(pasted[0, 40:, 40:border], torch.tensor(0.2), atol=1e-6) and torch.allclose(pasted[0, 40:, border:], torch.tensor(0.8), atol=1e-6)


def test_segs_paste_leaves_the_frames_that_a_seg_has_no_picture_for_and_says_so(detail, pack, caplog):
    seg = detail.seg((8, 8, 40, 24))._replace(cropped_image=np.full((2, 48, 96, 3), 0.5, np.float32))

    with caplog.at_level(logging.WARNING):
        for frames in (1, 2):
            pack.nodes.SEGSPaste.execute(torch.zeros(frames, 64, 64, 3), ((64, 64), [seg]), 0)
        said_for_as_many_frames = caplog.text
        pasted = pack.nodes.SEGSPaste.execute(torch.zeros(3, 64, 64, 3), ((64, 64), [seg]), 0).result[0]

    assert torch.allclose(pasted[:2, 8:24, 8:40], torch.tensor(0.5), atol=1 / 255) and pasted[2].max() == 0
    assert pasted[:, 24:].max() == 0 and pasted[:, :, 40:].max() == 0
    assert "fewer frames" not in said_for_as_many_frames and "fewer frames" in caplog.text


def test_segs_paste_brings_a_picture_back_to_the_size_of_its_area_and_pastes_one_of_that_size_as_it_is(detail, pack):
    seg = detail.seg((8, 8, 40, 40))
    scaled, of_the_size = seg._replace(cropped_image=np.full((1, 96, 96, 3), 0.5, np.float32)), seg._replace(cropped_image=np.full((1, 32, 32, 3), 0.5, np.float32))

    def paste(seg, frames=1):
        return pack.nodes.SEGSPaste.execute(torch.zeros(frames, 64, 64, 3), ((64, 64), [seg]), 0).result[0]

    assert torch.allclose(paste(scaled)[0, 8:40, 8:40], torch.tensor(0.5), atol=1 / 255) and paste(scaled)[0, 40:].max() == 0 and paste(scaled)[0, :, 40:].max() == 0
    assert paste(of_the_size)[0, 20, 20, 0] == 0.5 and paste(scaled)[0, 20, 20, 0] != 0.5
    frames = seg._replace(cropped_image=np.concatenate([np.full((1, 96, 96, 3), value, np.float32) for value in (0.2, 0.5, 0.8)]))
    for frame, value in enumerate((0.2, 0.5, 0.8)):
        assert torch.allclose(paste(frames, 3)[frame, 8:40, 8:40], torch.tensor(value), atol=1 / 255) and paste(frames, 3)[frame, 40:].max() == 0


def test_decompose_takes_a_seg_of_the_seven_fields_of_another_pack_and_keeps_the_latent_of_a_prepared_one(pack, start):
    prepared = start.prepare([start.left])[1][0]

    of_another_pack, of_this_pack = pack.nodes.DecomposedSEG.of("place", start.left), pack.nodes.DecomposedSEG.of("place", prepared)

    assert of_another_pack.latent is None and of_another_pack.label == "face" and of_another_pack.crop_region == start.left.crop_region and of_another_pack.origin == "place"
    assert of_this_pack.latent is prepared.latent and of_this_pack._replace(label="eye").latent is prepared.latent
    assert len(pack.core.SEG._fields) == 8 and pack.core.SEG._fields[:7] == SEVEN_FIELDS._fields and pack.core.SEG(*start.left).latent is None
    assert pack.core.latent_of(start.left) is None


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


@pytest.mark.parametrize("node", ["KSampler (Advanced/SEGS)", "Detailer (SEGS)", "SEGSDetailer"])
def test_a_mask_of_the_conditioning_in_another_shape_than_the_picture_is_cropped_by_the_ratio_of_each_side(detail, pack, monkeypatch, node):
    left_of_the_picture = torch.zeros(1, 64, 64)
    left_of_the_picture[:, :, :32] = 1.0
    model, clip, vae, _, negative = detail.pipe()
    positive = [[torch.ones(1, 1, 8), {"mask": left_of_the_picture}]]
    given = []
    segs = (64, 128), [detail.seg((0, 0, 64, 64)), detail.seg((64, 0, 128, 64))]
    image = torch.rand(1, 64, 128, 3, generator=torch.Generator().manual_seed(5))

    if node == "KSampler (Advanced/SEGS)":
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
