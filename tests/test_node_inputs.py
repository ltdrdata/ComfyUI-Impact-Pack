"""A node leaves the values it was given as they were.

ComfyUI keeps the output of a node in its cache and hands the same object to every node that reads it, in later
prompts too. Run with IMPACT_COMFY_ROOT set.
"""
import inspect
import logging
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture(scope="module")
def pack():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(
            routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock()), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import core, impact_pack, impact_sampling, special_samplers, util_nodes
        yield SimpleNamespace(TwoSamplersForMask=special_samplers.TwoSamplersForMask, StringListToString=util_nodes.StringListToString,
                              FaceDetailer=impact_pack.FaceDetailer, SAMLoader=impact_pack.SAMLoader, impact_pack=impact_pack,
                              impact_server=impact_server, core=core, special_samplers=special_samplers, impact_sampling=impact_sampling)


class Sampler:
    def __init__(self, value):
        self.value, self.given = value, []

    def sample(self, latent_image):
        self.given.append(dict(latent_image))
        return {**latent_image, "samples": torch.full_like(latent_image["samples"], self.value)}


@pytest.fixture
def mask():
    mask = torch.zeros(1, 64, 64)
    mask[:, :, 32:] = 1.0
    return mask


@pytest.mark.parametrize("own_mask", [None, torch.full((1, 64, 64), 0.5)], ids=["without a noise mask", "with a noise mask"])
def test_two_samplers_for_mask_leaves_the_latent_it_was_given_as_it_was(pack, mask, own_mask):
    latent = {"samples": torch.zeros(1, 4, 8, 8), "downscale_ratio_spacial": 8}
    if own_mask is not None:
        latent["noise_mask"] = own_mask
    before = dict(latent)

    pack.TwoSamplersForMask.doit(latent, Sampler(1.0), Sampler(2.0), mask)

    assert latent.keys() == before.keys() and all(latent[key] is before[key] for key in before)
    assert torch.count_nonzero(latent["samples"]) == 0


def test_two_samplers_for_mask_gives_each_sampler_its_side_of_the_mask_and_a_result_without_one(pack, mask):
    latent = {"samples": torch.zeros(1, 4, 8, 8), "downscale_ratio_spacial": 8}
    base, masked = Sampler(1.0), Sampler(2.0)

    result = pack.TwoSamplersForMask.doit(latent, base, masked, mask)[0]

    assert torch.equal(base.given[0]["noise_mask"], 1.0 - mask) and torch.count_nonzero(base.given[0]["samples"]) == 0
    assert masked.given[0]["noise_mask"] is mask and torch.all(masked.given[0]["samples"] == 1.0)
    assert "noise_mask" not in result and torch.all(result["samples"] == 2.0) and result["downscale_ratio_spacial"] == 8


@pytest.mark.parametrize("given, joined", [("\\n", "a\nb"), (", ", "a, b")], ids=["backslash n", "another separator"])
def test_string_list_to_string_leaves_the_separator_it_was_given_as_it_was(pack, given, joined):
    join_with = [given]

    assert pack.StringListToString().doit(join_with, ["a", "b"]) == (joined,)
    assert join_with == [given]


def test_face_detailer_takes_its_default_prompt_off_the_detector_when_detection_fails(pack):
    class Detector:
        def __init__(self):
            self.aux = []

        def setAux(self, x):
            self.aux.append(x)

        def detect(self, *args, **kwargs):
            raise RuntimeError("interrupted")

    detector = Detector()
    given = dict.fromkeys(inspect.signature(pack.FaceDetailer.enhance_face).parameters)
    given["bbox_detector"] = detector

    with pytest.raises(RuntimeError, match="interrupted"):
        pack.FaceDetailer.enhance_face(**given)

    assert detector.aux == ["face", None]


@pytest.mark.parametrize("folder", ["sams", "checkpoints"])
def test_sam_loader_loads_a_file_named_sam3_as_sam3_from_either_folder(pack, monkeypatch, folder):
    files = {"sams": ["sam_vit_b_01ec64.pth"], "checkpoints": ["sd15.safetensors"]}
    files[folder].append("SAM3.1_multiplex_fp16.safetensors")
    folder_paths, loaded = pack.impact_pack.folder_paths, []
    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace(
        forward_segment=lambda images, point_inputs=None, box_inputs=None: None,
        forward_video=lambda images, initial_masks, pbar=None, target_device=None, target_dtype=None: None)))
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda name: files[name])
    monkeypatch.setattr(folder_paths, "get_full_path", lambda name, file: f"/{name}/{file}" if file in files[name] else None)
    monkeypatch.setattr(pack.impact_pack.comfy.sd, "load_checkpoint_guess_config_model_only", lambda path: loaded.append(path) or model)

    assert pack.SAMLoader.INPUT_TYPES()["required"]["model_name"][0] == ["sam_vit_b_01ec64.pth", "SAM3.1_multiplex_fp16.safetensors"]

    sam, = pack.SAMLoader().load_model("SAM3.1_multiplex_fp16.safetensors", "AUTO")
    assert loaded == [f"/{folder}/SAM3.1_multiplex_fp16.safetensors"]
    assert isinstance(sam, pack.impact_pack.core.SAM3Wrapper) and sam.model is model


def test_sam_loader_refuses_a_sam3_model_on_a_comfyui_without_sam3(pack, monkeypatch):
    monkeypatch.delattr(pack.impact_pack.comfy.model_base, "SAM3")
    with pytest.raises(Exception, match="SAM3 cannot be used with the current version of ComfyUI"):
        pack.SAMLoader().load_model("sam3.1_multiplex_fp16.safetensors", "AUTO")


@pytest.mark.parametrize("request_body", [{"1": {"class_type": "ImpactInt", "inputs": {"value": 1}}}, {}],
                         ids=["a prompt as the body itself", "empty"])
def test_a_request_without_a_prompt_passes_the_prompt_handler_as_it_is(pack, caplog, request_body):
    """ComfyUI calls the prompt handlers with every POST /prompt, and refuses one without a prompt afterwards.
    A prompt that is posted as the body itself, not as the value of "prompt", is such a request."""
    given = dict(request_body)

    with caplog.at_level(logging.ERROR):
        assert pack.impact_server.onprompt(request_body) is request_body

    assert request_body == given
    assert caplog.records == []


class Denoiser:
    def __init__(self):
        import comfy.model_sampling
        sampling = type("Sampling", (comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS), {})()
        self.inner_model = SimpleNamespace(inner_model=SimpleNamespace(model_sampling=sampling), model_patcher=SimpleNamespace(get_model_object=lambda name: sampling))

    def __call__(self, x, sigma, **kwargs):
        denoised = x * 0.5
        for function in kwargs.get("model_options", {}).get("sampler_post_cfg_function", []):
            denoised = function({"denoised": denoised, "uncond_denoised": x * 0.4, "cond": x * 0.5, "uncond": x * 0.6})
        return denoised


def one_step_depends_on_the_seed(sampler):
    def one_step(seed):
        x = torch.linspace(-1, 1, 64).reshape(1, 4, 4, 4)
        return sampler.sampler_function(Denoiser(), x, torch.tensor([5.0, 4.0]), extra_args={"seed": seed}, callback=None, disable=True, **sampler.extra_options)

    return not torch.equal(one_step(1), one_step(2))


def test_a_sampler_of_comfyui_is_told_to_draw_its_noise_anew_in_every_call_exactly_when_a_call_of_one_step_depends_on_the_seed(pack):
    import comfy.samplers
    spread_over_the_schedule = ("dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu")

    told = {name: pack.impact_sampling.KSamplerAdvancedWrapper(None, 7.0, name, "normal", [], []).draws_noise_in_each_call() for name in comfy.samplers.SAMPLER_NAMES}
    draws = {name: name not in spread_over_the_schedule and one_step_depends_on_the_seed(comfy.samplers.sampler_object(name)) for name in comfy.samplers.SAMPLER_NAMES}

    assert told == draws
    assert {"euler_ancestral", "lcm"} <= {name for name in draws if draws[name]}


@pytest.mark.parametrize("name,options", [("euler_ancestral", {"eta": 1.0, "s_noise": 1.0}), ("euler_ancestral", {"eta": 0.0, "s_noise": 1.0}),
                                          ("euler_ancestral", {"eta": 1.0, "s_noise": 0.0}), ("er_sde", {"s_noise": 0.0}), ("er_sde", {"s_noise": 1.0}),
                                          ("res_multistep", {}), ("dpmpp_2m_sde", {}), ("euler", {})])
def test_a_sampler_given_as_an_object_is_told_apart_in_the_same_way(pack, name, options):
    import comfy.samplers
    sampler = comfy.samplers.ksampler(name, options)

    told = pack.impact_sampling.KSamplerAdvancedWrapper(None, 7.0, "euler", "normal", [], [], sampler_opt=sampler).draws_noise_in_each_call()

    assert told is one_step_depends_on_the_seed(sampler)


TRACE_OUTSIDE_OF_THE_MASK = 0.25
ADDED_NOISE = 100.0


def step_noise(seed):
    return torch.randn((1, 4, 8, 8), generator=torch.Generator().manual_seed(seed))


class StepSampler:
    scheduler_func = None

    def __init__(self, draws):
        self.draws, self.seeds = draws, []
        self.params = (SimpleNamespace(get_model_object=lambda name: SimpleNamespace(latent_channels=4, latent_dimensions=2)), 7.0, "stand-in", "normal", [], [], 1.0)

    def draws_noise_in_each_call(self):
        return self.draws

    def adds_noise_in_each_step(self):
        return self.draws

    def sigma_at(self, steps, step):
        return 1.0

    def sample_advanced(self, add_noise, seed, steps, latent_image, start_at_step, end_at_step, return_with_leftover_noise, **kwargs):
        if start_at_step >= steps:
            return latent_image
        self.seeds.append(seed)
        samples = latent_image["samples"]
        inside = torch.ones_like(samples, dtype=torch.bool)
        if "noise_mask" in latent_image:
            import comfy.utils
            inside = comfy.utils.reshape_mask(latent_image["noise_mask"], samples.shape) > 0
        samples = samples + torch.where(inside, float(end_at_step - start_at_step), TRACE_OUTSIDE_OF_THE_MASK)
        if self.draws:
            samples = samples + step_noise(seed)
        if add_noise:
            samples = samples + ADDED_NOISE
        return dict(latent_image, samples=samples)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("draws", [True, False], ids=["a sampler that draws its noise", "a sampler without noise of its own"])
def test_the_regional_samplers_step_a_sampler_once_through_every_area(pack, monkeypatch, node, draws):
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    base, region = StepSampler(draws), StepSampler(draws)
    mask = torch.zeros(64, 64)
    mask[:, :32] = 1.0
    prompts = [pack.core.REGIONAL_PROMPT(mask, region)]
    start = torch.full((1, 4, 8, 8), 0.5)
    seed, steps = 100, 4

    if node == "RegionalSampler":
        result, = pack.special_samplers.RegionalSampler.doit(seed, 0, "ignore", steps, 1, 1.0, {"samples": start.clone()}, base, prompts, 0, True,
                                                              "DISABLE", "AUTO", 0.3)
        stepped, base_only_steps, added_noise = range(steps), 1, ADDED_NOISE
    else:
        result, = pack.special_samplers.RegionalSamplerAdvanced.doit(False, seed, steps, 0, steps, 0, True, True, {"samples": start.clone()}, base, prompts,
                                                                      "DISABLE", "AUTO", 0.3, unique_id=None)
        stepped, base_only_steps, added_noise = range(steps), 0, 0.0

    if draws:
        expected = start + added_noise + len(stepped) + sum(step_noise(seed + step) for step in stepped)
        torch.testing.assert_close(result["samples"], expected, rtol=0, atol=1e-5)
    else:
        expected = start + added_noise + len(stepped)
        expected[..., :4] += TRACE_OUTSIDE_OF_THE_MASK * (len(stepped) - base_only_steps)
        torch.testing.assert_close(result["samples"], expected, rtol=0, atol=0)
        assert set(base.seeds + region.seeds) == {seed}


@pytest.mark.parametrize("node", ["RegionalSampler", "TwoAdvancedSamplersForMask"])
def test_a_regional_sampler_with_denoise_0_gives_the_latent_it_was_given(pack, node):
    mask = torch.zeros(64, 64)
    mask[:, :32] = 1.0
    start = torch.full((1, 4, 8, 8), 0.5)

    if node == "RegionalSampler":
        result, = pack.special_samplers.RegionalSampler.doit(100, 0, "ignore", 4, 1, 0.0, {"samples": start.clone()}, StepSampler(False),
                                                              [pack.core.REGIONAL_PROMPT(mask, StepSampler(False))], 0, True, "DISABLE", "AUTO", 0.3)
    else:
        result, = pack.special_samplers.TwoAdvancedSamplersForMask.doit(100, 4, 0.0, {"samples": start.clone()}, StepSampler(False), StepSampler(False), mask, 0)

    assert torch.equal(result["samples"], start)


def test_comfyui_draws_noise_on_the_cpu_from_the_seed_of_any_step_of_the_last_seed(pack):
    from comfy.k_diffusion.sampling import default_noise_sampler
    last_seed = 2**64 - 1

    for step in range(4):
        seed = pack.special_samplers.seed_of_step(StepSampler(True), last_seed - step, step)
        default_noise_sampler(torch.zeros(1), seed=seed)(None, None)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
def test_the_noise_that_the_base_sampler_adds_in_a_step_stays_in_the_regions(pack, monkeypatch, node):
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    mask = torch.zeros(64, 64)
    mask[:, :32] = 1.0
    prompts = [pack.core.REGIONAL_PROMPT(mask, StepSampler(True))]
    start = torch.full((1, 4, 8, 8), 0.5)
    steps = 4

    if node == "RegionalSampler":
        base_only_steps = 0
        result, = pack.special_samplers.RegionalSampler.doit(100, 0, "ignore", steps, base_only_steps, 1.0, {"samples": start.clone()}, StepSampler(True), prompts, 0, True,
                                                              "DISABLE", "AUTO", 0.3)
    else:
        result, = pack.special_samplers.RegionalSamplerAdvanced.doit(True, 100, steps, 0, steps, 0, True, True, {"samples": start.clone()}, StepSampler(True), prompts,
                                                                      "DISABLE", "AUTO", 0.3, unique_id=None)

    in_the_region = (result["samples"] - start)[..., :4]
    assert ADDED_NOISE * 0.5 < in_the_region.min() and in_the_region.max() < ADDED_NOISE * 1.5


class ExactDenoiserOfUnitGaussianLatents(torch.nn.Module):
    dtype = torch.float32

    def __init__(self, sigma):
        super().__init__()
        self.sigma = sigma

    def forward(self, x, timesteps, **kwargs):
        sigma = self.sigma(timesteps).reshape(-1, 1, 1, 1)
        return x * sigma / torch.sqrt(sigma ** 2 + 1)


@pytest.fixture(scope="module")
def ideal_sampler(pack):
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models_base
    config = comfy.supported_models_base.BASE({"disable_unet_model_creation": True})
    config.latent_format = comfy.latent_formats.SD15()
    model = comfy.model_base.BaseModel(config, model_type=comfy.model_base.ModelType.EPS)
    model.diffusion_model = ExactDenoiserOfUnitGaussianLatents(model.model_sampling.sigma)
    model = comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    cond = [[torch.zeros(1, 1, 8), {}]]
    return lambda sampler_name="euler", scheduler="normal", sigma_factor=1.0: pack.impact_sampling.KSamplerAdvancedWrapper(model, 7.0, sampler_name, scheduler, cond, cond,
                                                                                                                         sigma_factor=sigma_factor)


@pytest.mark.parametrize("restore_latent", [True, False], ids=["restore_latent", "without restore_latent"])
@pytest.mark.parametrize("base_only_steps,seed_2nd_mode,seed_of_the_regional_stage", [(2, "ignore", 1), (0, "ignore", 1), (2, "fixed", 5), (0, "seed+seed_2nd", 6)])
def test_the_regional_sampler_with_the_same_model_in_every_area_samples_as_one_sampler_with_the_same_noise(pack, monkeypatch, ideal_sampler, base_only_steps, seed_2nd_mode,
                                                                                                         seed_of_the_regional_stage, restore_latent):
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    mask = torch.zeros(64, 64)
    mask[:, :32] = 1.0
    steps = 6

    result, = pack.special_samplers.RegionalSampler.doit(1, 5, seed_2nd_mode, steps, base_only_steps, 1.0, {"samples": torch.zeros(1, 4, 8, 8)}, ideal_sampler(),
                                                          [pack.core.REGIONAL_PROMPT(mask, ideal_sampler())], 0, restore_latent, "DISABLE", "AUTO", 0.3)

    one, latent = ideal_sampler(), {"samples": torch.zeros(1, 4, 8, 8)}
    if seed_2nd_mode == "ignore":
        expected = one.sample_advanced(True, 1, steps, latent, 0, steps, False)
    else:
        if base_only_steps > 0:
            latent = one.sample_advanced(True, 1, steps, latent, 0, base_only_steps, False)
        expected = one.sample_advanced(True, seed_of_the_regional_stage, steps, latent, base_only_steps, steps, False)
    torch.testing.assert_close(result["samples"], expected["samples"], rtol=0, atol=1e-4)


@pytest.mark.parametrize("restore_latent", [True, False], ids=["restore_latent", "without restore_latent"])
@pytest.mark.parametrize("return_with_leftover_noise", [True, False], ids=["with leftover noise", "finished"])
@pytest.mark.parametrize("start_at_step,end_at_step", [(0, 6), (0, 3), (2, 6), (2, 4)])
def test_the_regional_sampler_advanced_with_the_same_model_in_every_area_samples_as_one_sampler_over_the_same_steps(pack, monkeypatch, ideal_sampler, start_at_step, end_at_step,
                                                                                                                 return_with_leftover_noise, restore_latent):
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    mask = torch.zeros(64, 64)
    mask[:, :32] = 1.0
    steps = 6
    one, latent = ideal_sampler(), {"samples": torch.zeros(1, 4, 8, 8)}
    add_noise = start_at_step == 0
    if not add_noise:
        latent = one.sample_advanced(True, 1, steps, latent, 0, start_at_step, True)

    result, = pack.special_samplers.RegionalSamplerAdvanced.doit(add_noise, 1, steps, start_at_step, end_at_step, 0, restore_latent, return_with_leftover_noise,
                                                                  {"samples": latent["samples"].clone()}, ideal_sampler(), [pack.core.REGIONAL_PROMPT(mask, ideal_sampler())],
                                                                  "DISABLE", "AUTO", 0.3, unique_id=None)

    expected = one.sample_advanced(add_noise, 1, steps, latent, start_at_step, end_at_step, return_with_leftover_noise)
    torch.testing.assert_close(result["samples"], expected["samples"], rtol=0, atol=1e-4)


SDE_SAMPLERS = ["dpmpp_sde", "dpmpp_2m_sde", "dpmpp_3m_sde"]
SPREAD_OF_A_DENOISED_LATENT = 1.0


def spread_of_the_region_and_of_the_rest(pack, monkeypatch, base, region, additional_mode, base_only_steps=2, denoise=1.0):
    import comfy.latent_formats
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    mask = torch.zeros(256, 256)
    mask[:, :128] = 1.0

    result, = pack.special_samplers.RegionalSampler.doit(1, 0, "ignore", 20, base_only_steps, denoise, {"samples": torch.zeros(1, 4, 32, 32)}, base,
                                                          [pack.core.REGIONAL_PROMPT(mask, region)], 0, True, additional_mode, "AUTO", 0.3)

    latent = result["samples"] * comfy.latent_formats.SD15().scale_factor
    return latent[..., :16].std().item(), latent[..., 16:].std().item()


@pytest.mark.parametrize("sampler_name", SDE_SAMPLERS)
def test_an_sde_base_sampler_leaves_none_of_its_noise_in_the_region(pack, monkeypatch, ideal_sampler, sampler_name):
    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_sampler(sampler_name), ideal_sampler(), "DISABLE")

    assert region == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.2)


@pytest.mark.parametrize("sampler_name", ["euler", "dpmpp_2m"])
@pytest.mark.parametrize("sigma_factor", [2.0, 4.5])
def test_a_region_with_a_sigma_factor_above_one_is_denoised_to_a_picture(pack, monkeypatch, ideal_sampler, sampler_name, sigma_factor):
    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_sampler(), ideal_sampler(sampler_name, sigma_factor=sigma_factor), "DISABLE", denoise=0.5)

    assert region == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.2)


@pytest.mark.parametrize("base_scheduler,region_scheduler", [("normal", "karras"), ("sgm_uniform", "karras"), ("karras", "beta")])
def test_a_region_whose_scheduler_starts_above_the_base_noise_is_denoised_as_if_the_base_shared_its_scheduler(pack, monkeypatch, ideal_sampler, base_scheduler, region_scheduler):
    same, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_sampler("euler", region_scheduler), ideal_sampler("euler", region_scheduler), "DISABLE")

    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_sampler("euler", base_scheduler), ideal_sampler("euler", region_scheduler), "DISABLE")

    assert region == pytest.approx(same, abs=0.03)


@pytest.mark.parametrize("region_scheduler", ["normal", "sgm_uniform"])
def test_a_region_whose_scheduler_is_below_the_base_noise_after_the_base_only_steps_is_denoised_as_if_the_base_shared_its_scheduler(pack, monkeypatch, ideal_sampler, region_scheduler):
    same, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_sampler("euler", region_scheduler), ideal_sampler("euler", region_scheduler), "DISABLE")

    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_sampler("euler", "karras"), ideal_sampler("euler", region_scheduler), "DISABLE")

    assert region == pytest.approx(same, abs=0.03)


def spread_of_a_noised_latent(sigma):
    return (1 + sigma ** 2) ** 0.5


class ModelInputs:
    def __init__(self, sampler):
        model, *others = sampler.params
        model, self.latents, self.sigmas, self.pictures = model.clone(), [], [], []
        model.set_model_unet_function_wrapper(self.keep)
        sampler.params = (model, *others)

    def keep(self, apply_model, args):
        self.latents.append(args["input"][0].clone())
        self.sigmas.append(args["timestep"][0].item())
        pictures = apply_model(args["input"], args["timestep"], **args["c"])
        self.pictures.append(pictures[0].clone())
        return pictures

    def noise_levels(self, columns, spread_at=spread_of_a_noised_latent):
        return [latent[..., columns].std().item() / spread_at(sigma) for latent, sigma in zip(self.latents, self.sigmas)]


LEAST_OF_THE_TOLD_NOISE, MOST_OF_THE_TOLD_NOISE = 0.75, 1.2


def assert_at_the_noise_the_model_is_told(levels):
    assert LEAST_OF_THE_TOLD_NOISE < min(levels) and max(levels) < MOST_OF_THE_TOLD_NOISE, levels


LEFT_HALF, RIGHT_HALF = slice(0, 16), slice(16, 32)


def image_mask(columns):
    mask = torch.zeros(256, 256)
    mask[:, int(columns.start * 8):int(columns.stop * 8)] = 1.0
    return mask


def sample_with_regions(pack, monkeypatch, base, regions, **way):
    return sample_with_prompts(pack, monkeypatch, base, [pack.core.REGIONAL_PROMPT(image_mask(columns), sampler) for columns, sampler in regions], **way)


def sample_with_prompts(pack, monkeypatch, base, prompts, node="RegionalSampler", seed_2nd_mode="ignore", base_only_steps=2, steps=20, denoise=1.0, restore_latent=True,
                        overlap_factor=0, additional_mode="DISABLE"):
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    latent = {"samples": torch.zeros(1, 4, 32, 32)}

    if node == "RegionalSampler":
        result, = pack.special_samplers.RegionalSampler.doit(1, 5, seed_2nd_mode, steps, base_only_steps, denoise, latent, base, prompts, overlap_factor, restore_latent,
                                                              additional_mode, "AUTO", 0.3)
    elif node == "TwoAdvancedSamplersForMask":
        (region,) = prompts
        result, = pack.special_samplers.TwoAdvancedSamplersForMask.doit(1, steps, denoise, latent, base, region.sampler, region.mask, overlap_factor)
    else:
        result, = pack.special_samplers.RegionalSamplerAdvanced.doit(True, 1, steps, 0, steps, overlap_factor, restore_latent, False, latent, base, prompts,
                                                                      additional_mode, "AUTO", 0.3, unique_id=None)
    return result["samples"]


@pytest.mark.parametrize("restore_latent", [True, False], ids=["restore_latent", "without restore_latent"])
@pytest.mark.parametrize("way", [{}, {"base_only_steps": 0}, {"seed_2nd_mode": "fixed"}, {"node": "RegionalSamplerAdvanced"}],
                         ids=["base_only_steps 2", "base_only_steps 0", "seed_2nd_mode fixed", "RegionalSamplerAdvanced"])
def test_the_model_of_the_base_sampler_is_shown_a_region_with_a_sigma_factor_above_one_at_the_noise_it_is_told(pack, monkeypatch, ideal_sampler, way, restore_latent):
    base = ideal_sampler(scheduler="karras")
    given = ModelInputs(base)

    sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, ideal_sampler(scheduler="karras", sigma_factor=2.0))], restore_latent=restore_latent, **way)

    assert_at_the_noise_the_model_is_told(given.noise_levels(LEFT_HALF))


@pytest.mark.parametrize("sampler_name,additional_mode", [("euler", "DISABLE"), ("dpmpp_2m_sde", "ratio between")])
@pytest.mark.parametrize("sigma_factor", [0.5, 0.7])
def test_the_model_of_a_region_with_a_sigma_factor_below_one_is_given_its_area_at_the_noise_it_is_told_after_the_base_only_steps(pack, monkeypatch, ideal_sampler, sampler_name,
                                                                                                                                additional_mode, sigma_factor):
    import comfy.latent_formats
    region = ideal_sampler(sampler_name, "karras", sigma_factor)
    given = ModelInputs(region)

    result = sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), [(LEFT_HALF, region)], additional_mode=additional_mode)

    assert_at_the_noise_the_model_is_told(given.noise_levels(LEFT_HALF))
    assert (result[..., LEFT_HALF] * comfy.latent_formats.SD15().scale_factor).std().item() == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.2)


def test_the_models_of_two_regions_with_sigma_factors_below_one_are_given_their_areas_at_the_noise_they_are_told_after_the_base_only_steps(pack, monkeypatch, ideal_sampler):
    first, second = ideal_sampler(scheduler="karras", sigma_factor=0.7), ideal_sampler(scheduler="karras", sigma_factor=0.5)
    given_first, given_second = ModelInputs(first), ModelInputs(second)

    sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), [(FIRST_QUARTER, first), (SECOND_QUARTER, second)])

    assert_at_the_noise_the_model_is_told(given_first.noise_levels(FIRST_QUARTER))
    assert_at_the_noise_the_model_is_told(given_second.noise_levels(SECOND_QUARTER))


def test_the_model_of_a_region_with_a_sigma_factor_below_one_is_shown_an_earlier_region_as_its_sampler_left_it_in_its_first_step_after_the_base_only_steps(pack, monkeypatch,
                                                                                                                                                          ideal_sampler):
    base, earlier, region = (ideal_sampler(scheduler="karras", sigma_factor=factor) for factor in (1.0, 1.0, 0.5))
    given_earlier, given_region = ModelInputs(earlier), ModelInputs(region)

    sample_with_regions(pack, monkeypatch, base, [(FIRST_QUARTER, earlier), (SECOND_QUARTER, region)])

    left_by_the_earlier_region = given_earlier.latents[1]
    torch.testing.assert_close(given_region.latents[0][..., FIRST_QUARTER], left_by_the_earlier_region[..., FIRST_QUARTER], rtol=0, atol=1e-4)


def test_a_region_that_starts_below_the_base_noise_leaves_the_sigmas_that_its_scheduler_func_gives_as_they_were(pack, monkeypatch, ideal_sampler):
    region = ideal_sampler(scheduler="karras", sigma_factor=0.7)
    sigmas = pack.impact_sampling.calculate_sigmas(region.params[0], "euler", "karras", 20)
    region.scheduler_func = lambda model, sampler_name, steps: sigmas
    as_they_were = sigmas.clone()

    sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), [(LEFT_HALF, region)])

    torch.testing.assert_close(sigmas, as_they_were, rtol=0, atol=0)


def test_a_region_with_a_sigma_factor_of_zero_leaves_the_area_of_the_base_sampler_finite_after_the_base_only_steps(pack, monkeypatch, ideal_sampler):
    result = sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), [(LEFT_HALF, ideal_sampler("uni_pc", "karras", 0.0))])

    assert result[..., RIGHT_HALF].isfinite().all()


@pytest.mark.parametrize("region_scheduler", ["normal", "beta"])
def test_the_model_of_the_base_sampler_is_shown_a_region_with_a_scheduler_above_its_own_at_the_noise_it_is_told(pack, monkeypatch, ideal_sampler, region_scheduler):
    base = ideal_sampler(scheduler="karras")
    given = ModelInputs(base)

    sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, ideal_sampler(scheduler=region_scheduler))])

    assert_at_the_noise_the_model_is_told(given.noise_levels(LEFT_HALF))


@pytest.mark.parametrize("sigma_factor_of_the_later_region", [1.5, 1.0])
def test_the_model_of_the_base_sampler_is_shown_each_of_two_regions_at_the_noise_it_is_told_and_their_overlap_at_first_and_never_above_it(pack, monkeypatch, ideal_sampler,
                                                                                                                                       sigma_factor_of_the_later_region):
    base = ideal_sampler(scheduler="karras")
    given = ModelInputs(base)
    first, later = ideal_sampler(scheduler="karras", sigma_factor=2.0), ideal_sampler(scheduler="karras", sigma_factor=sigma_factor_of_the_later_region)

    sample_with_regions(pack, monkeypatch, base, [(slice(0, 16), first), (slice(8, 24), later)], base_only_steps=0)

    assert_at_the_noise_the_model_is_told(given.noise_levels(slice(0, 8)))
    assert_at_the_noise_the_model_is_told(given.noise_levels(slice(16, 24)))
    assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given.noise_levels(slice(8, 16)), first_calls=2)


FIRST_QUARTER, SECOND_QUARTER = slice(0, 8), slice(8, 16)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("first,second", [(1.0, 2.0), (2.0, 1.0), (1.5, 2.0), (0.7, 2.0), (0.7, 1.0)])
def test_the_model_of_a_region_is_shown_a_region_with_a_higher_sigma_factor_at_the_noise_it_is_told(pack, monkeypatch, ideal_sampler, node, first, second):
    regions = [(FIRST_QUARTER, ideal_sampler(scheduler="karras", sigma_factor=first)), (SECOND_QUARTER, ideal_sampler(scheduler="karras", sigma_factor=second))]
    (_, lower), (columns_of_the_higher, _) = regions if first < second else reversed(regions)
    given = ModelInputs(lower)

    sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), regions, node=node)

    after_the_higher_region_was_sampled_once = slice(1, None)
    assert_at_the_noise_the_model_is_told(given.noise_levels(columns_of_the_higher)[after_the_higher_region_was_sampled_once])


@pytest.mark.parametrize("sigma_factor", [0.5, 2.0])
def test_the_model_of_a_region_is_shown_the_area_of_the_base_sampler_as_that_sampler_left_it(pack, monkeypatch, ideal_sampler, sigma_factor):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras", sigma_factor=sigma_factor)
    given_base, given_region = ModelInputs(base), ModelInputs(region)

    sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, region)], base_only_steps=0)

    # In the first step ComfyUI adds the noise of the region to the whole latent.
    for shown, left in zip(given_region.latents[1:], given_base.latents[2:]):
        torch.testing.assert_close(shown[..., RIGHT_HALF], left[..., RIGHT_HALF], rtol=0, atol=1e-4)


def test_every_model_is_shown_regions_that_name_no_more_noise_than_its_own_sampler_as_they_are(pack, monkeypatch, ideal_sampler):
    base, first, second = (ideal_sampler(scheduler="karras", sigma_factor=factor) for factor in (1.0, 1.0, 0.7))
    given_base, given_first, given_second = ModelInputs(base), ModelInputs(first), ModelInputs(second)

    sample_with_regions(pack, monkeypatch, base, [(FIRST_QUARTER, first), (SECOND_QUARTER, second)], base_only_steps=0)

    for step in range(1, 19):
        for shown, columns, as_it_is in ((given_base.latents[step], FIRST_QUARTER, given_first.latents[step]), (given_base.latents[step], SECOND_QUARTER, given_second.latents[step]),
                                         (given_first.latents[step], SECOND_QUARTER, given_second.latents[step])):
            torch.testing.assert_close(shown[..., columns], as_it_is[..., columns], rtol=0, atol=1e-4)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
def test_a_region_of_an_sde_sampler_is_shown_around_the_picture_of_the_second_sampling_of_ratio_between(pack, monkeypatch, ideal_sampler, node):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler("dpmpp_2m_sde", "karras", 2.0)
    given_base, given_region = ModelInputs(base), ModelInputs(region)

    sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, region)], node=node, base_only_steps=0, additional_mode="ratio between")

    assert len(given_base.latents) == 20 and len(given_region.latents) == 39
    for step in range(1, 20):
        expected = torch.lerp(given_region.pictures[2 * step - 1], given_region.latents[2 * step], given_base.sigmas[step] / given_region.sigmas[2 * step])
        torch.testing.assert_close(given_base.latents[step][..., LEFT_HALF], expected[..., LEFT_HALF], rtol=0, atol=1e-3)


def go_on_with_regions(pack, monkeypatch, latent, base, regions, start_at_step, end_at_step=20, add_noise=False, overlap_factor=0):
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    prompts = [pack.core.REGIONAL_PROMPT(image_mask(columns), sampler) for columns, sampler in regions]
    result, = pack.special_samplers.RegionalSamplerAdvanced.doit(add_noise, 1, 20, start_at_step, end_at_step, overlap_factor, True, end_at_step < 20, latent, base,
                                                                  prompts, "DISABLE", "AUTO", 0.3, unique_id=None)
    return result


@pytest.mark.parametrize("handed_over_at_step", [1, 5, 10])
def test_a_regional_sampler_advanced_that_goes_on_from_another_shows_the_base_sampler_every_region_at_the_noise_it_is_told_from_its_first_step(pack, monkeypatch, ideal_sampler,
                                                                                                                                           handed_over_at_step):
    base = ideal_sampler(scheduler="karras")
    regions = [(FIRST_QUARTER, ideal_sampler(scheduler="karras", sigma_factor=2.0)), (SECOND_QUARTER, ideal_sampler(scheduler="karras", sigma_factor=3.0))]
    empty = {"samples": torch.zeros(1, 4, 32, 32)}
    in_one_node = go_on_with_regions(pack, monkeypatch, empty, base, regions, 0, add_noise=True)
    latent = go_on_with_regions(pack, monkeypatch, empty, base, regions, 0, handed_over_at_step, add_noise=True)
    given = ModelInputs(base)

    result = go_on_with_regions(pack, monkeypatch, latent, base, regions, handed_over_at_step)

    assert_at_the_noise_the_model_is_told(given.noise_levels(FIRST_QUARTER))
    assert_at_the_noise_the_model_is_told(given.noise_levels(SECOND_QUARTER))
    torch.testing.assert_close(result["samples"], in_one_node["samples"], rtol=0, atol=1e-4)


@pytest.mark.parametrize("handed_over_at_step", [2, 5])
@pytest.mark.parametrize("first,later,overlap_factor", [(slice(0, 16), slice(8, 24), 0), (FIRST_QUARTER, SECOND_QUARTER, 32)], ids=["in their masks", "through the overlap_factor alone"])
def test_a_regional_sampler_advanced_that_goes_on_from_another_gives_the_result_of_one_node_where_a_region_shares_cells_with_a_later_noisier_one(pack, monkeypatch, ideal_sampler,
                                                                                                                                             first, later, overlap_factor,
                                                                                                                                             handed_over_at_step):
    base = ideal_sampler(scheduler="karras")
    regions = [(first, ideal_sampler(scheduler="karras")), (later, ideal_sampler(scheduler="karras", sigma_factor=2.0))]
    empty = {"samples": torch.zeros(1, 4, 32, 32)}
    in_one_node = go_on_with_regions(pack, monkeypatch, empty, base, regions, 0, add_noise=True, overlap_factor=overlap_factor)
    latent = go_on_with_regions(pack, monkeypatch, empty, base, regions, 0, handed_over_at_step, add_noise=True, overlap_factor=overlap_factor)

    result = go_on_with_regions(pack, monkeypatch, latent, base, regions, handed_over_at_step, overlap_factor=overlap_factor)

    torch.testing.assert_close(result["samples"], in_one_node["samples"], rtol=0, atol=1e-2)


@pytest.mark.parametrize("first,later,overlap_factor,handed_over_at_step", [(1.5, 2.0, 0, 1), (2.0, 1.5, 0, 1), (1.5, 2.0, 0, 5), (2.0, 1.5, 32, 5), (1.0, 2.0, 32, 10)])
def test_a_regional_sampler_advanced_that_goes_on_from_another_shows_no_model_a_region_with_more_noise_than_it_is_told(pack, monkeypatch, ideal_sampler, first, later,
                                                                                                                     overlap_factor, handed_over_at_step):
    base, first, later = (ideal_sampler(scheduler="karras", sigma_factor=factor) for factor in (1.0, first, later))
    regions = [(FIRST_QUARTER, first), (SECOND_QUARTER, later)]
    latent = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, regions, 0, handed_over_at_step, add_noise=True, overlap_factor=overlap_factor)
    given_base, given_first, given_later = (ModelInputs(sampler) for sampler in (base, first, later))

    go_on_with_regions(pack, monkeypatch, latent, base, regions, handed_over_at_step, overlap_factor=overlap_factor)

    for columns in (FIRST_QUARTER, SECOND_QUARTER):
        assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given_base.noise_levels(columns), first_calls=1)
        for given in (given_first, given_later):
            assert max(given.noise_levels(columns)) < MOST_OF_THE_TOLD_NOISE, given.noise_levels(columns)


@pytest.mark.parametrize("regions,overlap_factor,cells_of_the_region", [([(slice(8.5, 9.5), 3.0)], 10, slice(8, 10)), ([(slice(0, 8), 2.0), (slice(2, 16), 1.0)], 0, slice(0, 8))],
                         ids=["whose mask covers no cell by more than half", "that a later region with less noise covers for the most part"])
def test_a_regional_sampler_advanced_that_goes_on_from_another_gives_the_result_of_one_node_with_a_region(pack, monkeypatch, ideal_sampler, regions, overlap_factor,
                                                                                                       cells_of_the_region):
    base = ideal_sampler(scheduler="karras")
    regions = [(columns, ideal_sampler(scheduler="karras", sigma_factor=sigma_factor)) for columns, sigma_factor in regions]
    empty = {"samples": torch.zeros(1, 4, 32, 32)}
    in_one_node = go_on_with_regions(pack, monkeypatch, empty, base, regions, 0, add_noise=True, overlap_factor=overlap_factor)
    latent = go_on_with_regions(pack, monkeypatch, empty, base, regions, 0, 5, add_noise=True, overlap_factor=overlap_factor)
    given = ModelInputs(base)

    result = go_on_with_regions(pack, monkeypatch, latent, base, regions, 5, overlap_factor=overlap_factor)

    assert max(given.noise_levels(cells_of_the_region)) < MOST_OF_THE_TOLD_NOISE
    torch.testing.assert_close(result["samples"], in_one_node["samples"], rtol=0, atol=1e-2)


def mixed_with_cells_around(prediction):
    return torch.lerp(prediction, torch.nn.functional.avg_pool2d(prediction, 5, stride=1, padding=2, count_include_pad=False), 0.5)


def samplers_whose_models_look_at_cells_around(ideal_sampler, sigma_factors):
    samplers = [ideal_sampler(scheduler="karras", sigma_factor=sigma_factor) for sigma_factor in (1.0, *sigma_factors)]
    for sampler in samplers:
        model, *others = sampler.params
        model = model.clone()
        model.set_model_unet_function_wrapper(lambda apply_model, args: mixed_with_cells_around(apply_model(args["input"], args["timestep"], **args["c"])))
        sampler.params = (model, *others)
    return samplers


with_each_layout_of_regions = pytest.mark.parametrize("columns,sigma_factors,overlap_factor", [
    ([LEFT_HALF], [2.0], 10), ([LEFT_HALF], [1.1], 0), ([FIRST_QUARTER, SECOND_QUARTER], [1.0, 2.0], 10), ([FIRST_QUARTER, SECOND_QUARTER], [2.0, 1.5], 32),
    ([slice(0, 8), slice(2, 16)], [2.0, 1.0], 0), ([LEFT_HALF], [0.7], 10)],
    ids=["a region at 2.0", "a region at 1.1", "regions at 1.0 and 2.0", "regions at 2.0 and 1.5 that share cells", "a region at 2.0 under one at 1.0", "a region at 0.7"])


@with_each_layout_of_regions
@pytest.mark.parametrize("stops", [(5,), (5, 12)], ids=["two nodes", "three nodes"])
def test_a_regional_sampler_advanced_split_into_nodes_gives_the_result_of_one_node(pack, monkeypatch, ideal_sampler, columns, sigma_factors, overlap_factor, stops):
    base, *of_regions = samplers_whose_models_look_at_cells_around(ideal_sampler, sigma_factors)
    regions = list(zip(columns, of_regions))
    in_one_node = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, regions, 0, add_noise=True, overlap_factor=overlap_factor)

    latent = {"samples": torch.zeros(1, 4, 32, 32)}
    for start, end in zip((0, *stops), (*stops, 20)):
        latent = go_on_with_regions(pack, monkeypatch, latent, base, regions, start, end, add_noise=start == 0, overlap_factor=overlap_factor)

    torch.testing.assert_close(latent["samples"], in_one_node["samples"], rtol=0, atol=0)


@with_each_layout_of_regions
@pytest.mark.parametrize("stops", [(), (8,)], ids=["one node", "two nodes"])
def test_a_regional_sampler_split_into_its_base_sampler_and_regional_sampler_advanced_nodes_gives_the_same_result(pack, monkeypatch, ideal_sampler, columns, sigma_factors,
                                                                                                                 overlap_factor, stops):
    base, *of_regions = samplers_whose_models_look_at_cells_around(ideal_sampler, sigma_factors)
    regions = list(zip(columns, of_regions))
    in_one_node = sample_with_regions(pack, monkeypatch, base, regions, base_only_steps=2, overlap_factor=overlap_factor)

    latent = base.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 2, True)
    for start, end in zip((2, *stops), (*stops, 20)):
        latent = go_on_with_regions(pack, monkeypatch, latent, base, regions, start, end, overlap_factor=overlap_factor)

    torch.testing.assert_close(latent["samples"], in_one_node, rtol=0, atol=0)


@with_each_layout_of_regions
def test_a_regional_sampler_without_base_only_steps_gives_the_result_of_a_regional_sampler_advanced_that_adds_the_noise(pack, monkeypatch, ideal_sampler, columns, sigma_factors,
                                                                                                                      overlap_factor):
    base, *of_regions = samplers_whose_models_look_at_cells_around(ideal_sampler, sigma_factors)
    regions = list(zip(columns, of_regions))

    with_regional_sampler = sample_with_regions(pack, monkeypatch, base, regions, base_only_steps=0, overlap_factor=overlap_factor)
    with_regional_sampler_advanced = sample_with_regions(pack, monkeypatch, base, regions, node="RegionalSamplerAdvanced", overlap_factor=overlap_factor)

    torch.testing.assert_close(with_regional_sampler_advanced, with_regional_sampler, rtol=0, atol=0)


@pytest.mark.parametrize("sigma_factor", [2.0, 1.5, 0.7, 0.5])
@pytest.mark.parametrize("handed_over_at_step", [5, 10])
def test_a_sampler_that_goes_on_from_a_regional_sampler_advanced_is_given_a_region_with_a_sigma_factor_other_than_one_at_the_noise_it_is_told(pack, monkeypatch, ideal_sampler,
                                                                                                                                       sigma_factor, handed_over_at_step):
    import comfy.latent_formats
    base, sampler_that_goes_on = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras")
    regions = [(LEFT_HALF, ideal_sampler(scheduler="karras", sigma_factor=sigma_factor))]
    latent = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, regions, 0, handed_over_at_step, add_noise=True)
    given = ModelInputs(sampler_that_goes_on)

    result = sampler_that_goes_on.sample_advanced(False, 1, 20, latent, handed_over_at_step, 20, False)["samples"]

    assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given.noise_levels(LEFT_HALF), first_calls=1)
    assert (result[..., LEFT_HALF] * comfy.latent_formats.SD15().scale_factor).std().item() == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.2)


@pytest.mark.parametrize("regions_that_go_on", [[(LEFT_HALF, 1.0)], [(LEFT_HALF, 3.0)], [(RIGHT_HALF, 2.0)], [(FIRST_QUARTER, 2.0), (SECOND_QUARTER, 2.0)]],
                         ids=["with another sigma_factor below", "with another sigma_factor above", "over other cells", "more of them"])
def test_a_regional_sampler_advanced_that_goes_on_from_another_with_other_regions_gives_no_model_more_noise_than_it_is_told(pack, monkeypatch, ideal_sampler, regions_that_go_on):
    base = ideal_sampler(scheduler="karras")
    latent = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, [(LEFT_HALF, ideal_sampler(scheduler="karras", sigma_factor=2.0))], 0, 5,
                                add_noise=True)
    regions = [(columns, ideal_sampler(scheduler="karras", sigma_factor=sigma_factor)) for columns, sigma_factor in regions_that_go_on]
    given = [ModelInputs(sampler) for sampler in (base, *(sampler for _, sampler in regions))]

    go_on_with_regions(pack, monkeypatch, latent, base, regions, 5)

    for given_model in given:
        for columns in (FIRST_QUARTER, SECOND_QUARTER, RIGHT_HALF):
            assert max(given_model.noise_levels(columns)) < MOST_OF_THE_TOLD_NOISE, given_model.noise_levels(columns)


@pytest.mark.parametrize("sigma_factor", [2.0, 3.0, 0.7, 0.5])
def test_a_regional_sampler_advanced_that_goes_on_after_another_and_a_plain_sampler_gives_the_model_of_a_region_the_noise_it_is_told(pack, monkeypatch, ideal_sampler, sigma_factor):
    import comfy.latent_formats
    base, plain = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras")
    region = ideal_sampler(scheduler="karras", sigma_factor=sigma_factor)
    regions = [(LEFT_HALF, region)]
    latent = base.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 2, True)
    latent = go_on_with_regions(pack, monkeypatch, latent, base, regions, 2, 5)
    latent = plain.sample_advanced(False, 1, 20, latent, 5, 8, True)
    given = ModelInputs(region)

    result = go_on_with_regions(pack, monkeypatch, latent, base, regions, 8)["samples"]

    assert_at_the_noise_the_model_is_told(given.noise_levels(LEFT_HALF)[:1])
    assert (result[..., LEFT_HALF] * comfy.latent_formats.SD15().scale_factor).std().item() == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.2)


def test_a_regional_sampler_advanced_goes_on_from_a_latent_that_another_node_copied_as_from_one_without_the_noise_of_the_regions(pack, monkeypatch, ideal_sampler):
    base, regions = ideal_sampler(scheduler="karras"), [(LEFT_HALF, ideal_sampler(scheduler="karras", sigma_factor=2.0))]
    latent = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, regions, 0, 5, add_noise=True)
    copied = dict(latent, samples=latent["samples"].clone())
    of_a_plain_sampler = {"samples": latent["samples"].clone()}

    result = go_on_with_regions(pack, monkeypatch, copied, base, regions, 5)["samples"]

    torch.testing.assert_close(result, go_on_with_regions(pack, monkeypatch, of_a_plain_sampler, base, regions, 5)["samples"], rtol=0, atol=0)


def test_two_regional_sampler_advanced_nodes_that_go_on_from_the_same_latent_give_the_same_result(pack, monkeypatch, ideal_sampler):
    base, regions = ideal_sampler(scheduler="karras"), [(LEFT_HALF, ideal_sampler(scheduler="karras", sigma_factor=2.0))]
    latent = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, regions, 0, 5, add_noise=True)

    first = go_on_with_regions(pack, monkeypatch, latent, base, regions, 5)["samples"]
    second = go_on_with_regions(pack, monkeypatch, latent, base, regions, 5)["samples"]

    torch.testing.assert_close(second, first, rtol=0, atol=0)


def test_a_regional_sampler_advanced_split_into_nodes_after_the_schedule_of_a_region_has_ended_gives_the_result_of_one_node(pack, monkeypatch, ideal_sampler):
    base, ended, region = (ideal_sampler(scheduler="karras", sigma_factor=sigma_factor) for sigma_factor in (1.0, 1.0, 2.0))
    ended.scheduler_func = lambda model, sampler_name, steps: pack.impact_sampling.calculate_sigmas(model, sampler_name, "karras", 12)
    regions = [(FIRST_QUARTER, ended), (SECOND_QUARTER, region)]
    of_the_base_sampler = base.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 14, True)
    in_one_node = go_on_with_regions(pack, monkeypatch, of_the_base_sampler, base, regions, 14)

    latent = go_on_with_regions(pack, monkeypatch, of_the_base_sampler, base, regions, 14, 17)
    result = go_on_with_regions(pack, monkeypatch, latent, base, regions, 17)

    torch.testing.assert_close(result["samples"], in_one_node["samples"], rtol=0, atol=0)


def test_a_regional_sampler_advanced_goes_on_from_a_latent_that_another_node_resized(pack, monkeypatch, ideal_sampler):
    base, regions = ideal_sampler(scheduler="karras"), [(LEFT_HALF, ideal_sampler(scheduler="karras", sigma_factor=2.0))]
    latent = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, regions, 0, 5, add_noise=True)
    resized = dict(latent, samples=torch.nn.functional.interpolate(latent["samples"], scale_factor=2))

    result = go_on_with_regions(pack, monkeypatch, resized, base, regions, 5)["samples"]

    assert result.shape == resized["samples"].shape and result.isfinite().all()


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("restore_latent", [True, False], ids=["restore_latent", "without restore_latent"])
def test_a_region_with_a_sigma_factor_above_one_and_the_area_outside_come_out_as_each_sampler_makes_them_alone(pack, monkeypatch, ideal_sampler, node, restore_latent):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras", sigma_factor=2.0)

    result = sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, region)], node=node, base_only_steps=0, restore_latent=restore_latent)

    for sampler, columns in ((region, LEFT_HALF), (base, RIGHT_HALF)):
        alone = sampler.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 20, False)["samples"]
        torch.testing.assert_close(result[..., columns], alone[..., columns], rtol=0, atol=1e-4)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("restore_latent", [True, False], ids=["restore_latent", "without restore_latent"])
def test_two_regions_with_different_sigma_factors_come_out_as_each_sampler_makes_them_alone(pack, monkeypatch, ideal_sampler, node, restore_latent):
    base, first, second = (ideal_sampler(scheduler="karras", sigma_factor=factor) for factor in (1.0, 1.0, 2.0))

    result = sample_with_regions(pack, monkeypatch, base, [(FIRST_QUARTER, first), (SECOND_QUARTER, second)], node=node, base_only_steps=0, restore_latent=restore_latent)

    for sampler, columns in ((first, FIRST_QUARTER), (second, SECOND_QUARTER), (base, RIGHT_HALF)):
        alone = sampler.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 20, False)["samples"]
        torch.testing.assert_close(result[..., columns], alone[..., columns], rtol=0, atol=1e-4)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("sampler_name", ["dpmpp_sde", "euler_ancestral"])
def test_a_region_whose_sampler_draws_noise_leaves_none_of_it_outside_the_region_without_restore_latent(pack, monkeypatch, ideal_sampler, node, sampler_name):
    base = ideal_sampler()

    result = sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, ideal_sampler(sampler_name))], node=node, restore_latent=False)

    alone = base.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 20, False)["samples"]
    torch.testing.assert_close(result[..., RIGHT_HALF], alone[..., RIGHT_HALF], rtol=0, atol=1e-4)


OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE = 32
BAND = slice(LEFT_HALF.stop, LEFT_HALF.stop + 2)


def test_the_band_that_the_overlap_factor_adds_to_a_region_is_sampled_by_the_base_sampler_and_the_one_of_the_region_in_turn(pack, monkeypatch, ideal_sampler):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras")

    result = sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, region)], node="RegionalSamplerAdvanced", overlap_factor=OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE)

    expected = region.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 1, True)
    for step in range(1, 20):
        for sampler in (base, region):
            expected = sampler.sample_advanced(False, 1, 20, expected, step, step + 1, True)
    torch.testing.assert_close(result[..., BAND], expected["samples"][..., BAND], rtol=0, atol=1e-4)


OVERLAP_FACTOR_OF_HALF_A_CELL_ON_THE_LEFT = 10
HALF_COVERED_CELL = slice(RIGHT_HALF.start - 1, RIGHT_HALF.start)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
def test_a_cell_that_a_region_covers_by_half_is_sampled_by_the_base_sampler_and_by_half_by_the_sde_sampler_of_the_region_in_turn(pack, monkeypatch, ideal_sampler, node):
    base, region = ideal_sampler(), ideal_sampler("dpmpp_sde")
    after_two_steps = base.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 2, True)

    if node == "RegionalSampler":
        result = sample_with_regions(pack, monkeypatch, base, [(RIGHT_HALF, region)], base_only_steps=2, overlap_factor=OVERLAP_FACTOR_OF_HALF_A_CELL_ON_THE_LEFT)
    else:
        result = go_on_with_regions(pack, monkeypatch, after_two_steps, base, [(RIGHT_HALF, region)], 2, overlap_factor=OVERLAP_FACTOR_OF_HALF_A_CELL_ON_THE_LEFT)["samples"]

    expected, by_half = after_two_steps["samples"], torch.full((256, 256), 0.5)
    for step in range(2, 20):
        by_the_base = base.sample_advanced(False, 1, 20, {"samples": expected}, step, step + 1, True)["samples"]
        by_the_region = region.sample_advanced(False, 1, 20, {"samples": by_the_base, "noise_mask": by_half}, step, step + 1, True, recovery_mode="DISABLE")["samples"]
        expected = torch.lerp(by_the_base, by_the_region, 0.5)
    torch.testing.assert_close(result[..., HALF_COVERED_CELL], expected[..., HALF_COVERED_CELL], rtol=0, atol=1e-4)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
def test_the_band_of_a_region_comes_out_with_more_of_a_picture_the_higher_its_sigma_factor_is_above_one_but_with_less_than_one_sampler_makes(
        pack, monkeypatch, ideal_sampler, node):
    def spread_of_the_band(sigma_factor):
        region = ideal_sampler(scheduler="karras", sigma_factor=sigma_factor)
        return sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), [(LEFT_HALF, region)], node=node,
                                   overlap_factor=OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE)[..., BAND].std().item()

    at_equal_noise, at_twice_the_noise, at_more_noise = (spread_of_the_band(sigma_factor) for sigma_factor in (1.0, 2.0, 4.5))
    of_one_sampler = ideal_sampler(scheduler="karras").sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 20, False)["samples"][..., BAND].std().item()

    assert 2 * at_equal_noise < at_twice_the_noise < at_more_noise < of_one_sampler


def assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(levels, first_calls):
    assert_at_the_noise_the_model_is_told(levels[:first_calls])
    assert max(levels) < MOST_OF_THE_TOLD_NOISE, levels


@pytest.mark.parametrize("restore_latent", [True, False], ids=["restore_latent", "without restore_latent"])
@pytest.mark.parametrize("way", [{}, {"base_only_steps": 0}, {"seed_2nd_mode": "fixed"}, {"node": "RegionalSamplerAdvanced"}],
                         ids=["base_only_steps 2", "base_only_steps 0", "seed_2nd_mode fixed", "RegionalSamplerAdvanced"])
def test_the_models_of_the_base_sampler_and_of_a_region_with_a_sigma_factor_above_one_are_given_the_band_at_the_noise_they_are_told_at_first_and_never_above_it(
        pack, monkeypatch, ideal_sampler, way, restore_latent):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras", sigma_factor=2.0)
    given_base, given_region = ModelInputs(base), ModelInputs(region)

    sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, region)], overlap_factor=OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE, restore_latent=restore_latent, **way)

    assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given_base.noise_levels(BAND), first_calls=4)
    assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given_region.noise_levels(BAND), first_calls=3)


def test_a_sampler_that_goes_on_from_a_regional_sampler_advanced_is_given_the_band_of_a_region_with_a_sigma_factor_below_one_with_no_more_noise_than_it_is_told(pack, monkeypatch,
                                                                                                                                                              ideal_sampler):
    base, sampler_that_goes_on = ideal_sampler("euler_ancestral", "karras"), ideal_sampler("euler_ancestral", "karras")
    regions = [(LEFT_HALF, ideal_sampler(scheduler="karras", sigma_factor=0.3))]
    latent = go_on_with_regions(pack, monkeypatch, {"samples": torch.zeros(1, 4, 32, 32)}, base, regions, 0, 5, add_noise=True, overlap_factor=OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE)
    given = ModelInputs(sampler_that_goes_on)

    sampler_that_goes_on.sample_advanced(False, 1, 20, latent, 5, 6, True)

    assert given.noise_levels(BAND)[0] < MOST_OF_THE_TOLD_NOISE


@pytest.mark.parametrize("node,lower,higher", [("RegionalSampler", 1.0, 2.0), ("RegionalSamplerAdvanced", 1.0, 2.0), ("RegionalSamplerAdvanced", 1.5, 2.0),
                                               ("RegionalSamplerAdvanced", 0.7, 1.0)])
def test_the_model_of_a_region_is_given_the_cells_it_shares_with_a_later_region_with_a_higher_sigma_factor_at_the_noise_it_is_told_at_first_and_never_above_it(
        pack, monkeypatch, ideal_sampler, node, lower, higher):
    first, later = ideal_sampler(scheduler="karras", sigma_factor=lower), ideal_sampler(scheduler="karras", sigma_factor=higher)
    given = ModelInputs(first)

    sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), [(FIRST_QUARTER, first), (SECOND_QUARTER, later)], node=node,
                        overlap_factor=OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE)

    shared = slice(FIRST_QUARTER.stop - 2, FIRST_QUARTER.stop + 2)
    assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given.noise_levels(shared), first_calls=3)


SHARED_BY_THE_QUARTERS = slice(FIRST_QUARTER.stop - 2, FIRST_QUARTER.stop + 2)


@pytest.mark.parametrize("node,first,later", [("RegionalSampler", 2.0, 1.0), ("RegionalSampler", 1.5, 2.0), ("RegionalSampler", 1.2, 2.0), ("RegionalSampler", 2.0, 1.5),
                                              ("RegionalSampler", 5.0, 4.5), ("RegionalSamplerAdvanced", 2.0, 1.0)])
def test_every_model_is_given_the_cells_that_two_regions_share_at_the_noise_it_is_told_at_first_and_never_above_it(pack, monkeypatch, ideal_sampler, node, first, later):
    base, first, later = (ideal_sampler(scheduler="karras", sigma_factor=factor) for factor in (1.0, first, later))
    given_base, given_first, given_later = (ModelInputs(sampler) for sampler in (base, first, later))

    sample_with_regions(pack, monkeypatch, base, [(FIRST_QUARTER, first), (SECOND_QUARTER, later)], node=node, overlap_factor=OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE)

    calls_before_the_regions = 2 if node == "RegionalSampler" else 0
    for given, first_calls in ((given_base, calls_before_the_regions + 2), (given_first, 2), (given_later, 2)):
        assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given.noise_levels(SHARED_BY_THE_QUARTERS), first_calls)


def test_a_region_with_a_sigma_factor_above_one_comes_out_the_same_after_a_region_that_adds_no_noise(pack, monkeypatch, ideal_sampler):
    def result(*regions):
        return sample_with_regions(pack, monkeypatch, ideal_sampler(scheduler="karras"), [(columns, ideal_sampler(scheduler="karras", sigma_factor=sigma_factor))
                                                                                         for columns, sigma_factor in regions])

    alone, after_another = result((RIGHT_HALF, 2.0)), result((FIRST_QUARTER, 1.0), (RIGHT_HALF, 2.0))

    torch.testing.assert_close(after_another[..., RIGHT_HALF], alone[..., RIGHT_HALF], rtol=0, atol=1e-4)


@pytest.mark.parametrize("first,later", [(1.9, 2.0), (2.0, 1.5)])
def test_no_model_is_given_the_cells_that_two_regions_share_with_more_noise_than_it_is_told_in_few_steps(pack, monkeypatch, ideal_sampler, first, later):
    base, first, later = (ideal_sampler(scheduler="karras", sigma_factor=factor) for factor in (1.0, first, later))
    given_base, given_first, given_later = (ModelInputs(sampler) for sampler in (base, first, later))

    sample_with_regions(pack, monkeypatch, base, [(FIRST_QUARTER, first), (SECOND_QUARTER, later)], steps=8, overlap_factor=OVERLAP_FACTOR_OF_TWO_CELLS_ON_EACH_SIDE)

    for given in (given_base, given_first, given_later):
        assert max(given.noise_levels(SHARED_BY_THE_QUARTERS)) < MOST_OF_THE_TOLD_NOISE, given.noise_levels(SHARED_BY_THE_QUARTERS)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
def test_no_model_is_given_a_cell_that_a_region_with_a_sigma_factor_above_one_covers_by_half_with_more_noise_than_it_is_told(pack, monkeypatch, ideal_sampler, node):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras", sigma_factor=4.5)
    given_base, given_region = ModelInputs(base), ModelInputs(region)

    sample_with_regions(pack, monkeypatch, base, [(RIGHT_HALF, region)], node=node, overlap_factor=OVERLAP_FACTOR_OF_HALF_A_CELL_ON_THE_LEFT)

    assert_at_the_noise_the_model_is_told_at_first_and_never_above_it(given_base.noise_levels(HALF_COVERED_CELL), first_calls=4)
    assert max(given_region.noise_levels(HALF_COVERED_CELL)) < MOST_OF_THE_TOLD_NOISE


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("region_columns,overlap_factor,half_covered_cell", [(slice(0, 16.5), 0, slice(16, 17)), (RIGHT_HALF, OVERLAP_FACTOR_OF_HALF_A_CELL_ON_THE_LEFT, HALF_COVERED_CELL)],
                         ids=["by its mask", "through the overlap_factor"])
def test_a_cell_that_a_region_covers_by_half_comes_out_as_a_share_of_the_picture_without_noise_with_a_sigma_factor_above_one(pack, monkeypatch, ideal_sampler, node,
                                                                                                                           region_columns, overlap_factor, half_covered_cell):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras", sigma_factor=2.0)
    picture = base.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 20, False)["samples"]

    result = sample_with_regions(pack, monkeypatch, base, [(region_columns, region)], node=node, overlap_factor=overlap_factor)

    cell, cell_of_the_picture = result[..., half_covered_cell].flatten(), picture[..., half_covered_cell].flatten()
    assert torch.corrcoef(torch.stack([cell, cell_of_the_picture]))[0, 1] > 0.99


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
def test_a_regional_sampler_with_more_steps_than_its_scheduler_has_samples_as_one_sampler_with_that_scheduler(pack, monkeypatch, ideal_sampler, node):
    from comfy_extras.nodes_lt import LTXVScheduler
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LTXVScheduler", LTXVScheduler)
    one = ideal_sampler(scheduler="LTXV[default]")

    result = sample_with_regions(pack, monkeypatch, one, [(LEFT_HALF, one)], node=node, steps=24)

    alone = one.sample_advanced(True, 1, 24, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 24, False)["samples"]
    torch.testing.assert_close(result, alone, rtol=0, atol=1e-4)


class ExactDenoiserOfUnitGaussianLatentsOfAFlowModel(torch.nn.Module):
    dtype = torch.float32

    def forward(self, x, timesteps, **kwargs):
        sigma = (timesteps / 1000).reshape(-1, 1, 1, 1)
        picture = x * (1 - sigma) / ((1 - sigma) ** 2 + sigma ** 2)
        return (x - picture) / sigma


@pytest.fixture(scope="module")
def ideal_flow_sampler(pack):
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models_base
    config = comfy.supported_models_base.BASE({"disable_unet_model_creation": True})
    config.latent_format = comfy.latent_formats.SD15()
    config.sampling_settings = {"shift": 3.0}
    model = comfy.model_base.BaseModel(config, model_type=comfy.model_base.ModelType.FLOW)
    model.diffusion_model = ExactDenoiserOfUnitGaussianLatentsOfAFlowModel()
    model = comfy.model_patcher.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    cond = [[torch.zeros(1, 1, 8), {}]]
    return lambda sigma_factor: pack.impact_sampling.KSamplerAdvancedWrapper(model, 7.0, "euler", "simple", cond, cond, sigma_factor=sigma_factor)


@pytest.mark.parametrize("denoise", [0.4, 0.7], ids=["sigma of the region below 1", "sigma of the region starts above 1"])
def test_a_region_of_a_flow_model_with_a_sigma_factor_above_one_is_denoised_to_a_picture(pack, monkeypatch, ideal_flow_sampler, denoise):
    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_flow_sampler(1.0), ideal_flow_sampler(1.3), "DISABLE", denoise=denoise)

    assert region == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.2)


@pytest.mark.parametrize("sigma_factor", [0.7, 0.9])
def test_a_region_of_a_flow_model_with_a_sigma_factor_below_one_is_denoised_to_a_picture_after_the_base_only_steps(pack, monkeypatch, ideal_flow_sampler, sigma_factor):
    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, ideal_flow_sampler(1.0), ideal_flow_sampler(sigma_factor), "DISABLE")

    assert region == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.2)


def spread_of_a_noised_latent_of_a_flow_model(sigma):
    return ((1 - sigma) ** 2 + sigma ** 2) ** 0.5


def test_a_flow_model_of_the_base_sampler_is_shown_a_region_with_a_sigma_factor_above_one_at_the_noise_it_is_told(pack, monkeypatch, ideal_flow_sampler):
    base = ideal_flow_sampler(1.0)
    given = ModelInputs(base)

    sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, ideal_flow_sampler(1.3))], denoise=0.4)

    assert_at_the_noise_the_model_is_told(given.noise_levels(LEFT_HALF, spread_at=spread_of_a_noised_latent_of_a_flow_model))


@pytest.mark.parametrize("sigma_factor", [1.1, 1.3])
def test_a_flow_model_of_the_base_sampler_is_never_shown_more_noise_than_it_is_told_where_the_sigma_of_the_region_passes_one(pack, monkeypatch, ideal_flow_sampler, sigma_factor):
    base = ideal_flow_sampler(1.0)
    given = ModelInputs(base)

    sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, ideal_flow_sampler(sigma_factor))], base_only_steps=0)

    assert max(given.noise_levels(LEFT_HALF, spread_at=spread_of_a_noised_latent_of_a_flow_model)) < MOST_OF_THE_TOLD_NOISE


@pytest.mark.parametrize("sigma_factor,denoise", [(1.1, 1.0), (1.3, 1.0), (1.5, 0.7)])
def test_the_area_outside_a_region_of_a_flow_model_whose_sigma_starts_above_one_comes_out_as_its_sampler_makes_it_alone(pack, monkeypatch, ideal_flow_sampler, sigma_factor, denoise):
    base, steps = ideal_flow_sampler(1.0), int(20 / denoise)

    result = sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, ideal_flow_sampler(sigma_factor))], denoise=denoise)

    alone = base.sample_advanced(True, 1, steps, {"samples": torch.zeros(1, 4, 32, 32)}, steps - 20, steps, False)["samples"]
    assert result.isfinite().all()
    torch.testing.assert_close(result[..., RIGHT_HALF], alone[..., RIGHT_HALF], rtol=0, atol=1e-4)


def test_the_area_outside_a_region_of_a_flow_model_that_starts_at_a_sigma_of_one_comes_out_as_its_sampler_makes_it_alone(pack, monkeypatch, ideal_flow_sampler):
    base, region = ideal_flow_sampler(1.0), ideal_flow_sampler(2.0)
    first_step_of_the_region = 15
    assert region.sigma_at(20, first_step_of_the_region) == 1.0

    result = sample_with_regions(pack, monkeypatch, base, [(LEFT_HALF, region)], base_only_steps=first_step_of_the_region)

    alone = base.sample_advanced(True, 1, 20, {"samples": torch.zeros(1, 4, 32, 32)}, 0, 20, False)["samples"]
    torch.testing.assert_close(result[..., RIGHT_HALF], alone[..., RIGHT_HALF], rtol=0, atol=1e-4)


@pytest.mark.parametrize("scheduler", ["normal", "sgm_uniform"])
@pytest.mark.parametrize("sampler_name", SDE_SAMPLERS)
def test_ratio_between_denoises_the_area_of_an_sde_sampler_as_far_as_the_sampler_alone(pack, monkeypatch, ideal_sampler, sampler_name, scheduler):
    sde, euler = ideal_sampler(sampler_name, scheduler), ideal_sampler("euler", scheduler)
    alone, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, euler, sde, "DISABLE")

    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, euler, sde, "ratio between")
    _, rest = spread_of_the_region_and_of_the_rest(pack, monkeypatch, sde, euler, "ratio between")

    assert alone - 0.05 < region < SPREAD_OF_A_DENOISED_LATENT + 0.2
    assert alone - 0.05 < rest < SPREAD_OF_A_DENOISED_LATENT + 0.2


@pytest.mark.parametrize("sampler_name", SDE_SAMPLERS)
def test_ratio_between_adds_the_noise_of_an_sde_sampler_once_with_base_only_steps_0(pack, monkeypatch, ideal_sampler, sampler_name):
    sde, euler = ideal_sampler(sampler_name), ideal_sampler()
    alone, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, euler, sde, "DISABLE", base_only_steps=0, denoise=0.7)
    _, alone_as_the_base = spread_of_the_region_and_of_the_rest(pack, monkeypatch, sde, euler, "DISABLE", base_only_steps=0, denoise=0.7)

    region, _ = spread_of_the_region_and_of_the_rest(pack, monkeypatch, euler, sde, "ratio between", base_only_steps=0, denoise=0.7)
    _, rest = spread_of_the_region_and_of_the_rest(pack, monkeypatch, sde, euler, "ratio between", base_only_steps=0, denoise=0.7)

    assert region == pytest.approx(alone, abs=0.05)
    assert rest == pytest.approx(alone_as_the_base, abs=0.05)


def test_the_regional_sampler_advanced_with_ratio_between_and_an_sde_base_sampler_denoises_each_area_as_far_as_with_disable(pack, monkeypatch, ideal_sampler):
    import comfy.latent_formats
    monkeypatch.setattr(pack.core, "update_node_status", lambda *args: None)
    from comfy_extras.nodes_mask import LatentCompositeMasked
    monkeypatch.setitem(pack.core.nodes.NODE_CLASS_MAPPINGS, "LatentCompositeMasked", LatentCompositeMasked)
    mask = torch.zeros(256, 256)
    mask[:, :128] = 1.0

    def spread(additional_mode):
        result, = pack.special_samplers.RegionalSamplerAdvanced.doit(True, 1, 20, 6, 20, 0, True, False, {"samples": torch.zeros(1, 4, 32, 32)}, ideal_sampler("dpmpp_sde"),
                                                                      [pack.core.REGIONAL_PROMPT(mask, ideal_sampler())], additional_mode, "AUTO", 0.3, unique_id=None)
        latent = result["samples"] * comfy.latent_formats.SD15().scale_factor
        return latent[..., :16].std().item(), latent[..., 16:].std().item()

    assert spread("ratio between") == pytest.approx(spread("DISABLE"), abs=0.05)


def mask_with_a_soft_edge():
    mask = image_mask(slice(0, 12))
    mask[:, 12 * 8:20 * 8] = torch.linspace(1, 0, 8 * 8)
    return mask


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced", "TwoAdvancedSamplersForMask"])
def test_a_soft_edge_between_a_region_and_the_area_of_the_base_sampler_is_denoised_to_a_picture(pack, monkeypatch, ideal_sampler, node):
    import comfy.latent_formats
    samples = sample_with_prompts(pack, monkeypatch, ideal_sampler(), [pack.core.REGIONAL_PROMPT(mask_with_a_soft_edge(), ideal_sampler())], node=node)

    spread_of_columns = (samples * comfy.latent_formats.SD15().scale_factor).std(dim=(0, 1, 2))
    assert spread_of_columns.min().item() == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.3)
    assert spread_of_columns.max().item() == pytest.approx(SPREAD_OF_A_DENOISED_LATENT, abs=0.3)


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced", "TwoAdvancedSamplersForMask"])
@pytest.mark.parametrize("overlap_factor", [0, 10])
def test_a_mask_with_a_soft_edge_is_sampled_as_the_same_mask_cut_at_a_half(pack, monkeypatch, ideal_sampler, node, overlap_factor):
    def sampled(mask):
        base, region = samplers_whose_models_look_at_cells_around(ideal_sampler, (2.0,))
        return sample_with_prompts(pack, monkeypatch, base, [pack.core.REGIONAL_PROMPT(mask, region)], node=node, overlap_factor=overlap_factor)

    assert torch.equal(sampled(mask_with_a_soft_edge()), sampled(image_mask(slice(0, 16))))


MASKS_OF_A_REGION_ON_THE_LEFT = {
    "edge between two cells": lambda pack: image_mask(slice(0, 16)),
    "edge through the middle of a cell": lambda pack: image_mask(slice(0, 16.5)),
    "soft edge": lambda pack: mask_with_a_soft_edge(),
    "Gaussian Blur Mask at its default": lambda pack: pack.core.utils.tensor_gaussian_blur_mask(image_mask(slice(0, 16)), 10, 10.0).squeeze(-1),
}


@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("mask_of_the_region", MASKS_OF_A_REGION_ON_THE_LEFT.values(), ids=MASKS_OF_A_REGION_ON_THE_LEFT.keys())
def test_the_varied_noise_of_a_region_leaves_no_cell_of_the_latent_without_noise(pack, monkeypatch, ideal_sampler, node, mask_of_the_region):
    base, given = ideal_sampler(), []
    sample_advanced = base.sample_advanced

    def keep_the_noise(*args, **kwargs):
        given.append(inspect.signature(sample_advanced).bind(*args, **kwargs).arguments.get("noise"))
        return sample_advanced(*args, **kwargs)

    monkeypatch.setattr(base, "sample_advanced", keep_the_noise)
    sample_with_prompts(pack, monkeypatch, base, [pack.core.REGIONAL_PROMPT(mask_of_the_region(pack), ideal_sampler(), variation_seed=7, variation_strength=1.0)], node=node)

    noise = given[0]
    of_the_seed, of_the_variation_seed = (pack.core.Noise_RandomNoise(seed).generate_noise({"samples": torch.zeros(1, 4, 32, 32)}) for seed in (1, 7))
    varied, plain = (noise == of_the_variation_seed).all(dim=1), (noise == of_the_seed).all(dim=1)
    assert (varied ^ plain).all()
    assert varied[..., :12].all() and plain[..., 20:].all()
