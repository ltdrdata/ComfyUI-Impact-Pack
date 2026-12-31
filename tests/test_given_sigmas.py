import logging
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

GIVEN = torch.linspace(4.0, 0.0, 17) ** 2
LATENT = {"samples": torch.zeros(1, 4, 8, 8)}


@pytest.fixture
def pack():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        server = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id="page")
        patch.setattr(PromptServer, "instance", server, raising=False)
        from impact import impact_server  # noqa: F401
        from impact import core, impact_pack, impact_sampling, segs_nodes, special_samplers
        import comfy.model_sampling
        import comfy.sample
        from comfy_extras import nodes_custom_sampler, nodes_gits, nodes_mask
        for node in (nodes_gits.GITSScheduler, nodes_mask.LatentCompositeMasked):
            patch.setitem(core.nodes.NODE_CLASS_MAPPINGS, node.__name__, node)
        patch.setattr(comfy.sample, "fix_empty_latent_channels", lambda model, latent, *args, **kwargs: latent)
        patch.setattr(core, "latent_upscale_on_pixel_space_shape", lambda samples, *args, **kwargs: samples)

        class Eps(comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS):
            pass

        noise_levels = Eps()

        def pipe(name):
            model = SimpleNamespace(name=name, model_options={}, get_model_object=lambda key: {"model_sampling": noise_levels}[key])
            vae = SimpleNamespace(encode=lambda pixels: torch.zeros(len(pixels), 4, pixels.shape[1] // 8, pixels.shape[2] // 8),
                                  decode=lambda samples: torch.zeros(len(samples), samples.shape[2] * 8, samples.shape[3] * 8, 3),
                                  temporal_compression_decode=lambda: None, spacial_compression_decode=lambda: 8, spacial_compression_encode=lambda: 8)
            return model, "clip", vae, [], []

        calls = []

        def sample(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image, noise=None, callback=None):
            calls.append((model.name, sigmas.clone()))
            latent = dict(latent_image, samples=latent_image["samples"] + 1)
            return latent, latent

        patch.setattr(impact_sampling, "sample_with_custom_noise", sample)

        def sigmas_of(name):
            joined = []
            for _, sigmas in (call for call in calls if call[0] == name):
                assert not joined or joined[-1] == sigmas[0], "a call does not go on where the one before it ended"
                joined += sigmas.tolist()[1 if joined else 0:]
            return joined

        yield SimpleNamespace(core=core, samplers=special_samplers, upscale=impact_pack, sample=impact_sampling.impact_sample, detailer=segs_nodes.SEGSDetailer,
                              calls=calls, sigmas_of=sigmas_of, pipe=pipe, split=nodes_custom_sampler.SplitSigmasDenoise,
                              provide=lambda sigmas: special_samplers.SigmasSchedulerFuncProvider.execute(sigmas).result[0],
                              schedule=lambda name, steps: impact_sampling.calculate_sigmas(pipe("base")[0], "euler", name, steps),
                              warned=lambda: [{"node_id": call.args[1]["node_id"], "text": call.args[1]["text"]} for call in server.send_sync.call_args_list if call.args[0] == "impact-node-warning"])


def basic_pipe(pack, steps, denoise, func, scheduler="karras"):
    return pack.samplers.KSamplerBasicPipe.sample(pack.pipe("base"), 1, steps, 7.0, "euler", scheduler, LATENT, denoise, scheduler_func_opt=func)[1]


def provider(pack, steps, denoise, func, scheduler="karras"):
    return pack.samplers.KSamplerProvider.doit(1, steps, 7.0, "euler", scheduler, denoise, pack.pipe("base"), scheduler_func_opt=func)[0].sample(LATENT)


def detailer(pack, steps, denoise, func, scheduler="karras", segs=1, **kwargs):
    box = (0, 0, 64, 64)
    segs = (64, 64), [pack.core.SEG(None, np.ones((64, 64), np.float32), 1.0, box, box, "face", None) for _ in range(segs)]
    return pack.detailer.do_detail(torch.zeros(1, 64, 64, 3), segs, 64, True, 64, 1, steps, 7.0, "euler", scheduler, denoise, True, True,
                                   pack.pipe("base"), scheduler_func_opt=func, **kwargs)


NODES_WITH_DENOISE = pytest.mark.parametrize("node", [basic_pipe, provider, detailer])


def regional(pack, func, region_func, steps, denoise=1.0, base_only_steps=0):
    base, region = regional_samplers(pack, func, region_func)
    return pack.samplers.RegionalSampler.doit(
        seed=1, seed_2nd=0, seed_2nd_mode="ignore", steps=steps, base_only_steps=base_only_steps, denoise=denoise, samples=LATENT, base_sampler=base,
        regional_prompts=region, overlap_factor=0, restore_latent=True, additional_mode="DISABLE", additional_sampler="AUTO", additional_sigma_ratio=0.3)[0]


def regional_advanced(pack, func, region_func, steps, start_at_step=0, end_at_step=10000, return_with_leftover_noise=False):
    base, region = regional_samplers(pack, func, region_func)
    return pack.samplers.RegionalSamplerAdvanced.doit(
        add_noise=True, noise_seed=1, steps=steps, start_at_step=start_at_step, end_at_step=end_at_step, overlap_factor=0, restore_latent=True,
        return_with_leftover_noise=return_with_leftover_noise, latent_image=LATENT, base_sampler=base, regional_prompts=region,
        additional_mode="DISABLE", additional_sampler="AUTO", additional_sigma_ratio=0.3, unique_id=None)[0]


def regional_samplers(pack, func, region_func):
    base, region = (pack.samplers.KSamplerAdvancedProvider.doit(7.0, "euler", "karras", pack.pipe(name), scheduler_func_opt=given)[0]
                    for name, given in (("base", func), ("region", region_func)))
    right_half = torch.zeros(64, 64)
    right_half[:, 32:] = 1.0
    return base, pack.samplers.RegionalPrompt.execute(right_half, region).result[0]


def ignored(rest):
    return f"steps is ignored: {rest}"


MISCOUNTED = "the given sigmas have 16 steps, but the node counts its steps in a schedule of 20: it samples other steps than it means, or none"


def test_the_provider_gives_the_sigmas_for_any_number_of_steps(pack):
    given = GIVEN.clone()
    func = pack.provide(given)

    for steps in (16, 5, 40):
        assert torch.equal(func("model", "euler", steps), GIVEN)
    func("model", "euler", 16)[:] = 0
    assert torch.equal(given, GIVEN)


@pytest.mark.parametrize("denoise", [1.0, 0.97, 0.53, 0.5, 0.47, 0.3, 0.05])
def test_the_denoise_takes_the_sigmas_that_the_core_SplitSigmasDenoise_takes(pack, denoise):
    low_sigmas = pack.split.execute(GIVEN, denoise).result[1]

    basic_pipe(pack, 20, denoise, pack.provide(GIVEN.clone()))

    assert pack.sigmas_of("base") == low_sigmas.tolist()


@NODES_WITH_DENOISE
@pytest.mark.parametrize("steps", [4, 16, 50])
@pytest.mark.parametrize("denoise, sampled", [(1.0, 16), (0.5, 8), (0.47, 8), (0.3, 5), (0.05, 1)])
def test_the_denoise_takes_the_last_sigmas_of_the_given_sigmas_whatever_steps_is(pack, node, steps, denoise, sampled):
    given = GIVEN.clone()

    node(pack, steps, denoise, pack.provide(given))

    assert len(pack.calls) == 1
    assert pack.sigmas_of("base") == GIVEN[-(sampled + 1):].tolist()
    assert torch.equal(given, GIVEN)


@NODES_WITH_DENOISE
@pytest.mark.parametrize("scheduler", ["karras", "simple"])
@pytest.mark.parametrize("whole, denoise, steps", [(16, 1.0, 16), (16, 0.5, 8), (20, 0.3, 6)])
def test_the_sigmas_of_a_scheduler_sample_as_that_scheduler_of_the_node(pack, node, scheduler, whole, denoise, steps):
    node(pack, steps, denoise, None, scheduler)
    node(pack, 3, denoise, pack.provide(pack.schedule(scheduler, whole)), "normal")

    of_the_node, given = pack.calls
    assert len(given[1]) == steps + 1
    assert torch.equal(of_the_node[1], given[1])


def test_the_refiner_takes_its_part_of_the_steps_that_the_denoise_takes(pack):
    detailer(pack, 30, 0.5, pack.provide(GIVEN), refiner_ratio=0.25, refiner_basic_pipe_opt=pack.pipe("refiner"))

    assert pack.sigmas_of("base") == GIVEN[8:15].tolist()
    assert pack.sigmas_of("refiner") == GIVEN[14:].tolist()


@NODES_WITH_DENOISE
@pytest.mark.parametrize("denoise, said", [(0.02, "0.02"), (0.0, "0")])
def test_a_denoise_too_small_for_a_step_samples_nothing_and_says_so(pack, caplog, node, denoise, said):
    from comfy_execution.utils import CurrentNodeContext
    text = ignored(f"denoise {said} takes none of the 16 steps in the given sigmas")

    with caplog.at_level(logging.WARNING), CurrentNodeContext("prompt", "12"):
        result = node(pack, 20, denoise, pack.provide(GIVEN))

    assert pack.calls == []
    if node is not detailer:
        assert torch.equal(result["samples"], LATENT["samples"])
    assert caplog.messages == [f"[Impact Pack] scheduler_func_opt: {text}"]
    assert pack.warned() == [{"node_id": "12", "text": text}]


@pytest.mark.parametrize("steps", [5, 16, 50])
@pytest.mark.parametrize("start, end, leftover, expected", [
    (0, 10000, False, GIVEN.tolist()),
    (3, 9, True, GIVEN[3:10].tolist()),
    (3, 9, False, [*GIVEN[3:9].tolist(), 0.0]),
    (12, 10000, False, GIVEN[12:].tolist()),
])
def test_the_advanced_ksampler_counts_its_steps_in_the_given_sigmas(pack, caplog, steps, start, end, leftover, expected):
    from comfy_execution.utils import CurrentNodeContext
    given = GIVEN.clone()
    text = ignored("the given sigmas have 16 steps")

    with caplog.at_level(logging.WARNING), CurrentNodeContext("prompt", "12"):
        pack.samplers.KSamplerAdvancedBasicPipe.sample(pack.pipe("base"), True, 1, steps, 7.0, "euler", "karras", LATENT, start, end, leftover,
                                                       scheduler_func_opt=pack.provide(given))

    assert pack.sigmas_of("base") == expected
    assert torch.equal(given, GIVEN)
    assert caplog.messages == [f"[Impact Pack] scheduler_func_opt: {text}"]
    assert pack.warned() == [{"node_id": "12", "text": text}]


@pytest.mark.parametrize("steps", [3, 8, 50])
@pytest.mark.parametrize("base_only_steps", [0, 2])
def test_the_regional_sampler_samples_the_given_sigmas_to_their_end(pack, steps, base_only_steps):
    from comfy_execution.utils import CurrentNodeContext

    with CurrentNodeContext("prompt", "12"):
        regional(pack, pack.provide(GIVEN), pack.provide(GIVEN), steps, 0.5, base_only_steps)

    assert pack.sigmas_of("base") == GIVEN[8:].tolist()
    assert pack.sigmas_of("region") == GIVEN[8 + base_only_steps:].tolist()
    assert pack.warned() == [{"node_id": "12", "text": ignored("denoise 0.5 takes the last 8 of the 16 steps in the given sigmas")}]


@pytest.mark.parametrize("steps", [3, 16, 50])
@pytest.mark.parametrize("start, end, leftover, expected", [
    (0, 10000, False, GIVEN.tolist()),
    (2, 7, True, GIVEN[2:8].tolist()),
    (2, 7, False, [*GIVEN[2:7].tolist(), 0.0]),
])
def test_the_advanced_regional_sampler_counts_its_steps_in_the_given_sigmas(pack, steps, start, end, leftover, expected):
    from comfy_execution.utils import CurrentNodeContext

    with CurrentNodeContext("prompt", "12"):
        regional_advanced(pack, pack.provide(GIVEN), pack.provide(GIVEN), steps, start, end, leftover)

    assert pack.sigmas_of("base") == pack.sigmas_of("region") == expected
    assert pack.warned() == [{"node_id": "12", "text": ignored("the given sigmas have 16 steps")}]


@pytest.mark.parametrize("node", [regional, regional_advanced])
def test_a_region_with_sigmas_of_another_length_than_the_schedule_is_named_in_a_warning(pack, node):
    from comfy_execution.utils import CurrentNodeContext

    with CurrentNodeContext("prompt", "12"):
        node(pack, None, pack.provide(GIVEN), 20)

    assert pack.sigmas_of("base") == pack.schedule("karras", 20).tolist()
    assert pack.warned() == [{"node_id": "12", "text": MISCOUNTED}]


def test_a_sampler_of_another_pack_that_counts_its_own_steps_is_named_in_a_warning(pack):
    """The Inspire Pack works out the steps itself and samples through RegionalSampler.separated_sample."""
    from comfy_execution.utils import CurrentNodeContext

    def sample(steps, start_at_step):
        pack.samplers.RegionalSampler.separated_sample(pack.pipe("base")[0], True, 1, steps, 7.0, "euler", "karras", [], [], LATENT,
                                                       start_at_step, steps, False, scheduler_func=pack.provide(GIVEN))

    with CurrentNodeContext("prompt", "12"):
        sample(16, 8)
        assert pack.sigmas_of("base") == GIVEN[8:].tolist()
        assert pack.warned() == []
        pack.calls.clear()
        sample(20, 10)
    assert pack.sigmas_of("base") == GIVEN[10:].tolist()
    assert pack.warned() == [{"node_id": "12", "text": MISCOUNTED}]


def test_a_node_that_samples_several_times_warns_once_in_each_run(pack, caplog):
    from comfy_execution.utils import CurrentNodeContext
    func = pack.provide(GIVEN)
    warning = {"node_id": "12", "text": ignored("denoise 0.5 takes the last 8 of the 16 steps in the given sigmas")}

    with caplog.at_level(logging.WARNING):
        for run in (1, 2):
            with CurrentNodeContext(f"prompt {run}", "12"):
                detailer(pack, 20, 0.5, func, segs=3)
            assert len(pack.calls) == 3 * run
            assert pack.warned() == [warning] * run
            assert len(caplog.messages) == run


def test_a_node_whose_passes_have_another_denoise_each_warns_once_in_a_run(pack):
    from comfy_execution.utils import CurrentNodeContext
    func = pack.provide(GIVEN)

    with CurrentNodeContext("prompt", "12"):
        for denoise in (0.5, 0.4, 0.3):
            pack.sample(pack.pipe("base")[0], 1, 20, 7.0, "euler", "karras", [], [], LATENT, denoise, scheduler_func=func)

    assert [len(sigmas) - 1 for _, sigmas in pack.calls] == [8, 6, 5]
    assert pack.warned() == [{"node_id": "12", "text": ignored("denoise 0.5 takes the last 8 of the 16 steps in the given sigmas")}]


def test_a_sampler_from_a_provider_warns_on_the_provider_and_not_on_the_node_that_samples(pack):
    from comfy_execution.utils import CurrentNodeContext
    whole = torch.ones(64, 64)

    with CurrentNodeContext("prompt", "7"):
        base, mask = (pack.samplers.KSamplerProvider.doit(1, 20, 7.0, "euler", "karras", 0.5, pack.pipe(name), scheduler_func_opt=pack.provide(GIVEN))[0] for name in ("base", "mask"))
    said_by_the_provider = pack.warned()
    with CurrentNodeContext("prompt", "9"):
        pack.samplers.TwoSamplersForMask.doit(LATENT, base, mask, whole)

    assert pack.sigmas_of("base") == pack.sigmas_of("mask") == GIVEN[8:].tolist()
    assert said_by_the_provider == pack.warned() == [{"node_id": "7", "text": ignored("denoise 0.5 takes the last 8 of the 16 steps in the given sigmas")}] * 2


def test_an_upscaler_from_a_provider_warns_on_the_provider_and_not_on_the_iterative_upscale(pack):
    from comfy_execution.utils import CurrentNodeContext
    model, _, vae, positive, negative = pack.pipe("base")

    with CurrentNodeContext("prompt", "7"):
        upscaler = pack.upscale.PixelKSampleUpscalerProvider().doit("nearest-exact", model, vae, 1, 20, 7.0, "euler", "karras", positive, negative, 0.5, False,
                                                                    scheduler_func_opt=pack.provide(GIVEN))[0]
    said_by_the_provider = pack.warned()
    with CurrentNodeContext("prompt", "9"):
        pack.upscale.IterativeLatentUpscale().doit(LATENT, 2.0, 3, "", upscaler, "simple")

    assert [sigmas.tolist() for _, sigmas in pack.calls] == [GIVEN[8:].tolist()] * 3
    assert said_by_the_provider == pack.warned() == [{"node_id": "7", "text": ignored("denoise 0.5 takes the last 8 of the 16 steps in the given sigmas")}]


def test_two_nodes_with_the_same_sigmas_warn_each_on_their_own(pack):
    from comfy_execution.utils import CurrentNodeContext
    func = pack.provide(GIVEN)

    for node_id in ("12", "13"):
        with CurrentNodeContext("prompt", node_id):
            basic_pipe(pack, 20, 0.5, func)

    assert [warning["node_id"] for warning in pack.warned()] == ["12", "13"]


def test_a_call_from_outside_a_prompt_warns_in_the_log_each_time(pack, caplog):
    func = pack.provide(GIVEN)

    with caplog.at_level(logging.WARNING):
        basic_pipe(pack, 20, 0.5, func)
        basic_pipe(pack, 20, 0.5, func)

    text = ignored("denoise 0.5 takes the last 8 of the 16 steps in the given sigmas")
    assert caplog.messages == [f"[Impact Pack] scheduler_func_opt: {text}"] * 2
    assert pack.warned() == []


@pytest.mark.parametrize("gits", [False, True], ids=["scheduler of the node", "GITSScheduler Func Provider"])
def test_without_given_sigmas_steps_counts_the_sampled_steps_and_nothing_is_warned(pack, caplog, gits):
    from comfy_execution.utils import CurrentNodeContext
    func = pack.samplers.GITSSchedulerFuncProvider.execute(1.2, 1.0).result[0] if gits else None
    whole = {steps: func(None, "euler", steps) if gits else pack.schedule("karras", steps) for steps in (8, 16, 26)}

    with caplog.at_level(logging.WARNING), CurrentNodeContext("prompt", "12"):
        for node in (basic_pipe, detailer):
            for denoise, total in ((0.5, 16), (0.3, 26)):
                node(pack, 8, denoise, func)
                assert pack.sigmas_of("base") == whole[total][-9:].tolist()
                pack.calls.clear()
        regional(pack, func, func, 8, 0.5)
        assert pack.sigmas_of("base") == pack.sigmas_of("region") == whole[16][-9:].tolist()
        pack.calls.clear()
        regional_advanced(pack, func, func, 8)
        assert pack.sigmas_of("base") == whole[8].tolist()
        pack.calls.clear()
        pack.samplers.KSamplerAdvancedBasicPipe.sample(pack.pipe("base"), True, 1, 8, 7.0, "euler", "karras", LATENT, 2, 10000, False, scheduler_func_opt=func)
        assert pack.sigmas_of("base") == whole[8][2:].tolist()

    assert not caplog.messages
    assert pack.warned() == []
