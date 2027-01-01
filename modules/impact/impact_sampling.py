import copy
import functools
import inspect
import logging
from typing import NamedTuple

import nodes
from comfy.k_diffusion import sampling as k_diffusion_sampling
from comfy import samplers
from comfy_extras import nodes_custom_sampler
import latent_preview
import comfy
import comfy.sampler_helpers
import torch
import math
import comfy.model_management as mm
from comfy_api import feature_flags
from comfy_execution.progress import get_progress_state
from comfy_execution.utils import get_executing_context
from server import BinaryEventTypes, PromptServer
from impact.node_base import warn_on_node


try:
    from comfy_extras.nodes_custom_sampler import Noise_EmptyNoise, Noise_RandomNoise
    import node_helpers
except Exception:
    logging.warning("\n#############################################\n[Impact Pack] ComfyUI is an outdated version.\n#############################################\n")
    raise Exception("[Impact Pack] ComfyUI is an outdated version.")


def scheduler_node_sigmas(node_id, *args, **kwargs):
    scheduler = nodes.NODE_CLASS_MAPPINGS[node_id]()
    if hasattr(scheduler, 'execute'):
        return scheduler.execute(*args, **kwargs)[0]
    else:
        return scheduler.get_sigmas(*args, **kwargs)[0]


def calculate_sigmas(model, sampler, scheduler, steps):
    discard_penultimate_sigma = False
    if sampler in ['dpm_2', 'dpm_2_ancestral', 'uni_pc', 'uni_pc_bh2']:
        steps += 1
        discard_penultimate_sigma = True

    if scheduler.startswith('AYS'):
        sigmas = scheduler_node_sigmas('AlignYourStepsScheduler', scheduler[4:], steps, denoise=1.0)
    elif scheduler.startswith('GITS[coeff='):
        sigmas = scheduler_node_sigmas('GITSScheduler', float(scheduler[11:-1]), steps, denoise=1.0)
    elif scheduler == 'LTXV[default]':
        sigmas = scheduler_node_sigmas('LTXVScheduler', 20, 2.05, 0.95, True, 0.1)
    elif scheduler.startswith('OSS'):
        sigmas = scheduler_node_sigmas('OptimalStepsScheduler', scheduler[4:], steps, denoise=1.0)
    else:
        sigmas = samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, steps)

    if discard_penultimate_sigma:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
    return sigmas


def composite_masked(destination, source, mask):
    compositor = nodes.NODE_CLASS_MAPPINGS['LatentCompositeMasked']()
    if hasattr(compositor, 'execute'):
        return compositor.execute(destination, source, 0, 0, False, mask)[0]
    else:
        return compositor.composite(destination, source, 0, 0, False, mask)[0]


def get_noise_sampler(x, cpu, total_sigmas, **kwargs):
    if 'extra_args' in kwargs and 'seed' in kwargs['extra_args']:
        sigma_min, sigma_max = total_sigmas[total_sigmas > 0].min(), total_sigmas.max()
        seed = kwargs['extra_args'].get("seed", None)
        return k_diffusion_sampling.BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=seed, cpu=cpu)
    return None


WHOLE_SCHEDULE_NOISE_SAMPLERS = ("dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu")
# ComfyUI gives them a noise sampler and calls them with eta 0
ETA_0_SAMPLER_FUNCTIONS = ("sample_res_multistep", "sample_res_multistep_cfg_pp")


def ksampler(sampler_name, total_sigmas, extra_options={}, inpaint_options={}):
    if sampler_name in WHOLE_SCHEDULE_NOISE_SAMPLERS:
        if sampler_name == "dpmpp_sde":
            orig_sampler_function = k_diffusion_sampling.sample_dpmpp_sde
        elif sampler_name == "dpmpp_sde_gpu":
            orig_sampler_function = k_diffusion_sampling.sample_dpmpp_sde_gpu
        elif sampler_name == "dpmpp_2m_sde":
            orig_sampler_function = k_diffusion_sampling.sample_dpmpp_2m_sde
        elif sampler_name == "dpmpp_2m_sde_gpu":
            orig_sampler_function = k_diffusion_sampling.sample_dpmpp_2m_sde_gpu
        elif sampler_name == "dpmpp_3m_sde":
            orig_sampler_function = k_diffusion_sampling.sample_dpmpp_3m_sde
        elif sampler_name == "dpmpp_3m_sde_gpu":
            orig_sampler_function = k_diffusion_sampling.sample_dpmpp_3m_sde_gpu

        def sampler_function_wrapper(model, x, sigmas, **kwargs):
            if 'noise_sampler' not in kwargs:
                kwargs['noise_sampler'] = get_noise_sampler(x, 'gpu' not in sampler_name, total_sigmas, **kwargs)

            return orig_sampler_function(model, x, sigmas, **kwargs)

        sampler_function = sampler_function_wrapper

    else:
        return comfy.samplers.sampler_object(sampler_name)

    return samplers.KSAMPLER(sampler_function, extra_options, inpaint_options)


def with_noise_of_the_whole_schedule(sampler, total_sigmas):
    sampler_function = getattr(sampler, 'sampler_function', None)
    for sampler_name in WHOLE_SCHEDULE_NOISE_SAMPLERS:
        if sampler_function is getattr(k_diffusion_sampling, f"sample_{sampler_name}"):
            sampler = copy.copy(sampler)
            sampler.sampler_function = ksampler(sampler_name, total_sigmas).sampler_function
    return sampler


class SamplingInParts(NamedTuple):
    """A sampling that is done in parts, as a latent that a part returns with leftover noise says it to the part that goes on:
    the latent that the sampling began from, its noise, and the sigma that it began at."""
    samples: torch.Tensor
    noise: torch.Tensor
    sigma: float


SAMPLING_IN_PARTS = "impact_sampling_in_parts"


def going_on_from(sampler, latent):
    """ComfyUI starts a KSAMPLER from its noise and its latent image, and takes the same two for what a noise mask keeps. So a part that goes on
    is given the noise and the latent image of the whole sampling, and starts from `latent`, the one that the part before it returned."""
    of_the_sampler = sampler.sampler_function

    @functools.wraps(of_the_sampler)
    def sampler_function(model, x, sigmas, **kwargs):
        of_the_part = model.inner_model.inner_model
        x = of_the_part.model_sampling.noise_scaling(sigmas[0], torch.zeros_like(x), of_the_part.process_latent_in(latent.to(x)))
        return of_the_sampler(model, x, sigmas, **kwargs)

    sampler = copy.copy(sampler)
    sampler.sampler_function = sampler_function
    return sampler


def kept_outside_the_mask(kept, latent):
    """`latent` with the samples `kept` where the noise mask of `latent` keeps them. The mask is shaped as ComfyUI shapes it for a sampler."""
    samples = latent["samples"]
    mask = comfy.sampler_helpers.prepare_mask(latent["noise_mask"], samples.shape, samples.device)
    return {**latent, "samples": kept.to(samples) * (1 - mask) + samples * mask}


def with_mask_over(model, sigmas):
    """Differential Diffusion opens a noise mask from the first sigma of its sampler to the last one. The mask function of this model is given `sigmas` in place of those of its sampler."""
    of_the_model = model.model_options.get("denoise_mask_function")
    if of_the_model is None:
        return model

    model = model.clone()
    model.set_model_denoise_mask_function(lambda sigma, denoise_mask, extra_options: of_the_model(sigma, denoise_mask, extra_options={**extra_options, "sigmas": sigmas.to(sigma.device)}))
    return model


PREVIEW_WINDOW = "impact_preview_window"
DISPLAY_ID_OF_NO_NODE = "impact_preview_window"


def prepare_preview_callback(model, steps, x0_output):
    context = get_executing_context()
    server = PromptServer.instance
    in_window = context is not None and get_progress_state().dynprompt.get_node(context.node_id).get("_meta", {}).get(PREVIEW_WINDOW)
    if not in_window or not feature_flags.supports_feature(server.sockets_metadata, server.client_id, "supports_preview_metadata"):
        return latent_preview.prepare_callback(model, steps, x0_output)

    previewer = latent_preview.get_previewer(model.load_device, model.model.latent_format)
    pbar = comfy.utils.ProgressBar(steps)
    metadata = {"node_id": context.node_id, "prompt_id": context.prompt_id, "display_node_id": DISPLAY_ID_OF_NO_NODE, "parent_node_id": None, "real_node_id": context.node_id}

    def callback(step, x0, x, total_steps):
        x0_output["x0"] = x0
        pbar.update_absolute(step + 1, total_steps)
        if previewer:
            if x0.is_nested:
                x0 = x0.tensors[0]
            server.send_sync(BinaryEventTypes.PREVIEW_IMAGE_WITH_METADATA, (previewer.decode_latent_to_preview_image("JPEG", x0), metadata), server.client_id)

    return callback


def sample_with_custom_noise(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image, noise=None, callback=None):
    latent = latent_image
    latent_image = latent["samples"]

    if hasattr(comfy.sample, 'fix_empty_latent_channels'):
        latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image)

    out = latent.copy()
    out['samples'] = latent_image

    if noise is None:
        if not add_noise:
            noise = Noise_EmptyNoise().generate_noise(out)
        else:
            noise = Noise_RandomNoise(noise_seed).generate_noise(out)

    noise_mask = None
    if "noise_mask" in latent:
        noise_mask = latent["noise_mask"]

    x0_output = {}
    preview_callback = prepare_preview_callback(model, sigmas.shape[-1] - 1, x0_output)

    if callback is not None:
        def touched_callback(step, x0, x, total_steps):
            callback(step, x0, x, total_steps)
            preview_callback(step, x0, x, total_steps)
    else:
        touched_callback = preview_callback

    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

    device = mm.get_torch_device()

    noise = noise.to(device)
    latent_image = latent_image.to(device)
    if noise_mask is not None:
        noise_mask = noise_mask.to(device)

    if negative != 'NegativePlaceholder':
        samples = comfy.sample.sample_custom(model, noise, cfg, sampler, sigmas, positive, negative, latent_image,
                                             noise_mask=noise_mask, callback=touched_callback,
                                             disable_pbar=disable_pbar, seed=noise_seed)
    else:
        guider = nodes_custom_sampler.Guider_Basic(model)
        positive = node_helpers.conditioning_set_values(positive, {"guidance": cfg})
        guider.set_conds(positive)
        samples = guider.sample(noise, latent_image, sampler, sigmas, denoise_mask=noise_mask, callback=touched_callback, disable_pbar=disable_pbar, seed=noise_seed)

    samples = samples.to(comfy.model_management.intermediate_device())

    out["samples"] = samples
    if "x0" in x0_output:
        out_denoised = latent.copy()
        out_denoised["samples"] = model.model.process_latent_out(x0_output["x0"].cpu())
    else:
        out_denoised = out
    return out, out_denoised


def sigmas_of_the_schedule(model, sampler_name, scheduler, steps, sampler_opt, scheduler_func):
    if scheduler_func is not None:
        return scheduler_func(model, sampler_name, steps)
    return calculate_sigmas(model, sampler_name if sampler_opt is None else "", scheduler, steps)


class GivenSigmas:
    """A SCHEDULER_FUNC of sigmas that another node made. They keep their own number of steps, whatever number is asked."""

    def __init__(self, sigmas, silent=False):
        self.sigmas = sigmas
        self.steps = max(len(sigmas) - 1, 0)
        self.silent = silent
        self.warned_in = None
        self.warned_of = set()

    def __call__(self, model, sampler_name, steps):
        if steps != self.steps:
            self.warn("count", f"the given sigmas have {self.steps} steps, but the node counts its steps in a schedule of {steps}: it samples other steps than it means, or none")
        return self.sigmas.clone()

    def taken_by(self, denoise):
        return round(self.steps * denoise)

    def warn(self, about, text):
        if self.silent:
            return
        run_of_the_node = get_executing_context()
        if run_of_the_node is None or run_of_the_node is not self.warned_in:
            self.warned_in, self.warned_of = run_of_the_node, set()
        if about not in self.warned_of:
            self.warned_of.add(about)
            warn_on_node("scheduler_func_opt", text)

    def warn_that_steps_is_ignored(self, denoise=None):
        if denoise is None:
            self.warn("steps", f"steps is ignored: the given sigmas have {self.steps} steps")
        else:
            sampled = self.taken_by(denoise)
            taken = f"the last {sampled}" if sampled > 0 else "none"
            self.warn("steps", f"steps is ignored: denoise {denoise:g} takes {taken} of the {self.steps} steps in the given sigmas")


def steps_of_the_schedule(steps, scheduler_func):
    if not isinstance(scheduler_func, GivenSigmas):
        return steps

    scheduler_func.warn_that_steps_is_ignored()
    return scheduler_func.steps


def steps_of_the_denoise(steps, denoise, scheduler_func):
    """Returns the steps of the whole schedule, and how many of its last ones the denoise samples."""
    if not isinstance(scheduler_func, GivenSigmas):
        return math.floor(steps / denoise), steps

    scheduler_func.warn_that_steps_is_ignored(denoise)
    return scheduler_func.steps, scheduler_func.taken_by(denoise)


def warned_on_its_provider(denoise, scheduler_func):
    if not isinstance(scheduler_func, GivenSigmas):
        return scheduler_func

    scheduler_func.warn_that_steps_is_ignored(denoise)
    return GivenSigmas(scheduler_func.sigmas, silent=True)


def separated_sample(model, add_noise, seed, steps, cfg, sampler_name, scheduler, positive, negative,
                     latent_image, start_at_step, end_at_step, return_with_leftover_noise, sigma_ratio=1.0, sampler_opt=None, noise=None, callback=None, scheduler_func=None,
                     span_part=None, first_sigma=None, in_parts=False, began_at_step=None):
    """`in_parts`: the steps are a part of a sampling that is done in parts. With add_noise the sampling begins here, and a latent that is returned
    with leftover noise says it under SAMPLING_IN_PARTS. Without add_noise the part goes on with the sampling that its latent says.
    `began_at_step`: the step of this schedule that the sampling began at, from a caller whose parts share one schedule, each with the sigmas of its own model.
    Without it the sampling began at the sigma that the latent says."""

    total_sigmas = sigmas_of_the_schedule(model, sampler_name, scheduler, steps, sampler_opt, scheduler_func)
    sigmas = total_sigmas

    if end_at_step is not None and end_at_step < (len(total_sigmas) - 1):
        sigmas = total_sigmas[:end_at_step + 1]
        if not return_with_leftover_noise:
            sigmas[-1] = 0

    if start_at_step is not None:
        if start_at_step < (len(sigmas) - 1):
            sigmas = sigmas[start_at_step:]
            if first_sigma is not None:
                sigmas = sigmas.clone()
                sigmas[0] = first_sigma
            if span_part is not None:
                part_start, part_end = sigmas.new_tensor(span_part)
                if sigmas[-1] == 0:
                    # The torchsde BrownianTree of get_noise_sampler starts at the smallest positive sigma and raises RecursionError for noise reaching below it.
                    if part_start > 0:
                        return latent_image
                else:
                    position = (sigmas - sigmas[0]) / (sigmas[-1] - sigmas[0])
                    sigmas = torch.lerp(sigmas[0], sigmas[-1], torch.lerp(part_start, part_end, position))
            sigmas = sigmas * sigma_ratio
        else:
            if latent_image is not None:
                return latent_image
            else:
                return {'samples': torch.zeros_like(noise)}

    if len(sigmas) == 0 or (len(sigmas) == 1 and sigmas[0] == 0):
        return latent_image

    sampling = None
    if in_parts:
        sampling = latent_image.get(SAMPLING_IN_PARTS)
        latent_image = {key: value for key, value in latent_image.items() if key != SAMPLING_IN_PARTS}
        if add_noise:
            latent_image["samples"] = comfy.sample.fix_empty_latent_channels(model, latent_image["samples"])
            if noise is None:
                noise = Noise_RandomNoise(seed).generate_noise(latent_image)
            sampling = SamplingInParts(latent_image["samples"], noise, float(sigmas[0]))
        elif sampling is not None and sampling.samples.shape != latent_image["samples"].shape:
            # A latent of another size or number of frames is no state of that sampling any more.
            sampling = None

    if sampler_opt is None:
        impact_sampler = ksampler(sampler_name, total_sigmas)
    elif sampling is not None and (not add_noise or end_at_step < len(total_sigmas) - 1):
        impact_sampler = with_noise_of_the_whole_schedule(sampler_opt, total_sigmas)
    else:
        impact_sampler = sampler_opt

    if sampling is not None:
        # Differential Diffusion opens the mask from where the sampling began to where it ends, whichever part of it is sampled here.
        to_the_end = total_sigmas * sigma_ratio
        if began_at_step is None:
            since_it_began = torch.cat([to_the_end.new_tensor([sampling.sigma]), to_the_end[to_the_end < sampling.sigma]])
            if return_with_leftover_noise and since_it_began[-1] > 0:
                # The schedule holds the first sigmas of the sampling alone, and the sampling goes on after it.
                since_it_began = torch.cat([since_it_began, since_it_began.new_zeros(1)])
        else:
            since_it_began = to_the_end[began_at_step:]
        model = with_mask_over(model, since_it_began)
        if not add_noise:
            if hasattr(impact_sampler, "sampler_function"):
                impact_sampler = going_on_from(impact_sampler, latent_image["samples"])
                latent_image, noise = {**latent_image, "samples": sampling.samples}, sampling.noise
            else:
                # Such a sampler has no noise and latent image of its own for a noise mask: it is given no noise, and the latent without noise where the mask keeps it.
                noise = None
                if "noise_mask" in latent_image:
                    latent_image = kept_outside_the_mask(sampling.samples, latent_image)

    res = sample_with_custom_noise(model, add_noise, seed, cfg, positive, negative, impact_sampler, sigmas, latent_image, noise=noise, callback=callback)

    if not return_with_leftover_noise:
        return res[1]
    return res[0] if sampling is None else {**res[0], SAMPLING_IN_PARTS: sampling}


def impact_sample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=1.0, sigma_ratio=1.0, sampler_opt=None, noise=None, scheduler_func=None):
    advanced_steps, steps = steps_of_the_denoise(steps, denoise, scheduler_func)
    start_at_step = advanced_steps - steps
    end_at_step = start_at_step + steps
    return separated_sample(model, True, seed, advanced_steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
                            start_at_step, end_at_step, False, scheduler_func=scheduler_func)


def ksampler_wrapper(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise,
                     refiner_ratio=None, refiner_model=None, refiner_clip=None, refiner_positive=None, refiner_negative=None, sigma_factor=1.0, noise=None, scheduler_func=None, sampler_opt=None):

    advanced_steps, steps = steps_of_the_denoise(steps, denoise, scheduler_func)

    if refiner_ratio is None or refiner_model is None or refiner_clip is None or refiner_positive is None or refiner_negative is None:
        start_at_step = advanced_steps - steps
        end_at_step = start_at_step + steps

        refined_latent = separated_sample(model, True, seed, advanced_steps, cfg, sampler_name, scheduler,
                                          positive, negative, latent_image, start_at_step, end_at_step, False,
                                          sigma_ratio=sigma_factor, sampler_opt=sampler_opt, noise=noise, scheduler_func=scheduler_func)
    else:
        start_at_step = advanced_steps - steps
        end_at_step = start_at_step + math.floor(steps * (1.0 - refiner_ratio))

        # The two parts are one sampling: the refiner goes on with the sampling that the latent of the first part says, with its noise and its latent image.
        # A noise mask keeps that latent image with the noise of each step, and an SDE sampler in WHOLE_SCHEDULE_NOISE_SAMPLERS that made its noise for
        # each part alone would add the same noise twice. A first part without a step leaves no sampling, and the refiner begins it.
        # Both parts have the schedule of this call, so each model is told the step that the sampling began at.
        temp_latent = separated_sample(model, True, seed, advanced_steps, cfg, sampler_name, scheduler,
                                       positive, negative, latent_image, start_at_step, end_at_step, end_at_step < advanced_steps,
                                       sigma_ratio=sigma_factor, sampler_opt=sampler_opt, noise=noise, scheduler_func=scheduler_func, in_parts=True, began_at_step=start_at_step)

        refined_latent = separated_sample(refiner_model, SAMPLING_IN_PARTS not in temp_latent, seed, advanced_steps, cfg, sampler_name, scheduler,
                                          refiner_positive, refiner_negative, temp_latent, end_at_step, advanced_steps, False,
                                          sigma_ratio=sigma_factor, sampler_opt=sampler_opt, noise=noise, scheduler_func=scheduler_func, in_parts=True, began_at_step=start_at_step)

    return refined_latent


def sample_a_part(model, add_noise, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, start_at_step, end_at_step,
                  return_with_leftover_noise, sampler_opt=None, noise_opt=None, scheduler_func=None):
    """Samples steps of a schedule as KSampler (Advanced) does, as a part of a sampling that nodes do in parts. With add_noise a sampling begins,
    with the noise of `noise_opt` or else of the seed. Without it the steps go on with the sampling that the latent says, if it says one, and add no noise."""
    noise = None
    if add_noise and noise_opt is not None:
        noise = noise_opt.generate_noise({**latent_image, "samples": comfy.sample.fix_empty_latent_channels(model, latent_image["samples"])})
        seed = noise_opt.seed

    return separated_sample(model, add_noise, seed, steps_of_the_schedule(steps, scheduler_func), cfg, sampler_name, scheduler, positive, negative, latent_image,
                            start_at_step, end_at_step, return_with_leftover_noise, sampler_opt=sampler_opt, noise=noise, scheduler_func=scheduler_func, in_parts=True)


class KSamplerAdvancedWrapper:
    params = None

    def __init__(self, model, cfg, sampler_name, scheduler, positive, negative, sampler_opt=None, sigma_factor=1.0, scheduler_func=None):
        self.params = model, cfg, sampler_name, scheduler, positive, negative, sigma_factor
        self.sampler_opt = sampler_opt
        self.scheduler_func = scheduler_func

    def clone_with_conditionings(self, positive, negative):
        model, cfg, sampler_name, scheduler, _, _, sigma_factor = self.params
        return KSamplerAdvancedWrapper(model, cfg, sampler_name, scheduler, positive, negative, self.sampler_opt, sigma_factor, self.scheduler_func)

    def draws_noise_in_each_call(self):
        sampler_name = self.params[2]
        if self.sampler_opt is None and sampler_name in WHOLE_SCHEDULE_NOISE_SAMPLERS:
            return False

        sampler = self.sampler_opt if self.sampler_opt is not None else comfy.samplers.sampler_object(sampler_name)
        sampler_function = getattr(sampler, 'sampler_function', None)
        if sampler_function is None or getattr(sampler_function, '__name__', None) in ETA_0_SAMPLER_FUNCTIONS:
            return False
        if sampler.extra_options.get('eta') == 0 or sampler.extra_options.get('s_noise') == 0:
            return False
        return 'noise_sampler' in inspect.signature(sampler_function).parameters

    def adds_noise_in_each_step(self):
        return self.draws_noise_in_each_call() or (self.sampler_opt is None and self.params[2] in WHOLE_SCHEDULE_NOISE_SAMPLERS)

    def sigma_at(self, steps, step):
        model, _, sampler_name, scheduler, _, _, sigma_factor = self.params
        sigmas = sigmas_of_the_schedule(model, sampler_name, scheduler, steps, self.sampler_opt, self.scheduler_func)
        # LTXV[default], beta and a scheduler_func may give fewer sigmas than steps
        return sigmas[min(step, len(sigmas) - 1)] * sigma_factor

    def sample_advanced(self, add_noise, seed, steps, latent_image, start_at_step, end_at_step, return_with_leftover_noise, hook=None,
                        recovery_mode="ratio additional", recovery_sampler="AUTO", recovery_sigma_ratio=1.0, noise=None, callback=None, sigma_in_latent=None):

        model, cfg, sampler_name, scheduler, positive, negative, sigma_factor = self.params
        first_sigma = None if sigma_in_latent is None else sigma_in_latent / sigma_factor

        if hook is not None:
            model, seed, steps, cfg, sampler_name, scheduler, positive, negative, upscaled_latent = hook.pre_ksample_advanced(model, add_noise, seed, steps, cfg, sampler_name, scheduler,
                                                                                                                              positive, negative, latent_image, start_at_step, end_at_step,
                                                                                                                              return_with_leftover_noise)

        if recovery_mode != 'DISABLE' and sampler_name in ['uni_pc', 'uni_pc_bh2', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_2m_sde', 'dpmpp_2m_sde_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu']:
            base_image = latent_image.copy()
            if recovery_mode == "ratio between":
                sigma_ratio = 1.0 - recovery_sigma_ratio
            else:
                sigma_ratio = 1.0
        else:
            base_image = None
            sigma_ratio = 1.0

        divide_the_step = base_image is not None and recovery_mode == "ratio between" and self.sampler_opt is None and sampler_name in WHOLE_SCHEDULE_NOISE_SAMPLERS
        if divide_the_step and add_noise and noise is None:
            noise = Noise_RandomNoise(seed).generate_noise(latent_image)

        try:
            if sigma_ratio > 0:
                latent_image = separated_sample(model, add_noise, seed, steps, cfg, sampler_name, scheduler,
                                                positive, negative, latent_image, start_at_step, end_at_step,
                                                return_with_leftover_noise, sigma_ratio=(1.0 if divide_the_step else sigma_ratio) * sigma_factor,
                                                sampler_opt=self.sampler_opt, noise=noise, callback=callback, scheduler_func=self.scheduler_func,
                                                span_part=(0.0, sigma_ratio) if divide_the_step else None, first_sigma=first_sigma)
        except ValueError as e:
            if str(e) == 'sigma_min and sigma_max must not be 0':
                logging.warning("\nWARN: sampling skipped - sigma_min and sigma_max are 0")
                return latent_image

        if (recovery_sigma_ratio > 0 and recovery_mode != 'DISABLE' and
                sampler_name in ['uni_pc', 'uni_pc_bh2', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_2m_sde', 'dpmpp_2m_sde_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu']):
            compensate = 0 if sampler_name in ['uni_pc', 'uni_pc_bh2', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_2m_sde', 'dpmpp_2m_sde_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu'] else 2
            if recovery_sampler == "AUTO":
                recovery_sampler = 'dpm_fast' if sampler_name in ['uni_pc', 'uni_pc_bh2', 'dpmpp_sde', 'dpmpp_sde_gpu'] else 'dpmpp_2m'

            noise_mask = latent_image['noise_mask']

            if len(noise_mask.shape) == 4:
                noise_mask = noise_mask.squeeze(0).squeeze(0)

            latent_image = composite_masked(base_image, latent_image, noise_mask)

            noise_outside_the_mask = noise * (1 - comfy.utils.reshape_mask(noise_mask, noise.shape)) if divide_the_step and add_noise else None

            try:
                latent_image = separated_sample(model, add_noise, seed, steps, cfg, recovery_sampler, scheduler,
                                                positive, negative, latent_image, start_at_step-compensate, end_at_step, return_with_leftover_noise,
                                                sigma_ratio=(1.0 if divide_the_step else recovery_sigma_ratio) * sigma_factor, sampler_opt=self.sampler_opt,
                                                noise=noise_outside_the_mask, callback=callback, scheduler_func=self.scheduler_func, span_part=(sigma_ratio, 1.0) if divide_the_step else None,
                                                first_sigma=first_sigma)
            except ValueError as e:
                if str(e) == 'sigma_min and sigma_max must not be 0':
                    logging.warning("\nWARN: sampling skipped - sigma_min and sigma_max are 0")

        return latent_image


class KSamplerWrapper:
    params = None

    def __init__(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, denoise, scheduler_func=None):
        self.params = model, seed, steps, cfg, sampler_name, scheduler, positive, negative, denoise
        self.scheduler_func = warned_on_its_provider(denoise, scheduler_func)

    def sample(self, latent_image, hook=None):
        model, seed, steps, cfg, sampler_name, scheduler, positive, negative, denoise = self.params

        if hook is not None:
            model, seed, steps, cfg, sampler_name, scheduler, positive, negative, upscaled_latent, denoise = \
                hook.pre_ksample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise)

        return impact_sample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise, scheduler_func=self.scheduler_func)
