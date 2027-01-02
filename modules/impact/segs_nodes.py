import os
import sys

import impact.impact_server
import nodes
from nodes import MAX_RESOLUTION

from . import core
from impact import impact_sampling
from .core import SEG
import impact.utils as utils
from impact.node_base import ImpactNode, warn_on_node
from comfy_api.latest import io
from . import defs
from . import segs_upscaler
from comfy.cli_args import args
import math
from PIL import Image
import comfy
import numpy as np
import torch
import folder_paths
import logging


from typing import Callable, Union

try:
    from comfy_extras import nodes_differential_diffusion
except Exception:
    logging.info("\n#############################################\n[Impact Pack] ComfyUI is an outdated version.\n#############################################\n")
    raise Exception("[Impact Pack] ComfyUI is an outdated version.")


class SEGSDetailer:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "image": ("IMAGE", ),
                     "segs": ("SEGS", ),
                     "guide_size": ("FLOAT", {"default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 8}),
                     "guide_size_for": ("BOOLEAN", {"default": True, "label_on": "bbox", "label_off": "crop_region"}),
                     "max_size": ("FLOAT", {"default": 768, "min": 64, "max": MAX_RESOLUTION, "step": 8}),
                     "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                     "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                     "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                     "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                     "scheduler": (core.get_schedulers(),),
                     "denoise": ("FLOAT", {"default": 0.5, "min": 0.0001, "max": 1.0, "step": 0.01}),
                     "noise_mask": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),
                     "force_inpaint": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),
                     "basic_pipe": ("BASIC_PIPE", {"tooltip": "If the `ImpactDummyInput` is connected to the model in the basic_pipe, the inference stage is skipped."}),
                     "refiner_ratio": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0}),
                     "batch_size": ("INT", {"default": 1, "min": 1, "max": 100}),

                     "cycle": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                     },
                "optional": {
                     "refiner_basic_pipe_opt": ("BASIC_PIPE",),
                     "inpaint_model": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                     "noise_mask_feather": ("INT", {"default": 20, "min": 0, "max": 1024, "step": 1}),
                     "scheduler_func_opt": ("SCHEDULER_FUNC",),
                     }
                }

    RETURN_TYPES = ("SEGS", "IMAGE")
    RETURN_NAMES = ("segs", "cnet_images")
    OUTPUT_IS_LIST = (False, True)

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Detailer"

    DESCRIPTION = "This node enhances details by inpainting each region within the detected area bundle (SEGS) after enlarging them based on the guide size.\nThis node is applied specifically to SEGS rather than the entire image. To apply it to the entire image, use the 'SEGS Paste' node."

    @staticmethod
    def do_detail(image, segs, guide_size, guide_size_for, max_size, seed, steps, cfg, sampler_name, scheduler,
                  denoise, noise_mask, force_inpaint, basic_pipe, refiner_ratio=None, batch_size=1, cycle=1,
                  refiner_basic_pipe_opt=None, inpaint_model=False, noise_mask_feather=0, scheduler_func_opt=None):

        model, clip, vae, positive, negative = basic_pipe
        if refiner_basic_pipe_opt is None:
            refiner_model, refiner_clip, refiner_positive, refiner_negative = None, None, None, None
        else:
            refiner_model, refiner_clip, _, refiner_positive, refiner_negative = refiner_basic_pipe_opt

        segs = core.segs_scale_match(segs, image.shape)

        new_segs = []
        cnet_pil_list = []

        if not (isinstance(model, str) and model == "DUMMY") and noise_mask_feather > 0 and 'denoise_mask_function' not in model.model_options:
            model = utils.apply_differential_diffusion(model)

        for i in range(batch_size):
            seed += 1
            for seg in segs[1]:
                cropped_image = core.picture_of_area(seg, image.shape[1:3]) if seg.cropped_image is not None \
                                                          else utils.to_tensor(utils.crop_ndarray4(image.numpy(), seg.crop_region))

                is_mask_all_zeros = (seg.cropped_mask == 0).all().item()
                if is_mask_all_zeros:
                    logging.info("Detailer: segment skip [empty mask]")
                    new_segs.append(seg)
                    continue

                if noise_mask:
                    cropped_mask = seg.cropped_mask
                else:
                    cropped_mask = None

                cropped_controls = {}
                cropped_positive = core.crop_conditioning(positive, image.shape[1:3], seg.crop_region, cropped_controls)
                cropped_negative = core.crop_conditioning(negative, image.shape[1:3], seg.crop_region, cropped_controls)

                if not (isinstance(model, str) and model == "DUMMY"):
                    enhanced_image, cnet_pils = core.enhance_detail(cropped_image, model, clip, vae, guide_size, guide_size_for, max_size,
                                                                    seg.bbox, seed, steps, cfg, sampler_name, scheduler,
                                                                    cropped_positive, cropped_negative, denoise, cropped_mask, force_inpaint,
                                                                    refiner_ratio=refiner_ratio, refiner_model=refiner_model,
                                                                    refiner_clip=refiner_clip, refiner_positive=refiner_positive, refiner_negative=refiner_negative,
                                                                    control_net_wrapper=seg.control_net_wrapper, cycle=cycle,
                                                                    inpaint_model=inpaint_model, noise_mask_feather=noise_mask_feather, scheduler_func=scheduler_func_opt)
                else:
                    enhanced_image = cropped_image
                    cnet_pils = None

                if cnet_pils is not None:
                    cnet_pil_list.extend(cnet_pils)

                if enhanced_image is None:
                    new_cropped_image = cropped_image
                else:
                    new_cropped_image = enhanced_image

                new_seg = SEG(utils.to_numpy(new_cropped_image), seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, seg.control_net_wrapper)
                new_segs.append(new_seg)

        return (segs[0], new_segs), cnet_pil_list

    def doit(self, image, segs, guide_size, guide_size_for, max_size, seed, steps, cfg, sampler_name, scheduler,
             denoise, noise_mask, force_inpaint, basic_pipe, refiner_ratio=None, batch_size=1, cycle=1,
             refiner_basic_pipe_opt=None, inpaint_model=False, noise_mask_feather=0, scheduler_func_opt=None):

        if len(image) > 1:
            raise Exception('[Impact Pack] ERROR: SEGSDetailer does not allow image batches.\nPlease refer to https://github.com/ltdrdata/ComfyUI-extension-tutorials/blob/Main/ComfyUI-Impact-Pack/tutorial/batching-detailer.md for more information.')

        segs, cnet_pil_list = SEGSDetailer.do_detail(image, segs, guide_size, guide_size_for, max_size, seed, steps, cfg, sampler_name,
                                                     scheduler, denoise, noise_mask, force_inpaint, basic_pipe, refiner_ratio, batch_size, cycle=cycle,
                                                     refiner_basic_pipe_opt=refiner_basic_pipe_opt,
                                                     inpaint_model=inpaint_model, noise_mask_feather=noise_mask_feather, scheduler_func_opt=scheduler_func_opt)

        if len(cnet_pil_list) == 0:
            cnet_pil_list = [utils.empty_pil_tensor()]

        return segs, cnet_pil_list



def copy_overlap(target, crop_region, source, crop_region_of_source):
    """Copies what two crop regions share from `source` into `target`. Height and width are the last two dimensions of both."""
    x1, y1, x2, y2 = crop_region
    ox1, oy1, ox2, oy2 = crop_region_of_source
    ix1, iy1 = max(x1, ox1), max(y1, oy1)
    ix2, iy2 = max(ix1, min(x2, ox2)), max(iy1, min(y2, oy2))
    target[..., iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = source[..., iy1 - oy1:iy2 - oy1, ix1 - ox1:ix2 - ox1]


def recropped_without_picture(seg, crop_region, size):
    """The SEG with another crop region of a picture of `size`, its height and width."""
    if list(crop_region) == list(seg.crop_region):
        return seg

    x1, y1, x2, y2 = crop_region
    old_mask = seg.cropped_mask
    shape = (*old_mask.shape[:-2], y2 - y1, x2 - x1)
    mask = old_mask.new_zeros(shape) if isinstance(old_mask, torch.Tensor) else np.zeros(shape, dtype=old_mask.dtype)
    copy_overlap(mask, crop_region, old_mask, seg.crop_region)
    return SEG(None, mask, seg.confidence, crop_region, seg.bbox, seg.label, core.control_net_for_crop_region(seg.control_net_wrapper, crop_region, size))


def picture_for_crop_region(image, seg, crop_region):
    """The picture that the SEG has; for another crop region than its own, the cut of the image with that picture in its place; the cut alone when it has none."""
    cut = utils.crop_image(image, crop_region)
    if seg.cropped_image is None:
        return cut
    if list(crop_region) == list(seg.crop_region):
        return utils.to_tensor(seg.cropped_image)

    own = core.picture_of_area(seg, image.shape[1:3])
    channels = min(cut.shape[-1], own.shape[-1])
    of_each_frame = torch.arange(len(own)).clamp(max=len(cut) - 1)
    cut = cut[of_each_frame][..., :channels]
    copy_overlap(cut.movedim(-1, 1), crop_region, own[..., :channels].movedim(-1, 1), seg.crop_region)
    return cut


class PrepareSEGSForSampling(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactPrepareSEGSForSampling",
            display_name="Prepare SEGS for Sampling",
            category="ImpactPack/Detailer",
            description="The start of a detail that 'KSampler (Advanced/SEGS)' samples. It takes the picture of each SEG, or cuts its area out of the image when the SEG has none, "
                        "scales it as SEGSDetailer does, and encodes it: each SEG carries its scaled picture and its latent from here.\n"
                        "Sample the SEGS with 'KSampler (Advanced/SEGS)', one or several in a row, and paste them with 'SEGSPaste', which brings each picture back to the size of its area.\n"
                        "SEGS that are prepared with other settings can be joined with 'SEGS Concat' and sampled together.\n"
                        "Nodes that filter, pick or join SEGS, and nodes that change the mask, the bbox or the ControlNet of a SEG, keep what is prepared: "
                        "the noise mask follows a mask that is changed. "
                        "A node that gives a SEG another picture or crop region drops it, so prepare again after such a node.",
            inputs=[
                io.Image.Input("image"),
                io.Custom("SEGS").Input("segs"),
                io.Vae.Input("vae", tooltip="Encodes the scaled picture of each SEG. Use the VAE of the basic_pipe that samples the SEGS."),
                io.Float.Input("guide_size", default=512, min=64, max=MAX_RESOLUTION, step=8),
                io.Boolean.Input("guide_size_for", default=True, label_on="bbox", label_off="crop_region"),
                io.Float.Input("max_size", default=768, min=64, max=MAX_RESOLUTION, step=8),
                io.Boolean.Input("force_inpaint", default=True, label_on="enabled", label_off="disabled",
                                 tooltip="enabled: every SEG is prepared, one that is large enough in its own size.\ndisabled: a SEG that is large enough is not sampled and stays as it is."),
                io.Boolean.Input("noise_mask", default=True, label_on="enabled", label_off="disabled",
                                 tooltip="enabled: the latent of each SEG gets the mask of the SEG, so that only the masked part is sampled.\ndisabled: the whole area is sampled."),
                io.Int.Input("noise_mask_feather", default=20, min=0, max=1024, step=1,
                             tooltip="Feathers the noise mask by this many pixels. Above 0, 'KSampler (Advanced/SEGS)' gives its model Differential Diffusion for these SEGS, as the Detailers do."),
                # ComfyUI before 0.10.0 has no `advanced` parameter.
                io.String.Input("resolutions", multiline=True, default="", extra_dict={"advanced": True},
                                tooltip="Empty: guide_size and max_size set the size.\n"
                                        "Resolutions as WIDTHxHEIGHT, separated by new lines, spaces or commas: each crop region grows to the ratio of the nearest resolution and is scaled to it, "
                                        "as with SamplingSizeDetailerHookProvider. Without force_inpaint, guide_size and max_size still decide which SEGs are not sampled."),
            ],
            outputs=[io.Custom("SEGS").Output(display_name="segs")],
        )

    @classmethod
    def execute(cls, image, segs, vae, guide_size, guide_size_for, max_size, force_inpaint, noise_mask, noise_mask_feather, resolutions):
        segs = core.segs_scale_match(segs, image.shape)
        height, width = image.shape[1:3]
        sizes = utils.resolutions_of(resolutions, "Prepare SEGS for Sampling")

        prepared = []
        for given in segs[1]:
            x1, y1, x2, y2 = given.crop_region
            crop_region = x1, y1, min(x2, width), min(y2, height)
            if sizes:
                nearest = utils.resolution_of_nearest_ratio(sizes, crop_region[2] - x1, crop_region[3] - y1)
                crop_region = utils.crop_region_to_ratio(width, height, given.bbox, crop_region, nearest[0] / nearest[1])
            seg = recropped_without_picture(given, crop_region, (height, width))

            size = None
            if (seg.cropped_mask == 0).all():
                logging.info("Detailer: segment skip [empty mask]")
            else:
                area_height, area_width = core.size_of_area(seg, image.shape[1:3])
                size = core.scaled_size_of_detail(area_width, area_height, seg.bbox, guide_size, guide_size_for, max_size, force_inpaint, vae,
                                                  (lambda w, h: utils.resolution_of_nearest_ratio(sizes, w, h)) if sizes else None)

            if size is None:
                prepared.append(SEG(given.cropped_image, given.cropped_mask, given.confidence, given.crop_region, given.bbox, given.label, given.control_net_wrapper, core.LEFT_OUT_OF_SAMPLING))
                continue

            picture = utils.tensor_resize(picture_for_crop_region(image, given, seg.crop_region), *size)
            latent = utils.to_latent_image(picture, vae)
            if noise_mask:
                latent = core.with_prepared_noise_mask(latent, seg.cropped_mask, noise_mask_feather)

            prepared.append(SEG(utils.to_numpy(picture), seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, seg.control_net_wrapper, latent))

        return io.NodeOutput((segs[0], prepared))


class KSamplerAdvancedSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactKSamplerAdvancedSEGS",
            display_name="KSampler (Advanced/SEGS)",
            category="ImpactPack/Detailer",
            description="Samples steps of the latent that each SEG carries from 'Prepare SEGS for Sampling', as KSampler (Advanced) samples steps of a latent. It does not scale.\n"
                        "SEGS that it returns with leftover noise go on in another KSampler (Advanced/SEGS), which may have another model: "
                        "that node keeps the area outside the noise mask as the node that began the sampling got it.\n"
                        "A node that returns without leftover noise decodes each latent into the picture of its SEG. Paste the SEGS with 'SEGSPaste'.\n"
                        "SEGSDetailer with 20 steps and a denoise of 0.5 is this node with 40 steps, start_at_step 20 and the seed of SEGSDetailer plus one.",
            inputs=[
                io.Custom("SEGS").Input("segs", tooltip="SEGS of 'Prepare SEGS for Sampling', or of another KSampler (Advanced/SEGS). A SEG that was not to be sampled passes as it is."),
                io.Custom("BASIC_PIPE").Input("basic_pipe", tooltip="The model and the conditioning of the steps of this node. Its VAE decodes the latents when the node returns without leftover noise."),
                io.Boolean.Input("add_noise", default=True, label_on="enable", label_off="disable",
                                 tooltip="enable: a sampling begins here, with the noise of noise_seed.\ndisable: the node adds no noise, and goes on with the sampling that another KSampler (Advanced/SEGS) returned."),
                io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             tooltip="The seed of the noise that add_noise adds, and of the noise that the sampler draws in the steps of this node.\n"
                                     "Give each node of a row another seed: with the seed of the node before, a sampler that draws noise in each step draws the same noise again.\n"
                                     "The dpmpp SDE samplers draw from one noise of the whole schedule: give the nodes of a row one seed with them."),
                io.Int.Input("steps", default=20, min=1, max=10000, tooltip="The steps of the whole schedule, as in KSampler (Advanced)."),
                io.Float.Input("cfg", default=8.0, min=0.0, max=100.0),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS),
                io.Combo.Input("scheduler", options=core.get_schedulers()),
                io.Int.Input("start_at_step", default=0, min=0, max=10000, tooltip="The step of the schedule that this node starts at. A later start keeps more of the picture, as a lower denoise does."),
                io.Int.Input("end_at_step", default=10000, min=0, max=10000, tooltip="The step of the schedule that this node stops at."),
                io.Boolean.Input("return_with_leftover_noise", default=False, label_on="enable", label_off="disable",
                                 tooltip="enable: the latents keep the noise that is left, for another KSampler (Advanced/SEGS) to go on with. The pictures of the SEGS stay as they are.\n"
                                         "disable: the latents have no noise left, and are decoded into the pictures of the SEGS."),
                io.Boolean.Input("inpaint_model", default=False, label_on="enabled", label_off="disabled", optional=True,
                                 tooltip="enabled: the conditioning of an inpaint model is made of the picture and the noise mask of each SEG, as the Detailers make it."),
                io.Custom("SCHEDULER_FUNC").Input("scheduler_func_opt", optional=True),
                io.Sampler.Input("sampler_opt", optional=True, tooltip="Samples in the place of sampler_name."),
                io.Noise.Input("noise_opt", optional=True, tooltip="The noise that add_noise adds, in the place of the noise of noise_seed. The sampler then draws the noise of its steps from the seed of this noise.\n"
                                                                   "Without add_noise it is not read."),
            ],
            outputs=[io.Custom("SEGS").Output(display_name="segs")],
        )

    @classmethod
    def execute(cls, segs, basic_pipe, add_noise, noise_seed, steps, cfg, sampler_name, scheduler, start_at_step, end_at_step, return_with_leftover_noise,
                inpaint_model=False, scheduler_func_opt=None, sampler_opt=None, noise_opt=None):
        model, _, vae, positive, negative = basic_pipe
        for_feathered_masks = model if 'denoise_mask_function' in model.model_options else None

        if any(core.latent_of(seg) is None for seg in segs[1]):
            raise ValueError("[Impact Pack] KSampler (Advanced/SEGS): a SEG of these SEGS is not prepared. Connect SEGS of 'Prepare SEGS for Sampling'. "
                             "A node between that node and this one that gives a SEG another picture or crop region drops what was prepared.")

        def reads_the_picture(seg):
            latent = core.latent_to_sample(seg)
            return latent is not None and (inpaint_model and "noise_mask" in latent or core.control_net_reads_the_picture(seg.control_net_wrapper))

        if any(seg.cropped_image is None and reads_the_picture(seg) for seg in segs[1]):
            raise ValueError("[Impact Pack] KSampler (Advanced/SEGS): a SEG of these SEGS has a latent but no picture, which inpaint_model and a ControlNet of the SEG read. "
                             "Give the SEG its picture with cropped_image_opt of 'Edit SEG_ELT', in the node that gives it latent_opt.")

        sampled = []
        for seg in segs[1]:
            latent = core.latent_to_sample(seg)
            if latent is None:
                sampled.append(seg)
                continue

            of_the_seg = model
            if core.feather_of(latent):
                if for_feathered_masks is None:
                    for_feathered_masks = utils.apply_differential_diffusion(model)
                of_the_seg = for_feathered_masks

            cropped_controls = {}
            of_the_positive = core.crop_conditioning(positive, segs[0], seg.crop_region, cropped_controls)
            of_the_negative = core.crop_conditioning(negative, segs[0], seg.crop_region, cropped_controls)

            picture = None if seg.cropped_image is None else utils.to_tensor(seg.cropped_image)
            mask = latent.get("noise_mask")
            if mask is not None:
                mask = mask.reshape(-1, *mask.shape[-2:])

            if seg.control_net_wrapper is not None:
                of_the_positive, of_the_negative, _ = seg.control_net_wrapper.apply(of_the_positive, of_the_negative, picture, mask)
                of_the_seg, _ = seg.control_net_wrapper.doit_ipadapter(of_the_seg)

            if inpaint_model and mask is not None:
                of_the_positive, of_the_negative, _ = nodes.InpaintModelConditioning().encode(of_the_positive, of_the_negative, picture, vae, mask=mask, noise_mask=True)

            latent = impact_sampling.sample_a_part(of_the_seg, add_noise, noise_seed, steps, cfg, sampler_name, scheduler, of_the_positive, of_the_negative, latent,
                                                   start_at_step, end_at_step, return_with_leftover_noise,
                                                   sampler_opt=sampler_opt, noise_opt=noise_opt, scheduler_func=scheduler_func_opt)
            if return_with_leftover_noise:
                sampled.append(seg._replace(latent=latent))
            else:
                sampled.append(seg._replace(cropped_image=utils.to_numpy(core.decode_detail(vae, latent)), latent=latent))

        return io.NodeOutput((segs[0], sampled))


class SEGSPaste(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SEGSPaste",
            display_name="SEGSPaste",
            category="ImpactPack/Detailer",
            description="This node provides a function to paste the enhanced SEGS, improved through the SEGS detailer, back onto the original image.",
            inputs=[
                io.Image.Input("image"),
                io.Custom("SEGS").Input("segs"),
                io.Int.Input("feather", default=5, min=0, max=1024, step=1),
                io.Int.Input("alpha", default=255, min=0, max=255, step=1),
                io.Image.Input("ref_image_opt", optional=True),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, image, segs, feather, alpha=255, ref_image_opt=None):
        segs = core.segs_scale_match(segs, image.shape)

        batch_size, _, _, _ = image.shape
        result = torch.empty_like(image)

        pictures = [None if ref_image_opt is not None or seg.cropped_image is None else core.picture_of_area(seg, image.shape[1:3]) for seg in segs[1]]
        if any(picture is not None and len(picture) < batch_size for picture in pictures):
            logging.warning("[Impact Pack] SEGSPaste: a SEG has a picture for fewer frames than the image has. The other frames stay as they are.")

        with torch.no_grad():
            for i in range(batch_size):
                image_i = image[i].unsqueeze(0).clone()

                for seg, picture in zip(segs[1], pictures):
                    if ref_image_opt is not None:
                        ref_tensor = ref_image_opt[i].unsqueeze(0)
                        ref_image = utils.crop_image(ref_tensor, seg.crop_region)
                    elif picture is not None and i < len(picture):
                        ref_image = picture[i].unsqueeze(0)
                    else:
                        continue

                    cmask = seg.cropped_mask
                    if cmask.ndim == 3 and len(cmask) == batch_size:
                        mask = cmask[i]
                    elif cmask.ndim == 3 and len(cmask) > 1:
                        mask = torch.any(cmask > 0.1, dim=0).float()
                    else:
                        mask = cmask

                    mask = utils.tensor_gaussian_blur_mask(mask, feather) * (alpha / 255.0)

                    mask = mask.to(image_i.device)
                    ref_image = ref_image.to(image_i.device)

                    x, y, *_ = seg.crop_region
                    utils.tensor_paste(image_i, ref_image, (x, y), mask)

                result[i] = image_i[0]

        if not args.highvram and not args.gpu_only:
            result = result.cpu()

        return io.NodeOutput(result)


class SEGSPreviewCNet:
    def __init__(self):
        self.output_dir = folder_paths.get_temp_directory()
        self.type = "temp"

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"segs": ("SEGS", ),}, }

    RETURN_TYPES = ("IMAGE", )
    OUTPUT_IS_LIST = (True, )
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    OUTPUT_NODE = True

    def doit(self, segs):
        full_output_folder, filename, counter, subfolder, filename_prefix = \
            folder_paths.get_save_image_path("impact_seg_preview", self.output_dir, segs[0][1], segs[0][0])

        results = list()
        result_image_list = []

        for seg in segs[1]:
            file = f"{filename}_{counter:05}_.webp"

            if seg.control_net_wrapper is not None and seg.control_net_wrapper.control_image is not None:
                cnet_image = seg.control_net_wrapper.control_image
                result_image_list.append(cnet_image)
            else:
                cnet_image = utils.empty_pil_tensor(64, 64)

            cnet_pil = utils.tensor2pil(cnet_image)
            cnet_pil.save(os.path.join(full_output_folder, file))

            results.append({
                "filename": file,
                "subfolder": subfolder,
                "type": self.type
            })

            counter += 1

        return {"ui": {"images": results}, "result": (result_image_list,)}


class SEGSPreview:
    def __init__(self):
        self.output_dir = folder_paths.get_temp_directory()
        self.type = "temp"

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "segs": ("SEGS", ),
                     "alpha_mode": ("BOOLEAN", {"default": True, "label_on": "enable", "label_off": "disable"}),
                     "min_alpha": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
                    },
                "optional": {
                     "fallback_image_opt": ("IMAGE", ),
                    }
                }

    RETURN_TYPES = ("IMAGE", )
    OUTPUT_IS_LIST = (True, )
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    OUTPUT_NODE = True

    def doit(self, segs, alpha_mode=True, min_alpha=0.0, fallback_image_opt=None):
        full_output_folder, filename, counter, subfolder, filename_prefix = \
            folder_paths.get_save_image_path("impact_seg_preview", self.output_dir, segs[0][1], segs[0][0])

        results = list()
        result_image_list = []

        if fallback_image_opt is not None:
            segs = core.segs_scale_match(segs, fallback_image_opt.shape)

        if min_alpha != 0:
            min_alpha = int(255 * min_alpha)

        if len(segs[1]) > 0:
            pictures = [seg.cropped_image for seg in segs[1] if seg.cropped_image is not None]
            if segs[1][0].cropped_image is None and fallback_image_opt is not None:
                batch_count = len(fallback_image_opt)
            elif pictures:
                batch_count = len(pictures[0])
            else:
                return {"ui": {"images": results}}

            for seg in segs[1]:
                result_image_batch = None
                cached_mask = None

                def get_combined_mask():
                    nonlocal cached_mask

                    if cached_mask is not None:
                        return cached_mask
                    else:
                        if isinstance(seg.cropped_mask, np.ndarray):
                            masks = torch.tensor(seg.cropped_mask)
                        else:
                            masks = seg.cropped_mask

                        cached_mask = (masks[0] * 255).to(torch.uint8)
                        for x in masks[1:]:
                            cached_mask |= (x * 255).to(torch.uint8)
                        cached_mask = (cached_mask/255.0).to(torch.float32)
                        cached_mask = utils.to_binary_mask(cached_mask, 0.1)
                        cached_mask = cached_mask.numpy()

                        return cached_mask

                def stack_image(image, mask=None):
                    nonlocal result_image_batch

                    if isinstance(image, np.ndarray):
                        image = torch.from_numpy(image)

                    if mask is not None:
                        image *= torch.tensor(mask)[None, ..., None]

                    if result_image_batch is None:
                        result_image_batch = image
                    else:
                        result_image_batch = torch.concat((result_image_batch, image), dim=0)

                for i in range(batch_count):
                    cropped_image = None

                    if seg.cropped_image is not None:
                        cropped_image = seg.cropped_image[i, None]
                    elif fallback_image_opt is not None:
                        ref_image = fallback_image_opt[i].unsqueeze(0)
                        cropped_image = utils.crop_image(ref_image, seg.crop_region)

                    if cropped_image is not None:
                        if isinstance(cropped_image, np.ndarray):
                            cropped_image = torch.from_numpy(cropped_image)

                        cropped_image = cropped_image.clone()
                        cropped_pil = utils.to_pil(cropped_image)

                        if alpha_mode:
                            if isinstance(seg.cropped_mask, np.ndarray):
                                cropped_mask = seg.cropped_mask
                            else:
                                if seg.cropped_image is not None and len(seg.cropped_image) != len(seg.cropped_mask):
                                    cropped_mask = get_combined_mask()
                                else:
                                    cropped_mask = seg.cropped_mask[i].numpy()

                            mask_array = (cropped_mask * 255).astype(np.uint8)

                            if min_alpha != 0:
                                mask_array[mask_array < min_alpha] = min_alpha

                            mask_pil = Image.fromarray(mask_array, mode='L').resize(cropped_pil.size)
                            cropped_pil.putalpha(mask_pil)
                            stack_image(cropped_image, utils.mask_of_size(cropped_mask, *cropped_image.shape[1:3]))
                        else:
                            stack_image(cropped_image)

                        file = f"{filename}_{counter:05}_.webp"
                        cropped_pil.save(os.path.join(full_output_folder, file))
                        results.append({
                            "filename": file,
                            "subfolder": subfolder,
                            "type": self.type
                        })

                        counter += 1

                if result_image_batch is not None:
                    result_image_list.append(result_image_batch)

        return {"ui": {"images": results}, "result": (result_image_list,) }


class SEGSLabelFilter:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                        "segs": ("SEGS", ),
                        "preset": (['all'] + defs.detection_labels, ),
                        "labels": ("STRING", {"multiline": True, "placeholder": "List the types of segments to be allowed, separated by commas"}),
                     },
                }

    RETURN_TYPES = ("SEGS", "SEGS",)
    RETURN_NAMES = ("filtered_SEGS", "remained_SEGS",)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    @staticmethod
    def filter(segs, labels):
        labels = set([label.strip() for label in labels])

        if 'all' in labels:
            return (segs, (segs[0], []), )
        else:
            res_segs = []
            remained_segs = []

            for x in segs[1]:
                if x.label in labels:
                    res_segs.append(x)
                elif 'eyes' in labels and x.label in ['left_eye', 'right_eye']:
                    res_segs.append(x)
                elif 'eyebrows' in labels and x.label in ['left_eyebrow', 'right_eyebrow']:
                    res_segs.append(x)
                elif 'pupils' in labels and x.label in ['left_pupil', 'right_pupil']:
                    res_segs.append(x)
                else:
                    remained_segs.append(x)

        return ((segs[0], res_segs), (segs[0], remained_segs), )

    def doit(self, segs, preset, labels):
        labels = labels.split(',')
        return SEGSLabelFilter.filter(segs, labels)


class SEGSLabelAssign(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSLabelAssign",
            display_name="SEGS Assign (label)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.String.Input("labels", multiline=True, placeholder="List the label to be assigned in order of segs, separated by commas"),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @staticmethod
    def assign(segs, labels):
        labels = [label.strip() for label in labels]

        if len(labels) != len(segs[1]):
            logging.warning(f'[Impact Pack] SEGSLabelAssign: length of labels ({len(labels)}) != length of segs ({len(segs[1])})')

        labeled_segs = []

        idx = 0
        for x in segs[1]:
            if len(labels) > idx:
                x = x._replace(label=labels[idx])
            labeled_segs.append(x)
            idx += 1

        return ((segs[0], labeled_segs), )

    @classmethod
    def execute(cls, segs, labels):
        labels = labels.split(',')
        return io.NodeOutput(*SEGSLabelAssign.assign(segs, labels))


class SEGSOrderedFilter(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSOrderedFilter",
            display_name="SEGS Filter (ordered)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.Combo.Input("target", options=["area(=w*h)", "width", "height", "x1", "y1", "x2", "y2", "confidence", "none"]),
                io.Boolean.Input("order", default=True, label_on="descending", label_off="ascending"),
                io.Int.Input("take_start", default=0, min=0, max=sys.maxsize, step=1),
                io.Int.Input("take_count", default=1, min=0, max=sys.maxsize, step=1),
            ],
            outputs=[
                io.Custom("SEGS").Output(display_name="filtered_SEGS"),
                io.Custom("SEGS").Output(display_name="remained_SEGS"),
            ],
        )

    @staticmethod
    def get_sort_key_fn(target: str) -> Union[Callable, None]:
        if target == "none":
            return None

        def sort_key_fn(seg):
            x1, y1, x2, y2 = seg.crop_region
            if target == "confidence": return seg.confidence
            if target == "area(=w*h)": return (x2 - x1) * (y2 - y1)
            if target == "width": return x2 - x1
            if target == "height": return y2 - y1
            if target == "x1": return x1
            if target == "y1": return y1
            if target == "x2": return x2
            if target == "y2": return y2
            raise Exception(f"[Impact Pack] SEGSOrderedFilter - Unexpected target '{target}'")

        return sort_key_fn

    @classmethod
    def execute(cls, segs, target, order, take_start, take_count):
        sort_key_fn = SEGSOrderedFilter.get_sort_key_fn(target)

        sorted_list = list(segs[1])
        if sort_key_fn is not None:
            sorted_list.sort(key=sort_key_fn, reverse=order)

        take_stop = take_start + take_count
        return io.NodeOutput((segs[0], sorted_list[take_start:take_stop]),
                             (segs[0], sorted_list[:take_start] + sorted_list[take_stop:]))


class SEGSRangeFilter(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSRangeFilter",
            display_name="SEGS Filter (range)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.Combo.Input("target", options=["area(=w*h)", "width", "height", "x1", "y1", "x2", "y2", "length_percent", "confidence(0-100)"]),
                io.Boolean.Input("mode", default=True, label_on="inside", label_off="outside"),
                io.Int.Input("min_value", default=0, min=0, max=sys.maxsize, step=1),
                io.Int.Input("max_value", default=67108864, min=0, max=sys.maxsize, step=1),
            ],
            outputs=[
                io.Custom("SEGS").Output(display_name="filtered_SEGS"),
                io.Custom("SEGS").Output(display_name="remained_SEGS"),
            ],
        )

    @classmethod
    def execute(cls, segs, target, mode, min_value, max_value):
        new_segs = []
        remained_segs = []

        for seg in segs[1]:
            x1 = seg.crop_region[0]
            y1 = seg.crop_region[1]
            x2 = seg.crop_region[2]
            y2 = seg.crop_region[3]

            if target == "area(=w*h)":
                value = (y2 - y1) * (x2 - x1)
            elif target == "length_percent":
                h = y2 - y1
                w = x2 - x1
                value = max(h/w, w/h)*100
            elif target == "width":
                value = x2 - x1
            elif target == "height":
                value = y2 - y1
            elif target == "x1":
                value = x1
            elif target == "x2":
                value = x2
            elif target == "y1":
                value = y1
            elif target == "y2":
                value = y2
            elif target == "confidence(0-100)":
                value = seg.confidence*100
            else:
                raise Exception(f"[Impact Pack] SEGSRangeFilter - Unexpected target '{target}'")

            if mode and min_value <= value <= max_value:
                logging.info(f"[in] value={value} / {mode}, {min_value}, {max_value}")
                new_segs.append(seg)
            elif not mode and (value < min_value or value > max_value):
                logging.info(f"[out] value={value} / {mode}, {min_value}, {max_value}")
                new_segs.append(seg)
            else:
                remained_segs.append(seg)
                logging.info(f"[filter] value={value} / {mode}, {min_value}, {max_value}")

        return io.NodeOutput((segs[0], new_segs), (segs[0], remained_segs))


class SEGSIntersectionFilter(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSIntersectionFilter",
            display_name="SEGS Filter (intersection)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs1"),
                io.Custom("SEGS").Input("segs2"),
                io.Float.Input("ioa_threshold", default=0.5, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[io.Custom("SEGS").Output(display_name="filtered_SEGS")],
        )

    @staticmethod
    def compute_ioa(mask1, mask2):
        """Compute Intersection over Area (IoA) between two boxes."""
        inter_mask = utils.bitwise_and_masks(mask1, mask2)

        inter_area = (inter_mask > 0).sum()
        area1 = (mask1 > 0).sum()

        return inter_area / area1 if area1 > 0 else 0

    @classmethod
    def execute(cls, segs1, segs2, ioa_threshold):
        """Remove segments from segs1 if their IoA with any segment in segs2 exceeds the threshold."""
        keep = []

        for idx1, seg1 in enumerate(segs1[1]):
            keep_segment = True
            mask1 = core.segs_to_combined_mask((segs1[0], [seg1]))

            for seg2 in segs2[1]:
                mask2 = core.segs_to_combined_mask((segs2[0], [seg2]))
                ioa = SEGSIntersectionFilter.compute_ioa(mask1, mask2)

                if ioa > ioa_threshold:
                    keep_segment = False
                    break

            if keep_segment:
                keep.append(segs1[1][idx1])

        return io.NodeOutput((segs1[0], keep))


class SEGSNMSFilter(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSNMSFilter",
            display_name="SEGS Filter (non max suppression)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.Float.Input("iou_threshold", default=0.5, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[io.Custom("SEGS").Output(display_name="filtered_SEGS")],
        )

    @staticmethod
    def compute_iou(mask1, mask2):
        """Compute IoU between two bounding boxes (x1, y1, x2, y2)."""
        inter_mask = utils.bitwise_and_masks(mask1, mask2)
        union_mask = utils.add_masks(mask1, mask2)

        inter_area = (inter_mask > 0).sum()
        union_area = (union_mask > 0).sum()

        return inter_area / union_area if union_area > 0 else 0

    @classmethod
    def execute(cls, segs, iou_threshold):
        """Perform NMS to filter overlapping segments."""
        confidences = np.ndarray.flatten(np.array([seg.confidence for seg in segs[1]]))

        sorted_indices = np.argsort(confidences)[::-1].tolist()
        keep = []

        while len(sorted_indices) > 0:
            idx = sorted_indices[0]
            mask1 = core.segs_to_combined_mask((segs[0], [segs[1][idx]]))
            keep.append(idx)
            sorted_indices = sorted_indices[1:]

            filtered_indices = []
            for i in sorted_indices:
                mask2 = core.segs_to_combined_mask((segs[0], [segs[1][i]]))
                iou = SEGSNMSFilter.compute_iou(mask1, mask2)
                if iou < iou_threshold:
                    filtered_indices.append(i)

            sorted_indices = np.array(filtered_indices)

        filtered_segs = [segs[1][i] for i in keep]
        return io.NodeOutput((segs[0], filtered_segs))


class SEGSToImageList:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "segs": ("SEGS", ),
                     },
                "optional": {
                     "fallback_image_opt": ("IMAGE", ),
                    }
                }

    RETURN_TYPES = ("IMAGE",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    def doit(self, segs, fallback_image_opt=None):
        results = list()

        if fallback_image_opt is not None:
            segs = core.segs_scale_match(segs, fallback_image_opt.shape)

        for seg in segs[1]:
            if seg.cropped_image is not None:
                cropped_image = utils.to_tensor(seg.cropped_image)
            elif fallback_image_opt is not None:
                cropped_image = utils.to_tensor(utils.crop_image(fallback_image_opt, seg.crop_region))
            else:
                cropped_image = utils.empty_pil_tensor()

            results.append(cropped_image)

        if len(results) == 0:
            results.append(utils.empty_pil_tensor())

        return (results,)


class SEGSToMaskList:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "segs": ("SEGS", ),
                     },
                }

    RETURN_TYPES = ("MASK",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    def doit(self, segs):
        masks = core.segs_to_masklist(segs)
        if len(masks) == 0:
            empty_mask = torch.zeros(segs[0], dtype=torch.float32, device="cpu")
            masks = [empty_mask]
        masks = [utils.make_3d_mask(mask) for mask in masks]
        return (masks,)


class SEGSToMaskBatch(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSToMaskBatch",
            display_name="SEGS to Mask Batch",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Mask.Output()],
        )

    @classmethod
    def execute(cls, segs):
        masks = core.segs_to_masklist(segs)
        masks = [utils.make_3d_mask(mask) for mask in masks]
        mask_batch = torch.concat(masks)
        return io.NodeOutput(mask_batch)


class SEGSToBoundingBoxes(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSToBoundingBoxes",
            display_name="SEGS to Bounding Boxes",
            category="ImpactPack/Util",
            description="Gives the box of each SEG as the bounding boxes that ComfyUI's own nodes take, such as SAM3 Detect.\n"
                        "When the SEGS hold a mask for each frame of a video, each frame gets the box of where its mask lies.",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Custom("BOUNDING_BOX").Output(display_name="bboxes", tooltip="A list of boxes for each frame. Each box has x, y, width, height, label and score.")],
        )

    @classmethod
    def execute(cls, segs):
        return io.NodeOutput(core.segs_to_bounding_boxes(segs))


class BoundingBoxesToSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactBoundingBoxesToSEGS",
            display_name="Bounding Boxes to SEGS",
            category="ImpactPack/Util",
            description="Makes SEGS from the bounding boxes that ComfyUI's own nodes give, such as SAM3 Detect.\n"
                        "Each box becomes a SEG whose mask is the box, as BBOX Detector (SEGS) gives them.",
            inputs=[
                io.Custom("BOUNDING_BOX").Input("bboxes", extra_dict={"forceInput": True},
                                                tooltip="A box, a list of boxes, or a list of boxes for a single frame. The label and the score of a box become the label and the confidence of its SEG."),
                io.Image.Input("image", tooltip="The image the boxes belong to. It gives the SEGS their size, and each SEG the picture of its crop region."),
                io.Float.Input("crop_factor", default=3.0, min=1.0, max=100, step=0.1, tooltip="How much wider than its box the crop region of each SEG is."),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, bboxes, image, crop_factor):
        return io.NodeOutput(core.bounding_boxes_to_segs(bboxes, image, crop_factor))


class SEGSMerge(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSMerge",
            display_name="SEGS Merge",
            category="ImpactPack/Util",
            description="SEGS contains multiple SEGs. SEGS Merge integrates several SEGs into a single merged SEG. The label is changed to `merged` and the confidence becomes the minimum confidence. The applied controlnet and cropped_image are removed.",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, segs):
        crop_left = sys.maxsize
        crop_right = 0
        crop_top = sys.maxsize
        crop_bottom = 0

        bbox_left = sys.maxsize
        bbox_right = 0
        bbox_top = sys.maxsize
        bbox_bottom = 0

        min_confidence = 1.0

        for seg in segs[1]:
            cx1 = seg.crop_region[0]
            cy1 = seg.crop_region[1]
            cx2 = seg.crop_region[2]
            cy2 = seg.crop_region[3]

            bx1 = seg.bbox[0]
            by1 = seg.bbox[1]
            bx2 = seg.bbox[2]
            by2 = seg.bbox[3]

            crop_left = min(crop_left, cx1)
            crop_top = min(crop_top, cy1)
            crop_right = max(crop_right, cx2)
            crop_bottom = max(crop_bottom, cy2)

            bbox_left = min(bbox_left, bx1)
            bbox_top = min(bbox_top, by1)
            bbox_right = max(bbox_right, bx2)
            bbox_bottom = max(bbox_bottom, by2)

            min_confidence = min(min_confidence, seg.confidence)

        combined_mask = core.segs_to_combined_mask(segs)
        cropped_mask = combined_mask[crop_top:crop_bottom, crop_left:crop_right]
        cropped_mask = cropped_mask.unsqueeze(0)

        crop_region = [crop_left, crop_top, crop_right, crop_bottom]
        bbox = [bbox_left, bbox_top, bbox_right, bbox_bottom]

        seg = SEG(None, cropped_mask, min_confidence, crop_region, bbox, 'merged', None)
        return io.NodeOutput((segs[0], [seg]))


class SEGSConcat:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "segs1": ("SEGS", ),
                     },
                }

    RETURN_TYPES = ("SEGS",)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    def doit(self, **kwargs):
        dim = None
        res = None

        for k, v in list(kwargs.items()):
            if v[0] == (0, 0) or len(v[1]) == 0:
                continue

            if dim is None:
                dim = v[0]
                res = v[1]
            else:
                if v[0] == dim:
                    res = res + v[1]
                else:
                    logging.error(f"[Impact Pack] source shape of 'segs1'{dim} and '{k}'{v[0]} are different. '{k}' will be ignored")

        if dim is None:
            empty_segs = ((0, 0), [])
            return (empty_segs, )
        else:
            return ((dim, res), )


class Count_Elts_in_SEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactCount_Elts_in_SEGS",
            display_name="Count Elts in SEGS",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Int.Output()],
        )

    @classmethod
    def execute(cls, segs):
        return io.NodeOutput(len(segs[1]))


class DecomposeSEGS:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "segs": ("SEGS", ),
                     },
                }

    RETURN_TYPES = ("SEGS_HEADER", "SEG_ELT",)
    OUTPUT_IS_LIST = (False, True, )

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    def doit(self, segs):
        return segs


class AssembleSEGS:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "seg_header": ("SEGS_HEADER", ),
                     "seg_elt": ("SEG_ELT", ),
                     },
                }

    INPUT_IS_LIST = True

    RETURN_TYPES = ("SEGS", )

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    def doit(self, seg_header, seg_elt):
        return ((seg_header[0], seg_elt), )


class SEGSHeader(tuple):
    """The header of one SEGS that Decompose (SEGS list) took apart, with the place it had there."""
    origin = None


class DecomposedSEG(SEG):
    """A SEG that knows which SEGS Decompose (SEGS list) took it out of."""
    origin = None

    @classmethod
    def of(cls, origin, seg):
        # A SEG of the definition of another pack has no latent: _make takes no fewer values than the fields.
        elt = cls(*seg)
        elt.origin = origin
        return elt

    @classmethod
    def like(cls, source, seg):
        return cls.of(source.origin, seg) if isinstance(source, cls) else seg

    def _replace(self, **fields):
        return self.of(self.origin, super()._replace(**fields))


class DecomposeSEGSList:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "segs": ("SEGS", ),
                     },
                "hidden": {"unique_id": "UNIQUE_ID"},
                }

    INPUT_IS_LIST = True

    RETURN_TYPES = ("SEGS_HEADER", "SEG_ELT",)
    OUTPUT_IS_LIST = (True, True, )

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    DESCRIPTION = "Decomposes each SEGS of a list as Decompose (SEGS) does, and notes on every header and element which SEGS it is of, so that Assemble (SEGS list) can put the list together again."

    def doit(self, segs, unique_id):
        headers = []
        elts = []
        for index, (header, items) in enumerate(segs):
            # This node and the place in its list. Not the objects: a cache may run this node again while
            # elements of the run before are still handed on by the nodes after it.
            origin = (unique_id[0], index)
            header = SEGSHeader(header)
            header.origin = origin
            headers.append(header)
            elts += [DecomposedSEG.of(origin, seg) for seg in items]
        return headers, elts


class AssembleSEGSList:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "seg_header": ("SEGS_HEADER", ),
                     "seg_elt": ("SEG_ELT", ),
                     },
                }

    INPUT_IS_LIST = True

    RETURN_TYPES = ("SEGS", )
    OUTPUT_IS_LIST = (True, )

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    DESCRIPTION = "Reassembles what Decompose (SEGS list) took apart into one SEGS per header: a list of SEGS stays a list, and each element returns to the SEGS it came from."

    def doit(self, seg_header, seg_elt):
        places = [getattr(header, "origin", None) for header in seg_header]
        origins = [getattr(elt, "origin", None) for elt in seg_elt]
        if any(origin is None or origin not in places for origin in origins):
            logging.warning("[Impact Pack] Assemble (SEGS list): an element is of none of the given headers, so all elements go into one SEGS. Take the headers and the elements from Decompose (SEGS list).")
            return ([(seg_header[0], seg_elt)], )
        return ([(header, [elt for elt, origin in zip(seg_elt, origins) if origin == place])
                 for header, place in zip(seg_header, places)], )


class From_SEG_ELT(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactFrom_SEG_ELT",
            display_name="From SEG_ELT",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEG_ELT").Input("seg_elt"),
            ],
            outputs=[
                io.Custom("SEG_ELT").Output(display_name="seg_elt"),
                io.Image.Output(display_name="cropped_image"),
                io.Mask.Output(display_name="cropped_mask"),
                io.Custom("SEG_ELT_crop_region").Output(display_name="crop_region"),
                io.Custom("SEG_ELT_bbox").Output(display_name="bbox"),
                io.Custom("SEG_ELT_control_net_wrapper").Output(display_name="control_net_wrapper"),
                io.Float.Output(display_name="confidence"),
                io.String.Output(display_name="label"),
                io.Latent.Output(display_name="latent"),
            ],
        )

    @classmethod
    def execute(cls, seg_elt):
        cropped_image = utils.to_tensor(seg_elt.cropped_image) if seg_elt.cropped_image is not None else None
        return io.NodeOutput(seg_elt, cropped_image, utils.to_tensor(seg_elt.cropped_mask), seg_elt.crop_region, seg_elt.bbox, seg_elt.control_net_wrapper, seg_elt.confidence, seg_elt.label,
                             core.latent_to_sample(seg_elt))


class From_SEG_ELT_bbox(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactFrom_SEG_ELT_bbox",
            display_name="From SEG_ELT bbox",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEG_ELT_bbox").Input("bbox"),
            ],
            outputs=[
                io.Int.Output(display_name="left"),
                io.Int.Output(display_name="top"),
                io.Int.Output(display_name="right"),
                io.Int.Output(display_name="bottom"),
            ],
        )

    @classmethod
    def execute(cls, bbox):
        return io.NodeOutput(*cls.doit(bbox))

    @classmethod
    def doit(cls, bbox):
        return [int(c) for c in bbox]


class From_SEG_ELT_crop_region(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactFrom_SEG_ELT_crop_region",
            display_name="From SEG_ELT crop_region",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEG_ELT_crop_region").Input("crop_region"),
            ],
            outputs=[
                io.Int.Output(display_name="left"),
                io.Int.Output(display_name="top"),
                io.Int.Output(display_name="right"),
                io.Int.Output(display_name="bottom"),
            ],
        )

    @classmethod
    def execute(cls, crop_region):
        return io.NodeOutput(*crop_region)

    @classmethod
    def doit(cls, crop_region):
        return crop_region


class Edit_SEG_ELT:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "seg_elt": ("SEG_ELT", ),
                     },
                "optional": {
                     "cropped_image_opt": ("IMAGE", ),
                     "cropped_mask_opt": ("MASK", ),
                     "crop_region_opt": ("SEG_ELT_crop_region", ),
                     "bbox_opt": ("SEG_ELT_bbox", ),
                     "control_net_wrapper_opt": ("SEG_ELT_control_net_wrapper", ),
                     "confidence_opt": ("FLOAT", {"min": 0, "max": 1.0, "step": 0.1, "forceInput": True}),
                     "label_opt": ("STRING", {"multiline": False, "forceInput": True}),
                     "latent_opt": ("LATENT", ),
                    }
                }

    RETURN_TYPES = ("SEG_ELT", )

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    def doit(self, seg_elt, cropped_image_opt=None, cropped_mask_opt=None, confidence_opt=None, crop_region_opt=None,
             bbox_opt=None, label_opt=None, control_net_wrapper_opt=None, latent_opt=None):

        cropped_image = seg_elt.cropped_image if cropped_image_opt is None else cropped_image_opt
        cropped_mask = seg_elt.cropped_mask if cropped_mask_opt is None else cropped_mask_opt
        confidence = seg_elt.confidence if confidence_opt is None else confidence_opt
        crop_region = seg_elt.crop_region if crop_region_opt is None else crop_region_opt
        bbox = seg_elt.bbox if bbox_opt is None else bbox_opt
        label = seg_elt.label if label_opt is None else label_opt
        control_net_wrapper = seg_elt.control_net_wrapper if control_net_wrapper_opt is None else control_net_wrapper_opt
        another_picture = cropped_image_opt is not None and not (seg_elt.cropped_image is not None and np.array_equal(utils.to_numpy(cropped_image_opt), utils.to_numpy(seg_elt.cropped_image)))
        another_crop_region = crop_region_opt is not None and list(crop_region_opt) != list(seg_elt.crop_region)
        if latent_opt is not None:
            latent = core.with_the_noise_mask_of(latent_opt, core.latent_of(seg_elt))
        elif another_picture or another_crop_region:
            latent = None
        else:
            latent = core.latent_of(seg_elt)

        cropped_image = utils.to_numpy(cropped_image) if cropped_image is not None else None

        if isinstance(cropped_mask, torch.Tensor):
            if len(cropped_mask.shape) == 3:
                cropped_mask = cropped_mask.squeeze(0)

            cropped_mask = cropped_mask.numpy()

        seg = SEG(cropped_image, cropped_mask, confidence, crop_region, bbox, label, control_net_wrapper, latent)
        if cropped_mask_opt is not None:
            seg = core.with_mask(seg, cropped_mask)

        return (DecomposedSEG.like(seg_elt, seg),)


class DilateMask(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactDilateMask",
            display_name="Dilate Mask",
            category="ImpactPack/Util",
            inputs=[
                io.Mask.Input("mask"),
                io.Int.Input("dilation", default=10, min=-512, max=512, step=1),
            ],
            outputs=[io.Mask.Output()],
        )

    @classmethod
    def execute(cls, mask, dilation):
        masks = [torch.from_numpy(utils.dilate_mask(m.numpy(), dilation)) for m in utils.make_3d_mask(mask)]
        return io.NodeOutput(torch.stack(masks))


class GaussianBlurMask(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactGaussianBlurMask",
            display_name="Gaussian Blur Mask",
            category="ImpactPack/Util",
            inputs=[
                io.Mask.Input("mask"),
                io.Int.Input("kernel_size", default=10, min=0, max=100, step=1),
                io.Float.Input("sigma", default=10.0, min=0.1, max=100.0, step=0.1),
            ],
            outputs=[io.Mask.Output()],
        )

    @classmethod
    def execute(cls, mask, kernel_size, sigma):
        mask = utils.make_3d_mask(mask)
        mask = torch.unsqueeze(mask, dim=-1)
        mask = utils.tensor_gaussian_blur_mask(mask, kernel_size, sigma)
        mask = torch.squeeze(mask, dim=-1)
        return io.NodeOutput(mask)


def dilate_seg_mask(mask, dilation):
    if mask.ndim == 3:
        return torch.from_numpy(np.stack([utils.dilate_mask(np.asarray(m), dilation) for m in mask]))
    return utils.dilate_mask(mask, dilation)


class DilateMaskInSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactDilateMaskInSEGS",
            display_name="Dilate Mask (SEGS)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.Int.Input("dilation", default=10, min=-512, max=512, step=1),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, segs, dilation):
        new_segs = []
        for seg in segs[1]:
            seg = core.with_mask(seg, dilate_seg_mask(seg.cropped_mask, dilation))
            new_segs.append(seg)

        return io.NodeOutput((segs[0], new_segs))


class GaussianBlurMaskInSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactGaussianBlurMaskInSEGS",
            display_name="Gaussian Blur Mask (SEGS)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.Int.Input("kernel_size", default=10, min=0, max=100, step=1),
                io.Float.Input("sigma", default=10.0, min=0.1, max=100.0, step=0.1),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, segs, kernel_size, sigma):
        new_segs = []
        for seg in segs[1]:
            mask = utils.tensor_gaussian_blur_mask(seg.cropped_mask, kernel_size, sigma)
            seg = core.with_mask(seg, torch.squeeze(mask, dim=-1).squeeze(0).numpy())
            new_segs.append(seg)

        return io.NodeOutput((segs[0], new_segs))


class Dilate_SEG_ELT(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactDilate_Mask_SEG_ELT",
            display_name="Dilate Mask (SEG_ELT)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEG_ELT").Input("seg_elt"),
                io.Int.Input("dilation", default=10, min=-512, max=512, step=1),
            ],
            outputs=[io.Custom("SEG_ELT").Output()],
        )

    @classmethod
    def execute(cls, seg_elt, dilation):
        return io.NodeOutput(DecomposedSEG.like(seg_elt, core.with_mask(seg_elt, dilate_seg_mask(seg_elt.cropped_mask, dilation))))


class SEG_ELT_BBOX_ScaleBy(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactScaleBy_BBOX_SEG_ELT",
            display_name="ScaleBy BBOX (SEG_ELT)",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEG_ELT").Input("seg"),
                io.Float.Input("scale_by", default=1.0, min=0.01, max=8.0, step=0.01),
            ],
            outputs=[io.Custom("SEG_ELT").Output()],
        )

    @staticmethod
    def fill_zero_outside_bbox(mask, crop_region, bbox):
        cx1, cy1, _, _ = crop_region
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = x1-cx1, y1-cy1, x2-cx1, y2-cy1
        h, w = mask.shape[-2:]

        x1 = int(min(w, max(0, x1)))
        x2 = int(min(w, max(0, x2)))
        y1 = int(min(h, max(0, y1)))
        y2 = int(min(h, max(0, y2)))

        mask_cropped = mask.clone() if isinstance(mask, torch.Tensor) else mask.copy()
        mask_cropped[..., :, :x1] = 0
        mask_cropped[..., :, x2:] = 0
        mask_cropped[..., :y1, :] = 0
        mask_cropped[..., y2:, :] = 0
        return mask_cropped

    @classmethod
    def execute(cls, seg, scale_by):
        x1, y1, x2, y2 = seg.bbox
        w = x2-x1
        h = y2-y1

        dw = int((w * scale_by - w)/2)
        dh = int((h * scale_by - h)/2)

        bbox = (x1-dw, y1-dh, x2+dw, y2+dh)

        cropped_mask = SEG_ELT_BBOX_ScaleBy.fill_zero_outside_bbox(seg.cropped_mask, seg.crop_region, bbox)
        return io.NodeOutput(DecomposedSEG.like(seg, core.with_mask(seg, cropped_mask)._replace(bbox=bbox)))


class EmptySEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="EmptySegs",
            display_name="EmptySegs",
            category="ImpactPack/Util",
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls):
        shape = 0, 0
        return io.NodeOutput((shape, []))


class SegsToCombinedMask(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SegsToCombinedMask",
            display_name="SEGS to MASK (combined)",
            category="ImpactPack/Operation",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Mask.Output()],
        )

    @classmethod
    def execute(cls, segs):
        mask = core.segs_to_combined_mask(segs)
        mask = utils.make_3d_mask(mask)
        return io.NodeOutput(mask)


class MediaPipeFaceMeshToSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MediaPipeFaceMeshToSEGS",
            display_name="MediaPipe FaceMesh to SEGS",
            category="ImpactPack/Operation",
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("crop_factor", default=3.0, min=1.0, max=100, step=0.1),
                io.Boolean.Input("bbox_fill", default=False, label_on="enabled", label_off="disabled"),
                io.Int.Input("crop_min_size", min=10, max=MAX_RESOLUTION, step=1, default=50),
                io.Int.Input("drop_size", min=1, max=MAX_RESOLUTION, step=1, default=1),
                io.Int.Input("dilation", default=0, min=-512, max=512, step=1),
                io.Boolean.Input("face", default=True, label_on="Enabled", label_off="Disabled"),
                io.Boolean.Input("mouth", default=False, label_on="Enabled", label_off="Disabled"),
                io.Boolean.Input("left_eyebrow", default=False, label_on="Enabled", label_off="Disabled"),
                io.Boolean.Input("left_eye", default=False, label_on="Enabled", label_off="Disabled"),
                io.Boolean.Input("left_pupil", default=False, label_on="Enabled", label_off="Disabled"),
                io.Boolean.Input("right_eyebrow", default=False, label_on="Enabled", label_off="Disabled"),
                io.Boolean.Input("right_eye", default=False, label_on="Enabled", label_off="Disabled"),
                io.Boolean.Input("right_pupil", default=False, label_on="Enabled", label_off="Disabled"),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, image, crop_factor, bbox_fill, crop_min_size, drop_size, dilation, face, mouth, left_eyebrow, left_eye, left_pupil, right_eyebrow, right_eye, right_pupil):
        if len(image) > 1:
            warn_on_node("MediaPipeFaceMeshToSEGS", f"used the first of {len(image)} images: put Image Batch to Image List before this node")
            image = image[:1]

        result = core.mediapipe_facemesh_to_segs(image, crop_factor, bbox_fill, crop_min_size, drop_size, dilation, face, mouth, left_eyebrow, left_eye, left_pupil, right_eyebrow, right_eye, right_pupil)
        return io.NodeOutput(result)


class MaskToSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MaskToSEGS",
            display_name="MASK to SEGS",
            category="ImpactPack/Operation",
            inputs=[
                io.Mask.Input("mask"),
                io.Boolean.Input("combined", default=False, label_on="True", label_off="False"),
                io.Float.Input("crop_factor", default=3.0, min=1.0, max=100, step=0.1),
                io.Boolean.Input("bbox_fill", default=False, label_on="enabled", label_off="disabled"),
                io.Int.Input("drop_size", min=1, max=MAX_RESOLUTION, step=1, default=10),
                io.Boolean.Input("contour_fill", default=False, label_on="enabled", label_off="disabled"),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, mask, combined, crop_factor, bbox_fill, drop_size, contour_fill=False):
        mask = utils.make_2d_mask(mask)
        result = core.mask_to_segs(mask, combined, crop_factor, bbox_fill, drop_size, is_contour=contour_fill)

        return io.NodeOutput(result)


class MaskToSEGS_for_AnimateDiff(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MaskToSEGS_for_AnimateDiff",
            display_name="MASK to SEGS for Video",
            category="ImpactPack/Operation",
            inputs=[
                io.Mask.Input("mask"),
                io.Boolean.Input("combined", default=False, label_on="True", label_off="False"),
                io.Float.Input("crop_factor", default=3.0, min=1.0, max=100, step=0.1),
                io.Boolean.Input("bbox_fill", default=False, label_on="enabled", label_off="disabled"),
                io.Int.Input("drop_size", min=1, max=MAX_RESOLUTION, step=1, default=10),
                io.Boolean.Input("contour_fill", default=False, label_on="enabled", label_off="disabled"),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, mask, combined, crop_factor, bbox_fill, drop_size, contour_fill=False):
        if (len(mask.shape) == 4 and mask.shape[1] > 1) or (len(mask.shape) == 3 and mask.shape[0] > 1):
            mask = utils.make_3d_mask(mask)
            if contour_fill:
                logging.info("[Impact Pack] MaskToSEGS_for_AnimateDiff: 'contour_fill' is ignored because batch mask 'contour_fill' is not supported.")
            result = core.batch_mask_to_segs(mask, combined, crop_factor, bbox_fill, drop_size)
            return io.NodeOutput(result)

        mask = utils.make_2d_mask(mask)
        segs = core.mask_to_segs(mask, combined, crop_factor, bbox_fill, drop_size, is_contour=contour_fill)
        all_masks = SEGSToMaskList().doit(segs)[0]

        result_mask = (all_masks[0] * 255).to(torch.uint8)
        for mask in all_masks[1:]:
            result_mask |= (mask * 255).to(torch.uint8)

        result_mask = (result_mask/255.0).to(torch.float32)
        result_mask = utils.to_binary_mask(result_mask, 0.1)[0]

        return io.NodeOutput(*MaskToSEGS.doit(result_mask, combined, crop_factor, False, drop_size, contour_fill))


class IPAdapterApplySEGS:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "segs": ("SEGS",),
                    "ipadapter_pipe": ("IPADAPTER_PIPE",),
                    "weight": ("FLOAT", {"default": 0.7, "min": -1, "max": 3, "step": 0.05}),
                    "noise": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "weight_type": (["original", "linear", "channel penalty"], {"default": 'channel penalty'}),
                    "start_at": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                    "end_at": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.001}),
                    "unfold_batch": ("BOOLEAN", {"default": False}),
                    "faceid_v2": ("BOOLEAN", {"default": False}),
                    "weight_v2": ("FLOAT", {"default": 1.0, "min": -1, "max": 3, "step": 0.05}),
                    "context_crop_factor": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 100, "step": 0.1}),
                    "reference_image": ("IMAGE",),
                    },
                "optional": {
                    "combine_embeds": (["concat", "add", "subtract", "average", "norm average"],),
                    "neg_image": ("IMAGE",),
                    },
                }

    RETURN_TYPES = ("SEGS",)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    @staticmethod
    def doit(segs, ipadapter_pipe, weight, noise, weight_type, start_at, end_at, unfold_batch, faceid_v2, weight_v2, context_crop_factor, reference_image, combine_embeds="concat", neg_image=None):

        if len(ipadapter_pipe) == 4:
            logging.info("[Impact Pack] IPAdapterApplySEGS: Installed Inspire Pack is outdated.")
            raise Exception("Inspire Pack is outdated.")

        new_segs = []

        h, w = segs[0]

        if reference_image.shape[2] != w or reference_image.shape[1] != h:
            reference_image = utils.tensor_resize(reference_image, w, h)

        for seg in segs[1]:
            context_crop_region = utils.make_crop_region(w, h, seg.crop_region, context_crop_factor)
            cropped_image = utils.crop_image(reference_image, context_crop_region)

            control_net_wrapper = core.IPAdapterWrapper(ipadapter_pipe, weight, noise, weight_type, start_at, end_at, unfold_batch, weight_v2, cropped_image, neg_image=neg_image, prev_control_net=seg.control_net_wrapper, combine_embeds=combine_embeds)
            new_seg = SEG(seg.cropped_image, seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, control_net_wrapper, core.latent_of(seg))
            new_segs.append(new_seg)

        return ((segs[0], new_segs), )


class ControlNetApplySEGS:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "segs": ("SEGS",),
                    "control_net": ("CONTROL_NET",),
                    "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                    },
                "optional": {
                    "segs_preprocessor": ("SEGS_PREPROCESSOR",),
                    "control_image": ("IMAGE",)
                    }
                }

    RETURN_TYPES = ("SEGS",)
    FUNCTION = "doit"

    DEPRECATED = True

    CATEGORY = "ImpactPack/Util"

    @staticmethod
    def doit(segs, control_net, strength, segs_preprocessor=None, control_image=None):
        new_segs = []

        for seg in segs[1]:
            control_net_wrapper = core.ControlNetWrapper(control_net, strength, segs_preprocessor, seg.control_net_wrapper,
                                                         original_size=segs[0], crop_region=seg.crop_region, control_image=control_image)
            new_seg = SEG(seg.cropped_image, seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, control_net_wrapper, core.latent_of(seg))
            new_segs.append(new_seg)

        return ((segs[0], new_segs), )


class ControlNetApplyAdvancedSEGS:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "segs": ("SEGS",),
                    "control_net": ("CONTROL_NET",),
                    "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                    "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                    "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001})
                    },
                "optional": {
                    "segs_preprocessor": ("SEGS_PREPROCESSOR",),
                    "control_image": ("IMAGE",),
                    "vae": ("VAE",),
                    "attn_mask": ("MASK", {"tooltip": "A mask of the whole picture. The ControlNet acts only where it is set. Without it the ControlNet acts on the whole crop of each SEG."}),
                    }
                }

    RETURN_TYPES = ("SEGS",)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    @staticmethod
    def doit(segs, control_net, strength, start_percent, end_percent, segs_preprocessor=None, control_image=None, vae=None, attn_mask=None):
        new_segs = []

        for seg in segs[1]:
            control_net_wrapper = core.ControlNetAdvancedWrapper(control_net, strength, start_percent, end_percent, segs_preprocessor,
                                                                 seg.control_net_wrapper, original_size=segs[0], crop_region=seg.crop_region,
                                                                 control_image=control_image, vae=vae, attn_mask=attn_mask)
            new_seg = SEG(seg.cropped_image, seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, control_net_wrapper, core.latent_of(seg))
            new_segs.append(new_seg)

        return ((segs[0], new_segs), )


class ControlNetClearSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactControlNetClearSEGS",
            display_name="ImpactControlNetClearSEGS",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, segs):
        new_segs = []

        for seg in segs[1]:
            new_seg = SEG(seg.cropped_image, seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, None, core.latent_of(seg))
            new_segs.append(new_seg)

        return io.NodeOutput((segs[0], new_segs))


class SEGSSwitch:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "select": ("INT", {"default": 1, "min": 1, "max": 99999, "step": 1}),
                    "segs1": ("SEGS",),
                    },
                }

    RETURN_TYPES = ("SEGS", )

    OUTPUT_NODE = True

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    def doit(self, *args, **kwargs):
        input_name = f"segs{int(kwargs['select'])}"

        if input_name in kwargs:
            return (kwargs[input_name],)
        else:
            logging.info("SEGSSwitch: invalid select index ('segs1' is selected)")
            return (kwargs['segs1'],)


class SEGSPicker:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "picks": ("STRING", {"multiline": True, "dynamicPrompts": False, "pysssss.autocomplete": False}),
                    "segs": ("SEGS",),
                    },
                "optional": {
                     "fallback_image_opt": ("IMAGE", ),
                    },
                "hidden": {"unique_id": "UNIQUE_ID"},
                }

    RETURN_TYPES = ("SEGS", )

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"

    DESCRIPTION = "This node provides a function to select only the chosen SEGS from the input SEGS."

    @staticmethod
    def doit(picks, segs, fallback_image_opt=None, unique_id=None):
        if fallback_image_opt is not None:
            segs = core.segs_scale_match(segs, fallback_image_opt.shape)

        cands = []
        for seg in segs[1]:
            if seg.cropped_image is not None:
                cropped_image = seg.cropped_image
            elif fallback_image_opt is not None:
                cropped_image = utils.crop_image(fallback_image_opt, seg.crop_region)
            else:
                cropped_image = utils.empty_pil_tensor()

            mask_array = utils.to_numpy(utils.mask_of_size(seg.cropped_mask, *cropped_image.shape[1:3])).reshape(-1, *cropped_image.shape[1:3]).copy()
            mask_array[mask_array < 0.3] = 0.3
            mask_array = mask_array[..., None]
            cropped_image = cropped_image * mask_array

            cands.append(cropped_image)

        impact.impact_server.segs_picker_map[unique_id] = cands

        pick_ids = set()

        for pick in picks.split(","):
            try:
                pick_ids.add(int(pick)-1)
            except Exception:
                pass

        new_segs = []
        for i in pick_ids:
            if 0 <= i < len(segs[1]):
                new_segs.append(segs[1][i])

        return ((segs[0], new_segs),)


class DefaultImageForSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SetDefaultImageForSEGS",
            display_name="Set Default Image for SEGS",
            category="ImpactPack/Util",
            description="If the SEGS have not passed through the detailer, they contain only detection area information without an image. This node sets a default image for the SEGS.",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.Image.Input("image"),
                io.Boolean.Input("override", default=True),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, segs, image, override):
        results = []

        segs = core.segs_scale_match(segs, image.shape)

        if len(segs[1]) > 0:
            if segs[1][0].cropped_image is not None:
                batch_count = len(segs[1][0].cropped_image)
            else:
                batch_count = len(image)

            for seg in segs[1]:
                if seg.cropped_image is not None and not override:
                    results.append(seg)
                    continue

                cropped_image = None
                for i in range(0, batch_count):
                    ref_image = image[i].unsqueeze(0)
                    cropped_image2 = utils.crop_image(ref_image, seg.crop_region)

                    if cropped_image is None:
                        cropped_image = cropped_image2
                    else:
                        cropped_image = torch.cat((cropped_image, cropped_image2), dim=0)

                new_seg = SEG(cropped_image, seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, seg.control_net_wrapper)
                results.append(new_seg)

            return io.NodeOutput((segs[0], results))
        else:
            return io.NodeOutput(segs)


class RemoveImageFromSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RemoveImageFromSEGS",
            display_name="Remove Image from SEGS",
            category="ImpactPack/Util",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, segs):
        results = []

        if len(segs[1]) > 0:
            for seg in segs[1]:
                new_seg = SEG(None, seg.cropped_mask, seg.confidence, seg.crop_region, seg.bbox, seg.label, seg.control_net_wrapper)
                results.append(new_seg)

            return io.NodeOutput((segs[0], results))
        else:
            return io.NodeOutput(segs)


class SEGSApplyCropRegionHook(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactSEGSApplyCropRegionHook",
            display_name="Apply Crop Region Hook (SEGS)",
            category="ImpactPack/Util",
            description="Gives each SEG the crop region that the detailer hook makes of it, as a detector with that hook does.\n"
                        "Use it on SEGS from nodes that take no detailer hook, such as Make Tile SEGS or MASK to SEGS.\n"
                        "A control image that Control Net Apply (SEGS) gave a SEG before is cut out again for the new crop region.",
            inputs=[
                io.Custom("SEGS").Input("segs"),
                io.Custom("DETAILER_HOOK").Input("detailer_hook", tooltip="A hook that changes crop regions, such as CropRegionMultipleDetailerHookProvider. Its other effects are not applied here."),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, segs, detailer_hook):
        h, w = segs[0]
        return io.NodeOutput((segs[0], [recropped_without_picture(seg, detailer_hook.post_crop_region(w, h, seg.bbox, seg.crop_region), (h, w)) for seg in segs[1]]))


class MakeTileSEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactMakeTileSEGS",
            display_name="Make Tile SEGS",
            category="ImpactPack/Util",
            inputs=[
                io.Image.Input("images"),
                io.Int.Input("bbox_size", default=512, min=64, max=4096, step=8),
                io.Float.Input("crop_factor", default=3.0, min=1.0, max=10, step=0.01),
                io.Int.Input("min_overlap", default=5, min=0, max=512, step=1),
                io.Int.Input("filter_segs_dilation", default=20, min=-255, max=255, step=1),
                io.Float.Input("mask_irregularity", default=0, min=0, max=1.0, step=0.01),
                io.Combo.Input("irregular_mask_mode", options=["Reuse fast", "Reuse quality", "All random fast", "All random quality"]),
                io.Custom("SEGS").Input("filter_in_segs_opt", optional=True),
                io.Custom("SEGS").Input("filter_out_segs_opt", optional=True),
            ],
            outputs=[io.Custom("SEGS").Output()],
        )

    @classmethod
    def execute(cls, images, bbox_size, crop_factor, min_overlap, filter_segs_dilation, mask_irregularity=0, irregular_mask_mode="Reuse fast", filter_in_segs_opt=None, filter_out_segs_opt=None):
        if bbox_size <= 2*min_overlap:
            new_min_overlap = bbox_size / 2
            logging.info(f"[MakeTileSEGS] min_overlap should be greater than bbox_size. (value changed: {min_overlap} => {new_min_overlap})")
            min_overlap = new_min_overlap

        _, ih, iw, _ = images.size()

        mask_cache = None
        mask_quality = 512
        if mask_irregularity > 0:
            if irregular_mask_mode == "Reuse fast":
                mask_quality = 128
                mask_cache = np.zeros((128, 128)).astype(np.float32)
                core.random_mask(mask_cache, (0, 0, 128, 128), factor=mask_irregularity, size=mask_quality)
            elif irregular_mask_mode == "Reuse quality":
                mask_quality = 512
                mask_cache = np.zeros((512, 512)).astype(np.float32)
                core.random_mask(mask_cache, (0, 0, 512, 512), factor=mask_irregularity, size=mask_quality)
            elif irregular_mask_mode == "All random fast":
                mask_quality = 512

        if mask_irregularity > 0:
            compensate = max(6, int(mask_quality * mask_irregularity / 4))
            min_overlap += compensate
            bbox_size += compensate*2

        if filter_out_segs_opt is not None:
            exclusion_mask = core.segs_to_combined_mask(filter_out_segs_opt)
            exclusion_mask = utils.make_3d_mask(exclusion_mask)
            exclusion_mask = utils.resize_mask(exclusion_mask, (ih, iw))
            exclusion_mask = utils.dilate_mask(exclusion_mask.cpu().numpy(), filter_segs_dilation)
        else:
            exclusion_mask = None

        if filter_in_segs_opt is not None:
            and_mask = core.segs_to_combined_mask(filter_in_segs_opt)
            and_mask = utils.make_3d_mask(and_mask)
            and_mask = utils.resize_mask(and_mask, (ih, iw))
            and_mask = utils.dilate_mask(and_mask.cpu().numpy(), filter_segs_dilation)

            a, b = core.mask_to_segs(and_mask, True, 1.0, False, 0)
            if len(b) == 0:
                return io.NodeOutput((a, b))

            start_x, start_y, c, d = b[0].crop_region
            w = c - start_x
            h = d - start_y
        else:
            start_x = 0
            start_y = 0
            h, w = ih, iw
            and_mask = None

        if bbox_size > h or bbox_size > w:
            new_bbox_size = min(bbox_size, min(w, h))
            logging.info(f"[MaskTileSEGS] bbox_size is greater than resolution (value changed: {bbox_size} => {new_bbox_size}")
            bbox_size = new_bbox_size

        n_horizontal = math.ceil(w / (bbox_size - min_overlap))
        n_vertical = math.ceil(h / (bbox_size - min_overlap))

        w_overlap_sum = (bbox_size * n_horizontal) - w
        if w_overlap_sum < 0:
            n_horizontal += 1
            w_overlap_sum = (bbox_size * n_horizontal) - w

        w_overlap_size = 0 if n_horizontal == 1 else int(w_overlap_sum/(n_horizontal-1))

        h_overlap_sum = (bbox_size * n_vertical) - h
        if h_overlap_sum < 0:
            n_vertical += 1
            h_overlap_sum = (bbox_size * n_vertical) - h

        h_overlap_size = 0 if n_vertical == 1 else int(h_overlap_sum/(n_vertical-1))

        new_segs = []

        if w_overlap_size == bbox_size:
            n_horizontal = 1

        if h_overlap_size == bbox_size:
            n_vertical = 1

        y = start_y
        for j in range(0, n_vertical):
            x = start_x
            for i in range(0, n_horizontal):
                x1 = x
                y1 = y

                if x+bbox_size < iw-1:
                    x2 = x+bbox_size
                else:
                    x2 = iw
                    x1 = iw-bbox_size

                if y+bbox_size < ih-1:
                    y2 = y+bbox_size
                else:
                    y2 = ih
                    y1 = ih-bbox_size

                bbox = x1, y1, x2, y2
                crop_region = utils.make_crop_region(iw, ih, bbox, crop_factor)
                cx1, cy1, cx2, cy2 = crop_region

                mask = np.zeros((cy2 - cy1, cx2 - cx1)).astype(np.float32)

                rel_left = x1 - cx1
                rel_top = y1 - cy1
                rel_right = x2 - cx1
                rel_bot = y2 - cy1

                if mask_irregularity > 0:
                    if mask_cache is not None:
                        core.adaptive_mask_paste(mask, mask_cache, (rel_left, rel_top, rel_right, rel_bot))
                    else:
                        core.random_mask(mask, (rel_left, rel_top, rel_right, rel_bot), factor=mask_irregularity, size=mask_quality, seed=j * n_horizontal + i)

                    if rel_left == 0:
                        pad = int((x2 - x1) / 8)
                        mask[rel_top:rel_bot, :pad] = 1.0

                    if rel_top == 0:
                        pad = int((y2 - y1) / 8)
                        mask[:pad, rel_left:rel_right] = 1.0

                    if rel_right == mask.shape[1]:
                        pad = int((x2 - x1) / 8)
                        mask[rel_top:rel_bot, -pad:] = 1.0

                    if rel_bot == mask.shape[0]:
                        pad = int((y2 - y1) / 8)
                        mask[-pad:, rel_left:rel_right] = 1.0
                else:
                    mask[rel_top:rel_bot, rel_left:rel_right] = 1.0

                mask = torch.tensor(mask)

                if exclusion_mask is not None:
                    exclusion_mask_cropped = exclusion_mask[cy1:cy2, cx1:cx2]
                    mask[exclusion_mask_cropped != 0] = 0.0

                if and_mask is not None:
                    and_mask_cropped = and_mask[cy1:cy2, cx1:cx2]
                    mask[and_mask_cropped == 0] = 0.0

                is_mask_zero = torch.all(mask == 0.0).item()

                if not is_mask_zero:
                    item = SEG(None, mask.numpy(), 1.0, crop_region, bbox, "", None)
                    new_segs.append(item)

                x += bbox_size - w_overlap_size
            y += bbox_size - h_overlap_size

        res = (ih, iw), new_segs
        return io.NodeOutput(res)


class SEGSUpscaler:
    @classmethod
    def INPUT_TYPES(s):
        resampling_methods = ["lanczos", "nearest", "bilinear", "bicubic"]

        return {"required": {
                    "image": ("IMAGE",),
                    "segs": ("SEGS",),
                    "model": ("MODEL",),
                    "clip": ("CLIP",),
                    "vae": ("VAE",),
                    "rescale_factor": ("FLOAT", {"default": 2, "min": 0.01, "max": 100.0, "step": 0.01}),
                    "resampling_method": (resampling_methods,),
                    "supersample": (["true", "false"],),
                    "rounding_modulus": ("INT", {"default": 8, "min": 8, "max": 1024, "step": 8}),
                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                    "scheduler": (core.get_schedulers(),),
                    "positive": ("CONDITIONING",),
                    "negative": ("CONDITIONING",),
                    "denoise": ("FLOAT", {"default": 0.5, "min": 0.0001, "max": 1.0, "step": 0.01}),
                    "feather": ("INT", {"default": 5, "min": 0, "max": 1024, "step": 1}),
                    "inpaint_model": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                    "noise_mask_feather": ("INT", {"default": 20, "min": 0, "max": 1024, "step": 1}),
                    },
                "optional": {
                    "upscale_model_opt": ("UPSCALE_MODEL",),
                    "upscaler_hook_opt": ("UPSCALER_HOOK",),
                    "scheduler_func_opt": ("SCHEDULER_FUNC",),
                    }
                }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Upscale"

    @staticmethod
    def doit(image, segs, model, clip, vae, rescale_factor, resampling_method, supersample, rounding_modulus,
             seed, steps, cfg, sampler_name, scheduler, positive, negative, denoise, feather, inpaint_model, noise_mask_feather,
             upscale_model_opt=None, upscaler_hook_opt=None, scheduler_func_opt=None):

        new_image = segs_upscaler.upscaler(image, upscale_model_opt, rescale_factor, resampling_method, supersample, rounding_modulus)

        segs = core.segs_scale_match(segs, new_image.shape)

        ordered_segs = segs[1]

        for i, seg in enumerate(ordered_segs):
            cropped_image = utils.crop_ndarray4(new_image.numpy(), seg.crop_region)
            cropped_image = utils.to_tensor(cropped_image)
            mask = utils.to_tensor(seg.cropped_mask)
            mask = utils.tensor_gaussian_blur_mask(mask, feather)

            is_mask_all_zeros = (seg.cropped_mask == 0).all().item()
            if is_mask_all_zeros:
                logging.info("SEGSUpscaler: segment skip [empty mask]")
                continue

            cropped_mask = seg.cropped_mask

            seg_seed = seed + i

            cropped_controls = {}
            cropped_positive = core.crop_conditioning(positive, new_image.shape[1:3], seg.crop_region, cropped_controls)
            cropped_negative = core.crop_conditioning(negative, new_image.shape[1:3], seg.crop_region, cropped_controls)

            enhanced_image = segs_upscaler.img2img_segs(cropped_image, model, clip, vae, seg_seed, steps, cfg, sampler_name, scheduler,
                                                        cropped_positive, cropped_negative, denoise,
                                                        noise_mask=cropped_mask, control_net_wrapper=seg.control_net_wrapper,
                                                        inpaint_model=inpaint_model, noise_mask_feather=noise_mask_feather, scheduler_func_opt=scheduler_func_opt)
            if enhanced_image is not None:
                new_image = new_image.cpu()
                enhanced_image = enhanced_image.cpu()
                left = seg.crop_region[0]
                top = seg.crop_region[1]
                utils.tensor_paste(new_image, enhanced_image, (left, top), mask)

                if upscaler_hook_opt is not None:
                    new_image = upscaler_hook_opt.post_paste(new_image)

        enhanced_img = utils.tensor_convert_rgb(new_image)

        return (enhanced_img,)


class SEGSUpscalerPipe:
    @classmethod
    def INPUT_TYPES(s):
        resampling_methods = ["lanczos", "nearest", "bilinear", "bicubic"]

        return {"required": {
                    "image": ("IMAGE",),
                    "segs": ("SEGS",),
                    "basic_pipe": ("BASIC_PIPE",),
                    "rescale_factor": ("FLOAT", {"default": 2, "min": 0.01, "max": 100.0, "step": 0.01}),
                    "resampling_method": (resampling_methods,),
                    "supersample": (["true", "false"],),
                    "rounding_modulus": ("INT", {"default": 8, "min": 8, "max": 1024, "step": 8}),
                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                    "scheduler": (core.get_schedulers(),),
                    "denoise": ("FLOAT", {"default": 0.5, "min": 0.0001, "max": 1.0, "step": 0.01}),
                    "feather": ("INT", {"default": 5, "min": 0, "max": 1024, "step": 1}),
                    "inpaint_model": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                    "noise_mask_feather": ("INT", {"default": 20, "min": 0, "max": 1024, "step": 1}),
                    },
                "optional": {
                    "upscale_model_opt": ("UPSCALE_MODEL",),
                    "upscaler_hook_opt": ("UPSCALER_HOOK",),
                    "scheduler_func_opt": ("SCHEDULER_FUNC",),
                    }
                }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Upscale"

    @staticmethod
    def doit(image, segs, basic_pipe, rescale_factor, resampling_method, supersample, rounding_modulus,
             seed, steps, cfg, sampler_name, scheduler, denoise, feather, inpaint_model, noise_mask_feather,
             upscale_model_opt=None, upscaler_hook_opt=None, scheduler_func_opt=None):

        model, clip, vae, positive, negative = basic_pipe

        return SEGSUpscaler.doit(image, segs, model, clip, vae, rescale_factor, resampling_method, supersample, rounding_modulus,
                                 seed, steps, cfg, sampler_name, scheduler, positive, negative, denoise, feather, inpaint_model, noise_mask_feather,
                                 upscale_model_opt=upscale_model_opt, upscaler_hook_opt=upscaler_hook_opt, scheduler_func_opt=scheduler_func_opt)
