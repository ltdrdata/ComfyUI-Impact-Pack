"""measure2.py <base-url> <server.log> <temp>: which hook the TwoSamplersForMask upscaler calls while it enlarges the latent, without and with an upscale model.
The hook is an Unsampler hook, which acts in post_encode and logs a line each time."""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

BASE, LOG, TEMP = sys.argv[1].rstrip("/"), Path(sys.argv[2]), Path(sys.argv[3])


def prompt(model, hook_at):
    p = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "SD1.5/epicrealism_naturalSinRC1VAE.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "photo of a red apple on a wooden table", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, lowres", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 256, "height": 256, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 3, "steps": 12, "cfg": 6.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0, "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0]}},
        "6": {"class_type": "ToBasicPipe", "inputs": {"model": ["1", 0], "clip": ["1", 1], "vae": ["1", 2], "positive": ["2", 0], "negative": ["3", 0]}},
        "7": {"class_type": "KSamplerProvider", "inputs": {"seed": 3, "steps": 8, "cfg": 6.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 0.4, "basic_pipe": ["6", 0]}},
        "8": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": 256, "height": 128}},
        "9": {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": 256, "height": 256}},
        "10": {"class_type": "MaskComposite", "inputs": {"destination": ["9", 0], "source": ["8", 0], "x": 0, "y": 0, "operation": "add"}},
        "11": {"class_type": "TwoSamplersForMaskUpscalerProvider", "inputs": {"scale_method": "lanczos", "full_sample_schedule": "none", "use_tiled_vae": False, "base_sampler": ["7", 0], "mask_sampler": ["7", 0],
                                                                              "mask": ["10", 0], "vae": ["1", 2], "tile_size": 512}},
        "12": {"class_type": "IterativeLatentUpscale", "inputs": {"samples": ["5", 0], "upscale_factor": 1.5, "steps": 2, "temp_prefix": "", "upscaler": ["11", 0], "step_mode": "simple", "vae_compression": 8}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["1", 2]}},
        "14": {"class_type": "PreviewImage", "inputs": {"images": ["13", 0]}},
    }
    if model:
        p["20"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharp.pth"}}
        p["11"]["inputs"]["upscale_model_opt"] = ["20", 0]
    if hook_at:
        p["21"] = {"class_type": "UnsamplerHookProvider", "inputs": {"model": ["1", 0], "steps": 20, "start_end_at_step": 2, "end_end_at_step": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal",
                                                                    "normalize": "disable", "positive": ["2", 0], "negative": ["3", 0], "schedule_for_iteration": "simple"}}
        p["11"]["inputs"][hook_at] = ["21", 0]
    return p


def post(p):
    request = urllib.request.Request(BASE + "/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"})
    prompt_id = json.load(urllib.request.urlopen(request))["prompt_id"]
    while True:
        history = json.load(urllib.request.urlopen(f"{BASE}/history/{prompt_id}"))
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(1)


for model in (False, True):
    baseline = None
    for hook_at in (None, "pk_hook_base_opt", "pk_hook_mask_opt"):
        start = LOG.stat().st_size
        entry = post(prompt(model, hook_at))
        with LOG.open() as log:
            log.seek(start)
            calls = log.read().count("UnsamplerHook: end_at_step")
        images = [i["filename"] for o in entry["outputs"].values() for i in o.get("images", [])]
        digest = hashlib.md5(Image.open(TEMP / images[0]).tobytes()).hexdigest()[:10] if images else "none"
        baseline = baseline or digest
        print(f"upscale model {'4x-UltraSharp' if model else 'none':<13} | hook at {hook_at or 'nothing':<17} | {entry['status']['status_str']} | the hook acted {calls} times | picture {digest}"
              f"{'' if hook_at is None else (' differs from' if digest != baseline else ' EQUAL to') + ' the run without a hook'}")
