"""measure.py <base-url> <label>: the four hook providers that name ComfyUI Noise, each in a real run, with and without the hook.
Prints the status of each run, the error if any, whether the picture differs from the run without the hook, and the log lines of the pack."""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

BASE, LABEL = sys.argv[1].rstrip("/"), sys.argv[2]
HERE = Path(__file__).resolve().parent
LOG = Path(sys.argv[3])
TEMP = Path(sys.argv[4])
COMMON = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "SD1.5/epicrealism_naturalSinRC1VAE.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "photo of a face, detailed skin", "clip": ["1", 1]}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, lowres", "clip": ["1", 1]}},
}
UNSAMPLER = {"model": ["1", 0], "steps": 20, "start_end_at_step": 2, "end_end_at_step": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "normalize": "disable", "positive": ["2", 0], "negative": ["3", 0]}
INJECT = {"source": "CPU", "seed": 5, "start_strength": 2.0, "end_strength": 1.0}


def upscale(hook):
    p = dict(COMMON)
    p["4"] = {"class_type": "EmptyLatentImage", "inputs": {"width": 256, "height": 256, "batch_size": 1}}
    p["5"] = {"class_type": "KSampler", "inputs": {"seed": 3, "steps": 12, "cfg": 6.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0, "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0]}}
    p["6"] = {"class_type": "PixelKSampleUpscalerProvider", "inputs": {"scale_method": "lanczos", "model": ["1", 0], "vae": ["1", 2], "seed": 3, "steps": 10, "cfg": 6.0, "sampler_name": "euler", "scheduler": "normal",
                                                                       "positive": ["2", 0], "negative": ["3", 0], "denoise": 0.5, "use_tiled_vae": False, "tile_size": 512}}
    if hook:
        p["9"] = hook
        p["6"]["inputs"]["pk_hook_opt"] = ["9", 0]
    p["7"] = {"class_type": "IterativeLatentUpscale", "inputs": {"samples": ["5", 0], "upscale_factor": 1.5, "steps": 2, "temp_prefix": "", "upscaler": ["6", 0], "step_mode": "simple", "vae_compression": 8}}
    p["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}}
    p["10"] = {"class_type": "PreviewImage", "inputs": {"images": ["8", 0]}}
    return p


def detailer(hook):
    p = dict(COMMON)
    p["4"] = {"class_type": "LoadImage", "inputs": {"image": "sam-two-people.png"}}
    p["5"] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": "bbox/face_yolov8m.pt"}}
    p["6"] = {"class_type": "FaceDetailer", "inputs": {"guide_size": 384.0, "guide_size_for": True, "max_size": 768.0, "seed": 3, "steps": 10, "cfg": 6.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 0.5, "feather": 5,
                                                       "noise_mask": True, "force_inpaint": True, "bbox_threshold": 0.5, "bbox_dilation": 10, "bbox_crop_factor": 3.0, "sam_detection_hint": "center-1", "sam_dilation": 0,
                                                       "sam_threshold": 0.93, "sam_bbox_expansion": 0, "sam_mask_hint_threshold": 0.7, "sam_mask_hint_use_negative": "False", "drop_size": 10, "wildcard": "", "cycle": 2,
                                                       "inpaint_model": False, "noise_mask_feather": 20, "tiled_encode": False, "tiled_decode": False,
                                                       "image": ["4", 0], "model": ["1", 0], "clip": ["1", 1], "vae": ["1", 2], "positive": ["2", 0], "negative": ["3", 0], "bbox_detector": ["5", 0]}}
    if hook:
        p["9"] = hook
        p["6"]["inputs"]["detailer_hook"] = ["9", 0]
    p["10"] = {"class_type": "PreviewImage", "inputs": {"images": ["6", 0]}}
    return p


RUNS = [
    ("Iterative Upscale, no hook", upscale(None)),
    ("UnsamplerHookProvider", upscale({"class_type": "UnsamplerHookProvider", "inputs": dict(UNSAMPLER, schedule_for_iteration="simple")})),
    ("NoiseInjectionHookProvider", upscale({"class_type": "NoiseInjectionHookProvider", "inputs": dict(INJECT, schedule_for_iteration="simple")})),
    ("FaceDetailer cycle 2, no hook", detailer(None)),
    ("UnsamplerDetailerHookProvider", detailer({"class_type": "UnsamplerDetailerHookProvider", "inputs": dict(UNSAMPLER, schedule_for_cycle="from_start")})),
    ("NoiseInjectionDetailerHookProvider", detailer({"class_type": "NoiseInjectionDetailerHookProvider", "inputs": dict(INJECT, schedule_for_cycle="from_start")})),
]


def post(prompt):
    request = urllib.request.Request(BASE + "/prompt", data=json.dumps({"prompt": prompt}).encode(), headers={"Content-Type": "application/json"})
    try:
        prompt_id = json.load(urllib.request.urlopen(request))["prompt_id"]
    except urllib.error.HTTPError as error:
        return {"status": {"status_str": "refused"}, "refused": error.read().decode()[:600], "outputs": {}}
    while True:
        history = json.load(urllib.request.urlopen(f"{BASE}/history/{prompt_id}"))
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(1)


nodes = json.load(urllib.request.urlopen(BASE + "/object_info/BNK_Unsampler"))
print(f"## {LABEL}: ComfyUI Noise {'installed (BNK_Unsampler is served)' if nodes else 'not installed (no BNK_Unsampler)'}")
baseline = None
for name, prompt in RUNS:
    start = LOG.stat().st_size
    entry = post(prompt)
    status = entry["status"]["status_str"]
    line = f"{name}: {status}"
    if status == "refused":
        line += f" | {entry['refused']}"
    for message in entry["status"].get("messages", []):
        if message[0] == "execution_error":
            line += f" | {message[1]['node_type']}: {message[1]['exception_type']}: {message[1]['exception_message'].strip()[:260]}"
    images = [i["filename"] for o in entry["outputs"].values() for i in o.get("images", [])]
    if images:
        digest = hashlib.md5(Image.open(TEMP / images[0]).tobytes()).hexdigest()[:10]
        if "no hook" in name:
            baseline = digest
            line += f" | picture {digest}"
        else:
            line += f" | picture {digest}, {'differs from' if digest != baseline else 'EQUAL to'} the run without the hook"
    print(line)
    with LOG.open() as log:
        log.seek(start)
        for text in log.read().split("\n"):
            if "Impact Pack]" in text or "isn't installed" in text or "not installed" in text:
                print("    log:", text.replace("\x1b[32m", "").replace("\x1b[0m", "").replace("\x1b[1m", "").replace("\x1b[31m", "").strip()[:330])
