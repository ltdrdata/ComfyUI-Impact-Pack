"""Measures each candidate fault with a real workflow on a real ComfyUI server.

usage: SERVER_LOG=<log file of the server> python measure.py <url of the server> <output folder> [case ...]

The server loads the pack under test, the Impact Subpack, the Inspire Pack and IPAdapter Plus, and has
`faces.png` (a picture with one face, not square) in its input folder. Models: an SD1.5 checkpoint,
`ultralytics/bbox/face_yolov8m.pt`, `sams/sam_vit_b_01ec64.pth`, an SD1.5 canny ControlNet, an SD1.5 LoRA
and the SD1.5 Plus Face IPAdapter. Their names are at the top of this file.
"""
import asyncio
import io
import json
import sys
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image

CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"
LORA = "ElementalMagicAIv2-000008"
CONTROLNET = "SD1.5/control_v11p_sd15_canny_fp16.safetensors"

base, out = sys.argv[1], Path(sys.argv[2])
only = sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)


def call(path, data=None):
    request = urllib.request.Request(base + path, data=json.dumps(data).encode() if data is not None else None, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        return error.read()


class Result:
    def __init__(self, entry=None, refused=None):
        self.refused = refused
        self.error = None
        self.outputs = {}
        self.prompt = {}
        if entry is not None:
            self.outputs = entry["outputs"]
            self.prompt = entry["prompt"][2]
            for kind, message in entry["status"]["messages"]:
                if kind == "execution_error":
                    self.error = f"STOPS at {message['node_type']} with {message['exception_type']}: {message['exception_message'].strip().splitlines()[0]}"

    def pictures(self, node="save"):
        found = []
        for item in self.outputs.get(node, {}).get("images", []):
            query = urllib.parse.urlencode({"filename": item["filename"], "subfolder": item["subfolder"], "type": item["type"]})
            found.append(Image.open(io.BytesIO(call("/view?" + query))).convert("RGB"))
        return found

    def text(self, node="show"):
        return self.outputs.get(node, {}).get("text")


def run(prompt, timeout=3600):
    answer = json.loads(call("/prompt", {"prompt": prompt}))
    if "prompt_id" not in answer:
        return Result(refused="REFUSED by the server: " + json.dumps(answer.get("node_errors") or answer.get("error"))[:300])
    for _ in range(timeout * 2):
        history = json.loads(call(f"/history/{answer['prompt_id']}"))
        if answer["prompt_id"] in history:
            return Result(history[answer["prompt_id"]])
        time.sleep(0.5)
    raise TimeoutError


def box(picture):
    white = np.array(picture.convert("L")) > 127
    if not white.any():
        return "nothing white"
    rows, columns = np.nonzero(white.any(1))[0], np.nonzero(white.any(0))[0]
    return f"x {columns[0]}..{columns[-1]}, y {rows[0]}..{rows[-1]}, {int(white.sum())} px"


def row(pictures, gap=6):
    sheet = Image.new("RGB", (sum(p.width for p in pictures) + gap * (len(pictures) - 1), max(p.height for p in pictures)), (70, 70, 70))
    x = 0
    for picture in pictures:
        sheet.paste(picture, (x, 0))
        x += picture.width + gap
    return sheet


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


LOAD = {"load": node("LoadImage", image="faces.png")}
DETECTOR = {"detector": node("UltralyticsDetectorProvider", model_name="bbox/face_yolov8m.pt")}
SEGS = {**LOAD, **DETECTOR, "segs": node("BboxDetectorSEGS", bbox_detector=["detector", 0], image=["load", 0], threshold=0.5, dilation=10, crop_factor=3.0, drop_size=10, labels="all")}
MODEL = {"ckpt": node("CheckpointLoaderSimple", ckpt_name=CHECKPOINT),
         "positive": node("CLIPTextEncode", clip=["ckpt", 1], text="a photo of a woman, detailed face"),
         "negative": node("CLIPTextEncode", clip=["ckpt", 1], text="blurry")}


def video_detector(frames, masking_mode, segs_pivot):
    return {**DETECTOR, "vsegs": node("ImpactSimpleDetectorSEGS_for_AD", bbox_detector=["detector", 0], image_frames=frames, bbox_threshold=0.5, bbox_dilation=0,
                                      crop_factor=3.0, drop_size=10, sub_threshold=0.5, sub_dilation=0, sub_bbox_expansion=0, sam_mask_hint_threshold=0.7,
                                      masking_mode=masking_mode, segs_pivot=segs_pivot)}


def video_detailer_without_model(frames):
    return {**MODEL, "dummy": node("ImpactDummyInput"),
            "pipe": node("ToBasicPipe", model=["dummy", 0], clip=["ckpt", 1], vae=["ckpt", 2], positive=["positive", 0], negative=["negative", 0]),
            "detail": node("SEGSDetailerForAnimateDiff", image_frames=frames, segs=["vsegs", 0], guide_size=256, guide_size_for=True, max_size=512, seed=0, steps=4, cfg=7.0,
                           sampler_name="euler", scheduler="simple", denoise=0.5, basic_pipe=["pipe", 0], refiner_ratio=0.2, noise_mask_feather=0),
            "paste": node("SEGSPaste", image=frames, segs=["detail", 0], feather=0, alpha=255),
            "save": node("SaveImage", images=["paste", 0], filename_prefix="measure")}


def three_different_frames():
    return {**LOAD, "inverted": node("ImageInvert", image=["load", 0]), "gray": node("ImageBlur", image=["load", 0], blur_radius=6, sigma=4.0),
            "two": node("ImageBatch", image1=["load", 0], image2=["inverted", 0]), "frames": node("ImageBatch", image1=["two", 0], image2=["gray", 0])}


def a1_dummy_model_video():
    result = run({**LOAD, "frames": node("RepeatImageBatch", image=["load", 0], amount=3), **video_detector(["frames", 0], "Pivot SEGS", "Combined mask"),
                  **video_detailer_without_model(["frames", 0])})
    frames = result.pictures()
    if frames:
        row(frames).save(out / "a1-video-detailer-without-a-model.png")
    return result.error or result.refused or f"runs, saves {len(frames)} frames", []


def a2_preview_with_ipadapter():
    result = run({**SEGS, **MODEL,
                  "helper": node("IPAdapterModelHelper //Inspire", model=["ckpt", 0], preset="SD1.5 Plus Face", lora_strength_model=1.0, lora_strength_clip=1.0,
                                 insightface_provider="CPU", cache_mode="none", clip=["ckpt", 1]),
                  "apply": node("ImpactIPAdapterApplySEGS", segs=["segs", 0], ipadapter_pipe=["helper", 0], weight=0.7, noise=0.4, weight_type="channel penalty", start_at=0.0,
                                end_at=0.9, unfold_batch=False, faceid_v2=False, weight_v2=1.0, context_crop_factor=1.2, reference_image=["load", 0]),
                  "save": node("SEGSPreviewCNet", segs=["apply", 0])})
    found = result.pictures()
    if found:
        found[0].save(out / "a2-preview-of-segs-with-an-ipadapter.png")
    return result.error or result.refused or f"runs, shows {len(found)} preview picture of {found[0].size}", []


def a3_nunchaku_loader():
    text = f"a cat <lora:{LORA}:0.8:LOADER=nunchaku>"
    result = run({**MODEL, "encode": node("ImpactWildcardEncode", model=["ckpt", 0], clip=["ckpt", 1], wildcard_text=text, populated_text=text, mode="populate", seed=0,
                                          **{"Select to add LoRA": "Select the LoRA to add to the text", "Select to add Wildcard": "Select the Wildcard to add to the text"}),
                  "show": node("PreviewAny", source=["encode", 3])})
    return result.error or result.refused or f"runs, the text that was encoded: {result.text()}", []


def a4_concat_warning(log):
    before = len(Path(log).read_text(errors="replace"))
    result = run({**MODEL, "two": node("ConditioningCombine", conditioning_1=["positive", 0], conditioning_2=["negative", 0]),
                  "concat": node("ImpactConcatConditionings", conditioning1=["positive", 0], conditioning2=["two", 0]),
                  "show": node("PreviewAny", source=["concat", 0])})
    lines = [line.strip() for line in Path(log).read_text(errors="replace")[before:].splitlines() if "ConcatConditionings" in line]
    return result.error or result.refused or f"server log: {lines}", []


def a5_tooltips():
    info = json.loads(call("/object_info/KSamplerAdvancedProvider"))["KSamplerAdvancedProvider"]["input"]
    shown = sorted(name for group in info.values() for name, spec in group.items() if len(spec) > 1 and "tooltip" in spec[1])
    return f"/object_info: inputs with a tooltip: {shown}", []


def regional(width, height, steps, **sampler):
    half = width // 2
    settings = dict(seed=5, seed_2nd=7, seed_2nd_mode="ignore", steps=steps, base_only_steps=2, denoise=1.0, overlap_factor=30, restore_latent=True,
                    additional_mode="ratio between", additional_sampler="AUTO", additional_sigma_ratio=0.3)
    settings.update(sampler)
    return {**MODEL,
            "left_text": node("CLIPTextEncode", clip=["ckpt", 1], text="a red brick wall"),
            "right_text": node("CLIPTextEncode", clip=["ckpt", 1], text="a green hedge"),
            "pipe": node("ToBasicPipe", model=["ckpt", 0], clip=["ckpt", 1], vae=["ckpt", 2], positive=["positive", 0], negative=["negative", 0]),
            "left_pipe": node("ToBasicPipe", model=["ckpt", 0], clip=["ckpt", 1], vae=["ckpt", 2], positive=["left_text", 0], negative=["negative", 0]),
            "right_pipe": node("ToBasicPipe", model=["ckpt", 0], clip=["ckpt", 1], vae=["ckpt", 2], positive=["right_text", 0], negative=["negative", 0]),
            "base": node("KSamplerAdvancedProvider", cfg=7.0, sampler_name="euler", scheduler="simple", sigma_factor=1.0, basic_pipe=["pipe", 0]),
            "left_sampler": node("KSamplerAdvancedProvider", cfg=7.0, sampler_name="euler", scheduler="simple", sigma_factor=1.0, basic_pipe=["left_pipe", 0]),
            "right_sampler": node("KSamplerAdvancedProvider", cfg=7.0, sampler_name="euler", scheduler="simple", sigma_factor=1.0, basic_pipe=["right_pipe", 0]),
            "black": node("SolidMask", value=0.0, width=width, height=height),
            "white": node("SolidMask", value=1.0, width=half - 64, height=height // 2),
            "left_mask": node("MaskComposite", destination=["black", 0], source=["white", 0], x=32, y=height // 4, operation="add"),
            "right_mask": node("MaskComposite", destination=["black", 0], source=["white", 0], x=half + 32, y=height // 4, operation="add"),
            "left": node("RegionalPrompt", mask=["left_mask", 0], advanced_sampler=["left_sampler", 0]),
            "right": node("RegionalPrompt", mask=["right_mask", 0], advanced_sampler=["right_sampler", 0]),
            "regions": node("CombineRegionalPrompts", regional_prompts1=["left", 0], regional_prompts2=["right", 0]),
            "latent": node("EmptyLatentImage", width=width, height=height, batch_size=1),
            "sample": node("RegionalSampler", samples=["latent", 0], base_sampler=["base", 0], regional_prompts=["regions", 0], **settings),
            "decode": node("VAEDecode", samples=["sample", 0], vae=["ckpt", 2]),
            "save": node("SaveImage", images=["decode", 0], filename_prefix="measure")}


def a6_seed_2nd_increment():
    async def listen():
        events = []
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(base.replace("http", "ws") + "/ws?clientId=measure") as socket:
                prompt = regional(512, 512, 2, seed_2nd_mode="increment", denoise=0.0)
                await session.post(base + "/prompt", json={"prompt": prompt, "client_id": "measure"})
                try:
                    while True:
                        message = await socket.receive(timeout=20)
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        data = json.loads(message.data)
                        if data["type"] == "impact-node-feedback":
                            events.append(data["data"])
                        if data["type"] in ("execution_error", "execution_success"):
                            break
                except asyncio.TimeoutError:
                    pass
        return events
    events = asyncio.run(listen())
    tooltip = json.loads(call("/object_info/RegionalSampler"))["RegionalSampler"]["input"]["required"]["seed_2nd_mode"][1]["tooltip"]
    return (f"seed_2nd was 7, seed_2nd_mode 'increment': the server tells the page {[e for e in events if e.get('widget_name') == 'seed_2nd']}. "
            f"The tooltip says: {tooltip[tooltip.index('d) increment'):]}"), []


def a7_segs_of_another_aspect_ratio():
    result = run({**SEGS, "wide": node("ImageScale", image=["load", 0], upscale_method="bilinear", width=512, height=320, crop="disabled"),
                  "gray": node("ImageBlur", image=["wide", 0], blur_radius=20, sigma=10.0),
                  "paste": node("SEGSPaste", image=["gray", 0], segs=["segs", 0], feather=0, alpha=255),
                  "save": node("SaveImage", images=["paste", 0], filename_prefix="measure")})
    pictures = result.pictures()
    if pictures:
        pictures[0].save(out / "a7-segs-on-a-stretched-picture.png")
    return result.error or result.refused or "the face detected on the 256x320 picture is pasted on the same picture stretched to 512x320 and blurred: see the picture", pictures


def b1_first_frame_pivot():
    texts, pictures = [], []
    for mode in ("Pivot SEGS", "Combine neighboring frames", "Don't combine"):
        result = run({**three_different_frames(), **video_detector(["frames", 0], mode, "1st frame mask"), **video_detailer_without_model(["frames", 0])})
        frames = result.pictures()
        if frames:
            row(frames).save(out / f"b1-first-frame-{mode.lower().replace(' ', '-').replace(chr(39), '')}.png")
            pictures += frames
        texts.append(f"masking_mode '{mode}': " + (result.error or result.refused or f"runs, saves {len(frames)} frames"))
    return " | ".join(texts), pictures


def b1_combined_pivot():
    result = run({**three_different_frames(), **video_detector(["frames", 0], "Pivot SEGS", "Combined mask"), **video_detailer_without_model(["frames", 0])})
    frames = result.pictures()
    if frames:
        row(frames).save(out / "b1-combined-mask-pivot.png")
    return result.error or result.refused or f"runs, saves {len(frames)} frames", frames


def b2_combine_neighboring_frames():
    crops = {f"crop{i}": node("ImageCrop", image=["load", 0], width=192, height=320, x=x, y=0) for i, x in enumerate((0, 32, 64))}
    texts = []
    for mode in ("Don't combine", "Combine neighboring frames"):
        result = run({**LOAD, **crops, "two": node("ImageBatch", image1=["crop0", 0], image2=["crop1", 0]), "frames": node("ImageBatch", image1=["two", 0], image2=["crop2", 0]),
                      **video_detector(["frames", 0], mode, "Combined mask"),
                      "decompose": node("ImpactDecomposeSEGS", segs=["vsegs", 0]), "from": node("ImpactFrom_SEG_ELT", seg_elt=["decompose", 1]),
                      "image": node("MaskToImage", mask=["from", 2]),
                      "save": node("SaveImage", images=["image", 0], filename_prefix="measure")})
        frames = result.pictures()
        if frames:
            row(frames).save(out / f"b2-{mode.lower().replace(' ', '-').replace(chr(39), '')}.png")
        texts.append(f"'{mode}': " + (result.error or result.refused or f"mask of the SEG in each frame, inside its crop region {[box(f) for f in frames]}"))
    return "the face moves 32 px to the left in each of 3 frames. " + " | ".join(texts), []


def b3_outter_hints():
    texts, pictures = [], []
    for hint in ("False", "Outter"):
        result = run({**SEGS, "sam": node("SAMLoader", model_name="sam_vit_b_01ec64.pth", device_mode="CPU"),
                      "mask": node("SAMDetectorCombined", sam_model=["sam", 0], segs=["segs", 0], image=["load", 0], detection_hint="center-1", dilation=0, threshold=0.93,
                                   bbox_expansion=0, mask_hint_threshold=0.7, mask_hint_use_negative=hint),
                      "image": node("MaskToImage", mask=["mask", 0]), "save": node("SaveImage", images=["image", 0], filename_prefix="measure")})
        found = result.pictures()
        if found:
            found[0].save(out / f"b3-sam-{hint.lower()}.png")
            pictures += found
        texts.append(f"mask_hint_use_negative '{hint}': " + (result.error or result.refused or box(found[0])))
    return "SAM vit_b on the 256x320 picture, center-1. " + " | ".join(texts), pictures


def b4_regional_overlap():
    texts, pictures = [], []
    for width, height in ((512, 768), (512, 512)):
        result = run(regional(width, height, 6))
        found = result.pictures()
        if found:
            found[0].save(out / f"b4-regional-{width}x{height}.png")
            pictures += found
        texts.append(f"{width}x{height}: " + (result.error or result.refused or "runs, see the picture"))
    return "two regions, overlap_factor 30, 6 steps, seed 5. " + " | ".join(texts), pictures


def b5_dilate_batch():
    def rect(prefix, x, y):
        return {f"{prefix}0": node("SolidMask", value=0.0, width=64, height=64), f"{prefix}1": node("SolidMask", value=1.0, width=16, height=16),
                f"{prefix}2": node("MaskComposite", destination=[f"{prefix}0", 0], source=[f"{prefix}1", 0], x=x, y=y, operation="add"),
                f"{prefix}3": node("MaskToImage", mask=[f"{prefix}2", 0])}
    result = run({**rect("a", 8, 8), **rect("b", 40, 32), "batch": node("ImageBatch", image1=["a3", 0], image2=["b3", 0]),
                  "masks": node("ImageToMask", image=["batch", 0], channel="red"), "dilate": node("ImpactDilateMask", mask=["masks", 0], dilation=8),
                  "image": node("MaskToImage", mask=["dilate", 0]), "save": node("SaveImage", images=["image", 0], filename_prefix="measure")})
    found = result.pictures()
    if found:
        row([p.resize((192, 192), Image.NEAREST) for p in found]).save(out / "b5-dilate-mask-batch.png")
    return result.error or result.refused or f"saves {len(found)} masks: {[box(p) for p in found]}", found


def b6_remote_int_on_a_boolean():
    result = run({"1": node("ImpactBoolean", value=False), "2": node("ImpactRemoteInt", node_id=1, widget_name="value", value=5), "show": node("PreviewAny", source=["1", 0])})
    return result.error or result.refused or f"ImpactBoolean was False, Remote Int sends 5 to its 'value': the node ran with {result.prompt['1']['inputs']} and gave {result.text()}", []


def b7_pixelwise_controlnet():
    texts = []
    for name, segs in (("straight from ControlNetApply (SEGS)", ["apply", 0]), ("after Pixelwise(SEGS & MASK) with a full white mask", ["and", 0])):
        result = run({**SEGS, "cn": node("ControlNetLoader", control_net_name=CONTROLNET), "canny": node("Canny", image=["load", 0], low_threshold=0.2, high_threshold=0.6),
                      "apply": node("ImpactControlNetApplySEGS", segs=["segs", 0], control_net=["cn", 0], strength=1.0, control_image=["canny", 0]),
                      "white": node("SolidMask", value=1.0, width=256, height=320), "and": node("ImpactSegsAndMask", segs=["apply", 0], mask=["white", 0]),
                      "save": node("SEGSPreviewCNet", segs=segs)})
        found = result.pictures()
        if found:
            found[0].save(out / f"b7-cnet-preview-{'after-pixelwise' if 'after' in name else 'straight'}.png")
        texts.append(f"{name}: " + (result.error or result.refused or f"preview {found[0].size}, mean brightness {np.array(found[0]).mean():.1f}"))
    return " | ".join(texts), []


def b8_all_random_modes():
    hashes = {}
    for mode in ("All random fast", "All random quality", "Reuse fast", "Reuse quality"):
        result = run({"image": node("EmptyImage", width=640, height=512, batch_size=1, color=0),
                      "tiles": node("ImpactMakeTileSEGS", images=["image", 0], bbox_size=256, crop_factor=1.5, min_overlap=32, filter_segs_dilation=20, mask_irregularity=0.7,
                                    irregular_mask_mode=mode),
                      "mask": node("SegsToCombinedMask", segs=["tiles", 0]), "list": node("ImpactSEGSToMaskList", segs=["tiles", 0]),
                      "pictures": node("MaskToImage", mask=["list", 0]), "save": node("SaveImage", images=["pictures", 0], filename_prefix="measure")})
        found = result.pictures()
        hashes[mode] = result.error or result.refused or (len(found), found[0].size, zlib.crc32(b"".join(p.tobytes() for p in found)))
    return f"mask_irregularity 0.7, 640x512, bbox_size 256: (tiles, size of the first mask, checksum of all masks) {hashes}", []


def b9_denoise_zero():
    result = run(regional(512, 512, 2, denoise=0.0))
    return result.error or result.refused or "runs", []


def c_unknown_wildcard():
    text = "a __nosuchwildcardname__ cat"
    result = run({"process": node("ImpactWildcardProcessor", wildcard_text=text, populated_text=text, mode="populate", seed=0,
                                  **{"Select to add Wildcard": "Select the Wildcard to add to the text"}), "show": node("PreviewAny", source=["process", 0])})
    return result.error or result.refused or f"'{text}' comes out as {result.text()}", []


def c_from_seg_elt_on_empty_segs():
    result = run({"black": node("SolidMask", value=0.0, width=64, height=64),
                  "segs": node("MaskToSEGS", mask=["black", 0], combined=False, crop_factor=3.0, bbox_fill=False, drop_size=10, contour_fill=False),
                  "decompose": node("ImpactDecomposeSEGS", segs=["segs", 0]), "from": node("ImpactFrom_SEG_ELT", seg_elt=["decompose", 1]),
                  "show": node("PreviewAny", source=["from", 7])})
    return result.error or result.refused or f"runs, label {result.text()}", []


CASES = {
    "A-1 SEGSDetailer For Video with ImpactDummyInput as the model (3 frames, real face detector)": a1_dummy_model_video,
    "A-2 SEGSPreview (CNET Image) after IPAdapterApply (SEGS) (SD1.5 Plus Face)": a2_preview_with_ipadapter,
    "A-3 ImpactWildcardEncode with <lora:...:LOADER=nunchaku>, ComfyUI-nunchaku not loaded": a3_nunchaku_loader,
    "A-4 Concat Conditionings with two conditionings in conditioning2": lambda: a4_concat_warning(LOG),
    "A-5 KSamplerAdvancedProvider tooltips": a5_tooltips,
    "A-6 RegionalSampler seed_2nd_mode increment": a6_seed_2nd_increment,
    "A-7 SEGS used on a picture of another aspect ratio (SEGSPaste)": a7_segs_of_another_aspect_ratio,
    "B-1 Simple Detector for Video, segs_pivot '1st frame mask', then the video Detailer without a model, frames: picture, inverted, blurred": b1_first_frame_pivot,
    "B-1 the same with segs_pivot 'Combined mask', masking_mode 'Pivot SEGS'": b1_combined_pivot,
    "B-2 Simple Detector for Video, 'Combine neighboring frames' against 'Don't combine'": b2_combine_neighboring_frames,
    "B-3 SAMDetector (combined) with Outter negative hints": b3_outter_hints,
    "B-4 RegionalSampler with overlap_factor 30": b4_regional_overlap,
    "B-5 Dilate Mask with a batch of two masks": b5_dilate_batch,
    "B-6 Remote Int (on prompt) aimed at a boolean widget": b6_remote_int_on_a_boolean,
    "B-7 ControlNet of SEGS after a Pixelwise node": b7_pixelwise_controlnet,
    "B-8 Make Tile SEGS, the four irregular_mask_mode values": b8_all_random_modes,
    "B-9 RegionalSampler with denoise 0": b9_denoise_zero,
    "C unknown wildcard name": c_unknown_wildcard,
    "C From SEG_ELT after Decompose (SEGS) of empty SEGS": c_from_seg_elt_on_empty_segs,
}

import os  # noqa: E402

LOG = os.environ.get("SERVER_LOG", "")
lines = []
for title, case in CASES.items():
    if only and not any(title.startswith(key) for key in only):
        continue
    started = time.time()
    try:
        text, _ = case()
    except Exception as error:
        text = f"MEASUREMENT FAILED: {type(error).__name__}: {error}"
    lines.append(f"{title}\n    {text}\n")
    print(lines[-1], f"({time.time() - started:.0f}s)", flush=True)
name = "measured.txt" if not only else "measured-" + "-".join(only).lower() + ".txt"
(out / name).write_text("\n".join(lines))
