import os
import re
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def runtime():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(
            routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import core, hooks, impact_pack, segs_nodes, utils
        yield SimpleNamespace(
            fit=utils.crop_region_to_ratio, make_crop_region=utils.make_crop_region,
            hook=lambda resolutions=impact_pack.SamplingSizeDetailerHookProvider.define_schema().inputs[0].default:
                impact_pack.SamplingSizeDetailerHookProvider.execute(resolutions).result[0],
            apply=lambda segs, hook: segs_nodes.SEGSApplyCropRegionHook.execute(segs, hook).result[0],
            core=core, hooks=hooks, detailer=impact_pack.DetailerForEach)


SDXL = [(1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216), (1344, 768), (768, 1344), (1536, 640), (640, 1536)]
TALL = (1536, 2688), (568, 1081, 968, 1606), [385, 842, 1151, 1845]
IMAGE = torch.rand((1, 300, 500, 3), generator=torch.Generator().manual_seed(1))
BLOB = (200, 100, 260, 150)


def test_a_crop_region_that_was_grown_to_a_ratio_stays_when_it_is_grown_to_it_again(runtime):
    random = np.random.default_rng(7)
    for _ in range(3000):
        width, height = (int(side) for side in random.integers(64, 2048, 2))
        bbox_width, bbox_height = int(random.integers(8, width // 2)), int(random.integers(8, height // 2))
        left, top = int(random.integers(0, width - bbox_width)), int(random.integers(0, height - bbox_height))
        bbox = (left, top, left + bbox_width, top + bbox_height)
        wide, high = SDXL[int(random.integers(len(SDXL)))]

        grown = runtime.fit(width, height, bbox, runtime.make_crop_region(width, height, bbox, 3.0), wide / high)

        assert runtime.fit(width, height, bbox, grown, wide / high) == grown, (width, height, bbox, wide, high)


@pytest.mark.parametrize("size, bbox, region, ratio, expected", [
    (*TALL, 1, [267, 842, 1270, 1845]),
    (*TALL, 512 / 768, [385, 769, 1151, 1918]),
    (*TALL, 768 / 512, [16, 842, 1520, 1845]),
    ((1000, 1000), (50, 400, 150, 600), [0, 300, 200, 700], 1, [0, 300, 400, 700]),
    ((2000, 2000), (100, 100, 200, 200), [100, 100, 1124, 1124], 1, [100, 100, 1124, 1124]),
    ((2000, 2000), (100, 100, 200, 200), [100, 100, 868, 612], 1.5, [100, 100, 868, 612]),
], ids=["square", "portrait", "landscape", "at the left border", "already square", "already 3:2"])
def test_the_short_side_of_a_crop_region_grows_to_the_ratio(runtime, size, bbox, region, ratio, expected):
    assert runtime.fit(*size, bbox, region, ratio) == expected


@pytest.mark.parametrize("size, bbox, region, ratio, expected", [
    ((800, 1400), (250, 450, 550, 950), [100, 200, 700, 1205], 1, [0, 300, 800, 1100]),
    ((2000, 600), (800, 200, 1100, 400), [500, 100, 1500, 500], 1, [650, 0, 1250, 600]),
    ((370, 1200), (59, 432, 311, 764), [0, 100, 370, 1097], 1.5, [0, 432, 370, 764]),
    ((370, 1200), np.array([59.4, 432.6, 311.2, 764.3], dtype=np.float32), [0, 100, 370, 1097], 1.5, [0, 432, 370, 765]),
], ids=["width stopped", "height stopped", "stops at the bbox", "stops at a float bbox"])
def test_where_the_image_stops_the_grown_side_the_other_side_shrinks_around_the_bbox(runtime, size, bbox, region, ratio, expected):
    result = runtime.fit(*size, bbox, region, ratio)

    assert result == expected and all(type(value) is int for value in result)


@pytest.mark.parametrize("ratio", [640 / 1536, 768 / 1344, 1, 1216 / 832, 1536 / 640])
@pytest.mark.parametrize("crop_factor", [1.0, 2.0, 3.5])
@pytest.mark.parametrize("bbox", [(10, 20, 70, 120), (250, 180, 330, 200), (400, 150, 600, 380), (0, 0, 600, 400)])
def test_a_crop_region_holds_its_bbox_inside_the_image_and_gets_the_ratio_where_the_image_lets_it(runtime, ratio, crop_factor, bbox):
    region = runtime.make_crop_region(600, 400, bbox, crop_factor)

    x1, y1, x2, y2 = runtime.fit(600, 400, bbox, region, ratio)

    assert 0 <= x1 <= bbox[0] and bbox[2] <= x2 <= 600 and 0 <= y1 <= bbox[1] and bbox[3] <= y2 <= 400
    if x2 - x1 < 600 and y2 - y1 < 400:
        assert x1 <= region[0] and region[2] <= x2 and y1 <= region[1] and region[3] <= y2
        assert abs((x2 - x1) - (y2 - y1) * ratio) <= 0.5 or abs((y2 - y1) - (x2 - x1) / ratio) <= 0.5


@pytest.mark.parametrize("region, expected", [
    ((1000, 1000), (1024, 1024)), ((1300, 1000), (1152, 896)), ((1000, 1400), (832, 1216)),
    ((2500, 1000), (1536, 640)), ((300, 1000), (640, 1536)),
])
def test_the_hook_samples_at_the_default_resolution_of_the_nearest_ratio(runtime, region, expected):
    assert runtime.hook().touch_scaled_size(*region) == expected


def test_each_listed_resolution_is_chosen_for_a_region_of_its_ratio(runtime):
    hook = runtime.hook()

    assert [hook.touch_scaled_size(width * 3, height * 3) for width, height in SDXL] == SDXL


@pytest.mark.parametrize("resolutions, region, expected", [
    ("1024x1024 1536x640", (1600, 1000), (1536, 640)),
    ("1024x1024 640x1536", (1000, 1600), (640, 1536)),
], ids=["wide", "tall"])
def test_the_nearest_ratio_is_nearest_on_the_log_of_the_ratio(runtime, resolutions, region, expected):
    assert runtime.hook(resolutions).touch_scaled_size(*region) == expected


@pytest.mark.parametrize("resolutions, expected", [("1152x896 896x1152", (1152, 896)), ("896x1152 1152x896", (896, 1152))])
def test_of_two_resolutions_as_near_the_first_listed_is_chosen(runtime, resolutions, expected):
    hook = runtime.hook(resolutions)

    assert hook.touch_scaled_size(700, 700) == expected
    assert hook.post_crop_region(2000, 2000, (900, 900, 1100, 1100), [700, 700, 1300, 1300]) == \
        runtime.fit(2000, 2000, (900, 900, 1100, 1100), [700, 700, 1300, 1300], expected[0] / expected[1])


def test_one_resolution_is_used_for_every_region(runtime):
    hook = runtime.hook("768x1344")

    assert [hook.touch_scaled_size(*region) for region in [(1000, 300), (500, 500), (64, 2000)]] == [(768, 1344)] * 3


def test_resolutions_are_separated_by_new_lines_spaces_or_commas(runtime):
    listed = [(1152, 896), (896, 1152), (1024, 1024), (1536, 640), (640, 1536)]
    hook = runtime.hook("1152x896,896x1152\n 1024x1024\t, 1536X640 ,,\n\n640x1536\n")

    assert [hook.touch_scaled_size(*size) for size in listed] == listed


@pytest.mark.parametrize("entry", ["1024x", "x1024", "0x512", "512x0", "1024*1024", "1024x1024x2", "-512x512", "1.5x2", "big"])
def test_an_entry_that_is_not_two_positive_integers_is_an_error_naming_it(runtime, entry):
    with pytest.raises(ValueError, match=re.escape(entry)):
        runtime.hook(f"896x1152, {entry}\n832x1216")


@pytest.mark.parametrize("resolutions", ["", " \n\t", " , ,\n"])
def test_no_resolution_is_an_error(runtime, resolutions):
    with pytest.raises(ValueError):
        runtime.hook(resolutions)


def test_the_hook_shapes_the_crop_region_through_detailer_hook_combine(runtime):
    hook = runtime.hook("768x512 512x768")
    plain = runtime.hooks.DetailerHook()
    region = [140, 50, 320, 200]

    for combined in (runtime.hooks.DetailerHookCombine(plain, hook), runtime.hooks.DetailerHookCombine(hook, plain)):
        assert combined.post_crop_region(500, 300, BLOB, region) == hook.post_crop_region(500, 300, BLOB, region) == [118, 50, 343, 200]
        assert combined.touch_scaled_size(450, 300) == (768, 512)


def blob_segs(runtime, hook=None):
    mask = np.zeros((300, 500), dtype=np.float32)
    mask[100:150, 200:260] = 1.0
    return runtime.core.mask_to_segs(mask, False, 3.0, False, detailer_hook=hook)


def placed(shape, seg):
    canvas = np.zeros(shape, dtype=np.float32)
    x1, y1, x2, y2 = seg.crop_region
    canvas[y1:y2, x1:x2] = seg.cropped_mask
    return canvas


def test_a_detector_given_the_hook_gives_crop_regions_of_the_nearest_ratio(runtime):
    shape, (seg,) = blob_segs(runtime, runtime.hook("768x512 512x768"))

    assert tuple(seg.bbox) == BLOB and list(seg.crop_region) == [118, 50, 343, 200]
    assert seg.cropped_mask.shape == (150, 225) and np.count_nonzero(seg.cropped_mask) == 50 * 60


def test_apply_crop_region_hook_gives_segs_the_crop_regions_of_a_detector_with_the_hook(runtime):
    hook = runtime.hook("768x512 512x768")
    before = blob_segs(runtime)

    after = runtime.apply(before, hook)

    (old,), (new,), (detected,) = before[1], after[1], blob_segs(runtime, hook)[1]
    assert list(new.crop_region) == list(detected.crop_region) == [118, 50, 343, 200]
    np.testing.assert_array_equal(placed((300, 500), new), placed((300, 500), old))


@pytest.fixture
def vae(runtime, monkeypatch):
    monkeypatch.setattr(runtime.core.impact_sampling, "ksampler_wrapper", lambda *args, **kwargs: args[8])
    return SimpleNamespace(
        encode=Mock(side_effect=lambda pixels: torch.zeros(len(pixels), 4, pixels.shape[1] // 8, pixels.shape[2] // 8)),
        decode=Mock(side_effect=lambda samples: torch.zeros(len(samples), samples.shape[2] * 8, samples.shape[3] * 8, 3)),
        spacial_compression_encode=lambda: 8)


@pytest.mark.parametrize("hooked_segs", [True, False], ids=["segs made with the hook", "segs made without the hook"])
@pytest.mark.parametrize("guide_size, max_size", [(128, 1024), (1024, 1024), (512, 4096)])
def test_the_detailer_samples_each_crop_region_at_the_listed_resolution(runtime, vae, hooked_segs, guide_size, max_size):
    hook = runtime.hook("768x512 512x768")
    segs = blob_segs(runtime, hook if hooked_segs else None)

    image, *_, detailed = runtime.detailer.do_detail(
        IMAGE, segs, SimpleNamespace(model_options={}), None, vae, guide_size, True, max_size, 0, 20, 8.0, "euler", "normal",
        [], [], 0.5, 5, True, True, detailer_hook=hook)

    assert vae.encode.call_count == 1 and vae.encode.call_args.args[0].shape == (1, 512, 768, 3)
    x1, y1, x2, y2 = detailed[1][0].crop_region
    assert image.shape == IMAGE.shape and detailed[1][0].cropped_image.shape == (1, y2 - y1, x2 - x1, 3)
