import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def impact():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        server = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id="page")
        patch.setattr(PromptServer, "instance", server, raising=False)
        from impact import animatediff_nodes, core, detectors, segs_nodes, wildcards
        yield SimpleNamespace(core=core, segs_nodes=segs_nodes, detectors=detectors, animatediff_nodes=animatediff_nodes, wildcards=wildcards, patch=patch)


def seg(impact, left, top, right, bottom, wrapper=None):
    mask = np.ones((bottom - top, right - left), dtype=np.float32)
    return impact.core.SEG(None, mask, 1.0, [left, top, right, bottom], [left, top, right, bottom], "seg", wrapper)


def test_dilate_mask_dilates_every_mask_of_a_batch(impact):
    batch = torch.zeros(2, 32, 32)
    batch[0, 12:20, 12:20] = 1.0
    batch[1, 4:8, 20:24] = 1.0

    dilated = impact.segs_nodes.DilateMask.execute(batch, 4).result[0]

    assert dilated.shape == batch.shape
    for mask, one in zip(dilated, batch):
        assert torch.equal(mask, impact.segs_nodes.DilateMask.execute(one[None], 4).result[0][0])
        assert mask.sum() > one.sum()


def test_segs_follow_a_picture_scaled_by_another_factor_in_each_direction(impact):
    segs = (100, 100), [seg(impact, 10, 20, 20, 40)]

    shape, scaled = impact.core.segs_scale_match(segs, (1, 300, 200, 3))

    assert shape == (300, 200)
    assert tuple(scaled[0].crop_region) == tuple(scaled[0].bbox) == (20, 60, 40, 120)
    assert scaled[0].cropped_mask.shape == (60, 20)


class DetectorOfMovingBox:
    def __init__(self):
        self.frame = 0

    def detect(self, image, threshold, dilation, crop_factor, drop_size):
        left = 8 * self.frame
        self.frame += 1
        box = [left, 8, left + 8, 16]
        return (32, 32), [SimpleNamespace(cropped_image=image[:, 8:16, left:left + 8].numpy(), cropped_mask=np.ones((8, 8), dtype=np.float32), confidence=1.0,
                                          crop_region=box, bbox=box, label="box", control_net_wrapper=None)]


def detect_in_video(impact, masking_mode, segs_pivot):
    return impact.detectors.SimpleDetectorForAnimateDiff.detect(
        DetectorOfMovingBox(), torch.zeros(3, 32, 32, 3), 0.5, 0, 1.0, 1, 0.5, 0, 0, 0.7,
        masking_mode=masking_mode, segs_pivot=segs_pivot)[0]


def test_the_pivot_of_the_first_frame_is_the_segs_of_the_first_frame_without_its_picture(impact):
    shape, segs = detect_in_video(impact, "Pivot SEGS", "1st frame mask")

    assert shape == (32, 32)
    assert [(list(s.bbox), s.cropped_image) for s in segs] == [([0, 8, 8, 16], None)]

    shape, segs = detect_in_video(impact, "Don't combine", "1st frame mask")

    assert [(s.cropped_mask.shape, s.cropped_image) for s in segs] == [((3, 8, 8), None)]
    assert [frame.sum().item() for frame in segs[0].cropped_mask] == [64, 0, 0]


def test_combine_neighboring_frames_joins_the_frame_before_and_the_frame_after(impact):
    _, segs = detect_in_video(impact, "Combine neighboring frames", "Combined mask")

    left = segs[0].crop_region[0]
    columns = [sorted({x + left for x in torch.nonzero(frame)[:, 1].tolist()}) for frame in segs[0].cropped_mask]
    assert columns == [list(range(0, 16)), list(range(0, 24)), list(range(8, 24))]


def test_the_video_detailer_passes_the_frames_on_without_a_model(impact):
    frames = torch.rand(3, 32, 32, 3)
    segs = (32, 32), [seg(impact, 8, 8, 24, 24)]

    (shape, detailed), cnet_images = impact.animatediff_nodes.SEGSDetailerForAnimateDiff.do_detail(
        frames, segs, 64, True, 128, 0, 1, 1.0, "euler", "normal", 0.5, ("DUMMY", None, None, [], []))

    assert shape == (32, 32) and cnet_images == []
    np.testing.assert_array_equal(detailed[0].cropped_image, frames[:, 8:24, 8:24].numpy())


def detail_video(impact, frames, picture):
    segs = (32, 32), [seg(impact, 8, 8, 24, 24)._replace(cropped_image=picture)]
    (_, detailed), _ = impact.animatediff_nodes.SEGSDetailerForAnimateDiff.do_detail(
        frames, segs, 64, True, 128, 0, 1, 1.0, "euler", "normal", 0.5, ("DUMMY", None, None, [], []))
    return detailed[0].cropped_image


def test_the_video_detailer_crops_every_frame_of_a_seg_that_carries_the_picture_of_one_frame(impact):
    frames = torch.rand(3, 32, 32, 3)

    detailed = detail_video(impact, frames, frames[:1, 8:24, 8:24].numpy())

    np.testing.assert_array_equal(detailed, frames[:, 8:24, 8:24].numpy())


def test_the_video_detailer_takes_the_picture_a_seg_carries_for_every_frame(impact):
    refined = np.random.rand(3, 16, 16, 3).astype(np.float32)

    detailed = detail_video(impact, torch.rand(3, 32, 32, 3), refined)

    np.testing.assert_array_equal(detailed, refined)


def test_segs_preview_of_controlnet_takes_segs_with_an_ipadapter(impact, tmp_path):
    wrapper = impact.core.IPAdapterWrapper(None, 1.0, 0.0, "linear", 0.0, 1.0, False, 1.0, torch.zeros(1, 8, 8, 3))
    node = impact.segs_nodes.SEGSPreviewCNet()
    node.output_dir = str(tmp_path)

    result = node.doit(((32, 32), [seg(impact, 0, 0, 8, 8, wrapper)]))

    assert len(result["ui"]["images"]) == 1


@pytest.mark.parametrize("node", ["SEGSDetailer", "SEGSDetailerForAnimateDiff"])
def test_the_segs_detailers_return_the_controlnet_and_the_ipadapter_of_each_seg(impact, node):
    controlnet = impact.core.ControlNetWrapper("control net", 0.8, None)
    ipadapter = impact.core.IPAdapterWrapper(None, 1.0, 0.0, "linear", 0.0, 1.0, False, 1.0, torch.zeros(1, 8, 8, 3))
    segs = (32, 32), [seg(impact, 0, 0, 16, 16, controlnet), seg(impact, 16, 16, 32, 32, ipadapter)]
    pipe = "DUMMY", None, None, [], []

    if node == "SEGSDetailer":
        (_, detailed), _ = impact.segs_nodes.SEGSDetailer.do_detail(
            torch.rand(1, 32, 32, 3), segs, 64, True, 128, 0, 1, 1.0, "euler", "normal", 0.5, True, True, pipe)
    else:
        (_, detailed), _ = impact.animatediff_nodes.SEGSDetailerForAnimateDiff.do_detail(
            torch.rand(3, 32, 32, 3), segs, 64, True, 128, 0, 1, 1.0, "euler", "normal", 0.5, pipe)

    assert [s.control_net_wrapper for s in detailed] == [controlnet, ipadapter]


def test_the_overlap_of_a_region_grows_by_the_same_amount_in_each_direction(impact):
    mask = torch.zeros(16, 48)
    mask[6:10, 20:28] = 1.0

    assert torch.equal(impact.core.erosion_mask(mask, 0)[0, 0], mask)

    grown = impact.core.erosion_mask(mask, 5)[0, 0]
    rows, columns = torch.nonzero(grown.sum(1)).flatten(), torch.nonzero(grown.sum(0)).flatten()
    assert grown.shape == mask.shape
    assert (rows[0].item(), rows[-1].item(), columns[0].item(), columns[-1].item()) == (4, 11, 18, 29)


def test_a_lora_of_a_loader_that_is_not_installed_is_loaded_by_the_default_loader(impact, caplog):
    wildcards = impact.wildcards
    impact.patch.delitem(wildcards.nodes.NODE_CLASS_MAPPINGS, "NunchakuFluxLoraLoader", raising=False)
    impact.patch.setattr(wildcards.folder_paths, "get_filename_list", lambda folder: ["style.safetensors"])
    impact.patch.setattr(wildcards.folder_paths, "get_full_path", lambda folder, name: f"/loras/{name}")
    loaded = Mock(return_value=("model with lora", "clip with lora"))
    impact.patch.setattr(wildcards.nodes, "LoraLoader", lambda: SimpleNamespace(load_lora=loaded))
    encoder = SimpleNamespace(encode=Mock(return_value=("conditioning",)))

    model, clip, conditioning = wildcards.process_with_loras("a cat <lora:style:0.8:LOADER=nunchaku>", "model", "clip", clip_encoder=encoder)

    loaded.assert_called_once_with("model", "clip", "style.safetensors", 0.8, 0.8)
    assert (model, clip, conditioning) == ("model with lora", "clip with lora", "conditioning")
    assert "LOADER= attribute is being ignored" in caplog.text


@pytest.mark.parametrize("values,a,b", [("", 1.0, 1.0), ("A=0.5;", 0.5, 1.0), ("B=0.2;", 1.0, 0.2), ("A=0.5;B=0.2;", 0.5, 0.2)])
def test_a_block_weight_tag_gives_1_for_the_a_and_b_it_does_not_name(impact, values, a, b):
    wildcards = impact.wildcards
    impact.patch.setattr(wildcards.folder_paths, "get_filename_list", lambda folder: ["style.safetensors"])
    impact.patch.setattr(wildcards.folder_paths, "get_full_path", lambda folder, name: f"/loras/{name}")
    loaded = Mock(return_value=("model with lora", "clip with lora", "populated vector"))
    impact.patch.setitem(wildcards.nodes.NODE_CLASS_MAPPINGS, "LoraLoaderBlockWeight //Inspire", lambda: SimpleNamespace(doit=loaded))
    encoder = SimpleNamespace(encode=Mock(return_value=("conditioning",)))
    vector = "1,A,a,B,b,0,0,0,0,0,0,0"

    model, clip, _ = wildcards.process_with_loras(f"a cat <lora:style:0.8:0.6:LBW={vector};{values}>", "model", "clip", clip_encoder=encoder)

    loaded.assert_called_once_with("model", "clip", "style.safetensors", 0.8, 0.6, False, 0, a, b, "", vector)
    assert (model, clip) == ("model with lora", "clip with lora")


def test_a_lora_name_is_only_matched_at_a_filename_boundary(impact):
    wildcards = impact.wildcards
    impact.patch.setattr(wildcards.folder_paths, "get_filename_list", lambda folder: ["aaa/NotA.safetensors"])

    assert wildcards.resolve_lora_name([], "A.safetensors") is None

    impact.patch.setattr(wildcards.folder_paths, "get_filename_list", lambda folder: ["zzz/A.safetensors"])
    assert wildcards.resolve_lora_name([], "A.safetensors") == "zzz/A.safetensors"


def test_a_lora_name_with_forward_slashes_matches_a_windows_subfolder(impact):
    wildcards = impact.wildcards
    impact.patch.setattr(wildcards.folder_paths, "get_filename_list", lambda folder: [r"sub\Foo.safetensors"])

    assert wildcards.resolve_lora_name([], "sub/Foo.safetensors") == r"sub\Foo.safetensors"
    assert wildcards.resolve_lora_name([], "Foo.safetensors") == r"sub\Foo.safetensors"


def test_a_lora_tag_with_an_uppercase_extension_is_loaded(impact):
    wildcards = impact.wildcards
    impact.patch.delitem(wildcards.nodes.NODE_CLASS_MAPPINGS, "NunchakuFluxLoraLoader", raising=False)
    impact.patch.delitem(wildcards.nodes.NODE_CLASS_MAPPINGS, "LoraLoaderBlockWeight //Inspire", raising=False)
    impact.patch.setattr(wildcards.folder_paths, "get_filename_list", lambda folder: ["Style.Safetensors"])
    impact.patch.setattr(wildcards.folder_paths, "get_full_path", lambda folder, name: f"/loras/{name}")
    loaded = Mock(side_effect=lambda m, c, n, a, b: (m, c))
    impact.patch.setattr(wildcards.nodes, "LoraLoader", lambda: SimpleNamespace(load_lora=loaded))
    encoder = SimpleNamespace(encode=Mock(return_value=("conditioning",)))

    wildcards.process_with_loras("a cat <lora:Style.Safetensors:0.8>", "model", "clip", clip_encoder=encoder)
    loaded.assert_called_once_with("model", "clip", "Style.Safetensors", 0.8, 0.8)

    loaded.reset_mock()
    wildcards.process_with_loras("a cat <lora:Style:0.8>", "model", "clip", clip_encoder=encoder)
    loaded.assert_called_once_with("model", "clip", "Style.Safetensors", 0.8, 0.8)


def test_an_absolute_windows_lora_path_keeps_its_drive(impact):
    wildcards = impact.wildcards

    assert wildcards.extract_lora_values("<lora:C:/loras/x.safetensors:0.8>") == [
        ("C:/loras/x.safetensors", 0.8, 0.8, None, 1.0, 1.0, None)]
