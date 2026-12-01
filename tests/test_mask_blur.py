import importlib.util
from pathlib import Path
import sys
import types
from unittest.mock import Mock

import pytest
import torch
import torchvision

from impact import config


@pytest.fixture
def utils(monkeypatch):
    for name in ("folder_paths", "nodes"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    comfy = types.ModuleType("comfy")
    comfy.model_management = types.SimpleNamespace(get_torch_device=Mock())
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    spec = importlib.util.spec_from_file_location(
        "impact.blur_test_utils", Path(__file__).resolve().parents[1] / "modules/impact/utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(config, "cached_config", {"gpu_gaussian_blur": False})
    return module


@pytest.fixture
def blur_devices(monkeypatch):
    devices = []
    forward = torchvision.transforms.GaussianBlur.forward

    def record(self, mask):
        devices.append(mask.device.type)
        return forward(self, mask)

    monkeypatch.setattr(torchvision.transforms.GaussianBlur, "forward", record)
    return devices


@pytest.mark.parametrize("layout", ["numpy", "HW", "NHW", "NHWC"])
def test_cpu_blur_does_not_select_gpu(utils, blur_devices, layout):
    utils.comfy.model_management.get_torch_device.side_effect = AssertionError("GPU was requested")
    image = torch.linspace(0, 1, 48 * 64).reshape(48, 64)
    mask = {"numpy": image.numpy(), "HW": image, "NHW": image[None], "NHWC": image[None, ..., None]}[layout]
    original = image.clone()

    result = utils.tensor_gaussian_blur_mask(mask, 5)

    assert blur_devices == ["cpu"]
    expected = torchvision.transforms.functional.gaussian_blur(image[None, None], 11, 10.0)
    torch.testing.assert_close(result, expected[:, 0, ..., None], rtol=0, atol=0)
    torch.testing.assert_close(image, original, rtol=0, atol=0)
    assert result.device.type == "cpu"
    assert result.dtype == image.dtype


@pytest.mark.parametrize("gpu_enabled", [False, True])
@pytest.mark.parametrize("input_device", ["cpu", "cuda"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA or ROCm GPU")
def test_blur_device_and_return_device(utils, blur_devices, gpu_enabled, input_device):
    config.cached_config["gpu_gaussian_blur"] = gpu_enabled
    select_device = utils.comfy.model_management.get_torch_device
    select_device.return_value = torch.device("cuda:0")
    mask = torch.linspace(0, 1, 2 * 48 * 64).reshape(2, 48, 64).to(input_device)
    original = mask.clone()

    result = utils.tensor_gaussian_blur_mask(mask, 5)

    assert blur_devices == ["cuda" if gpu_enabled else "cpu"]
    assert select_device.call_count == int(gpu_enabled)
    assert result.device == mask.device
    assert result.dtype == mask.dtype
    expected = torchvision.transforms.functional.gaussian_blur(mask.cpu()[:, None], 11, 10.0)
    torch.testing.assert_close(result.cpu(), expected[:, 0, ..., None], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mask, original, rtol=0, atol=0)


def test_gpu_option_respects_comfy_cpu_mode(utils, blur_devices):
    config.cached_config["gpu_gaussian_blur"] = True
    utils.comfy.model_management.get_torch_device.return_value = torch.device("cpu")
    result = utils.tensor_gaussian_blur_mask(torch.ones(48, 64), 5)
    assert blur_devices == ["cpu"]
    assert result.device.type == "cpu"
    torch.testing.assert_close(result, torch.ones(1, 48, 64, 1))


def disks(height, width, *circles):
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    mask = torch.zeros(height, width)
    for center_x, center_y, radius in circles:
        mask[(x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2] = 1
    return mask


def box(side, margin):
    mask = torch.zeros(side, side)
    mask[margin:side - margin, margin:side - margin] = 1
    return mask


def blurred(mask, reach, sigma):
    return torchvision.transforms.functional.gaussian_blur(mask[None, None], 2 * reach + 1, sigma)[:, 0, ..., None]


def soft_width(result, row):
    values = result[0, row, :result.shape[2] // 2, 0]
    return int(((values > 0.1) & (values < 0.9)).sum())


def border(result):
    return torch.cat([result[0, 0], result[0, -1], result[0, :, 0], result[0, :, -1]]).max()


@pytest.mark.parametrize("feather", [1, 20, 30])
@pytest.mark.parametrize("radius", [20, 100])
def test_feather_up_to_30_keeps_its_blur(utils, feather, radius):
    mask = disks(300, 400, (200, 150, radius))
    torch.testing.assert_close(utils.tensor_gaussian_blur_mask(mask, feather), blurred(mask, feather, 10.0), rtol=0, atol=0)


def test_feather_above_30_reaches_as_far_as_it_says_on_a_large_mask(utils):
    mask = box(900, 250)
    result = utils.tensor_gaussian_blur_mask(mask, 100)
    torch.testing.assert_close(result, blurred(mask, 100, 45.0), rtol=0, atol=1e-5)
    assert soft_width(result, 450) > 4 * soft_width(utils.tensor_gaussian_blur_mask(mask, 30), 450)
    assert result[0, 450, 450, 0] > 0.9999
    assert border(result) == 0


def test_feather_grows_past_100(utils):
    mask = box(1500, 350)
    widths = [soft_width(utils.tensor_gaussian_blur_mask(mask, feather), 750) for feather in (100, 200, 300)]
    assert widths[1] > 1.8 * widths[0] and widths[2] > 2.7 * widths[0]


@pytest.mark.parametrize("feather", [31, 100, 400])
@pytest.mark.parametrize("radius", [31, 45, 60, 90, 150])
def test_feather_keeps_the_middle_of_a_small_mask(utils, feather, radius):
    size = 6 * radius
    mask = disks(size, size, (size // 2, size // 2, radius))
    result = utils.tensor_gaussian_blur_mask(mask, feather)
    before = blurred(mask, 30, 10.0)
    assert result[0, size // 2, size // 2, 0] >= before[0, size // 2, size // 2, 0] - 1e-4
    assert soft_width(result, size // 2) >= soft_width(before, size // 2)


@pytest.mark.parametrize("margin", [20, 40, 80])
@pytest.mark.parametrize("feather", [100, 400])
def test_feather_stops_before_the_border_of_the_crop(utils, margin, feather):
    mask = box(400 + 2 * margin, margin)
    result = utils.tensor_gaussian_blur_mask(mask, feather)
    before = blurred(mask, 30, 10.0)
    assert border(result) <= border(before) + 1e-5
    assert soft_width(result, 200 + margin) >= soft_width(before, 200 + margin)


def test_feather_reaches_as_far_as_it_says_from_a_mask_on_the_border(utils):
    mask = torch.zeros(900, 900)
    mask[:450, :300] = 1
    torch.testing.assert_close(utils.tensor_gaussian_blur_mask(mask, 100), blurred(mask, 100, 45.0), rtol=0, atol=1e-5)


def test_feather_keeps_the_middle_of_every_part(utils):
    mask = disks(1024, 1024, (300, 500, 150), (800, 500, 60))
    result = utils.tensor_gaussian_blur_mask(mask, 100)
    assert result[0, 500, 300, 0] > 0.9999
    assert result[0, 500, 800, 0] > 0.9999
    assert soft_width(result, 500) > soft_width(blurred(mask, 30, 10.0), 500)


def test_feather_keeps_the_middle_in_every_mask_of_a_batch(utils):
    masks = torch.stack([disks(640, 640, (320, 320, 150)), disks(640, 640, (320, 320, 60))])
    result = utils.tensor_gaussian_blur_mask(masks, 100)
    assert result[:, 320, 320, 0].min() > 0.9999


@pytest.mark.parametrize("strength", [1.0, 0.4])
def test_feather_keeps_the_middle_of_a_mask_that_is_soft_already(utils, strength):
    mask = strength * blurred(disks(900, 900, (450, 450, 90)), 90, 30.0)[0, ..., 0]
    result = utils.tensor_gaussian_blur_mask(mask, 100)
    assert result[0, 450, 450, 0] >= 0.988 * blurred(mask, 30, 10.0)[0, 450, 450, 0]


@pytest.mark.parametrize("feather", [100, 1024])
def test_feather_above_30_on_a_mask_thinner_than_60_is_feather_30(utils, feather):
    mask = disks(400, 400, (200, 200, 25))
    torch.testing.assert_close(utils.tensor_gaussian_blur_mask(mask, feather), blurred(mask, 30, 10.0), rtol=0, atol=1e-5)


@pytest.mark.parametrize("sigma", [1.0, 10.0, 50.0])
def test_a_given_sigma_is_used_as_it_is(utils, sigma):
    mask = disks(900, 900, (450, 450, 150))
    torch.testing.assert_close(utils.tensor_gaussian_blur_mask(mask, 100, sigma), blurred(mask, 100, sigma), rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (7, 7), (40, 300), (150, 150), (201, 201), (202, 202)])
@pytest.mark.parametrize("feather", [30, 100, 1024])
def test_feather_on_any_size(utils, shape, feather):
    ones = utils.tensor_gaussian_blur_mask(torch.ones(shape), feather)
    torch.testing.assert_close(ones, torch.ones(1, *shape, 1))
    half = torch.ones(shape)
    half[:, shape[1] // 2:] = 0
    result = utils.tensor_gaussian_blur_mask(half, feather)
    assert result.shape == (1, *shape, 1)
    assert result.min() >= 0 and result.max() <= 1 + 1e-5
    assert utils.tensor_gaussian_blur_mask(torch.zeros(shape), feather).abs().max() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA or ROCm GPU")
def test_feather_above_30_blurs_on_the_gpu_when_the_option_is_on(utils):
    mask = box(900, 250)
    on_cpu = utils.tensor_gaussian_blur_mask(mask, 100)
    config.cached_config["gpu_gaussian_blur"] = True
    utils.comfy.model_management.get_torch_device.return_value = torch.device("cuda:0")
    result = utils.tensor_gaussian_blur_mask(mask, 100)
    assert utils.comfy.model_management.get_torch_device.call_count == 1
    assert result.device == mask.device
    torch.testing.assert_close(result, on_cpu, rtol=0, atol=1e-5)
