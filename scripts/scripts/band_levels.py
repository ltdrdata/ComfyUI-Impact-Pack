"""band_levels.py: noise given / noise told to the model of the base sampler and to the one of the region, step by step, in the band that overlap_factor adds around a region.
The model is the exact denoiser of tests/test_node_inputs.py, whose helpers it uses. Run with printed.sh."""
import pytest
import test_node_inputs as t
from test_node_inputs import pack, ideal_sampler  # noqa: F401


def shown(levels):
    return " ".join(f"{v:.2f}" for v in levels[:8]) + f"   highest {max(levels):.2f}"


@pytest.mark.parametrize("overlap_factor", [10, 32])
@pytest.mark.parametrize("node", ["RegionalSampler", "RegionalSamplerAdvanced"])
@pytest.mark.parametrize("factor", [1.0, 2.0, 4.5])
def test_one_node(pack, monkeypatch, ideal_sampler, node, factor, overlap_factor):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras", sigma_factor=factor)
    given_base, given_region = t.ModelInputs(base), t.ModelInputs(region)
    t.sample_with_regions(pack, monkeypatch, base, [(t.LEFT_HALF, region)], node=node, overlap_factor=overlap_factor)
    band = slice(16, 17 if overlap_factor == 10 else 18)
    print(f"\nLEVELS one node, {node}, region {factor}, overlap_factor {overlap_factor}, band: base   {shown(given_base.noise_levels(band))}")
    print(f"LEVELS one node, {node}, region {factor}, overlap_factor {overlap_factor}, band: region {shown(given_region.noise_levels(band))}")
