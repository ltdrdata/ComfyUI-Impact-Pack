"""band_levels.py: noise given / noise told to the model of the base sampler, step by step, in the band that overlap_factor 10 adds beside a region with sigma_factor 4.5, as beside the sofa. RegionalSampler, karras, 20 steps.
The model is the exact denoiser of tests/test_node_inputs.py, whose helpers it uses. Run with printed.sh."""
import test_node_inputs as t
from test_node_inputs import pack, ideal_sampler  # noqa: F401


def test_the_band_beside_a_region(pack, monkeypatch, ideal_sampler):
    base, region = ideal_sampler(scheduler="karras"), ideal_sampler(scheduler="karras", sigma_factor=4.5)
    given = t.ModelInputs(base)
    t.sample_with_regions(pack, monkeypatch, base, [(t.LEFT_HALF, region)], node="RegionalSampler", overlap_factor=10)
    print(f"\nLEVELS {max(given.noise_levels(slice(16, 17))):.2f}")
