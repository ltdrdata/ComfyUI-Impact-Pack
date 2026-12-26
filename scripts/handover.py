"""handover.py: what a latent that RegionalSamplerAdvanced returns with leftover noise is to whatever takes it next. Exact denoiser, 20 steps, 2-column windows.
PLAIN   0..k by RegionalSamplerAdvanced, k..20 by one plain sampler: the most noise the plain model is given over told in its first call, and the widest finished spread (a picture: about 5.1).
OTHER   0..5 by RegionalSamplerAdvanced, 5..20 by a RegionalSamplerAdvanced with other regions: the most any model is given over told, the widest finished spread.
MIXED   0..5 by RegionalSamplerAdvanced, 5..10 by a plain sampler with leftover noise, 10..20 by RegionalSamplerAdvanced with the same regions: the same two numbers."""
import itertools
from test_node_inputs import *

WINDOWS = [slice(c, c + 2) for c in range(0, 32, 2)]
REGIONS = {"2.0": [(LEFT_HALF, 2.0)], "1.0": [(LEFT_HALF, 1.0)], "1.0 and 2.0": [(FIRST_QUARTER, 1.0), (SECOND_QUARTER, 2.0)], "2.0 and 1.5": [(FIRST_QUARTER, 2.0), (SECOND_QUARTER, 1.5)],
           "2.0 under 1.0": [(slice(0, 8), 2.0), (slice(2, 16), 1.0)], "narrow 3.0": [(slice(8.5, 9.5), 3.0)], "4.5": [(LEFT_HALF, 4.5)]}


def test_measure(pack, monkeypatch, ideal_sampler):
    empty = lambda: {"samples": torch.zeros(1, 4, 32, 32)}
    go = lambda latent, base, prompts, start, end, overlap, add_noise=False: go_on_with_regions(pack, monkeypatch, latent, base, prompts, start, end, add_noise=add_noise, overlap_factor=overlap)
    widest = lambda samples: max(samples[..., window].std().item() for window in WINDOWS)

    def samplers(regions, name, region_name):
        return ideal_sampler(name, "karras"), [(columns, ideal_sampler(region_name, "karras", sigma_factor=factor)) for columns, factor in regions]

    print()
    for (case, regions), (name, region_name), overlap, k in itertools.product(REGIONS.items(), (("euler", "euler"), ("dpmpp_2m", "dpmpp_2m"), ("euler", "dpmpp_sde")), (0, 10, 32), (5, 10)):
        base, prompts = samplers(regions, name, region_name)
        latent = go(empty(), base, prompts, 0, k, overlap, True)
        plain = ideal_sampler(name, "karras")
        given = ModelInputs(plain)
        result = plain.sample_advanced(False, 1, 20, latent, k, 20, False)["samples"]
        most = max(given.noise_levels(window)[0] for window in WINDOWS)
        print(f"PLAIN {case:14} {name + '/' + region_name:18} overlap {overlap:2} at step {k:2} | given/told {most:5.2f} | finished {widest(result):5.2f}" + ("   <- above" if most > 1.2 else ""))

    others = {"factor 2.0 -> 1.0": [(LEFT_HALF, 1.0)], "factor 2.0 -> 3.0": [(LEFT_HALF, 3.0)], "left -> right half": [(RIGHT_HALF, 2.0)], "left half -> quarter": [(FIRST_QUARTER, 2.0)],
              "one region -> two": [(FIRST_QUARTER, 2.0), (SECOND_QUARTER, 2.0)]}
    for (case, later), (name, region_name), overlap in itertools.product(others.items(), (("euler", "euler"), ("dpmpp_2m", "dpmpp_2m")), (0, 10)):
        base, prompts = samplers(REGIONS["2.0"], name, region_name)
        latent = go(empty(), base, prompts, 0, 5, overlap, True)
        base, prompts = samplers(later, name, region_name)
        given = [ModelInputs(sampler) for sampler in (base, *(sampler for _, sampler in prompts))]
        result = go(latent, base, prompts, 5, 20, overlap)["samples"]
        most = max(max(inputs.noise_levels(window)) for inputs in given for window in WINDOWS)
        print(f"OTHER {case:22} {name + '/' + region_name:18} overlap {overlap:2} | given/told {most:5.2f} | finished {widest(result):5.2f}" + ("   <- above" if most > 1.2 else ""))

    for (case, regions), (name, region_name), overlap in itertools.product(REGIONS.items(), (("euler", "euler"), ("dpmpp_2m", "dpmpp_2m")), (0, 10)):
        base, prompts = samplers(regions, name, region_name)
        latent = go(empty(), base, prompts, 0, 5, overlap, True)
        plain = ideal_sampler(name, "karras")
        given = [ModelInputs(plain)]
        latent = plain.sample_advanced(False, 1, 20, latent, 5, 10, True)
        given += [ModelInputs(sampler) for sampler in (base, *(sampler for _, sampler in prompts))]
        result = go(latent, base, prompts, 10, 20, overlap)["samples"]
        most = max(max(inputs.noise_levels(window)) for inputs in given for window in WINDOWS)
        print(f"MIXED {case:14} {name + '/' + region_name:18} overlap {overlap:2} | given/told {most:5.2f} | finished {widest(result):5.2f}" + ("   <- above" if most > 1.2 else ""))
