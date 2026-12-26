"""handover_factors.py: a RegionalSamplerAdvanced 0..k that returns its leftover noise, finished by one plain sampler k..20 with the same exact model
(the call a KSamplerAdvanced makes: no added noise, the schedule of 20 steps from step k).
Prints for the region (left half) and the rest: the noise the model of the plain sampler is given in its first call over the noise it is told,
and the spread of the finished result, where 1.0 is a finished picture. The last column is the region finished by RegionalSamplerAdvanced itself."""
from test_node_inputs import *


def test_measure(pack, monkeypatch, ideal_sampler):
    empty = lambda: {"samples": torch.zeros(1, 4, 32, 32)}
    print()
    for name in ("euler", "dpmpp_2m"):
        for factor in (1.0, 1.1, 1.5, 2.0, 0.7):
            for k in (5, 10, 15):
                base, region = ideal_sampler(name, "karras"), ideal_sampler(name, "karras", sigma_factor=factor)
                regions = [(LEFT_HALF, region)]
                whole = go_on_with_regions(pack, monkeypatch, empty(), base, regions, 0, add_noise=True)["samples"]
                latent = go_on_with_regions(pack, monkeypatch, empty(), base, regions, 0, k, add_noise=True)
                plain = ideal_sampler(name, "karras")
                given = ModelInputs(plain)
                result = plain.sample_advanced(False, 1, 20, latent, k, 20, False)["samples"]
                print(f"HANDOFF {name:9} factor {factor:3} at step {k:2} | given/told region {given.noise_levels(LEFT_HALF)[0]:5.2f} rest {given.noise_levels(RIGHT_HALF)[0]:5.2f}"
                      f" | finished spread region {result[..., LEFT_HALF].std().item():5.2f} rest {result[..., RIGHT_HALF].std().item():5.2f}"
                      f" | by RegionalSamplerAdvanced region {whole[..., LEFT_HALF].std().item():5.2f}")
