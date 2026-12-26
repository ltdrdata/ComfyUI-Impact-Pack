"""split.py: one sampling against the same sampling split into nodes, more cases. The denoiser mixes every cell with its neighbours, so anything a node keeps to itself shows.
Prints the largest difference of the two results; a finished picture has a spread of about 5. Columns:
A  RegionalSamplerAdvanced 0..20 = 0..5 + 5..20            A3 the same in three nodes, 0..5 + 5..12 + 12..20
B  RegionalSampler(base_only_steps 2) = base sampler 0..2 + RegionalSamplerAdvanced 2..20       B3 = base 0..2 + advanced 2..8 + advanced 8..20
C  RegionalSampler(base_only_steps 0) = RegionalSamplerAdvanced(add_noise)"""
import itertools
from test_node_inputs import *


class Coupled:
    def __init__(self, sampler):
        model, *others = sampler.params
        model = model.clone()
        model.set_model_unet_function_wrapper(self.mix)
        sampler.params = (model, *others)

    def mix(self, apply_model, args):
        out = apply_model(args["input"], args["timestep"], **args["c"])
        return torch.lerp(out, torch.nn.functional.avg_pool2d(out, 5, stride=1, padding=2, count_include_pad=False), 0.5)


CASES = {"1.0": [(LEFT_HALF, 1.0)], "1.1": [(LEFT_HALF, 1.1)], "2.0": [(LEFT_HALF, 2.0)], "4.5": [(LEFT_HALF, 4.5)], "0.7": [(LEFT_HALF, 0.7)],
         "1.0 and 2.0": [(FIRST_QUARTER, 1.0), (SECOND_QUARTER, 2.0)], "2.0 and 1.5": [(FIRST_QUARTER, 2.0), (SECOND_QUARTER, 1.5)], "1.2 and 2.0": [(FIRST_QUARTER, 1.2), (SECOND_QUARTER, 2.0)],
         "2.0 under 1.0": [(slice(0, 8), 2.0), (slice(2, 16), 1.0)], "narrow 3.0": [(slice(8.5, 9.5), 3.0)], "0.7 and 2.0": [(FIRST_QUARTER, 0.7), (SECOND_QUARTER, 2.0)]}


def test_measure(pack, monkeypatch, ideal_sampler):
    def samplers(regions, name, region_name):
        made = [ideal_sampler(name, "karras")] + [ideal_sampler(region_name, "karras", sigma_factor=factor) for _, factor in regions]
        for sampler in made:
            Coupled(sampler)
        return made[0], [(columns, sampler) for (columns, _), sampler in zip(regions, made[1:])]

    empty = lambda: {"samples": torch.zeros(1, 4, 32, 32)}
    go = lambda latent, base, prompts, start, end, overlap, add_noise=False: go_on_with_regions(pack, monkeypatch, latent, base, prompts, start, end, add_noise=add_noise, overlap_factor=overlap)
    diff = lambda a, b: (a - b).abs().max().item()
    print()
    worst = [0.0] * 5
    for (case, regions), (name, region_name), overlap in itertools.product(CASES.items(), (("euler", "euler"), ("dpmpp_2m", "dpmpp_2m"), ("euler", "dpmpp_sde")), (0, 10, 32)):
        row = []
        base, prompts = samplers(regions, name, region_name)
        one = go(empty(), base, prompts, 0, 20, overlap, True)["samples"]
        row.append(diff(one, go(go(empty(), base, prompts, 0, 5, overlap, True), base, prompts, 5, 20, overlap)["samples"]))
        row.append(diff(one, go(go(go(empty(), base, prompts, 0, 5, overlap, True), base, prompts, 5, 12, overlap), base, prompts, 12, 20, overlap)["samples"]))
        base, prompts = samplers(regions, name, region_name)
        single = sample_with_regions(pack, monkeypatch, base, prompts, base_only_steps=2, overlap_factor=overlap)
        first = base.sample_advanced(True, 1, 20, empty(), 0, 2, True)
        row.append(diff(single, go(first, base, prompts, 2, 20, overlap)["samples"]))
        row.append(diff(single, go(go(first, base, prompts, 2, 8, overlap), base, prompts, 8, 20, overlap)["samples"]))
        base, prompts = samplers(regions, name, region_name)
        row.append(diff(sample_with_regions(pack, monkeypatch, base, prompts, base_only_steps=0, overlap_factor=overlap),
                        sample_with_regions(pack, monkeypatch, base, prompts, node="RegionalSamplerAdvanced", overlap_factor=overlap)))
        worst = [max(a, b) for a, b in zip(worst, row)]
        print(f"SPLIT {case:14} {name + '/' + region_name:18} overlap {overlap:2} | " + " ".join(f"{label} {value:9.2e}" for label, value in zip(("A", "A3", "B", "B3", "C"), row)) + ("   <- differs" if max(row) > 0 else ""))
    print("WORST " + " ".join(f"{label} {value:9.2e}" for label, value in zip(("A", "A3", "B", "B3", "C"), worst)))
