"""broken_copies.py <pack folder> <work dir> <out.txt>: tests/test_node_inputs.py of the change against copies of its code with one thing broken, to see that the tests notice it.
A copy whose text is not found once (or as often as the list says) is reported as NOT APPLIED. PYTHON and IMPACT_COMFY_ROOT come from the environment."""
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PACK, WORK, OUT = map(Path, sys.argv[1:4])
S, P = "special_samplers.py", "impact_sampling.py"
RS_BASE = "shown_latent = show_regions_at_noise_of(base_sampler, new_latent_image, inv_mask, sampled_regions, adv_steps, i)"
RA_BASE = RS_BASE.replace("adv_steps", "steps")
RS_REG = "shown_latent = show_regions_at_noise_of(regional_prompt.sampler, new_latent_image, region_mask, sampled_regions, adv_steps, i)"
RA_REG = RS_REG.replace("adv_steps", "steps")
ANY = "    if not any(is_noisier(carried, told) for _, _, _, carried in sampled_regions.values()):\n        return latent\n"
EACH = "        if is_noisier(carried, told):"
DEF = "def show_regions_at_noise_of(sampler, latent, mask, sampled_regions, steps, step):\n"
DEF_BASE = "def show_regions_at_noise_of(sampler, latent, mask, sampled_regions, steps, step, base_sampler=None):\n"
WITH_BASE = [(DEF, DEF_BASE), (RS_REG, RS_REG[:-1] + ", base_sampler)"), (RA_REG, RA_REG[:-1] + ", base_sampler)")]
MEAN = "geometric_mean = (named * named_by_base) ** 0.5"
JUDGE = "if j in sampled_regions and not has_noise_of_region(latent_image, *sampled_regions[j], base_sampler, steps, step):"
CB = "regional_prompt.sampler, region_mask, steps, i + 1)"; CBR = CB.replace(" steps", " adv_steps")
ASK = "        sampler.sample_advanced(False, noise_seed, steps, dict(latent_image, noise_mask=region_mask), step, step + 1, True, recovery_mode=\"DISABLE\",\n                                callback=keep_picture(sampled_regions, j, sampler, region_mask, steps, step))\n"
EROSION = "        region_mask = regional_prompt.get_mask_erosion(overlap_factor).squeeze(0).squeeze(0)\n        sampler.sample"
SAMPLE = "keep_picture(sampled_regions, j, regional_prompt.sampler, region_mask, %s, i + 1))\n                    new_latent_image = composite"
SCALE = "    model_sampling = model.get_model_object(\"model_sampling\")\n    return model_sampling"
# (what is broken, file, [(old, new)], how many times each old is there)
M = [
 ("nothing broken", S, [], 1),
 ("true content not put back", S, [("if shown is before and not sampler", "if not sampler")], 1),
 ("a later region with less noise left out", S, [("        shown = composite_masked(shown, region, region_mask)", "        if region is not latent: shown = composite_masked(shown, region, region_mask)")], 1),
 ("regions in reverse order", S, [("for model, region_mask, x0, carried in sampled_regions.values():", "for model, region_mask, x0, carried in reversed(list(sampled_regions.values())):")], 1),
 ("sigmas, not the scale of the leftover noise", S, [(SCALE, "    return sigma\n" + SCALE)], 1),
 ("picture left in the space of the model", S, [("model.model.process_latent_out(x0.to(latent['samples']))", "x0.to(latent['samples'])")], 1),
 ("only the picture shown", S, [("(told / carried).item()", "0.0")], 1),
 ("sigma_at past the end", P, [("sigmas[min(step, len(sigmas) - 1)]", "sigmas[step]")], 1),
 ("RegionalSampler: the base is shown the latent as it is", S, [(RS_BASE, "shown_latent = new_latent_image")], 1),
 ("RegionalSamplerAdvanced: the base is shown the latent as it is", S, [(RA_BASE, "shown_latent = new_latent_image")], 1),
 ("the own area of the caller replaced too", S, [("return replace_outside_of_mask(latent, shown, mask)", "return shown")], 1),
 ("callback not handed to the second sampling of a step", P, [("noise=noise_outside_the_mask, callback=callback,", "noise=noise_outside_the_mask,")], 1),
 ("callback handed to the second sampling only", P, [("noise=noise, callback=callback, scheduler_func=self.scheduler_func,", "noise=noise, scheduler_func=self.scheduler_func,")], 1),
 ("picture of the first step kept for the whole run", S, [("sampled_regions[region] = model, mask, x0,", "_, _, x0, _ = sampled_regions.get(region, (0, 0, x0, 0)); sampled_regions[region] = model, mask, x0,")], 1),
 ("every region keeps the slot of the first", S, [("sampled_regions[region] = ", "sampled_regions[1] = ")], 1),
 ("regions below the caller raised to it", S, [(ANY, ""), (EACH, "        if carried > 0:")], 1),
 ("RegionalSampler: a region is shown the latent as it is", S, [(RS_REG, "shown_latent = new_latent_image")], 1),
 ("RegionalSamplerAdvanced: a region is shown the latent as it is", S, [(RA_REG, "shown_latent = new_latent_image")], 1),
 ("every region is shown the others at the noise the base is told", S, [(RS_REG, RS_REG.replace("regional_prompt.sampler", "base_sampler")), (RA_REG, RA_REG.replace("regional_prompt.sampler", "base_sampler"))], 1),
 ("a region below the base is shown a noisier one at the noise of the base", S, WITH_BASE + [("(told / carried).item()", "(told / carried).item() if base_sampler is None else (torch.minimum(carried, torch.maximum(told, leftover_noise_scale(base_sampler.params[0], base_sampler.sigma_at(steps, step)))) / carried).item()")], 1),
 ("the area of the base raised for a region above it", S, WITH_BASE + [("    if not sampled_regions:\n        return latent\n\n    # A model is given", "    if base_sampler is not None and sampler.sigma_at(steps, step) > base_sampler.sigma_at(steps, step):\n        m = comfy.utils.reshape_mask(mask, latent['samples'].shape) > 0\n        latent = dict(latent, samples=torch.where(m, latent['samples'], latent['samples'] * (sampler.sigma_at(steps, step) / base_sampler.sigma_at(steps, step)).item()))\n    if not sampled_regions:\n        return latent\n\n    # A model is given")], 1),
 ("RegionalSampler: level of the step before for a region that has sampled this step", S, [(CBR, CBR.replace("i + 1", "i"))], 2),
 ("hand-over adds noise by sigma alone", S, [("    if not is_noisier(named, carried):\n        return latent\n", "")], 1),
 ("hand-over adds nothing from a sigma of 1 up", S, [("    if not is_noisier(named, carried):", "    if not is_noisier(named, carried) or (sigma >= 1 and leftover_noise_scale(model, sigma) != sigma):")], 1),
 ("a sampler with a sigma above 1 on a flow model left out of the rule", S, [("torch.zeros_like(sigma))).abs()", "torch.zeros_like(sigma)))")], 1),
 ("regions of a continued latent not asked", S, [("        if not add_noise:\n            sampled_regions, regions_with_noise_of_base = pictures", "        if False:\n            sampled_regions, regions_with_noise_of_base = pictures")], 1),
 ("a continued latent always taken for one of this node", S, [(JUDGE, "if False:")], 1),
 ("a continued latent always taken for one of a plain sampler", S, [(JUDGE, "if j in sampled_regions:")], 1),
 ("a region with the noise of the base followed after its first step", S, [("callback=None if j in regions_with_noise_of_base else keep_picture", "callback=keep_picture")], 1),
 ("the latent of the step that asks for the picture kept", S, [(ASK, ASK.replace("        sampler.sample", "        latent_image['samples'] = sampler.sample", 1).rstrip("\n") + "['samples']\n"), ("(regional_prompts, base_sampler, latent_image, overlap_factor, noise_seed, steps, start_at_step)", "(regional_prompts, base_sampler, new_latent_image, overlap_factor, noise_seed, steps, start_at_step)")], 1),
 ("RegionalSamplerAdvanced: level of the step before for a region that has sampled this step", S, [(CB, CB.replace("i + 1", "i"))], 2),
 ("continued: pictures filed under the wrong region (numbered from 0)", S, [("enumerate(regional_prompts, 1)", "enumerate(regional_prompts)")], 1),
 ("continued: only the first region asked", S, [("enumerate(regional_prompts, 1)", "enumerate(regional_prompts[:1], 1)")], 1),
 ("continued: overlap_factor left out of the mask", S, [(EROSION, EROSION.replace("overlap_factor", "0"))], 1),
 ("continued: border at the noise of the region", S, [(MEAN, "geometric_mean = named * 0.95")], 1),
 ("continued: border at the noise of the base", S, [(MEAN, "geometric_mean = named_by_base * 1.05")], 1),
 ("continued: arithmetic mean", S, [(MEAN, "geometric_mean = (named + named_by_base) / 2")], 1),
 ("continued: measured over the whole latent", S, [("noise[inside.expand_as(noise)].std()", "noise.std()")], 1),
 ("continued: every region asked, also those not above the base", S, [("        if sampler.sigma_at(steps, step) <= base_sampler.sigma_at(steps, step):\n            continue\n", "")], 1),
 ("continued: latent measured in the space outside the model", S, [("noise = model.model.process_latent_in(latent['samples'])", "noise = latent['samples']")], 1),
 ("infinite noise not left out", S, [("return than < scale < math.inf", "return than < scale")], 1),
 ("outside taken back only when something else was shown (noise of an SDE sampler stays there)", S, [("if shown is before and not sampler.adds_noise_in_each_step()", "if shown is before")], 1),
 ("RegionalSampler add_noise: picture of the region not kept", S, [("callback=" + SAMPLE % "adv_steps", "callback=None)\n                    new_latent_image = composite")], 1),
 ("RegionalSamplerAdvanced add_noise: picture of the region not kept", S, [("callback=" + SAMPLE % "steps", "callback=None)\n                    new_latent_image = composite")], 1),
]


def run(k):
    name, file, pairs, times = M[k]
    copy = WORK / f"broken{k}"
    shutil.copytree(PACK, copy)
    try:
        code = copy / "modules/impact" / file
        text = code.read_text()
        for old, new in pairs:
            if text.count(old) != times:
                return f"NOT APPLIED  {name}"
            text = text.replace(old, new)
        compile(text, file, "exec")
        code.write_text(text)
        result = subprocess.run([os.environ["PYTHON"], "-m", "pytest", "-c", "pytest.ini", "-p", "no:cacheprovider", "-W", "ignore", "test_node_inputs.py", "-q", "--show-capture=no"], cwd=copy / "tests", capture_output=True, text=True).stdout
    finally:
        shutil.rmtree(copy)
    failed = {re.split(r"[\[ ]", line.split("::")[1])[0] for line in result.splitlines() if line.startswith("FAILED")}
    last = re.sub(r" in [0-9.]+s.*", "", result.strip().splitlines()[-1])
    return f"{'noticed' if failed else 'NOT NOTICED' if pairs else 'whole'}  {name}: {last}" + "".join(f"\n    {test}" for test in sorted(failed))


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        lines = list(pool.map(run, range(len(M))))
    counts = {word: sum(line.startswith(word) for line in lines) for word in ("noticed", "NOT NOTICED", "NOT APPLIED")}
    OUT.write_text(f"{counts}\n" + "\n".join(lines) + "\n")
    print(counts)
