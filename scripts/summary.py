"""summary.py <out dir of take-cpu.sh>: the tables of results.txt from the lines that the measuring files printed"""
import re, sys
out = sys.argv[1]
def lines(name): return [line.rstrip("\n") for line in open(f"{out}/{name}")]
def last(name): return lines(name)[-1]

print("Exact denoiser on the CPU, 20 steps, the real nodes and the real sampling code of ComfyUI. base = Main, change = this PR.")
print()
print("1. One sampling against the same sampling cut into nodes (split.py): combinations of regions, samplers and overlap_factor whose results are not exactly equal, and the largest difference (a finished picture has a spread of about 5)")
print("   A  RegionalSamplerAdvanced 0..20 against 0..5 + 5..20          A3 against 0..5 + 5..12 + 12..20")
print("   B  RegionalSampler with base_only_steps 2 against its base sampler 0..2 + RegionalSamplerAdvanced 2..20          B3 against base 0..2 + 2..8 + 8..20")
print("   C  RegionalSampler with base_only_steps 0 against RegionalSamplerAdvanced with add_noise")
for side in ("base", "change"):
    rows = [dict(zip(("A", "A3", "B", "B3", "C"), map(float, re.findall(r"(?:A3|B3|A|B|C)\s+([\d.e+-]+)", line.split("|")[1])))) for line in lines(f"split-{side}.txt") if line.startswith("SPLIT")]
    print(f"   {side:7} of {len(rows)}: " + "   ".join(f"{column} {sum(row[column] > 0 for row in rows):2} ({max(row[column] for row in rows):.2e})" for column in ("A", "A3", "B", "B3", "C")))
print()
print("2. A RegionalSamplerAdvanced 0..k that returns its leftover noise, finished by one plain sampler (handover_factors.py, sampler euler): the noise that the model of the plain sampler is given in the region in its first call over the noise it is told, and the spread of the finished region (the same region finished by RegionalSamplerAdvanced: about 5.05)")
print(f"   {'sigma_factor, step k':24} {'base':>16} {'change':>16}")
rows = {}
for side in ("base", "change"):
    for line in lines(f"handover-factors-{side}.txt"):
        found = re.match(r"HANDOFF (\S+)\s+factor\s+([\d.]+) at step\s+(\d+) \| given/told region\s+([\d.]+) .*finished spread region\s+([\d.]+)", line)
        if found and found[1] == "euler": rows.setdefault((float(found[2]), int(found[3])), {})[side] = f"{found[4]} / {found[5]}"
for (factor, step), row in sorted(rows.items()):
    print(f"   {f'{factor}, {step}':24} {row['base']:>16} {row['change']:>16}")
print()
print("3. The same over more regions, samplers and overlap_factor (handover.py): conditions in which a model is given 1.2 times the noise it is told or more, and the largest value")
print("   PLAIN  finished by a plain sampler     OTHER  finished by a RegionalSamplerAdvanced with other regions     MIXED  RegionalSamplerAdvanced, a plain sampler, RegionalSamplerAdvanced")
for side in ("base", "change"):
    parts = []
    for kind in ("PLAIN", "OTHER", "MIXED"):
        values = [float(re.search(r"given/told\s+([\d.]+)", line)[1]) for line in lines(f"handover-{side}.txt") if line.startswith(kind)]
        parts.append(f"{kind} {sum(value >= 1.2 for value in values):3} of {len(values)} ({max(values):.2f})")
    print(f"   {side:7} " + "   ".join(parts))
print()
print("4. tests/test_node_inputs.py")
print(f"   the test file of the base on the base:     {last('own-tests-on-base.txt')}")
print(f"   the test file of the change on the base:   {last('new-tests-on-base.txt')}")
print(f"   the test file of the change on the change: {last('new-tests-on-change.txt')}")
