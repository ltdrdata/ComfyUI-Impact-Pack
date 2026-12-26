"""collect.py <cpu out dir> <gpu publication dir> <scripts dir> <base folder> <change folder> <publication dir>: the files to publish, with code.json and evidence-manifest.json.
A base or change folder is an exported copy of the pack with its commit in <folder>.commit. No published file may match the expression in PRIVATE_WORDS, and no picture may hold text."""
import hashlib, json, os, re, shutil, sys
cpu, gpu, scripts, base, change, out = sys.argv[1:]
private = re.compile(os.environ["PRIVATE_WORDS"].encode(), re.I)
in_pixels = re.compile("|".join(word for word in os.environ["PRIVATE_WORDS"].split("|") if r"\b" not in word).encode(), re.I)  # without the short words, which the bytes of a picture hold by chance
if os.path.exists(out): shutil.rmtree(out)
os.makedirs(out + "/tests"); os.makedirs(out + "/cpu"); os.makedirs(out + "/scripts")
for name in os.listdir(cpu):
    folder = "" if name == "results.txt" else "tests/" if "tests-on" in name else "cpu/"
    shutil.copy(f"{cpu}/{name}", f"{out}/{folder}{name}")
for name in ("take-cpu.sh", "split.py", "handover.py", "handover_factors.py", "summary.py"):
    shutil.copy(f"{scripts}/{name}", f"{out}/scripts/{name}")
shutil.copy(__file__, out + "/scripts/collect.py")
for name in sorted(os.listdir(gpu)):
    source, target = f"{gpu}/{name}", f"{out}/{'scripts/gpu' if name == 'scripts' else name}"
    shutil.copytree(f"{source}/gpu" if name == "scripts" else source, target) if os.path.isdir(source) else shutil.copy(source, target)
changed = ("modules/impact/special_samplers.py", "tests/test_node_inputs.py")
def sha256(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()
code = {side: {"commit": open(folder.rstrip("/") + ".commit").read().strip(), "files": {name: sha256(f"{folder}/{name}") for name in changed}} for side, folder in (("base", base), ("change", change))}
json.dump(code, open(out + "/code.json", "w"), indent=1)
files = sorted(os.path.relpath(os.path.join(folder, name), out) for folder, _, names in os.walk(out) for name in names)
for name in files:
    data = open(f"{out}/{name}", "rb").read()
    if name.endswith(".png"):
        assert not re.search(rb"tEXt|iTXt|zTXt", data), f"{name}: text stored in the picture"
    found = (in_pixels if name.endswith(".png") else private).search(data) or private.search(name.encode())
    assert not found, f"{name}: {found[0]!r}"
json.dump({name: sha256(f"{out}/{name}") for name in files}, open(out + "/evidence-manifest.json", "w"), indent=1)
print(len(files) + 1, "files,", sum(os.path.getsize(f"{out}/{name}") for name in files) // 1024, "KiB")
