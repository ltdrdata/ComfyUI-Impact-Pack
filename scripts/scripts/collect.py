"""collect.py <run dir> <publication dir>: the files to publish, with evidence-manifest.json (their sha256): the sheets, the numbers, the outputs of the tests (with every record that lies in <run dir>/tests), the scripts, and the pictures that sheets.py names, as the server saved them.
PRIVATE_WORDS is a regular expression that no file may match: the text files, the text that ComfyUI stores inside a picture, and the bytes of a picture. Exit 1 when one does."""
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

import sheets

run, out, here = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).resolve().parent
shutil.rmtree(out, ignore_errors=True)
files = {f"{name}.png": run / f"{name}.png" for name in sheets.SHEETS} | {name: run / name for name in ("results.txt", "results.json", "code.json")}
files |= {f"tests/{f.name}": f for f in sorted((run / "tests").glob("*.txt")) if not f.name.startswith("band-")}
files |= {"scripts/take-all.sh": here.parent / "take-all.sh"} | {f"scripts/scripts/{f.name}": f for f in sorted(here.iterdir()) if f.is_file()} | {f"scripts/input/{f.name}": f for f in sorted((here.parent / "input").iterdir())}
files |= {f"pictures/{name.replace('/', '-')}-{side}.png": run / side / f"{name}.png" for name in sheets.ORIGINALS for side in ("base", "change")}
for name, file in files.items():
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(file, out / name)
private = re.compile(os.environ["PRIVATE_WORDS"], re.I)
in_bytes = re.compile("|".join(w for w in os.environ["PRIVATE_WORDS"].split("|") if "\\b" not in w).encode(), re.I)  # without the short words, which the bytes of a picture hold by chance


def words(file):
    if file.suffix != ".png":
        return private.findall(file.read_text())
    return private.findall(" ".join(str(v) for v in Image.open(file).info.values())) + in_bytes.findall(file.read_bytes())


refused = {name: sorted({str(w) for w in found}) for name in files if (found := words(out / name) + private.findall(name))}
(out / "evidence-manifest.json").write_text(json.dumps({name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in sorted(files)}, indent=1) + "\n")
size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
print(len(files) + 1, "files,", round(size, 1), "MB, with a private word:", refused or "none")
sys.exit(bool(refused))
