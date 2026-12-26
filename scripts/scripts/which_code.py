"""which_code.py <dir> <out.json>: which code the sides are: the commit, and the git blob of every file of the node code that differs between the base and the change. PICTURES_NOTE, when it is set, is kept beside them."""
import hashlib
import json
import os
import sys
from pathlib import Path

root, code = Path(sys.argv[1]), {}
for side in ("before", "base", "change"):
    files = {}
    for file in sorted((root / side / "modules/impact").rglob("*.py")):
        data = file.read_bytes()
        files[str(file.relative_to(root / side))] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    code[side] = {"commit": (root / f"{side}.commit").read_text().strip(), "files": files}
differ = [f for f in sorted(set(code["base"]["files"]) | set(code["change"]["files"])) if code["base"]["files"].get(f) != code["change"]["files"].get(f)]
for side in code.values():
    side["files"] = {f: side["files"].get(f) for f in differ}
Path(sys.argv[2]).write_text(json.dumps({**code, "files": "the files of modules/impact that differ between the base and the change, with their git blobs"} | ({"pictures": note} if (note := os.environ.get("PICTURES_NOTE")) else {}), indent=1) + "\n")
