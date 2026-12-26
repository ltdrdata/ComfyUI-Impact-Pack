#!/bin/bash
# tests.sh <pack folder> <out file>: every Python test file of the pack that needs no browser, one pytest process for each file, then the JS tests.
# Needs COMFY (a ComfyUI checkout), TUTORIALS (a ComfyUI-extension-tutorials checkout), PYTHON and NODE (Node 24).
set -euo pipefail
pack=$(cd "$1" && pwd); out=$2; : > "$out"
export PYTHONDONTWRITEBYTECODE=1 IMPACT_COMFY_ROOT=$COMFY COMFYUI_ROOT=$COMFY IMPACT_TUTORIALS_DIR=$TUTORIALS
cd "$pack/tests"
for f in $(ls test_*.py wildcards/test_*.py | grep -v test_e2e_); do
  line=$(PYTHONPATH=$COMFY:$pack/modules timeout 900 "$PYTHON" -m pytest "$f" -q -rs -p no:cacheprovider -W ignore 2>&1 \
         | grep -E "^(FAILED|ERROR|SKIPPED) |^[0-9]+ (passed|failed|error|skipped)|^no tests ran" | sed -E 's/ in [0-9.]+s.*//; s/ - .*//' | tr '\n' '|' || true)
  echo "$f: ${line:-NO RESULT}" >> "$out"
done
cd "$pack"; "$NODE" --experimental-vm-modules --test tests/*.test.mjs 2>&1 | grep -E "^(# |ℹ )(tests|pass|fail|skipped)|^not ok" | sed 's/^/js: /' >> "$out" || true
"$PYTHON" - "$out" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
total = {w: sum(int(n) for n in re.findall(rf"(\d+) {w}", text.split("js: ")[0])) for w in ("passed", "failed", "skipped", "error")}
open(sys.argv[1], "a").write(f"python, all files: {total}\n")
print(total)
PY
