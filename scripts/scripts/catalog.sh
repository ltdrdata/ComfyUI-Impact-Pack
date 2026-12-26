#!/bin/bash
# catalog.sh <pack folder> <work dir> <out file>: a CPU server with this pack alone, and its tests/test_e2e_widget_catalog.py in Chrome: the names, the order and the values of the widgets
# of every node of a saved workflow, restored by position and by name. CONTROL_IMPACT starts and stops the server. Needs PYTHON, CATALOG_PORT and CATALOG_COMFY,
# a ComfyUI that does not ask for a newer frontend than the installed one: its version warning lies over a switch that the test clicks.
set -euo pipefail
pack=$(cd "$1" && pwd); work=$2 out=$3
export PATH=$(dirname "$PYTHON"):$PATH PYTHONDONTWRITEBYTECODE=1
unset DISPLAY WAYLAND_DISPLAY
cd "$(dirname "$CONTROL_IMPACT")"
"$CONTROL_IMPACT" start "$work" --checkout "$pack" --port "$CATALOG_PORT" --comfy "$CATALOG_COMFY" > "$out.start" 2>&1 || { tail -5 "$out.start"; exit 1; }
trap '"$CONTROL_IMPACT" stop "$work" > /dev/null 2>&1' EXIT
cd "$pack"
export IMPACT_E2E_BASE_URL=http://127.0.0.1:$CATALOG_PORT IMPACT_E2E_ARTIFACTS=$work/artifacts
run() { timeout 1200 "$PYTHON" -m pytest "$@" -v -p no:cacheprovider -W ignore 2>&1 | grep -E "PASSED|FAILED|ERROR |passed|failed|root:e2e_ui" | grep -v "^FAILED" | sed -E 's/ in [0-9.]+s.*//; s/ +\[ *[0-9]+%\]//'; }
run tests/test_e2e_widget_catalog.py > "$out" || true
mapfile -t again < <(grep -oE "^tests/\S+ (FAILED|ERROR)" "$out" | sed -E 's/ (FAILED|ERROR)//' | sort -u)
if [ ${#again[@]} -gt 0 ]; then echo "== again, only those that failed or ended with an error:" >> "$out"; run "${again[@]}" >> "$out" || true; fi
cat "$out"
