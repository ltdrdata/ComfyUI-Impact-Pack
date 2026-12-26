#!/bin/bash
# printed.sh <pack folder> <test file> <out file>: runs a test file that uses the helpers of tests/test_node_inputs.py of that folder, on the CPU, and keeps the lines that it prints. Needs PYTHON and IMPACT_COMFY_ROOT.
set -uo pipefail
cd "$1/tests" && PYTHONPATH=$1/tests CUDA_VISIBLE_DEVICES= "$PYTHON" -m pytest -c "$1/tests/pytest.ini" -p no:cacheprovider -W ignore "$2" -s -q 2>&1 | grep -aE "^LEVELS|^FAILED|^ERROR|^[0-9]+ (passed|failed)" | sed -E 's/ in [0-9.]+s.*//' > "$3"
tail -1 "$3"; grep -qE "^[0-9]+ passed" "$3"
