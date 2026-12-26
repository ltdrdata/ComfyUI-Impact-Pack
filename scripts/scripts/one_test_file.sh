#!/bin/bash
# one_test_file.sh <pack folder> <file of tests/> <out file>: the file against the code of that folder on the CPU: each failed test with its reason, and the counts. Needs PYTHON and IMPACT_COMFY_ROOT.
set -uo pipefail
cd "$1/tests" && CUDA_VISIBLE_DEVICES= COLUMNS=320 "$PYTHON" -m pytest -c pytest.ini -p no:cacheprovider -W ignore "$2" -q --tb=no -rfE 2>&1 | grep -E "^(FAILED|ERROR) |^=*[ 0-9]+ (passed|failed)" | sed -E 's/ in [0-9.]+s.*//' > "$3"
tail -1 "$3"; grep -qE "[0-9]+ passed" "$3"
