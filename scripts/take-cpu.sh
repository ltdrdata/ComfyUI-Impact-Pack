#!/bin/bash
# take-cpu.sh <base> <change> <out dir>: the numbers without a GPU, on the code of both folders of the pack: the tests of the change, and what the three measuring files beside this one print.
# COMFY names a ComfyUI checkout and PYTHON the Python that runs it, with pytest. The code runs from copies. The measuring files use the helpers of the test file of the change, so the base runs with that test file too.
# The progress bars of the samplers share the lines of the output, so the printed lines are cut out of them.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); base=$(cd "$1" && pwd); change=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd)
: "${COMFY:?a ComfyUI checkout}" "${PYTHON:?the Python that runs it}"
export IMPACT_COMFY_ROOT=$COMFY PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
cp -r "$base/." "$work/base"; cp -r "$change/." "$work/change"
cp -r "$base/." "$work/base-with-the-new-tests"; cp "$change/tests/test_node_inputs.py" "$work/base-with-the-new-tests/tests/"
cp "$here"/split.py "$here"/handover_factors.py "$here"/handover.py "$work/base-with-the-new-tests/tests/"; cp "$here"/split.py "$here"/handover_factors.py "$here"/handover.py "$work/change/tests/"
run() { (cd "$work/$1/tests" && PYTHONPATH=$work/$1/tests "$PYTHON" -m pytest -c pytest.ini -p no:cacheprovider -W ignore "${@:2}" 2>&1) || true; }
run base test_node_inputs.py -q | grep -aE "^FAILED|passed|failed" > "$out/own-tests-on-base.txt"
run base-with-the-new-tests test_node_inputs.py -q | grep -aE "^FAILED|passed|failed" | sed 's/ - .*//' > "$out/new-tests-on-base.txt"
run change test_node_inputs.py -q | grep -aE "^FAILED|passed|failed" > "$out/new-tests-on-change.txt"
for side in base change; do
  code=base-with-the-new-tests; [ $side = change ] && code=change
  run $code split.py -s -q -k test_measure | grep -aoE "(SPLIT|WORST) .*" > "$out/split-$side.txt"
  run $code handover_factors.py -s -q -k test_measure | grep -aoE "HANDOFF .*" > "$out/handover-factors-$side.txt"
  run $code handover.py -s -q -k test_measure | grep -aoE "(PLAIN|OTHER|MIXED) .*" > "$out/handover-$side.txt"
done
"$PYTHON" "$here/summary.py" "$out" > "$out/results.txt"; cat "$out/results.txt"
