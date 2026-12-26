#!/bin/bash
# take-all.sh <base> <change> <out dir>: takes every piece of the evidence again: the pictures on the codes, the numbers, the tests, the sheets and the files to publish.
# <base> and <change> are folders of the pack: a clean git checkout (its HEAD is taken) or an exported copy with its commit in <folder>.commit.
# Started again with the same code and the same out dir after a stop, it makes only what is missing. The nodes run from copies in $NEUTRAL, never from the folders that are given.
# The settings come from env.sh beside this file, or from the file that EVIDENCE_ENV names. It exports what the scripts name in their first lines, and
#   BEFORE         a third folder of the pack: 9.6.1, the release before the noise was added to the regions
#   NEUTRAL        a folder to make, for the copies of the pack and the servers
#   PRIVATE_WORDS  a regular expression that no published file may match
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); scripts=$here/scripts
base=$(cd "$1" && pwd); change=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd)
. "${EVIDENCE_ENV:-$here/env.sh}"
before=$(cd "$BEFORE" && pwd)
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 LC_ALL=C.UTF-8 IMPACT_COMFY_ROOT=$COMFY
began=$(date +%s)

rm -rf "$NEUTRAL"; mkdir -p "$NEUTRAL" "$out/tests"
trap '[ -z "${tests:-}" ] || kill $tests 2>/dev/null || true; rm -rf "$NEUTRAL"' EXIT
for side in before base change; do
  mkdir "$NEUTRAL/$side" "$out/$side" 2>/dev/null || mkdir -p "$NEUTRAL/$side"
  if [ -e "${!side}/.git" ]; then
    [ -z "$(git -C "${!side}" status --porcelain --untracked-files=no)" ] || { echo "$side has uncommitted changes" >&2; exit 1; }
    git -C "${!side}" archive HEAD | tar -x -C "$NEUTRAL/$side"; git -C "${!side}" rev-parse HEAD > "$NEUTRAL/$side.commit"
  else
    cp -r "${!side}/." "$NEUTRAL/$side"; cp "${!side}.commit" "$NEUTRAL/$side.commit"
  fi
done
"$PYTHON" "$scripts/which_code.py" "$NEUTRAL" "$out/code.new"
[ ! -e "$out/code.json" ] || cmp "$out/code.json" "$out/code.new" || { echo "$out holds the evidence of other code" >&2; rm "$out/code.new"; exit 2; }
mv "$out/code.new" "$out/code.json"; cat "$out/code.json"

make() { [ -e "$1" ] && { echo "$(basename "$1"): kept"; return; }; echo "== $(basename "$1") $(date '+%T')"; "${@:2}" "$1.new" && mv "$1.new" "$1"; }  # make <file> <command...>: the command writes the file that is its last argument
on_gpu() { while :; do exec 9> "$GPU_LOCK"; flock 9; ${READY:-true} && break; exec 9>&-; sleep 60; done; "$@" 9>&-; exec 9>&-; }

# without the GPU, beside the pictures: what the models are given, and the tests
without_gpu() {
  for side in before base change; do make "$out/$side/levels.json" "$PYTHON" -W ignore "$scripts/levels.py" "$NEUTRAL/$side"; done
  cp -r "$NEUTRAL/base" "$NEUTRAL/base-with-the-new-tests"; cp "$NEUTRAL/change/tests/test_node_inputs.py" "$NEUTRAL/base-with-the-new-tests/tests/"
  make "$out/tests/new-tests-on-base.txt" bash "$scripts/one_test_file.sh" "$NEUTRAL/base-with-the-new-tests" test_node_inputs.py
  make "$out/tests/new-tests-on-change.txt" bash "$scripts/one_test_file.sh" "$NEUTRAL/change" test_node_inputs.py
  make "$out/tests/broken-copies.txt" "$PYTHON" "$scripts/broken_copies.py" "$NEUTRAL/change" "$NEUTRAL/broken"
  for side in base change; do make "$out/tests/widgets-$side.txt" bash "$scripts/catalog.sh" "$NEUTRAL/$side" "$NEUTRAL/widgets-$side"; done
}
without_gpu > "$out/tests/progress.log" 2>&1 & tests=$!

# with it: each hold of its lock is a part of the pictures of one code, or the whole suite of one code
for group in $("$PYTHON" -c "import sys; sys.path.insert(0, '$scripts'); import graphs; print(' '.join(graphs.GROUPS))"); do for side in change base before; do
  [ ! -e "$out/$side/$group.done" ] || { echo "$side $group: kept"; continue; }
  while echo "== $side $group"; code=0; bash "$scripts/session.sh" "$NEUTRAL/$side" "$NEUTRAL/server" "$out/$side" "$group" "$side" || code=$?; [ $code = 3 ]; do :; done
  [ $code = 0 ] || exit $code
  touch "$out/$side/$group.done"
done; done
for side in base change; do make "$out/tests/suite-$side.txt" on_gpu bash "$scripts/tests.sh" "$NEUTRAL/$side"; done

wait $tests || { tail -20 "$out/tests/progress.log"; exit 1; }
tests=

cd "$scripts"
"$PYTHON" measure.py "$out"
"$PYTHON" figure.py "$out"
"$PYTHON" collect.py "$out" "$out/publication"
echo "== done in $(( $(date +%s) - began )) s"
