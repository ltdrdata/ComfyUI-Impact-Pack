#!/bin/bash
# take-all.sh <base> <change> <out dir>: takes the evidence again: the pictures on both codes, the numbers, tests/test_node_inputs.py, the sheets and the files to publish.
# <base> and <change> are folders of the pack: a clean git checkout (its HEAD is taken) or an exported copy with its commit in <folder>.commit. The nodes run from copies in $NEUTRAL, never from the folders that are given.
# Started again with the same code and the same out dir after a stop, it makes only what is missing. An out dir that holds the evidence of other code is refused.
# The settings come from the file that EVIDENCE_ENV names. It exports
#   COMFY          a ComfyUI checkout                            PYTHON       the Python that runs it, with pytest, numpy and Pillow
#   PORT           a free port on 127.0.0.1                      NEUTRAL      a folder to make, for the copies of the pack and the servers
#   CHECKPOINTS    lines of <file name>=<file>, with the file names that graphs.py uses
#   INSPIRE        the folder of ComfyUI-Inspire-Pack            GPU_LOCK     a file that is locked while a server runs
#   BEFORE         a third folder of the pack: 9.6.1, for the scene with one person
#   PRIVATE_WORDS  a regular expression that no published file may match
# and may export READY (a command that succeeds when there is memory for a server) and PICTURES_NOTE (a sentence for code.json).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); scripts=$here/scripts
base=$(cd "$1" && pwd); change=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd)
. "${EVIDENCE_ENV:?names the file with the settings}"
before=$(cd "$BEFORE" && pwd)
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 LC_ALL=C.UTF-8 IMPACT_COMFY_ROOT=$COMFY HYPOTHESIS_STORAGE_DIRECTORY=$NEUTRAL/hypothesis

rm -rf "$NEUTRAL"; mkdir -p "$NEUTRAL" "$out/tests" "$out/before" "$out/base" "$out/change"
trap 'rm -rf "$NEUTRAL"' EXIT
for side in before base change; do
  mkdir "$NEUTRAL/$side"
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

# without the GPU: what the models are given, and the tests of the change against the code of both
cp -r "$NEUTRAL/base" "$NEUTRAL/base-with-the-new-tests"; cp "$NEUTRAL/change/tests/test_node_inputs.py" "$NEUTRAL/base-with-the-new-tests/tests/"
for side in base change; do make "$out/$side/levels.json" "$PYTHON" -W ignore "$scripts/levels.py" "$NEUTRAL/$side"; done
make "$out/tests/own-tests-on-main.txt" bash "$scripts/one_test_file.sh" "$NEUTRAL/base" test_node_inputs.py
make "$out/tests/new-tests-on-main.txt" bash "$scripts/one_test_file.sh" "$NEUTRAL/base-with-the-new-tests" test_node_inputs.py
make "$out/tests/new-tests-on-pr.txt" bash "$scripts/one_test_file.sh" "$NEUTRAL/change" test_node_inputs.py
make "$out/tests/band-on-main.txt" bash "$scripts/printed.sh" "$NEUTRAL/base-with-the-new-tests" "$scripts/band_levels.py"
make "$out/tests/band-on-pr.txt" bash "$scripts/printed.sh" "$NEUTRAL/change" "$scripts/band_levels.py"

# with it: each hold of its lock is a part of the pictures of one code
for group in sdxl sd15; do for side in change base before; do
  [ "$side $group" != "before sd15" ] || continue
  [ ! -e "$out/$side/$group.done" ] || { echo "$side $group: kept"; continue; }
  while echo "== $side $group"; code=0; bash "$scripts/session.sh" "$NEUTRAL/$side" "$NEUTRAL/server" "$out/$side" "$group" "$side" || code=$?; [ $code = 3 ]; do :; done
  [ $code = 0 ] || exit $code
  touch "$out/$side/$group.done"
done; done

cd "$scripts"
"$PYTHON" measure.py "$out" > /dev/null
"$PYTHON" figure.py "$out"
"$PYTHON" collect.py "$out" "$out/publication"
