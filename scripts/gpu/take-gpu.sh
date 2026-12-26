#!/bin/bash
# take-gpu.sh <main> <pr> <out dir>: takes the pictures of graphs.py on two versions of the pack and makes gpu-results.txt and the sheets from them.
# <main> and <pr> are folders of the pack: a git checkout, or an exported copy with its commit in <folder>.commit. A picture that is in <out dir> is not taken again, so use a new one for other code.
# Settings from the environment:
#   COMFY       a ComfyUI checkout               PYTHON  the Python that runs it, with numpy and Pillow
#   CHECKPOINT  the file of an SDXL checkpoint   PORT    a free port on 127.0.0.1
#   WORK        a folder that is made and removed again, for the server
#   GPU_LOCK    a file that is locked while a server runs
#   READY       may be left out: a command that succeeds when there is memory for a server
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${COMFY:?}" "${PYTHON:?}" "${CHECKPOINT:?}" "${PORT:?}" "${WORK:?}" "${GPU_LOCK:?}"
for side in pr main; do
  [ $side = pr ] && pack=$2 || pack=$1
  while echo "== $side"; code=0; bash "$here/session.sh" "$pack" "$3/$side" || code=$?; [ $code = 3 ]; do sleep 5; done
  [ $code = 0 ] || exit $code
done
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$here/results.py" "$3"
