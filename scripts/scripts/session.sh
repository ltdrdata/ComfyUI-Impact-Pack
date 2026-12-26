#!/bin/bash
# session.sh <pack folder> <work dir> <out dir> <group> <side>: one ComfyUI with this pack on 127.0.0.1, the pictures of a group of graphs.py, and the server stopped again.
# Exit 3: the time of one hold of the GPU is over and pictures are left.
# From the environment: COMFY, PYTHON, PORT, CHECKPOINTS (lines of <file name>=<file>), INSPIRE (the folder of ComfyUI-Inspire-Pack), GPU_LOCK (held while the server runs), READY (succeeds when there is memory).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); pack=$1; work=$2; out=$3 group=$4 side=$5
export PYTHONDONTWRITEBYTECODE=1
while :; do
  exec 9> "$GPU_LOCK"; flock 9
  ${READY:-true} && break
  exec 9>&-; sleep 60
done
held=$(date +%s); echo "the GPU is ours at $(date '+%T')"
! ss -ltn | grep -q "127.0.0.1:$PORT " || { echo "port $PORT is in use" >&2; exit 1; }
rm -rf "$work"; mkdir -p "$work"/{custom_nodes,input,output,user,models/checkpoints} "$out"
cp -r "$pack" "$work/custom_nodes/comfyui-impact-pack"
cp -r "$INSPIRE" "$work/custom_nodes/comfyui-inspire-pack"
cp "$here"/../input/*.png "$work/input/"
while IFS='=' read -r name file; do ln -s "$file" "$work/models/checkpoints/$name"; done <<< "$CHECKPOINTS"
cd "$COMFY"  # the proxies lead nowhere: no node reaches the internet
http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HF_HUB_OFFLINE=1 "$PYTHON" -u main.py --listen 127.0.0.1 --port "$PORT" --base-directory "$work" --database-url sqlite:///:memory: > "$out/server-$group.log" 2>&1 9>&- &
server=$!
stop() { kill -INT $server 2>/dev/null || true; for _ in $(seq 30); do kill -0 $server 2>/dev/null || break; sleep 1; done; kill -9 $server 2>/dev/null || true; wait $server 2>/dev/null || true; rm -rf "$work"; echo "server $server stopped, the GPU was held $(( $(date +%s) - held )) s"; }
trap stop EXIT
for _ in $(seq 180); do
  curl -sf "http://127.0.0.1:$PORT/object_info/RegionalSampler" 2>/dev/null | grep -q RegionalSampler && break
  kill -0 $server || { tail -20 "$out/server-$group.log"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/system_stats" > "$out/system.json"
timeout 840 "$PYTHON" "$here/run.py" "http://127.0.0.1:$PORT" "$out" "$group" "$side"
