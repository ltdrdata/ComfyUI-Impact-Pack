#!/bin/bash
# session.sh <pack folder> <out dir>: one ComfyUI with a copy of this pack on 127.0.0.1, the pictures of graphs.py, and the server stopped again. The settings are those of take-gpu.sh.
# Exit 3: the time of one hold of the GPU is over and pictures are left. Exit 4: READY failed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); pack=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd)
export PYTHONDONTWRITEBYTECODE=1
exec 9> "$GPU_LOCK"; flock 9
held=$(date +%s); echo "the GPU is ours at $(date '+%T')"
${READY:-true} || exit 4
! ss -ltn | grep -q "127.0.0.1:$PORT " || { echo "port $PORT is in use" >&2; exit 1; }
rm -rf "$WORK"; mkdir -p "$WORK"/{custom_nodes,input,output,user,models/checkpoints}
cp -r "$pack" "$WORK/custom_nodes/comfyui-impact-pack"
{ if [ -e "$pack.commit" ]; then cat "$pack.commit"; else git -C "$pack" rev-parse HEAD; fi; cd "$WORK/custom_nodes/comfyui-impact-pack"; md5sum modules/impact/special_samplers.py modules/impact/impact_sampling.py; } > "$out/code.txt"
ln -s "$CHECKPOINT" "$WORK/models/checkpoints/example-sdxl-checkpoint.safetensors"
cd "$COMFY"  # the proxies lead nowhere: no node reaches the internet
http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HF_HUB_OFFLINE=1 "$PYTHON" -u main.py --listen 127.0.0.1 --port "$PORT" --base-directory "$WORK" --database-url sqlite:///:memory: > "$out/server.log" 2>&1 9>&- &
server=$!
stop() { kill -INT $server 2>/dev/null || true; for _ in $(seq 30); do kill -0 $server 2>/dev/null || break; sleep 1; done; kill -9 $server 2>/dev/null || true; wait $server 2>/dev/null || true; rm -rf "$WORK"; echo "server $server stopped, the GPU was held $(( $(date +%s) - held )) s"; }
trap stop EXIT
for _ in $(seq 120); do
  curl -sf "http://127.0.0.1:$PORT/object_info/RegionalSamplerAdvanced" 2>/dev/null | grep -q RegionalSamplerAdvanced && break
  kill -0 $server || { tail -20 "$out/server.log"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/system_stats" > "$out/system.json"
timeout 700 "$PYTHON" "$here/run.py" "http://127.0.0.1:$PORT" "$out"
