"""run.py <base-url> <out dir>: posts the prompts of graphs.py one after the other. Keeps each picture and each final latent as the server saved it and, in <name>.json, the seconds and the graph.
A picture that is there is not made again. Exit 1 when a prompt failed, 3 when it stopped after HOLD seconds with pictures left, so that others get the GPU."""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import graphs

HOLD = 620


def get(url, body=None):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return answer.read()


url, out = sys.argv[1], Path(sys.argv[2])
started = time.monotonic()
for name, graph in graphs.runs():
    record = out / f"{name}.json"
    if record.exists():
        continue
    if time.monotonic() - started > HOLD:
        sys.exit(3)
    began = time.monotonic()
    prompt_id = json.loads(get(f"{url}/prompt", {"prompt": graph}))["prompt_id"]
    while not (entry := json.loads(get(f"{url}/history/{prompt_id}")).get(prompt_id)):
        time.sleep(0.2)
    seconds = round(time.monotonic() - began, 1)
    if entry["status"]["status_str"] != "success":
        print(name, "failed", *[m[1].get("exception_message") for m in entry["status"]["messages"] if m[0] == "execution_error"])
        sys.exit(1)
    for output in entry["outputs"].values():
        for kind, suffix in (("images", "png"), ("latents", "latent")):
            for file in output.get(kind, []):
                (out / f"{name}.{suffix}").write_bytes(get(f"{url}/view?{urllib.parse.urlencode({k: file[k] for k in ('filename', 'subfolder', 'type')})}"))
    record.write_text(json.dumps({"seconds": seconds, "graph": graph}, indent=1) + "\n")
    print(name, seconds, "s", flush=True)
