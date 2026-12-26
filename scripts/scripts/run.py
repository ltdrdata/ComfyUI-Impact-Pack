"""run.py <base-url> <out dir> <group> <side>: posts the prompts of a group of graphs.py one after the other.
Keeps each picture as the server saved it and, in <picture>.json, the status, the seconds and the graph. A picture that is there is not made again.
Exit 1 when a prompt failed, 3 when it stopped after HOLD seconds with pictures left, so that others get the GPU. ONLY is a regular expression for the names to make."""
import json
import os
import re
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


url, out, group, side = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
failed, started = 0, time.monotonic()
for name, graph in graphs.runs(group, side):
    record = out / f"{name}.json"
    if record.exists() or not re.search(os.environ.get("ONLY", ""), name):
        continue
    if time.monotonic() - started > HOLD:
        sys.exit(failed or 3)
    record.parent.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    prompt_id = json.loads(get(f"{url}/prompt", {"prompt": graph}))["prompt_id"]
    while not (entry := json.loads(get(f"{url}/history/{prompt_id}")).get(prompt_id)):
        time.sleep(0.2)
    seconds, status = round(time.monotonic() - began, 1), entry["status"]["status_str"]
    for output in entry["outputs"].values():
        for image in output.get("images", []):
            data = get(f"{url}/view?{urllib.parse.urlencode({k: image[k] for k in ('filename', 'subfolder', 'type')})}")
            (out / (f"{name.split('/')[0]}/source.png" if image["filename"].startswith("source") else f"{name}.png")).write_bytes(data)
    errors = [m[1].get("exception_message") for m in entry["status"]["messages"] if m[0] == "execution_error"]
    print(name, status, seconds, "s", *errors, flush=True)
    if status != "success":
        failed = 1
        continue
    record.write_text(json.dumps({"status": status, "seconds": seconds, "graph": graph}, indent=1) + "\n")
sys.exit(failed)
