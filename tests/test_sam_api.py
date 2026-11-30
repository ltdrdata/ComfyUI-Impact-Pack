import io
import os
import random
import time
from uuid import uuid4

import pytest
from PIL import Image
from playwright.sync_api import sync_playwright


@pytest.fixture(scope="module")
def sam_api():
    with sync_playwright() as playwright:
        api = playwright.request.new_context(
            base_url=os.environ.get("IMPACT_E2E_BASE_URL", "http://127.0.0.1:18188"), timeout=180000)
        try:
            image = io.BytesIO()
            Image.new("RGB", (256, 256), (64, 128, 192)).save(image, format="PNG")
            response = api.post("/upload/image", multipart={
                "image": {"name": f"sam-prepare-{uuid4().hex}.png", "mimeType": "image/png", "buffer": image.getvalue()},
                "type": "input",
            })
            assert response.ok
            uploaded = response.json()
            yield api, {"sam_model_name": "auto", "filename": uploaded["name"],
                        "type": uploaded["type"], "subfolder": uploaded["subfolder"]}
        finally:
            api.dispose()


@pytest.mark.parametrize("invalid", [
    {"type": "unknown"},
    {"filename": "../outside.png"},
    {"subfolder": "../../outside"},
], ids=["unknown-type", "filename-escape", "subfolder-escape"])
def test_sam_rejects_invalid_path_on_retry(sam_api, invalid):
    api, valid = sam_api
    assert api.post("/sam/prepare", data=valid).status == 200, "Valid SAM preparation must succeed before testing rejection"
    for _ in range(2):
        response = api.post("/sam/prepare", data={**valid, **invalid})
        assert response.status == 400, "Rejected SAM preparation was cached as successful"
    assert api.post("/sam/prepare", data=valid).status == 200, "Rejected paths prevented valid preparation"


def wait_for(condition, seconds=60):
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, "timed out"
        time.sleep(0.2)


def test_sam_prepare_waits_for_consent_while_a_workflow_runs(sam_api):
    api, valid = sam_api
    detect = {"positive_points": [[128, 128]], "negative_points": [], "threshold": 0.7}
    seconds = 10 + random.random()  # another value each run, so that the prompt is not taken from the cache
    queued = api.post("/prompt", data={"prompt": {
        "1": {"class_type": "ImpactInt", "inputs": {"value": 1}},
        "2": {"class_type": "ImpactSleep", "inputs": {"signal": ["1", 0], "seconds": seconds}}}})
    assert queued.ok, queued.text()
    prompt_id = queued.json()["prompt_id"]
    wait_for(lambda: api.get("/queue").json()["queue_running"])
    assert api.post("/sam/release").ok

    refused = api.post("/sam/prepare", data=valid)
    assert (refused.status, refused.json()) == (409, {"reason": "workflow_running"})
    assert api.post("/sam/detect", data=detect).status == 400, "the refused preparation loaded a model"
    assert api.post("/sam/prepare", data={**valid, "accept_running_workflow": True}).status == 200
    wait_for(lambda: api.post("/sam/detect", data=detect).status == 200)
    assert api.post("/sam/prepare", data=valid).status == 200, "a prepared editor was asked again"
    assert api.get("/queue").json()["queue_running"], "the workflow ended before the checks"

    wait_for(lambda: prompt_id in api.get(f"/history/{prompt_id}").json(), seconds + 60)
    assert api.post("/sam/release").ok
    assert api.post("/sam/prepare", data=valid).status == 200
    wait_for(lambda: api.post("/sam/detect", data=detect).status == 200)
