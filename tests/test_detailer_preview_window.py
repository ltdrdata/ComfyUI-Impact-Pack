from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_detailer_hooks import runtime as runtime

OPTION = {"impact_preview_window": {"x": 10, "y": 20, "w": 320, "h": 360}}
SUBGRAPH, INNER_SUBGRAPH = "0d2cbd4e-0f6c-4d7f-9a54-2f1f9d6a1c11", "5b1e2a7c-93aa-4f0e-8d0b-6f1e52f0b7aa"


def node(node_id, kind="DetailerForEach", **properties):
    return {"id": node_id, "type": kind, "properties": properties}


def marked(runtime, workflow, *prompt_ids):
    from impact import impact_server
    prompt = {prompt_id: {"class_type": "DetailerForEach", "inputs": {}, "_meta": {"title": "Detailer (SEGS)"}} for prompt_id in prompt_ids}
    impact_server.onprompt_for_preview_window({"prompt": prompt, "extra_data": {"extra_pnginfo": {"workflow": workflow}}})
    assert all(entry["_meta"]["title"] == "Detailer (SEGS)" for entry in prompt.values())
    return [prompt_id for prompt_id, entry in prompt.items() if entry["_meta"].get("impact_preview_window")]


def test_the_option_of_a_workflow_node_goes_to_its_node_of_the_prompt(runtime):
    workflow = {"nodes": [node(20, **OPTION), node(21), node(22, **{"impact_preview_window": None})]}
    assert marked(runtime, workflow, "20", "21", "22", "23") == ["20"]


def test_a_node_in_a_subgraph_is_found_by_the_ids_of_the_subgraph_nodes_it_is_in(runtime):
    workflow = {"nodes": [node(7, SUBGRAPH), node(9, SUBGRAPH), node(20)],
                "definitions": {"subgraphs": [{"id": SUBGRAPH, "nodes": [node(20, **OPTION), node(8, INNER_SUBGRAPH), node(21)]},
                                              {"id": INNER_SUBGRAPH, "nodes": [node(20), node(30, **OPTION)]}]}}
    assert marked(runtime, workflow, "20", "7:20", "7:21", "9:20", "7:8:20", "7:8:30", "7:99", "5:20") == ["7:20", "9:20", "7:8:30"]


def test_a_prompt_without_a_workflow_is_left_as_it_is(runtime):
    from impact import impact_server
    json_data = {"prompt": {"20": {"class_type": "DetailerForEach", "inputs": {}}}}
    impact_server.onprompt_for_preview_window(json_data)
    assert json_data == {"prompt": {"20": {"class_type": "DetailerForEach", "inputs": {}}}}


@pytest.fixture
def sampling(runtime, monkeypatch):
    import comfy.utils
    from comfy_execution.graph import DynamicPrompt
    from impact import impact_sampling

    def running(meta, node_id="20", supports=True):
        prompt = DynamicPrompt({"20": {"class_type": "DetailerForEach", "inputs": {}, "_meta": meta}})
        server = SimpleNamespace(send_sync=Mock(), client_id="page", sockets_metadata={"page": {"feature_flags": {"supports_preview_metadata": supports}}})
        monkeypatch.setattr(impact_sampling.PromptServer, "instance", server, raising=False)
        monkeypatch.setattr(impact_sampling, "get_progress_state", lambda: SimpleNamespace(dynprompt=prompt))
        monkeypatch.setattr(impact_sampling, "get_executing_context", lambda: node_id and SimpleNamespace(prompt_id="job", node_id=node_id))
        return server

    progress = Mock()
    monkeypatch.setattr(comfy.utils, "PROGRESS_BAR_HOOK", progress)
    monkeypatch.setattr(impact_sampling.latent_preview, "get_previewer", lambda device, latent_format: SimpleNamespace(decode_latent_to_preview_image=lambda kind, x0: (kind, "picture", 512)))
    monkeypatch.setattr(impact_sampling.latent_preview, "prepare_callback", lambda model, steps, x0_output: "the callback of ComfyUI")
    model = SimpleNamespace(load_device="cpu", model=SimpleNamespace(latent_format=None))
    return SimpleNamespace(running=running, progress=progress, callback=lambda x0_output: impact_sampling.prepare_preview_callback(model, 4, x0_output),
                           event=impact_sampling.BinaryEventTypes.PREVIEW_IMAGE_WITH_METADATA)


def test_the_preview_of_a_node_with_the_option_is_sent_for_the_window_and_not_for_the_node(sampling):
    server = sampling.running({"impact_preview_window": True})
    x0, x0_output = torch.zeros(1, 4, 8, 8), {}
    sampling.callback(x0_output)(1, x0, None, 4)
    server.send_sync.assert_called_once_with(sampling.event, (("JPEG", "picture", 512), {
        "node_id": "20", "prompt_id": "job", "display_node_id": "impact_preview_window", "parent_node_id": None, "real_node_id": "20"}), "page")
    assert sampling.progress.call_args.args == (2, 4, None)
    assert x0_output == {"x0": x0}


@pytest.mark.parametrize("meta, node_id, supports", [({}, "20", True), ({"title": "Detailer (SEGS)"}, "20", True),
                                                      ({"impact_preview_window": True}, "20", False), ({"impact_preview_window": True}, None, True)])
def test_other_nodes_and_pages_that_cannot_place_a_preview_get_the_preview_of_comfyui(sampling, meta, node_id, supports):
    server = sampling.running(meta, node_id, supports)
    assert sampling.callback({}) == "the callback of ComfyUI"
    server.send_sync.assert_not_called()
