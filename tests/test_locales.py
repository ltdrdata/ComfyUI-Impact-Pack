import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import v1_node_run_cases as recorded

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def inputs_of_every_node():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401

        def inputs(node):
            if hasattr(node, "define_schema"):
                return {spec.id for spec in node.define_schema().inputs}
            return {name for part in ("required", "optional") for name in node.INPUT_TYPES().get(part, {})}

        yield {node_id: inputs(node) for node_id, node in recorded.node_classes(ROOT).items()}


def test_the_simplified_chinese_locale_names_every_node_and_its_inputs(inputs_of_every_node):
    zh = json.loads((ROOT / "locales" / "zh" / "nodeDefs.json").read_text(encoding="utf-8"))

    assert sorted(set(inputs_of_every_node) - set(zh)) == []
    for node_id, inputs in inputs_of_every_node.items():
        assert zh[node_id]["display_name"] and set(zh[node_id].get("inputs", {})) == inputs, node_id
