import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

NEW_NODE_WIDGETS = {node["type"]: {widget["name"]: widget["value"] for widget in node["widgets"]}
                    for node in json.loads((Path(__file__).parent / "workflows" / "all-impact-nodes.widgets.json").read_text())["nodes"]}


@pytest.fixture(scope="module")
def impact_pack():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(
            routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import impact_pack
        yield impact_pack


@pytest.mark.parametrize("node_type", ["MaskRectArea", "MaskRectAreaAdvanced"])
def test_the_served_defaults_are_the_values_of_a_new_node(impact_pack, node_type):
    served = {name: spec[1]["default"] for name, spec in getattr(impact_pack, node_type).INPUT_TYPES()["required"].items()}

    assert served == {name: NEW_NODE_WIDGETS[node_type][name] for name in served}


def test_a_prompt_with_the_served_defaults_gives_the_mask_of_a_new_node(impact_pack):
    node = impact_pack.MaskRectAreaAdvanced
    served = {name: spec[1]["default"] for name, spec in node.INPUT_TYPES()["required"].items()}

    mask = node().create_mask_advanced(**served, extra_pnginfo=None, unique_id="1")[0]

    assert mask.shape == (1, 512, 512)
    assert mask[0, :256, :256].min() == 1.0 and mask.sum() == 256 * 256


def saved_workflow(properties, linked):
    inputs = [{"name": name, "type": "INT", "widget": {"name": name}, "link": index + 1} for index, name in enumerate(linked)]
    return {"workflow": {"nodes": [{"id": 5, "type": "MaskRectArea", "inputs": inputs, "properties": properties}]}}


def test_a_linked_input_gives_its_value_and_the_others_keep_the_saved_properties(impact_pack):
    saved = saved_workflow({"x": 10, "y": 20, "w": 100, "h": 50, "width": 512, "height": 512, "blur_radius": 0}, ["image_width", "image_height"])

    mask = impact_pack.MaskRectAreaAdvanced().create_mask_advanced(0, 0, 256, 256, 1024, 768, 0, extra_pnginfo=saved, unique_id="5")[0]

    assert mask.shape == (1, 768, 1024)
    assert mask[0, 20:70, 10:110].min() == 1.0 and mask.sum() == 100 * 50


def test_a_linked_percentage_gives_its_value_on_mask_rect_area(impact_pack):
    saved = saved_workflow({"x": 0, "y": 0, "w": 25, "h": 25, "blur_radius": 0}, ["width", "height"])

    mask = impact_pack.MaskRectArea().create_mask(0, 0, 90, 90, 0, extra_pnginfo=saved, unique_id="5")[0]

    assert mask.sum() == int(0.9 * 512) ** 2
