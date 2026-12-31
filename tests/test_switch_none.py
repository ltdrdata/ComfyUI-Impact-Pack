import logging
import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def switch():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        server = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, send_sync=Mock(), client_id="page")
        patch.setattr(PromptServer, "instance", server, raising=False)
        from impact import impact_server  # noqa: F401
        from impact import util_nodes
        from comfy_execution.utils import CurrentNodeContext
        yield SimpleNamespace(doit=util_nodes.GeneralSwitch.doit, sent=server.send_sync, running=CurrentNodeContext)


def test_a_select_without_a_link_gives_none_and_says_which_switch(switch, caplog):
    caplog.set_level(logging.INFO)
    with switch.running("prompt", "12"):
        result = switch.doit(select=9, sel_mode=False, input1=None, input2=None, unique_id="12", extra_pnginfo=None)
    assert result == (None, "", 9)
    assert "Switch (Any) 12: select is 9 and input9 has no link. It returns None. Linked inputs: input1, input2." in caplog.text
    assert switch.sent.call_args_list == [call("impact-switch-none", {"node_id": "12", "prompt_id": "prompt", "select": 9}, "page"),
                                          call("impact-switch-select", {"node_id": "12", "select": 9, "workflow": None}, "page")]


def test_a_selected_input_that_gave_none_is_passed_on_and_reported(switch, caplog):
    caplog.set_level(logging.INFO)
    with switch.running("prompt", "12"):
        assert switch.doit(select=2, sel_mode=False, input1=None, input2=None, unique_id="12", extra_pnginfo=None) == (None, "input2", 2)
    assert "Switch (Any) 12: select is 2 and input2 gave None. It returns None." in caplog.text
    assert switch.sent.call_args_list == [call("impact-switch-none", {"node_id": "12", "prompt_id": "prompt", "select": 2}, "page"),
                                          call("impact-switch-select", {"node_id": "12", "select": 2, "workflow": None}, "page")]


def test_a_select_with_a_link_gives_its_value_and_says_only_which_input_it_took(switch, caplog):
    caplog.set_level(logging.INFO)
    value = object()
    assert switch.doit(select=2, sel_mode=False, input1=None, input2=value, unique_id="12", extra_pnginfo=None) == (value, "input2", 2)
    assert "returns None" not in caplog.text
    switch.sent.assert_called_once_with("impact-switch-select", {"node_id": "12", "select": 2, "workflow": None}, "page")


@pytest.mark.parametrize("unique_id", ["12", "40:12", "40:41:12"], ids=["root", "subgraph", "nested_subgraph"])
def test_the_switch_tells_the_page_which_input_it_took(switch, unique_id):
    workflow = {"id": "5f0a0b53-d0e6-412d-a1ec-20eb98472bb6", "nodes": []}
    switch.doit(select=3, sel_mode=True, input1=object(), input3=object(), unique_id=unique_id, extra_pnginfo={"workflow": workflow})
    switch.sent.assert_called_once_with("impact-switch-select", {"node_id": unique_id, "select": 3, "workflow": workflow["id"]}, "page")
