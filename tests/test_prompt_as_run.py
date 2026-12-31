"""GET /impact/prompt/{prompt_id}: the graph of a prompt as the server ran it, which the page asks for to know what went into a node.

Run with IMPACT_COMFY_ROOT set.
"""
import asyncio
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def server():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
        import execution
        from server import PromptServer
        instance = SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None, queue_updated=lambda: None, send_sync=Mock(), client_id=None)
        queue = execution.PromptQueue(instance)
        instance.prompt_queue = queue
        patch.setattr(PromptServer, "instance", instance, raising=False)
        from impact import impact_server

        def queued(prompt_id, graph, **extra_data):
            """Puts a prompt into the queue as POST /prompt does, after the handler of the pack."""
            posted = impact_server.onprompt({"prompt": graph, "extra_data": extra_data})
            queue.put((0, prompt_id, posted["prompt"], posted["extra_data"], []))

        def asked(prompt_id):
            async def ask():
                app = web.Application()
                app.router.add_get("/impact/prompt/{prompt_id}", impact_server.prompt_as_run)
                async with TestClient(TestServer(app)) as client:
                    answer = await client.get(f"/impact/prompt/{prompt_id}")
                    return answer.status, await answer.json() if answer.status == 200 else None
            return asyncio.run(ask())

        def ends():
            queue.task_done(running.pop(0), {}, None)

        running = []
        yield SimpleNamespace(queued=queued, starts=lambda: running.append(queue.get()[1]), ends=ends, asked=asked)


def graph(seed=7):
    return {"1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0}},
            "2": {"class_type": "ImpactWildcardProcessor", "inputs": {"wildcard_text": "a cat", "populated_text": "a cat", "mode": "fixed", "seed": seed}}}


WORKFLOW = {"extra_pnginfo": {"workflow": {"id": "the workflow", "nodes": []}}}


def test_a_prompt_that_runs_gives_its_graph_and_the_id_of_its_workflow(server):
    server.queued("running", graph(), **WORKFLOW)
    server.starts()

    assert server.asked("running") == (200, {"output": graph(seed=0), "workflow": "the workflow"})


def test_the_graph_is_the_one_that_the_handler_of_the_pack_made_of_what_was_sent(server):
    """A text without a wildcard gives the same whatever its seed, so the pack sets the seed to 0 and the server takes the node from its cache."""
    for prompt_id, seed in (("first", 7), ("second", 8)):
        server.queued(prompt_id, graph(seed))
        server.starts()
        server.ends()

    assert server.asked("first")[1]["output"] == server.asked("second")[1]["output"] != graph(seed=7)


def test_a_prompt_that_has_ended_still_gives_them(server):
    server.queued("ended", graph(), **WORKFLOW)
    server.starts()
    server.ends()

    assert server.asked("ended") == (200, {"output": graph(seed=0), "workflow": "the workflow"})


def test_a_prompt_that_a_script_queued_has_no_workflow(server):
    server.queued("of a script", graph())
    server.starts()

    assert server.asked("of a script") == (200, {"output": graph(seed=0)})


@pytest.mark.parametrize("extra_data", [{"extra_pnginfo": None}, {"extra_pnginfo": {"workflow": None}}, {"extra_pnginfo": {"workflow": {"nodes": []}}}], ids=["no pnginfo", "no workflow", "no id"])
def test_a_prompt_whose_workflow_has_no_id_gives_its_graph_alone(server, extra_data):
    server.queued("no id", graph(), **extra_data)
    server.starts()

    assert server.asked("no id") == (200, {"output": graph(seed=0)})


def test_a_prompt_that_waits_or_that_nobody_queued_is_not_found(server):
    """The page asks when the first message of a prompt arrives, and a prompt that waits has sent none."""
    server.queued("running", graph())
    server.queued("waiting", graph())
    server.starts()

    assert server.asked("waiting") == (404, None)
    assert server.asked("of another server") == (404, None)
