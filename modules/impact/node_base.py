import logging

from comfy_api.latest import io
from comfy_execution.utils import get_executing_context
from server import PromptServer


class ImpactNode(io.ComfyNode):
    """A V3 node that can still be called the V1 way, `Node().doit(...)`, as other node packs do."""

    @classmethod
    def doit(cls, *args, **kwargs):
        return cls.execute(*args, **kwargs).result


def tell_the_page(event, **about):
    """Sends an event about the node that is running to the page that queued its prompt. A prompt without a client has no page: as ComfyUI does, nothing is sent for it.
    The event names its prompt, of which the page asks the server the workflow and the graph."""
    context = get_executing_context()
    client = PromptServer.instance.client_id
    if context is not None and client is not None:
        PromptServer.instance.send_sync(event, {"node_id": context.node_id, "prompt_id": context.prompt_id, **about}, client)


def warn_on_node(name, text):
    """Says in the log and on the node that is running, in the page, that the node did something else than what its inputs ask for."""
    logging.warning(f"[Impact Pack] {name}: {text}")
    tell_the_page("impact-node-warning", text=text)
