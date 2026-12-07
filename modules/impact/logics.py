import sys
import time

import execution
from server import PromptServer
from impact.utils import any_typ
from impact.node_base import ImpactNode
from comfy_api.latest import io
import impact.core as core
import re
import logging
import comfy.model_management


class ImpactCompare:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cmp": (['a = b', 'a <> b', 'a > b', 'a < b', 'a >= b', 'a <= b', 'tt', 'ff'],),
                "a": (any_typ, ),
                "b": (any_typ, ),
            },
        }

    FUNCTION = "doit"
    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = ("BOOLEAN", )

    def doit(self, cmp, a, b):
        if cmp == "a = b":
            return (a == b, )
        elif cmp == "a <> b":
            return (a != b, )
        elif cmp == "a > b":
            return (a > b, )
        elif cmp == "a < b":
            return (a < b, )
        elif cmp == "a >= b":
            return (a >= b, )
        elif cmp == "a <= b":
            return (a <= b, )
        elif cmp == 'tt':
            return (True, )
        else:
            return (False, )


class ImpactNotEmptySEGS(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactIsNotEmptySEGS",
            display_name="SEGS isn't Empty",
            category="ImpactPack/Logic",
            inputs=[
                io.Custom("SEGS").Input("segs"),
            ],
            outputs=[io.Boolean.Output()],
        )

    @classmethod
    def execute(cls, segs):
        return io.NodeOutput(segs[1] != [])


class ImpactNotEmptyMask(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactIsNotEmptyMask",
            display_name="MASK isn't Empty",
            category="ImpactPack/Logic",
            description="True when any pixel of the mask is not 0, false for a black mask. A mask batch is true when any of its masks has such a pixel.",
            inputs=[
                io.Mask.Input("mask"),
            ],
            outputs=[io.Boolean.Output()],
        )

    @classmethod
    def execute(cls, mask):
        return io.NodeOutput(bool(mask.any()))


class ImpactConditionalBranch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cond": ("BOOLEAN",),
                "tt_value": (any_typ,{"lazy": True}),
                "ff_value": (any_typ,{"lazy": True}),
            },
        }

    FUNCTION = "doit"
    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = (any_typ, )

    def check_lazy_status(self, cond, tt_value=None, ff_value=None):
        if cond and tt_value is None:
            return ["tt_value"]
        if not cond and ff_value is None:
            return ["ff_value"]

    def doit(self, cond, tt_value=None, ff_value=None):
        if cond:
            return (tt_value,)
        else:
            return (ff_value,)


class ImpactConditionalBranchSelMode:
    @classmethod
    def INPUT_TYPES(cls):
        if not core.is_execution_model_version_supported():
            required_inputs = {
                "cond": ("BOOLEAN",),
                "sel_mode": ("BOOLEAN", {"default": True, "label_on": "select_on_prompt", "label_off": "select_on_execution"}),
                }
        else:
            required_inputs = {
                "cond": ("BOOLEAN",),
                }

        return {
            "required": required_inputs,
            "optional": {
                "tt_value": (any_typ,),
                "ff_value": (any_typ,),
            },
        }

    FUNCTION = "doit"
    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = (any_typ, )

    def doit(self, cond, tt_value=None, ff_value=None, **kwargs):
        if cond:
            return (tt_value,)
        else:
            return (ff_value,)


class ImpactConvertDataType:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": (any_typ,)}}

    RETURN_TYPES = ("STRING", "FLOAT", "INT", "BOOLEAN")
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic"

    @staticmethod
    def is_number(string):
        pattern = re.compile(r'^[-+]?[0-9]*\.?[0-9]+$')
        return bool(pattern.match(string))

    def doit(self, value):
        if self.is_number(str(value)):
            num = value
        else:
            if str.lower(str(value)) != "false":
                num = 1
            else:
                num = 0
        return (str(value), float(num), int(float(num)), bool(float(num)), )


class ImpactIfNone:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {"signal": (any_typ,), "any_input": (any_typ,), }
        }

    RETURN_TYPES = (any_typ, "BOOLEAN")
    RETURN_NAMES = ("signal_opt", "bool")
    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic"

    def doit(self, signal=None, any_input=None):
        if any_input is None:
            return (signal, False, )
        else:
            return (signal, True, )


class ImpactLogicalOperators(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactLogicalOperators",
            display_name="ImpactLogicalOperators",
            category="ImpactPack/Logic",
            inputs=[
                io.Combo.Input("operator", options=["and", "or", "xor"]),
                io.Boolean.Input("bool_a", force_input=True),
                io.Boolean.Input("bool_b", force_input=True),
            ],
            outputs=[io.Boolean.Output()],
        )

    @classmethod
    def execute(cls, operator, bool_a, bool_b):
        if operator == "and":
            return io.NodeOutput(bool_a and bool_b)
        elif operator == "or":
            return io.NodeOutput(bool_a or bool_b)
        else:
            return io.NodeOutput(bool_a != bool_b)


class ImpactConditionalStopIteration:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": { "cond": ("BOOLEAN", {"forceInput": True}), },
        }

    FUNCTION = "doit"
    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = ()

    OUTPUT_NODE = True

    def doit(self, cond):
        if cond:
            # Only the tab that queued this prompt; without a client id it reaches every tab.
            PromptServer.instance.send_sync("stop-iteration", {}, PromptServer.instance.client_id or None)
        return {}


class ImpactNeg(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactNeg",
            display_name="ImpactNeg",
            category="ImpactPack/Logic",
            inputs=[
                io.Boolean.Input("value", force_input=True),
            ],
            outputs=[io.Boolean.Output()],
        )

    @classmethod
    def execute(cls, value):
        return io.NodeOutput(not value)


class ImpactInt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": ("INT", {"default": 0, "min": 0, "max": sys.maxsize, "step": 1}),
            },
        }

    FUNCTION = "doit"
    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = ("INT", )

    def doit(self, value):
        return (value, )


class ImpactFloat(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactFloat",
            display_name="ImpactFloat",
            category="ImpactPack/Logic",
            inputs=[
                io.Float.Input("value", default=1.0, min=-3.402823466e+38, max=3.402823466e+38),
            ],
            outputs=[io.Float.Output()],
        )

    @classmethod
    def execute(cls, value):
        return io.NodeOutput(value)


class ImpactBoolean(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactBoolean",
            display_name="ImpactBoolean",
            category="ImpactPack/Logic",
            inputs=[
                io.Boolean.Input("value", default=False),
            ],
            outputs=[io.Boolean.Output()],
        )

    @classmethod
    def execute(cls, value):
        return io.NodeOutput(value)


class ImpactValueSender:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "value": (any_typ, ),
                    "link_id": ("INT", {"default": 0, "min": 0, "max": sys.maxsize, "step": 1}),
                    },
                "optional": {
                        "signal_opt": (any_typ,),
                    }
                }

    OUTPUT_NODE = True

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = (any_typ, )
    RETURN_NAMES = ("signal", )

    def doit(self, value, link_id=0, signal_opt=None):
        PromptServer.instance.send_sync("value-send", {"link_id": link_id, "value": value})
        return (signal_opt, )


class ImpactIntConstSender:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "signal": (any_typ, ),
                    "value": ("INT", {"default": 0, "min": 0, "max": sys.maxsize, "step": 1}),
                    "link_id": ("INT", {"default": 0, "min": 0, "max": sys.maxsize, "step": 1}),
                    },
                }

    OUTPUT_NODE = True

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = ()

    def doit(self, signal, value, link_id=0):
        PromptServer.instance.send_sync("value-send", {"link_id": link_id, "value": value})
        return {}


class ImpactValueReceiver:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "typ": (["STRING", "INT", "FLOAT", "BOOLEAN"], ),
                    "value": ("STRING", {"default": ""}),
                    "link_id": ("INT", {"default": 0, "min": 0, "max": sys.maxsize, "step": 1}),
                    },
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic"

    RETURN_TYPES = (any_typ, )

    def doit(self, typ, value, link_id=0):
        if typ == "INT":
            return (int(value), )
        elif typ == "FLOAT":
            return (float(value), )
        elif typ == "BOOLEAN":
            return (value.lower() == "true", )
        else:
            return (value, )


class ImpactImageInfo(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactImageInfo",
            display_name="ImpactImageInfo",
            category="ImpactPack/Logic/_for_test",
            inputs=[
                io.Image.Input("value"),
            ],
            outputs=[
                io.Int.Output(display_name="batch"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="channel"),
            ],
        )

    @classmethod
    def execute(cls, value):
        return io.NodeOutput(value.shape[0], value.shape[1], value.shape[2], value.shape[3])


class ImpactLatentInfo(ImpactNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ImpactLatentInfo",
            display_name="ImpactLatentInfo",
            category="ImpactPack/Logic/_for_test",
            inputs=[
                io.Latent.Input("value"),
            ],
            outputs=[
                io.Int.Output(display_name="batch"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="channel"),
            ],
        )

    @classmethod
    def execute(cls, value):
        shape = value['samples'].shape
        return io.NodeOutput(shape[0], shape[-2] * 8, shape[-1] * 8, shape[1])


class ImpactMinMax:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "mode": ("BOOLEAN", {"default": True, "label_on": "max", "label_off": "min"}),
                    "a": (any_typ,),
                    "b": (any_typ,),
                    },
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"

    RETURN_TYPES = ("INT", )

    def doit(self, mode, a, b):
        if mode:
            return (max(a, b), )
        else:
            return (min(a, b),)


class ImpactQueueTrigger:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "signal": (any_typ,),
                    "mode": ("BOOLEAN", {"default": True, "label_on": "Trigger", "label_off": "Don't trigger"}),
                    }
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"
    RETURN_TYPES = (any_typ,)
    RETURN_NAMES = ("signal_opt",)
    OUTPUT_NODE = True

    def doit(self, signal, mode):
        if(mode):
            PromptServer.instance.send_sync("impact-add-queue", {})

        return (signal,)


class ImpactQueueTriggerCountdown:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "count": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "total": ("INT", {"default": 10, "min": 1, "max": 0xffffffffffffffff}),
                    "mode": ("BOOLEAN", {"default": True, "label_on": "Trigger", "label_off": "Don't trigger"}),
                    },
                "optional": {"signal": (any_typ,),},
                "hidden": {"unique_id": "UNIQUE_ID"}
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"
    RETURN_TYPES = (any_typ, "INT", "INT")
    RETURN_NAMES = ("signal_opt", "count", "total")
    OUTPUT_NODE = True

    def doit(self, count, total, mode, unique_id, signal=None):
        if (mode):
            if count < total - 1:
                PromptServer.instance.send_sync("impact-node-feedback",
                                                {"node_id": unique_id, "widget_name": "count", "type": "int", "value": count+1})
                PromptServer.instance.send_sync("impact-add-queue", {})
            if count >= total - 1:
                PromptServer.instance.send_sync("impact-node-feedback",
                                                {"node_id": unique_id, "widget_name": "count", "type": "int", "value": 0})

        return (signal, count, total)



class ImpactSetWidgetValue:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "signal": (any_typ,),
                    "node_id": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "widget_name": ("STRING", {"multiline": False}),
                    },
                "optional": {
                    "boolean_value": ("BOOLEAN", {"forceInput": True}),
                    "int_value": ("INT", {"forceInput": True}),
                    "float_value": ("FLOAT", {"forceInput": True}),
                    "string_value": ("STRING", {"forceInput": True}),
                    }
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"
    RETURN_TYPES = (any_typ,)
    RETURN_NAMES = ("signal_opt",)
    OUTPUT_NODE = True

    def doit(self, signal, node_id, widget_name, boolean_value=None, int_value=None, float_value=None, string_value=None, ):
        kind = None
        if boolean_value is not None:
            value = boolean_value
            kind = "BOOLEAN"
        elif int_value is not None:
            value = int_value
            kind = "INT"
        elif float_value is not None:
            value = float_value
            kind = "FLOAT"
        elif string_value is not None:
            value = string_value
            kind = "STRING"
        else:
            value = None

        if value is not None:
            PromptServer.instance.send_sync("impact-node-feedback",
                                            {"node_id": node_id, "widget_name": widget_name, "type": kind, "value": value})

        return (signal,)


class ImpactNodeSetMuteState:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "signal": (any_typ,),
                    "node_id": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "set_state": ("BOOLEAN", {"default": True, "label_on": "active", "label_off": "mute"}),
                    }
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"
    RETURN_TYPES = (any_typ,)
    RETURN_NAMES = ("signal_opt",)
    OUTPUT_NODE = True

    def doit(self, signal, node_id, set_state):
        PromptServer.instance.send_sync("impact-node-mute-state", {"node_id": node_id, "is_active": set_state})
        return (signal,)


class ImpactSleep:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "signal": (any_typ,),
                    "seconds": ("FLOAT", {"default": 0.5, "min": 0, "max": 3600}),
                    }
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"
    RETURN_TYPES = (any_typ,)
    RETURN_NAMES = ("signal_opt",)
    OUTPUT_NODE = True

    def doit(self, signal, seconds):
        time.sleep(seconds)
        return (signal,)


SUBGRAPH_OUTPUT = -20


def workflow_to_map(graph):
    nodes = {str(node['id']): node for node in graph['nodes']}
    links = {}
    for link in graph['links']:
        if isinstance(link, dict):  # a subgraph keeps a link as an object
            links[link['id']] = link['target_id'], link['target_slot']
        else:
            links[link[0]] = link[3], link[4]

    return nodes, links


def nodes_behind(workflow, node_id):
    """The nodes behind a node, as (ID, node). An ID is the one the server gives a node: '22:21' is node 21 in the subgraph of node 22."""
    subgraphs = {subgraph['id']: subgraph for subgraph in workflow.get('definitions', {}).get('subgraphs', [])}
    path = node_id.split(':')
    graphs = [workflow_to_map(workflow)]
    for subgraph_node in path[:-1]:
        graphs.append(workflow_to_map(subgraphs[graphs[-1][0][subgraph_node]['type']]))

    found = []

    def follow(depth, node_id, slot):
        nodes, links = graphs[depth]
        for link in nodes[node_id]['outputs'][slot]['links'] or ():  # None when nothing was ever linked
            target, target_slot = links[link]
            if target == SUBGRAPH_OUTPUT:
                follow(depth - 1, path[depth - 1], target_slot)
            elif nodes[str(target)]['type'] in ('Reroute', 'Reroute (rgthree)'):
                follow(depth, str(target), 0)
            else:
                found.append((':'.join(path[:depth] + [str(target)]), nodes[str(target)]))

    follow(len(path) - 1, path[-1], 0)
    return found


def is_taken(nodes, node_id):
    """Whether one of the nodes of a prompt takes the first output of a node."""
    return any(link == [node_id, 0] for node in nodes for link in node['inputs'].values())


class ImpactRemoteBoolean:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "node_id": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "widget_name": ("STRING", {"multiline": False}),
                    "value": ("BOOLEAN", {"default": True, "label_on": "True", "label_off": "False"}),
                    }}

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    def doit(self, **kwargs):
        return {}


class ImpactRemoteInt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "node_id": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "widget_name": ("STRING", {"multiline": False}),
                    "value": ("INT", {"default": 0, "min": -0xffffffffffffffff, "max": 0xffffffffffffffff}),
                    }}

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic/_for_test"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    def doit(self, **kwargs):
        return {}

class ImpactControlBridge:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                      "value": (any_typ, {"lazy": True}),
                      "mode": ("BOOLEAN", {"default": True, "label_on": "Active", "label_off": "Stop/Mute/Bypass"}),
                      "behavior": (["Stop", "Mute", "Bypass"], ),
                    },
                "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "dynprompt": "DYNPROMPT"}
                }

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Logic"
    RETURN_TYPES = (any_typ,)
    RETURN_NAMES = ("value",)
    OUTPUT_NODE = True

    DESCRIPTION = ("When behavior is Stop and mode is active, the input value is passed directly to the output.\n"
                   "When behavior is Mute/Bypass and mode is active, the node connected to the output is changed to active state.\n"
                   "When behavior is Stop and mode is Stop/Mute/Bypass, the workflow execution of the current node is halted.\n"
                   "When behavior is Mute/Bypass and mode is Stop/Mute/Bypass, the node connected to the output is changed to Mute/Bypass state.")

    @classmethod
    def IS_CHANGED(self, value, mode, behavior="Stop", unique_id=None, prompt=None, extra_pnginfo=None, dynprompt=None):
        if behavior == "Stop":
            return value, mode, behavior
        else:
            # NOTE: extra_pnginfo is not populated for IS_CHANGED.
            #       so extra_pnginfo is useless in here
            try:
                workflow = core.current_prompt['extra_data']['extra_pnginfo']['workflow']
            except Exception:
                logging.info("[Impact Pack] core.current_prompt['extra_data']['extra_pnginfo']['workflow']")
                return 0

            if unique_id not in core.current_prompt['prompt']:
                # a copy of the node that a loop made while the prompt runs: IS_CHANGED is not told which node it is a copy of
                return float("NaN")

            return [node_id for node_id, _ in nodes_behind(workflow, unique_id)], is_taken(core.current_prompt['prompt'].values(), unique_id)

    @staticmethod
    def change_behind(mode, behavior, unique_id, extra_pnginfo, dynprompt):
        """What the page has to change in the nodes behind the bridge before the prompt can go on, as the message for the page. None when there is nothing to change."""
        unique_id = dynprompt.get_display_node_id(unique_id)
        wanted, change = (0, 'actives') if mode else (2, 'mutes') if behavior == "Mute" or behavior == True else (4, 'bypasses')  # noqa: E712
        others = [node_id for node_id, node in nodes_behind(extra_pnginfo['workflow'], unique_id) if node['mode'] in (0, 2, 4) and node['mode'] != wanted]
        if others:
            return {"node_id": unique_id, change: others}

    def check_lazy_status(self, value, mode, behavior="Stop", unique_id=None, prompt=None, extra_pnginfo=None, dynprompt=None):
        if behavior == "Stop":
            taken = mode
        elif extra_pnginfo is None:
            taken = True
        elif self.change_behind(mode, behavior, unique_id, extra_pnginfo, dynprompt):
            taken = False
        else:
            taken = mode or is_taken((dynprompt.get_node(node_id) for node_id in dynprompt.all_node_ids()), unique_id)

        if taken:
            return ["value"]

    def doit(self, value, mode, behavior="Stop", unique_id=None, prompt=None, extra_pnginfo=None, dynprompt=None):
        global error_skip_flag

        if core.is_execution_model_version_supported():
            from comfy_execution.graph import ExecutionBlocker
        else:
            logging.info("[Impact Pack] ImpactControlBridge: ComfyUI is outdated. The 'Stop' behavior cannot function properly.")

        if behavior == "Stop":
            if mode:
                return (value, )
            else:
                return (ExecutionBlocker(None), )
        elif extra_pnginfo is None:
            logging.warning(f"[Impact Pack] limitation: '{behavior}' behavior cannot be used in API execution.")
            return (value,)
        else:
            change = self.change_behind(mode, behavior, unique_id, extra_pnginfo, dynprompt)
            if change:
                PromptServer.instance.send_sync("impact-bridge-continue", change)
                raise comfy.model_management.InterruptProcessingException()

            return (value, )


class ImpactExecutionOrderController:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "signal": (any_typ,),
                    "value": (any_typ,),
                    }}

    FUNCTION = "doit"

    CATEGORY = "ImpactPack/Util"
    RETURN_TYPES = (any_typ, any_typ)
    RETURN_NAMES = ("signal", "value")

    def doit(self, signal, value):
        return signal, value


class ImpactListBridge:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "list_input": (any_typ,),
                    }}

    FUNCTION = "doit"

    DESCRIPTION = "Deprecated. Passes the list on unchanged. ComfyUI runs each node for every item of a list before the next node starts, with or without this node."

    DEPRECATED = True

    CATEGORY = "ImpactPack/Util"
    RETURN_TYPES = (any_typ, )
    RETURN_NAMES = ("list_output", )

    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True, )

    @staticmethod
    def doit(list_input):
        return (list_input,)


original_handle_execution = execution.PromptExecutor.handle_execution_error


def handle_execution_error(**kwargs):
    execution.PromptExecutor.handle_execution_error(**kwargs)

