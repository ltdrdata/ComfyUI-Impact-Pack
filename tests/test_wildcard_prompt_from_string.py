import os
from types import SimpleNamespace

import pytest

TAGS = "red hair, blue eyes, smile, earrings, freckles, hat, scarf, glasses"


@pytest.fixture
def wildcard_prompt():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import util_nodes
        yield lambda string, restrict_to_tags="", exclude_tags="": util_nodes.WildcardPromptFromString().doit(
            string, "\\n", "", "", restrict_to_tags, exclude_tags)


def test_restrict_to_tags_keeps_the_tags_in_the_order_they_are_written(wildcard_prompt):
    wildcard, labels = wildcard_prompt(f"{TAGS}\nscarf, smile, red hair", restrict_to_tags="glasses, hat, red hair, smile, scarf, freckles")

    assert wildcard == "[LAB]\n[1] red hair, smile, freckles, hat, scarf, glasses\n[2] scarf, smile, red hair"
    assert labels == "1, 2"


def test_exclude_tags_keeps_the_other_tags_in_the_order_they_are_written(wildcard_prompt):
    wildcard, _ = wildcard_prompt(TAGS, exclude_tags="earrings")

    assert wildcard == "[LAB]\n[1] red hair, blue eyes, smile, freckles, hat, scarf, glasses"


def test_without_tags_to_restrict_or_exclude_the_part_is_as_written(wildcard_prompt):
    wildcard, _ = wildcard_prompt(f"{TAGS}, smile")

    assert wildcard == f"[LAB]\n[1] {TAGS}, smile"
