import pytest

from test_lora_wildcard_source import items, model_calls, source  # noqa: F401 - fixtures


def build(module, **kwargs):
    values = dict(model=(), clip=(), category="styles", lora_wildcard="A", all_entries=False,
                  strength=0.8, base_prompt="base")
    return module.LoraWildcardSelector().build(**(values | kwargs))


def test_input_names_order_and_control(source):
    module, custom = source
    (custom / "styles.txt").write_text("first, <lora:A:1>\nsecond, <lora:B:1>\n")
    required = module.LoraWildcardSelector.INPUT_TYPES()["required"]
    assert list(required) == ["model", "clip", "category", "lora_wildcard", "all_entries", "strength", "base_prompt"]
    assert required["lora_wildcard"][0] == items(module, "styles") == ["A", "B"]
    assert required["lora_wildcard"][1]["control_after_generate"] == "fixed"


@pytest.mark.parametrize("label", ["A", "B", "A (1)"])
def test_selected_entry_gives_the_result_of_the_fixed_source(source, model_calls, label):
    module, custom = source
    (custom / "styles.txt").write_text("first, <lora:A:1>\nsecond, <lora:B:1>\nthird, <lora:A:-0.5>\n")
    result = build(module, lora_wildcard=label)
    expected = module.LoraWildcardSource().build((), (), "styles", label, "fixed", 0.8, "base", 0)
    assert result == expected
    assert result[5] == [label]


def test_all_entries_runs_everything_the_dropdown_lists(source, model_calls):
    module, custom = source
    (custom / "styles.txt").write_text("first, <lora:A:1>\nsecond, <lora:B:-0.5>\nthird, <lora:A>\n")
    result = build(module, all_entries=True, lora_wildcard="removed")
    assert result[5] == items(module, "styles")
    assert sorted(result[3]) == ["base, first", "base, second", "base, third"]
    assert [len(output) for output in result] == [3] * 6


def test_missing_selection_is_not_silently_replaced(source, model_calls):
    module, custom = source
    (custom / "styles.txt").write_text("first, <lora:A:1>\n")
    with pytest.raises(ValueError, match="missing"):
        build(module, lora_wildcard="missing")
    assert model_calls == []


@pytest.mark.parametrize("all_entries", [False, True])
def test_category_without_entries_encodes_the_base_prompt(source, model_calls, all_entries):
    module, _ = source
    result = build(module, lora_wildcard="", all_entries=all_entries, base_prompt="flower, <lora:Base:0.2:0.3>")
    assert result[3:] == (["flower"], ["no_lora"], ["no_styles"])
    assert model_calls == [("Base.safetensors", 0.2, 0.3)]
