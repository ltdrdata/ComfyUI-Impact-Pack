"""The wildcard text of the Detailers: which SEG gets which prompt, with which seed, added to the positive or in its place.

The CLIP, the VAE, the sampler and the LoRA loader are stand-ins. The rest is the code of the nodes.
"""
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

SEED = 100
# The order of the list, of the left edges and of the areas all differ.
SEGS = {"A": ((64, 8, 80, 24), "face"), "B": ((8, 40, 40, 72), "hand"), "C": ((96, 8, 120, 32), "face")}
ORDER = {"ASC": "BAC", "DSC": "CAB", "ASC-SIZE": "ACB", "DSC-SIZE": "BCA"}
OPTIONS = "{alpha|bravo|charlie|delta|echo|foxtrot|golf|hotel}"


def each(segs, *values):
    return list(zip(segs, values))


@pytest.fixture
def harness():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(os.environ["IMPACT_COMFY_ROOT"])
        from comfy.cli_args import args
        patch.setattr(args, "cpu", True)
        from aiohttp import web
        from server import PromptServer
        patch.setattr(PromptServer, "instance", SimpleNamespace(routes=web.RouteTableDef(), add_on_prompt_handler=lambda handler: None,
                                                                 send_sync=Mock(), client_id="page"), raising=False)
        from impact import impact_server  # noqa: F401
        from impact import core, hooks, impact_pack, util_nodes, wildcards

        texts = ["positive"]
        names = []
        sampled = []

        def encode_text(text):
            texts.append(text)
            return [[torch.full((1, 77, 768), float(len(texts) - 1)), {}]]

        def encode_pixels(pixels):
            # Each SEG is painted with a level of its own, so its crop says which SEG it is.
            level = round(float(pixels.mean()) * 32) - 1
            return torch.full((len(pixels), 4, pixels.shape[1] // 8, pixels.shape[2] // 8), float(level))

        def ksampler_wrapper(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, *args, **kwargs):
            prompt = " + ".join(texts[int(part)] for cond, _ in positive for part in cond[0, ::77, 0])
            sampled.append(SimpleNamespace(seg=names[int(latent["samples"].mean())], prompt=prompt, seed=seed, loras=model.loras))
            return latent

        def load_lora(model, clip, name, model_weight, clip_weight):
            return SimpleNamespace(model_options={}, loras=model.loras + [(name, model_weight, clip_weight)]), clip

        patch.setattr(core.impact_sampling, "ksampler_wrapper", ksampler_wrapper)
        patch.setattr(wildcards.folder_paths, "get_filename_list", lambda folder: ["detail.safetensors", "style.safetensors"])
        patch.setattr(wildcards.folder_paths, "get_full_path", lambda folder, name: f"/loras/{name}")
        patch.setattr(wildcards.nodes, "LoraLoader", lambda: SimpleNamespace(load_lora=load_lora))
        clip = SimpleNamespace(tokenize=lambda text: text, encode_from_tokens_scheduled=encode_text)
        vae = SimpleNamespace(encode=encode_pixels,
                              decode=lambda samples: torch.ones(len(samples), samples.shape[2] * 8, samples.shape[3] * 8, 3),
                              temporal_compression_decode=lambda: None, spacial_compression_decode=lambda: 8, spacial_compression_encode=lambda: 8)

        def do_detail(node):
            def run(given):
                return getattr(impact_pack, node).do_detail(given.image, given.segs, given.model, given.clip, given.vae, 64, True, 64, given.seed,
                                                            4, 6.0, "euler", "normal", given.positive, [], 0.5, 0, True, True,
                                                            wildcard_opt=given.wildcard, **given.more)[0]
            return run

        def detail(wildcard, run=do_detail("DetailerForEach"), segs=SEGS, seed=SEED, empty=(), **more):
            del texts[1:], names[:], sampled[:]
            image = torch.zeros(1, 128, 128, 3)
            items = []
            for name, ((left, top, right, bottom), label) in segs.items():
                names.append(name)
                image[:, top:bottom, left:right] = len(names) / 32
                mask = np.zeros((bottom - top, right - left), np.float32) if name in empty else np.ones((bottom - top, right - left), np.float32)
                items.append(core.SEG(None, mask, 1.0, (left, top, right, bottom), (left, top, right, bottom), label))
            given = SimpleNamespace(image=image, segs=((128, 128), items), model=SimpleNamespace(model_options={}, loras=[]), clip=clip, vae=vae,
                                    positive=[[torch.zeros(1, 77, 768), {}]], seed=seed, wildcard=wildcard, more=more)
            result = run(given)
            untouched = [name for name, ((left, top, right, bottom), _) in segs.items()
                         if torch.equal(result[:, top:bottom, left:right], image[:, top:bottom, left:right])]
            return SimpleNamespace(prompts=[(call.seg, call.prompt) for call in sampled], seeds=[(call.seg, call.seed) for call in sampled],
                                   loras=[(call.seg, call.loras) for call in sampled], untouched=untouched)

        def video(wildcard, concat_mode=None, seed=SEED):
            del texts[1:], sampled[:]
            names[:] = ["frames"]
            core.enhance_detail_for_animatediff(np.full((2, 32, 32, 3), 1 / 32, np.float32), SimpleNamespace(model_options={}, loras=[]), clip, vae,
                                                64, True, 64, (0, 0, 32, 32), seed, 4, 6.0, "euler", "normal", [[torch.zeros(1, 77, 768), {}]], [], 0.5,
                                                np.ones((32, 32), np.float32), wildcard_opt=wildcard, wildcard_opt_concat_mode=concat_mode)
            return sampled[0]

        yield SimpleNamespace(detail=detail, do_detail=do_detail, video=video, pack=impact_pack, hooks=hooks, wildcards=wildcards, util_nodes=util_nodes)


@pytest.fixture(params=["DetailerForEach", "DetailerForEachAutoRetry"])
def detailer(harness, request):
    return lambda wildcard, **more: harness.detail(wildcard, harness.do_detail(request.param), **more)


@pytest.mark.parametrize("wildcard", [None, "", " ", "\n", " \n\t"])
def test_without_a_wildcard_every_seg_is_detailed_with_the_positive(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", "positive", "positive", "positive")


@pytest.mark.parametrize("wildcard", ["sun glasses", " sun glasses \n"])
def test_a_wildcard_is_the_prompt_of_every_seg_in_place_of_the_positive(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", "sun glasses", "sun glasses", "sun glasses")


def test_sep_without_an_order_tag_is_part_of_the_prompt(detailer):
    assert detailer("red[SEP]green").prompts == each("ABC", "red[SEP]green", "red[SEP]green", "red[SEP]green")


@pytest.mark.parametrize("wildcard,order", [(None, "ABC"), ("sun glasses", "ABC"), ("[CONCAT]sun glasses", "ABC"), ("[LAB][face] smile", "ABC"),
                                            ("[RND]red[SEP]green[SEP]blue", "ABC"), ("[ASC]red[SEP]green[SEP]blue", "BAC"),
                                            ("[DSC]red[SEP]green[SEP]blue", "CAB"), ("[ASC-SIZE]red[SEP]green[SEP]blue", "ACB"),
                                            ("[DSC-SIZE]red[SEP]green[SEP]blue", "BCA")])
def test_a_seg_is_sampled_with_the_seed_of_the_detailer_plus_its_place_in_the_order(detailer, wildcard, order):
    assert detailer(wildcard).seeds == each(order, SEED, SEED + 1, SEED + 2)


@pytest.mark.parametrize("tag", ORDER)
def test_an_order_tag_gives_the_prompts_to_the_segs_in_its_order(detailer, tag):
    assert detailer(f"[{tag}]red[SEP]green[SEP]blue").prompts == each(ORDER[tag], "red", "green", "blue")


@pytest.mark.parametrize("tag,tops,order", [("ASC", (60, 8), "BAC"), ("DSC", (8, 60), "CBA")])
def test_asc_and_dsc_sort_segs_with_the_same_left_edge_by_their_top_edge(detailer, tag, tops, order):
    segs = {"A": ((8, tops[0], 24, tops[0] + 16), "face"), "B": ((8, tops[1], 24, tops[1] + 16), "face"), "C": ((40, 8, 56, 24), "face")}

    assert detailer(f"[{tag}]red[SEP]green[SEP]blue", segs=segs).prompts == each(order, "red", "green", "blue")


@pytest.mark.parametrize("tag,order", [("ASC-SIZE", "ACB"), ("DSC-SIZE", "BCA")])
def test_the_size_tags_sort_by_the_area_of_the_bbox_and_not_by_its_width(detailer, tag, order):
    segs = {"A": ((8, 8, 40, 16), "face"), "B": ((8, 40, 32, 72), "face"), "C": ((64, 8, 80, 40), "face")}

    assert detailer(f"[{tag}]red[SEP]green[SEP]blue", segs=segs).prompts == each(order, "red", "green", "blue")


def test_the_tag_and_the_prompts_can_each_stand_on_a_line_of_their_own(detailer):
    assert detailer("[ASC]\nred [SEP]\ngreen [SEP]\nblue\n").prompts == each("BAC", "red", "green", "blue")


@pytest.mark.parametrize("wildcard,prompts", [("[ASC]red[SEP]green", ("red", "green", "red")), ("[ASC]red", ("red", "red", "red"))])
def test_with_fewer_prompts_than_segs_the_prompts_start_over(detailer, wildcard, prompts):
    assert detailer(wildcard).prompts == each("BAC", *prompts)


def test_a_prompt_past_the_last_seg_is_not_used(detailer):
    assert detailer("[ASC]red[SEP]green[SEP]blue[SEP]white").prompts == each("BAC", "red", "green", "blue")


@pytest.mark.parametrize("wildcard,order", [("[ASC]", "BAC"), ("[ASC]\n", "BAC"), ("[ASC][SEP]", "BAC"), ("[DSC-SIZE]", "BCA")])
def test_an_order_tag_without_a_prompt_details_with_the_positive_in_its_order(detailer, wildcard, order):
    assert detailer(wildcard).prompts == each(order, "positive", "positive", "positive")


@pytest.mark.parametrize("wildcard,prompts", [("[ASC]red[SEP][SEP]blue", ("red", "positive", "blue")),
                                              ("[ASC]red[SEP] \n [SEP]blue", ("red", "positive", "blue")),
                                              ("[ASC][SEP]green[SEP]blue", ("positive", "green", "blue")),
                                              ("[ASC]red[SEP]green[SEP]", ("red", "green", "positive")),
                                              ("[ASC]red[SEP]green[SEP]\n", ("red", "green", "positive"))])
def test_a_prompt_of_nothing_or_of_white_space_details_its_seg_with_the_positive(detailer, wildcard, prompts):
    assert detailer(wildcard).prompts == each("BAC", *prompts)


def test_a_seg_with_an_empty_mask_takes_no_prompt(detailer):
    assert detailer("[ASC]red[SEP]green[SEP]blue", empty=("A",)).prompts == each("BC", "red", "green")


def test_rnd_gives_each_prompt_to_one_seg(detailer):
    for _ in range(20):
        prompts = detailer("[RND]red[SEP]green[SEP]blue").prompts

        assert [seg for seg, _ in prompts] == list("ABC")
        assert sorted(prompt for _, prompt in prompts) == ["blue", "green", "red"]


def test_rnd_gives_the_prompts_in_another_order_on_another_run(detailer):
    assert len({tuple(detailer("[RND]red[SEP]green[SEP]blue").prompts) for _ in range(40)}) > 1


def test_rnd_with_fewer_prompts_than_segs_draws_from_the_prompts_again(detailer):
    for _ in range(20):
        first, second, third = (prompt for _, prompt in detailer("[RND]red[SEP]green").prompts)

        assert sorted([first, second]) == ["green", "red"]
        assert third in ("red", "green")


def test_rnd_draws_the_order_again_when_the_prompts_start_over(detailer):
    runs = [[prompt for _, prompt in detailer("[RND]red[SEP]green").prompts] for _ in range(40)]

    assert {third == first for first, _, third in runs} == {True, False}


def test_rnd_with_one_prompt_gives_it_to_every_seg(detailer):
    assert detailer("[RND]red").prompts == each("ABC", "red", "red", "red")


@pytest.mark.parametrize("wildcard", ["[ASC]red[SEP][SKIP][SEP]blue", "[ASC]\nred [SEP]\n [SKIP] \n[SEP]\nblue"])
def test_skip_leaves_its_seg_as_it_is_and_the_next_seg_keeps_its_place(detailer, wildcard):
    result = detailer(wildcard)

    assert result.prompts == each("BC", "red", "blue")
    assert result.seeds == each("BC", SEED, SEED + 2)
    assert result.untouched == ["A"]


def test_skip_comes_again_when_the_prompts_start_over(detailer):
    segs = dict(SEGS, D=((100, 100, 116, 116), "face"))
    result = detailer("[ASC]red[SEP][SKIP]", segs=segs)

    assert result.prompts == each("BC", "red", "red")
    assert result.untouched == ["A", "D"]


@pytest.mark.parametrize("wildcard", ["[ASC]red[SEP][STOP][SEP]blue", "[ASC]red[SEP]\n[STOP]\n[SEP]blue"])
def test_stop_leaves_its_seg_and_every_seg_after_it_as_they_are(detailer, wildcard):
    result = detailer(wildcard)

    assert result.prompts == [("B", "red")]
    assert result.untouched == ["A", "C"]


@pytest.mark.parametrize("wildcard", ["[SKIP]", "[STOP]", " [SKIP]\n", "[ASC][STOP]", "[ASC][SKIP]"])
def test_skip_or_stop_as_the_only_prompt_leaves_every_seg_as_it_is(detailer, wildcard):
    result = detailer(wildcard)

    assert result.prompts == []
    assert result.untouched == ["A", "B", "C"]


def test_sep_with_a_number_samples_the_seg_of_the_next_prompt_with_that_seed(detailer):
    result = detailer("[ASC]red[SEP:5]green[SEP:7]blue")

    assert result.prompts == each("BAC", "red", "green", "blue")
    assert result.seeds == each("BAC", SEED, 5, 7)


def test_the_seed_of_a_sep_stays_with_its_prompt_when_the_prompts_start_over(detailer):
    segs = dict(SEGS, D=((100, 100, 116, 116), "face"))
    result = detailer("[ASC]red[SEP:5]green", segs=segs)

    assert result.prompts == each("BACD", "red", "green", "red", "green")
    assert result.seeds == each("BACD", SEED, 5, SEED + 2, 5)


def test_sep_r_samples_the_seg_of_the_next_prompt_with_a_seed_drawn_for_the_run(detailer):
    runs = [dict(detailer("[ASC]red[SEP:R]green[SEP]blue").seeds) for _ in range(2)]

    assert [(run["B"], run["C"]) for run in runs] == [(SEED, SEED + 2)] * 2
    assert runs[0]["A"] != runs[1]["A"]
    assert all(0 <= run["A"] <= 2 ** 50 for run in runs)


def test_concat_adds_the_wildcard_to_the_positive(detailer):
    assert detailer("[CONCAT]sun glasses").prompts == each("ABC", *["positive + sun glasses"] * 3)


@pytest.mark.parametrize("wildcard", ["[CONCAT]", "[CONCAT] \n"])
def test_concat_without_a_prompt_details_with_the_positive(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", "positive", "positive", "positive")


@pytest.mark.parametrize("tag", ORDER)
@pytest.mark.parametrize("tags", ["[CONCAT][{}]", "[{}][CONCAT]"])
def test_concat_before_or_after_an_order_tag_adds_each_prompt_to_the_positive(detailer, tags, tag):
    assert detailer(tags.format(tag) + "red[SEP]green[SEP]blue").prompts == each(ORDER[tag], "positive + red", "positive + green", "positive + blue")


@pytest.mark.parametrize("wildcard", ["[CONCAT][RND]red[SEP]green[SEP]blue", "[RND][CONCAT]red[SEP]green[SEP]blue"])
def test_concat_before_or_after_rnd_adds_each_prompt_to_the_positive(detailer, wildcard):
    prompts = detailer(wildcard).prompts

    assert [seg for seg, _ in prompts] == list("ABC")
    assert sorted(prompt for _, prompt in prompts) == ["positive + blue", "positive + green", "positive + red"]


@pytest.mark.parametrize("wildcard", ["[CONCAT][LAB][face] smile [hand] nails", "[LAB][CONCAT][face] smile [hand] nails"])
def test_concat_before_or_after_lab_adds_the_prompt_of_the_label_to_the_positive(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", "positive + smile", "positive + nails", "positive + smile")


@pytest.mark.parametrize("wildcard,order,prompts", [("[ASC][CONCAT]red[SEP][SEP]blue", "BAC", ("positive + red", "positive", "positive + blue")),
                                                    ("[LAB][CONCAT][face] smile", "ABC", ("positive + smile", "positive", "positive + smile"))])
def test_with_concat_a_seg_without_a_prompt_is_detailed_with_the_positive_alone(detailer, wildcard, order, prompts):
    assert detailer(wildcard).prompts == each(order, *prompts)


def test_skip_works_with_concat(detailer):
    result = detailer("[ASC][CONCAT]red[SEP][SKIP][SEP]blue")

    assert result.prompts == each("BC", "positive + red", "positive + blue")
    assert result.untouched == ["A"]


@pytest.mark.parametrize("wildcard", ["[LAB][face] smile [hand] nails", "[LAB]\n[face] smile\n[hand] nails\n"])
def test_lab_gives_each_seg_the_prompt_of_its_label(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", "smile", "nails", "smile")


@pytest.mark.parametrize("wildcard", ["[LAB][ALL] photo, [face] smile [hand] nails", "[LAB][face] smile [hand] nails [ALL] photo,"])
def test_all_goes_before_the_prompt_of_every_label_with_one_space(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", "photo, smile", "photo, nails", "photo, smile")


def test_a_seg_whose_label_is_not_listed_gets_all_alone(detailer):
    assert detailer("[LAB][ALL] photo [face] smile").prompts == each("ABC", "photo smile", "photo", "photo smile")


def test_without_all_a_seg_whose_label_is_not_listed_is_detailed_with_the_positive(detailer):
    assert detailer("[LAB][face] smile").prompts == each("ABC", "smile", "positive", "smile")


@pytest.mark.parametrize("wildcard", ["[LAB]", "[LAB]\n", "[LAB][face]", "[LAB][face] \n[hand]"])
def test_lab_without_a_prompt_details_with_the_positive(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", "positive", "positive", "positive")


def test_a_label_holds_letters_digits_underscores_dots_and_spaces(detailer):
    segs = {"A": (SEGS["A"][0], "left eye"), "B": (SEGS["B"][0], "v1.5_b"), "C": (SEGS["C"][0], "7")}

    assert detailer("[LAB][left eye] wink [v1.5_b] scar [7] mole", segs=segs).prompts == each("ABC", "wink", "scar", "mole")


def test_the_prompt_of_a_label_can_hold_line_breaks(detailer):
    assert detailer("[LAB][face] long hair,\nblue eyes [hand] nails").prompts == each("ABC", "long hair,\nblue eyes", "nails", "long hair,\nblue eyes")


def test_each_seg_draws_its_options_with_the_seed_it_is_sampled_with(detailer, harness):
    result = detailer(OPTIONS)

    assert result.prompts == [(seg, harness.wildcards.process(OPTIONS, seed)) for seg, seed in result.seeds]
    assert len({prompt for _, prompt in result.prompts}) > 1
    assert detailer(OPTIONS).prompts == result.prompts
    assert detailer(OPTIONS, seed=SEED + 100).prompts != result.prompts


def test_the_prompt_after_a_sep_with_a_number_draws_its_options_with_that_seed(detailer, harness):
    assert detailer(f"[ASC]red[SEP:5]{OPTIONS}[SEP]blue").prompts == each("BAC", "red", harness.wildcards.process(OPTIONS, 5), "blue")


@pytest.mark.parametrize("wildcard,order,prompts", [("sun glasses\n# a note\n", "ABC", ("sun glasses",) * 3),
                                                    ("[ASC]red[SEP]\n# a note\ngreen[SEP]blue", "BAC", ("red", "green", "blue"))])
def test_a_comment_line_is_not_part_of_the_prompt(detailer, wildcard, order, prompts):
    assert detailer(wildcard).prompts == each(order, *prompts)


@pytest.mark.parametrize("wildcard,order,prompts", [("red BREAK green", "ABC", ("red + green",) * 3),
                                                    ("[CONCAT]red BREAK green", "ABC", ("positive + red + green",) * 3),
                                                    ("[ASC]red BREAK green[SEP]blue", "BAC", ("red + green", "blue", "red + green"))])
def test_break_splits_a_prompt_into_parts_that_are_joined(detailer, wildcard, order, prompts):
    assert detailer(wildcard).prompts == each(order, *prompts)


def test_a_lora_tag_loads_the_lora_for_the_seg_of_its_prompt_only(detailer):
    result = detailer("[ASC]<lora:detail:0.8> red[SEP]green[SEP]<lora:style:0.5:0.3> blue")

    assert result.prompts == each("BAC", "red", "green", "blue")
    assert result.loras == each("BAC", [("detail.safetensors", 0.8, 0.8)], [], [("style.safetensors", 0.5, 0.3)])


def test_a_lora_that_is_not_found_is_skipped(detailer):
    result = detailer("<lora:missing:0.8> sun glasses")

    assert result.prompts == each("ABC", "sun glasses", "sun glasses", "sun glasses")
    assert result.loras == each("ABC", [], [], [])


@pytest.mark.parametrize("wildcard,order,prompts,loras", [
    ("<lora:detail:0.8>", "ABC", ("positive",) * 3, ([("detail.safetensors", 0.8, 0.8)],) * 3),
    ("[CONCAT]<lora:detail:0.8>", "ABC", ("positive",) * 3, ([("detail.safetensors", 0.8, 0.8)],) * 3),
    ("[ASC]red[SEP]<lora:detail:0.8>[SEP]blue", "BAC", ("red", "positive", "blue"), ([], [("detail.safetensors", 0.8, 0.8)], [])),
    ("# only a note", "ABC", ("positive",) * 3, ([],) * 3),
    ("[CONCAT]# only a note", "ABC", ("positive",) * 3, ([],) * 3),
    ("[ASC]red[SEP]# only a note[SEP]blue", "BAC", ("red", "positive", "blue"), ([],) * 3)])
def test_a_prompt_that_holds_only_lora_tags_or_comments_details_its_seg_with_the_positive(detailer, wildcard, order, prompts, loras):
    result = detailer(wildcard)

    assert result.prompts == each(order, *prompts)
    assert result.loras == each(order, *loras)


@pytest.mark.parametrize("wildcard,order,prompts", [
    (" [ASC]red[SEP]green[SEP]blue", "BAC", ("red", "green", "blue")),
    ("\n[DSC]red[SEP]green[SEP]blue", "CAB", ("red", "green", "blue")),
    (" [CONCAT]sun glasses", "ABC", ("positive + sun glasses",) * 3),
    ("\n[CONCAT]sun glasses", "ABC", ("positive + sun glasses",) * 3),
    ("[ASC]\n[CONCAT]red[SEP]green[SEP]blue", "BAC", ("positive + red", "positive + green", "positive + blue")),
    ("[ASC] [CONCAT]red[SEP]green[SEP]blue", "BAC", ("positive + red", "positive + green", "positive + blue")),
    ("[CONCAT]\n[ASC]\nred[SEP]green[SEP]blue", "BAC", ("positive + red", "positive + green", "positive + blue")),
    ("[CONCAT] [DSC-SIZE]red[SEP]green[SEP]blue", "BCA", ("positive + red", "positive + green", "positive + blue")),
    ("\n[ASC]\n[CONCAT]\nred[SEP]green[SEP]blue", "BAC", ("positive + red", "positive + green", "positive + blue")),
    (" [LAB][face] smile [hand] nails", "ABC", ("smile", "nails", "smile")),
    (" [LAB][CONCAT][face] smile [hand] nails", "ABC", ("positive + smile", "positive + nails", "positive + smile")),
    ("[LAB]\n[CONCAT]\n[face] smile\n[hand] nails", "ABC", ("positive + smile", "positive + nails", "positive + smile")),
    ("[CONCAT]\n[LAB]\n[face] smile\n[hand] nails", "ABC", ("positive + smile", "positive + nails", "positive + smile"))])
def test_white_space_before_or_between_the_tags_at_the_beginning_does_not_hide_them(detailer, wildcard, order, prompts):
    assert detailer(wildcard).prompts == each(order, *prompts)


@pytest.mark.parametrize("wildcard", ["[asc]red[SEP]green", "[Asc]red[SEP]green", "[concat]sun glasses", "[lab][face] smile"])
def test_a_tag_in_lower_case_is_part_of_the_prompt(detailer, wildcard):
    assert detailer(wildcard).prompts == each("ABC", wildcard, wildcard, wildcard)


@pytest.mark.parametrize("wildcard,prompts", [("[ASC]red[sep]green[sep]blue", ("red[sep]green[sep]blue",) * 3),
                                              ("[ASC]red[SEP][skip][SEP]blue", ("red", "[skip]", "blue")),
                                              ("[ASC]red[SEP][stop][SEP]blue", ("red", "[stop]", "blue"))])
def test_sep_skip_and_stop_in_lower_case_are_part_of_the_prompt(detailer, wildcard, prompts):
    result = detailer(wildcard)

    assert result.prompts == each("BAC", *prompts)
    assert result.untouched == []


@pytest.mark.parametrize("wildcard,prompts", [("[LAB][all] photo [face] smile", ("smile", "positive", "smile")),
                                              ("[LAB][FACE] smile [Hand] nails", ("positive", "positive", "positive"))])
def test_a_label_and_all_are_read_in_the_case_they_are_written_in(detailer, wildcard, prompts):
    assert detailer(wildcard).prompts == each("ABC", *prompts)


def test_sep_with_a_word_that_is_neither_a_number_nor_r_separates_as_sep_does(detailer):
    result = detailer("[ASC]red[SEP:r]green[SEP:abc]blue")

    assert result.prompts == each("BAC", "red", "green", "blue")
    assert result.seeds == each("BAC", SEED, SEED + 1, SEED + 2)


@pytest.mark.parametrize("wildcard", ["red[SEP: 5]green", "red[SEP:-5]green", "red[SEP:]green", "red[ SEP]green"])
def test_sep_written_in_another_way_is_part_of_the_prompt(detailer, wildcard):
    assert detailer("[ASC]" + wildcard).prompts == each("BAC", wildcard, wildcard, wildcard)


@pytest.mark.parametrize("wildcard,order,prompts", [("sun glasses [CONCAT]", "ABC", ("sun glasses [CONCAT]",) * 3),
                                                    ("[CONCAT][CONCAT]red", "ABC", ("positive + [CONCAT]red",) * 3),
                                                    ("[ASC]red[SEP][CONCAT]green[SEP]blue", "BAC", ("red", "[CONCAT]green", "blue")),
                                                    ("[LAB][face] smile [CONCAT]", "ABC", ("smile", "positive", "smile"))])
def test_concat_past_the_tags_at_the_beginning_does_not_add_to_the_positive(detailer, wildcard, order, prompts):
    assert detailer(wildcard).prompts == each(order, *prompts)


@pytest.mark.parametrize("wildcard,prompts", [("[ASC][DSC]red[SEP]green[SEP]blue", ("[DSC]red", "green", "blue")),
                                              ("[ASC][LAB][face] smile", ("[LAB][face] smile",) * 3)])
def test_a_second_order_tag_or_lab_after_an_order_tag_is_part_of_the_first_prompt(detailer, wildcard, prompts):
    assert detailer(wildcard).prompts == each("BAC", *prompts)


@pytest.mark.parametrize("wildcard,prompts", [("[ASC]red[SEP][SKIP] text[SEP]blue", ("red", "[SKIP] text", "blue")),
                                              ("[ASC]red[SEP]text [STOP][SEP]blue", ("red", "text [STOP]", "blue")),
                                              ("[ASC]red[SEP][SKIP][SKIP][SEP]blue", ("red", "[SKIP][SKIP]", "blue"))])
def test_skip_or_stop_with_more_in_its_prompt_is_part_of_the_prompt(detailer, wildcard, prompts):
    result = detailer(wildcard)

    assert result.prompts == each("BAC", *prompts)
    assert result.untouched == []


@pytest.mark.parametrize("wildcard,prompts", [("[LAB][face] [SKIP] [hand] nails", ("positive", "nails", "positive")),
                                              ("[LAB][face] [STOP] [hand] nails", ("positive", "nails", "positive")),
                                              ("[LAB][ALL] photo [face] [SKIP]", ("photo", "photo", "photo")),
                                              ("[LAB][SKIP]", ("positive", "positive", "positive"))])
def test_within_lab_skip_and_stop_are_labels_and_leave_no_seg_as_it_is(detailer, wildcard, prompts):
    result = detailer(wildcard)

    assert result.prompts == each("ABC", *prompts)
    assert result.untouched == []


def test_within_lab_a_seg_with_the_label_skip_gets_the_prompt_of_that_label(detailer):
    segs = dict(SEGS, C=(SEGS["C"][0], "SKIP"))

    assert detailer("[LAB][face] smile [SKIP] scar", segs=segs).prompts == each("ABC", "smile", "positive", "scar")


@pytest.fixture
def retried(harness):
    class RetryOnce(harness.hooks.DetailerHook):
        calls = 0

        def should_retry_patch(self, patch):
            self.calls += 1
            return self.calls % 2 == 1

    return lambda wildcard: harness.detail(wildcard, harness.do_detail("DetailerForEachAutoRetry"), detailer_hook=RetryOnce(), max_retries=3)


def test_a_retry_samples_the_seg_again_with_the_same_prompt_and_the_next_seed(retried):
    result = retried("[ASC]red[SEP]green[SEP]blue")

    assert result.prompts == each("BBAACC", "red", "red", "green", "green", "blue", "blue")
    assert result.seeds == each("BBAACC", SEED, SEED + 1, SEED + 1, SEED + 2, SEED + 2, SEED + 3)


def test_a_retry_draws_the_options_again_with_its_seed(retried, harness):
    result = retried(OPTIONS)

    assert result.seeds == each("AABBCC", SEED, SEED + 1, SEED + 1, SEED + 2, SEED + 2, SEED + 3)
    assert result.prompts == [(seg, harness.wildcards.process(OPTIONS, seed)) for seg, seed in result.seeds]


# No node hands a wildcard to the function of the video Detailers, so these call it.
DETAIL = [("detail.safetensors", 0.8, 0.8)]


@pytest.mark.parametrize("wildcard,concat_mode,prompt,loras", [
    (None, None, "positive", []), ("", None, "positive", []), (" \n", None, "positive", []), (" \n", "concat", "positive", []),
    ("sun glasses", None, "sun glasses", []), ("sun glasses", "concat", "positive + sun glasses", []),
    ("red BREAK green\n# a note", "concat", "positive + red + green", []),
    ("<lora:detail:0.8> sun glasses", None, "sun glasses", DETAIL),
    ("<lora:detail:0.8>", None, "positive", DETAIL), ("<lora:detail:0.8>", "concat", "positive", DETAIL),
    ("# only a note", None, "positive", []), ("# only a note", "concat", "positive", [])])
def test_the_function_of_the_video_detailers_reads_a_wildcard_as_the_detailers_of_a_picture_do(harness, wildcard, concat_mode, prompt, loras):
    call = harness.video(wildcard, concat_mode)

    assert (call.prompt, call.loras) == (prompt, loras)


def test_the_function_of_the_video_detailers_draws_the_options_with_the_seed_it_samples_with(harness):
    calls = [harness.video(OPTIONS, seed=seed) for seed in (SEED, SEED, SEED + 1)]

    assert [(call.prompt, call.seed) for call in calls] == [(harness.wildcards.process(OPTIONS, seed), seed) for seed in (SEED, SEED, SEED + 1)]
    assert calls[0].prompt != calls[2].prompt


def face_detector(segs):
    return SimpleNamespace(setAux=lambda aux: None, detect=lambda image, threshold, dilation, crop_factor, drop_size, detailer_hook=None: segs)


FACE = (0.5, 0, 1.0, "none", 0, 0.9, 0, 0.7, "False", 10)
NODES = {
    "DetailerForEach": lambda node, g: node.doit(g.image, g.segs, g.model, g.clip, g.vae, 64, True, 64, g.seed, 4, 6.0, "euler", "normal",
                                                 g.positive, [], 0.5, 0, True, True, g.wildcard),
    "DetailerForEachAutoRetry": lambda node, g: node.doit(g.image, g.segs, g.model, g.clip, g.vae, 64, True, 64, g.seed, 4, 6.0, "euler", "normal",
                                                          g.positive, [], 0.5, 0, True, True, g.wildcard),
    "DetailerForEachTest": lambda node, g: node.doit(g.image, g.segs, g.model, g.clip, g.vae, 64, True, 64, g.seed, 4, 6.0, "euler", "normal",
                                                     g.positive, [], 0.5, 0, True, True, g.wildcard),
    "DetailerForEachPipe": lambda node, g: node.doit(g.image, g.segs, 64, True, 64, g.seed, 4, 6.0, "euler", "normal", 0.5, 0, True, True,
                                                     (g.model, g.clip, g.vae, g.positive, []), g.wildcard),
    "DetailerForEachTestPipe": lambda node, g: node.doit(g.image, g.segs, 64, True, 64, g.seed, 4, 6.0, "euler", "normal", 0.5, 0, True, True,
                                                         (g.model, g.clip, g.vae, g.positive, []), g.wildcard),
    "FaceDetailer": lambda node, g: node.doit(g.image, g.model, g.clip, g.vae, 64, True, 64, g.seed, 4, 6.0, "euler", "normal", g.positive, [],
                                              0.5, 0, True, True, *FACE, face_detector(g.segs), g.wildcard),
    "FaceDetailerPipe": lambda node, g: node.doit(g.image, (g.model, g.clip, g.vae, g.positive, [], g.wildcard, face_detector(g.segs),
                                                            None, None, None, None, None, None, None),
                                                  64, True, 64, g.seed, 4, 6.0, "euler", "normal", 0.5, 0, True, True, *FACE),
}


@pytest.mark.parametrize("node", NODES)
def test_the_wildcard_of_every_detailer_node_reads_the_tags(harness, node):
    result = harness.detail("[DSC][CONCAT]red[SEP][SKIP][SEP:7]" + OPTIONS, lambda given: NODES[node](getattr(harness.pack, node)(), given)[0])

    assert result.prompts == each("CB", "positive + red", "positive + " + harness.wildcards.process(OPTIONS, 7))
    assert result.seeds == each("CB", SEED, 7)
    assert result.untouched == ["A"]


def wildcard_prompt(harness, string, delimiter="\\n", prefix_all="", postfix_all="", restrict_to_tags="", exclude_tags=""):
    return harness.util_nodes.WildcardPromptFromString().doit(string, delimiter, prefix_all, postfix_all, restrict_to_tags, exclude_tags)


def test_wildcard_prompt_from_string_writes_a_lab_line_for_each_part(harness):
    assert wildcard_prompt(harness, "man, smiling\nwoman, laughing\nchild") == ("[LAB]\n[1] man, smiling\n[2] woman, laughing\n[3] child", "1, 2, 3")


def test_wildcard_prompt_from_string_splits_at_its_delimiter(harness):
    assert wildcard_prompt(harness, "man, smiling|woman, laughing", delimiter="|") == ("[LAB]\n[1] man, smiling\n[2] woman, laughing", "1, 2")


def test_wildcard_prompt_from_string_puts_the_prefix_and_the_postfix_around_every_part(harness):
    wildcard, _ = wildcard_prompt(harness, "man, smiling\nwoman", prefix_all="photo,", postfix_all=", detailed face")

    assert wildcard == "[LAB]\n[1] photo, man, smiling, detailed face\n[2] photo, woman, detailed face"


def test_wildcard_prompt_from_string_reads_inputs_that_are_not_linked_as_empty(harness):
    assert wildcard_prompt(harness, "man, smiling", prefix_all=None, postfix_all=None, restrict_to_tags=None, exclude_tags=None) == ("[LAB]\n[1] man, smiling", "1")


@pytest.mark.parametrize("filters,line", [({"restrict_to_tags": "glasses, smile, hat"}, "hat, smile, glasses"),
                                          ({"exclude_tags": "smile, blurry"}, "hat, red lipstick, glasses"),
                                          ({"restrict_to_tags": "glasses, smile, hat, red lipstick", "exclude_tags": "smile"}, "hat, red lipstick, glasses")])
def test_the_tags_that_pass_the_filters_keep_their_order_and_come_once(harness, filters, line):
    assert wildcard_prompt(harness, "hat, smile, hat, red lipstick, blurry, glasses, hat", **filters)[0] == f"[LAB]\n[1] {line}"


@pytest.mark.parametrize("filters,line", [({"restrict_to_tags": "glasses,smile,hat"}, "hat, smile, glasses"),
                                          ({"restrict_to_tags": " glasses ,smile,  hat "}, "hat, smile, glasses"),
                                          ({"exclude_tags": "smile,blurry"}, "hat, red lipstick, glasses"),
                                          ({"exclude_tags": "smile ,  blurry "}, "hat, red lipstick, glasses"),
                                          ({"restrict_to_tags": " ", "exclude_tags": "smile,blurry"}, "hat, red lipstick, glasses")])
def test_a_filter_takes_its_tags_with_or_without_white_space_around_the_commas(harness, filters, line):
    assert wildcard_prompt(harness, "hat, smile, hat, red lipstick, blurry, glasses, hat", **filters)[0] == f"[LAB]\n[1] {line}"


@pytest.mark.parametrize("string", ["hat,smile,glasses", " hat ,smile ,  glasses "])
def test_the_tags_of_a_part_are_read_with_or_without_white_space_around_the_commas(harness, string):
    assert wildcard_prompt(harness, string, exclude_tags="smile")[0] == "[LAB]\n[1] hat, glasses"


def test_a_filter_compares_a_tag_in_the_case_it_is_written_in(harness):
    assert wildcard_prompt(harness, "hat, smile, glasses", restrict_to_tags="Glasses, SMILE, hat")[0] == "[LAB]\n[1] hat"


def test_a_part_whose_tags_are_all_filtered_out_keeps_its_label(harness):
    assert wildcard_prompt(harness, "man, smiling\nblurry\nchild", exclude_tags="blurry") == ("[LAB]\n[1] man, smiling\n[2]\n[3] child", "1, 2, 3")


def test_the_detailer_gives_each_seg_the_line_wildcard_prompt_from_string_wrote_for_its_label(harness, detailer):
    wildcard, labels = wildcard_prompt(harness, "man, smiling, blurry\nblurry\nwoman, laughing", prefix_all="photo,", exclude_tags="blurry")
    segs = {name: (box, label) for (name, (box, _)), label in zip(SEGS.items(), labels.split(", "))}

    assert detailer(wildcard, segs=segs).prompts == each("ABC", "photo, man, smiling", "photo,", "photo, woman, laughing")
