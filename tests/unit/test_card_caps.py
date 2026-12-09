"""The capability registers' encoding and the driver's check of a configuration against them."""

from __future__ import annotations

import pytest

from railnet.runtime.card_caps import (
    CARD_ID,
    REG_CARD_ID,
    check_caps,
    decode_caps,
    encode_caps,
)

EXACT_CARD = {
    "num_tiles": 12,
    "rails": 256,
    "codebook_depth": 8192,
    "route_depth": 16,
    "max_terms": 3,
    "datapath": "bf16w",
    "lanes": 3,
    "act_w": 32,
    "term_w": 11,
    "route_w": 13,
    "prog_block": True,
    "weight_stream": False,
    "stream_width": 32,
    "codebook_banks": 1,
    "resident_words": 1 << 20,
    "x_depth": 2048,
    "prog_engine": True,
    "layer_sequencer": True,
    "weight_port": "external",
    "prog_port": "external",
    "fp16_rails": True,
    "overlap": False,
    "codebook_share": 2,
    "rail_share": True,
    "route_code_short": 10,
    "route_code_groups": 3,
    "batch": 1,
    "abort": True,
    "acc_lanes": 2,  # two-lane tiles, a route's third term deferred
    "defer_depth": 16,
    "prog_entries": 4,  # the programming engine writes four entries a cycle
    "topk": 16,  # a top-k unit on the results (the LM head on the card)
    "prog_overlap": True,  # codebooks load under the layer before
    "result_words": 8,  # results out to the sequencer eight a beat
    "k_split": 2,  # each row summed in two parts by its tiles
    "acc_w": 44,  # its tiles' Stage A accumulators
    "cb_side": 1024,  # two-term codebook words, 1,024 third terms in a side table
    "prog_words": 0,
    "word_w": 156,
    "load_w": 156,
}

GRID = EXACT_CARD | {
    "num_tiles": 256,
    "rails": 32,
    "datapath": "int8",
    "act_w": 16,
    "term_w": 9,
    "route_w": 16,
    "codebook_depth": 64,
    "route_depth": 512,
    "weight_stream": True,
    "stream_width": 16 + 16 * 256,
    "codebook_banks": 2,
    "resident_words": 0,
    "x_depth": 0,
    "prog_engine": False,
    "layer_sequencer": False,
    "weight_port": None,
    "prog_port": None,
    "fp16_rails": False,
    "codebook_share": 1,
    "rail_share": False,
    "route_code_short": 0,
    "route_code_groups": 0,
    "batch": 0,  # a card built before batching: one token per pass
    "abort": False,
    "acc_lanes": 0,  # built before two-lane tiles: as many as its lanes
    "defer_depth": 0,
    "prog_entries": 0,  # built before wide programming: one entry a cycle
    "topk": 0,  # no top-k unit
    "prog_overlap": False,  # codebooks load between layers
    "result_words": 0,  # built before wide results: one
    "k_split": 0,  # built before K-split: one part a row
    "acc_w": None,  # built before the field: 48
    "cb_side": 0,  # three-term codebook words
    "word_w": None,
    "load_w": None,
}


@pytest.mark.parametrize("caps", [EXACT_CARD, GRID])
def test_the_registers_read_back_every_key(caps):
    words = encode_caps(caps)
    assert words[REG_CARD_ID] == CARD_ID
    assert all(0 <= w < 1 << 32 for w in words.values())
    assert decode_caps(lambda a: words.get(a, 0)) == caps


def test_a_card_without_the_registers_reads_as_none():
    assert decode_caps(lambda a: 0) is None


def test_a_value_that_does_not_fit_is_refused_not_truncated():
    with pytest.raises(ValueError, match="rails=4096 does not fit"):
        encode_caps(EXACT_CARD | {"rails": 4096})
    with pytest.raises(ValueError, match="weight_port"):
        encode_caps(EXACT_CARD | {"weight_port": "pcie"})


def test_the_check_allows_less_but_never_different_or_more():
    card = EXACT_CARD
    # a feature left off, less memory, an unused coded stream: fine
    assert (
        check_caps(
            card,
            {
                "layer_sequencer": False,
                "resident_words": 1024,
                "route_code_short": 0,
                "route_code_groups": 3,
                "batch": 0,  # 0 (an older card's field) and 1 are one token per pass
                "foo": 1,
            },
        )
        == []
    )
    problems = check_caps(
        card,
        {
            "codebook_share": 1,  # geometry
            "rails": 96,
            "overlap": True,  # a feature the card lacks
            "codebook_depth": 16384,  # more than it has
            "route_code_short": 9,  # a different code
            "route_code_groups": 1,  # one stream where the card decodes three
            "batch": 4,  # four tokens per pass where the card takes one
        },
    )
    assert len(problems) == 7, problems
    assert "codebook_share=1 but the card reports 2" in problems[0]


def test_acc_w_must_match_and_an_older_card_is_48_bits():
    from railnet.runtime.card_caps import check_caps

    assert check_caps({"acc_w": 44}, {"acc_w": 44}) == []
    assert check_caps({"acc_w": 44}, {"acc_w": 48})  # a driver told 48 on a 44-bit card
    assert check_caps({"acc_w": None}, {"acc_w": 48}) == []  # older card: 48
    assert check_caps({"acc_w": None}, {"acc_w": 44})


def test_cb_side_must_match_the_card():
    """The driver orders each codebook for the card's layout: a driver told a different
    side table (or none on a card with one) would program codebooks the decoders misread."""
    from railnet.runtime.card_caps import check_caps

    assert check_caps({"cb_side": 1024}, {"cb_side": 1024}) == []
    assert check_caps({"cb_side": 0}, {"cb_side": None}) == []
    assert check_caps({"cb_side": 1024}, {"cb_side": 0})
    assert check_caps({"cb_side": 0}, {"cb_side": 512})
