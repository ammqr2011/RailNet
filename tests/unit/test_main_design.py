"""research/main_design.py: the main-card model's terms against the card's measured cycles,
and the steps doing what they say on a small layer stack."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research"))

import main_design as md  # noqa: E402


def test_fitted_terms_match_the_measured_card():
    """Stage B per group exactly, the per-linear fixed cycles within 0.2 %, at 1, 2 and 4
    tokens a pass (RTL simulation, results/card_batched_cycles.json)."""
    for row in md.check_fits():
        assert row["stage_b_model"] == row["stage_b_measured"], row
        assert row["fixed_model"] == pytest.approx(row["fixed_measured"], rel=2e-3), row


def _stack(layers=2):
    shapes = {
        "q_proj": (1024, 1152), "k_proj": (256, 1152), "v_proj": (256, 1152),
        "o_proj": (1152, 1024), "gate_proj": (6912, 1152), "up_proj": (6912, 1152),
        "down_proj": (1152, 6912),
    }  # fmt: skip
    return [
        {
            "layer": b,
            "role": role,
            "out": o,
            "in": i,
            "rails": 256,
            "routes": 4000,
            "three_term_per_row_max": 40,
        }  # fmt: skip
        for b in range(layers)
        for role, (o, i) in shapes.items()
    ]


HEAD = {"out": 262144, "in": 1152, "distinct_values": 6094}


def test_each_card_step_cuts_the_cards_cycles_at_thousands_of_tiles():
    linears = _stack()
    cycles = [
        sum(md.token_cycles(linears, HEAD, 4096, md.options(step))["parts"].values())
        for step in (1, 2, 3, 4, 5)
    ]
    assert cycles == sorted(cycles, reverse=True) and len(set(cycles)) == 5, cycles


def test_codebook_loads_between_linears_are_the_serial_engine_only():
    linears = _stack(1)
    serial = md.token_cycles(linears, HEAD, 4096, md.options(1))["parts"]
    assert serial["codebook_engine"] == sum(256 + 4000 + 2 for _ in linears)
    wide = md.token_cycles(linears, HEAD, 4096, md.options(2))["parts"]
    assert wide["codebook_engine"] == sum(-(-(256 + 4000 + 2) // 8) for _ in linears)
    hidden = md.token_cycles(linears, HEAD, 12, md.options(3))["parts"]
    assert hidden["codebook_engine"] == 0  # 12 tiles: every linear outlasts its next load


def test_two_lanes_cost_the_slowest_rows_three_term_weights():
    linears = _stack(1)
    # (results out 8 words a cycle: a pass's 4,096 results not its bound)
    three = md.token_cycles(linears, HEAD, 4096, md.options(4, result_words=8))["parts"]["passes"]
    two = md.token_cycles(linears, HEAD, 4096, md.options(4, lanes=2, result_words=8))["parts"][
        "passes"
    ]
    # q/k/v 1 group of 4,096 tiles, o 1, gate/up 4, down 1: each 40 cycles longer
    assert two - three == 7 * 40


def test_k_split_rows_shorten_the_down_projection():
    down = [m for m in _stack(1) if m["role"] == "down_proj"]
    whole = md.token_cycles(down, HEAD, 4096, md.options(4, result_words=8))["parts"]["passes"]
    split = md.token_cycles(down, HEAD, 4096, md.options(5, result_words=8))["parts"]["passes"]
    # 6,912 inputs a pass against six parts of 1,152 (2 groups of 4,096 tiles) + merges
    assert whole == 6912 + 8 + 1
    assert split == 2 * (1152 + 8 + 1)


def test_the_lm_head_moves_from_host_to_card():
    host_row = {
        "context": 256,
        "embed_norms_attention_gelu_ms": 10.49,
        "lm_head_q8_exact_ms": 15.81,
    }
    off = md.evaluate(_stack(1), HEAD, host_row, 11.39, 1e9, 819.2, md.options(5), 4096)
    on = md.evaluate(_stack(1), HEAD, host_row, 11.39, 1e9, 819.2, md.options(6), 4096)
    assert off["host_ms_per_token"] == pytest.approx(26.3)
    assert on["host_ms_per_token"] == pytest.approx(10.49)
    assert on["card_cycles_per_pass"] > off["card_cycles_per_pass"]


def test_results_out_a_word_a_cycle_bound_thousands_of_tiles():
    """As built the tile array's results leave a word a cycle: a pass of 4,096 rows takes
    4,096 cycles to empty, longer than its 1,152 inputs -- 8 words a cycle hide it again."""
    gate = [m for m in _stack(1) if m["role"] == "gate_proj"]  # 6,912 rows: two passes
    one = md.token_cycles(gate, HEAD, 4096, md.options(5))["parts"]["passes"]
    eight = md.token_cycles(gate, HEAD, 4096, md.options(5, result_words=8))["parts"]["passes"]
    assert one == 2 * (4096 + 1) and eight == 2 * (1152 + 8 + 1)
