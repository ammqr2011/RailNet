"""research/scale_32b.py: a 32B model's projection rests on the main-design model -- run on
Gemma3 1B's shapes with the carried-over statistics it gives main_design's own numbers -- and
its shapes, codebooks and layer unit are what they say."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research"))

import main_design as md  # noqa: E402
import scale_32b as sc  # noqa: E402


def _inputs():
    fit = sc.routes_fit()
    share = md.load("qwen2_5_0_5b_linear_stats.json")["terms_share"][2]
    bits = float(md.load("route_id_entropy.json")["summary"]["card_code_bits"])
    return fit, share, bits


def test_gemma3_1b_through_the_32b_code_is_main_designs():
    """Synthetic linears (measured per-weight statistics, the routes fit) on Gemma3 1B's
    shapes: the same tokens a second on 4,096 tiles as main_design's measured linears."""
    fit, share, bits = _inputs()
    lins, head = sc.synth_linears(sc.GEMMA3_1B, fit, share)
    ref = {r["layer_unit"]: r["single_stream_tok_s"]
           for r in md.load("main_design.json")["layer_unit_as_built"]["rows"]
           if r["tiles"] == 4096 and r["weights"] == "resident"}  # fmt: skip
    for unit, key in (("assumed", "assumed (256 a cycle)"), ("as built", "as built (measured)")):
        r = sc.run(sc.GEMMA3_1B, lins, head, tiles=4096, context=256, batch=1, unit=unit,
                   port_as_built=False, design="main", bw_GBps=0, clock_hz=1e9, bits=bits)  # fmt: skip
        assert r["tok_s_one_sequence"] == pytest.approx(ref[key], rel=1e-3)


def test_the_32b_model_its_codebooks_and_its_layer_unit():
    fit, share, _ = _inputs()
    p = sc.params(sc.QWEN25_32B)
    assert p["parameters"] == pytest.approx(32.76e9, rel=1e-3)  # Qwen2.5-32B
    lins, head = sc.synth_linears(sc.QWEN25_32B, fit, share)
    assert len(lins) == 64 * 7
    # every linear's routes fit the card's 8,192-entry codebook, the LM head's too
    assert max(lin["routes"] for lin in lins) < md.CODEBOOK_DEPTH
    assert head["distinct_values"] < md.CODEBOOK_DEPTH
    # the layer unit as built: the Gemma3 1B costs it was measured on, rescaled back
    g = sc.unit_as_built(sc.GEMMA3_1B, 256)
    assert g == pytest.approx(md.layer_unit_cycles_as_built(256, 1), rel=0.01)
    # attention grows with the context; the assumed unit is far faster than the built one
    q1, q8 = sc.unit_as_built(sc.QWEN25_32B, 1024), sc.unit_as_built(sc.QWEN25_32B, 8192)
    assert q8 > 6 * q1
    assert sc.unit_assumed(sc.QWEN25_32B, 1024) < q1 / 10
