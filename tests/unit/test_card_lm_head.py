"""railnet/runtime/card_lm_head.py: the card's top-k logits and their error bound give the
host's greedy token, exactly -- ties, near-ties and the uncertified fallback included."""

from __future__ import annotations

import numpy as np
import pytest

from railnet.embedding import tied_logits
from railnet.runtime.bf16_tile_model import block_fixed
from railnet.runtime.bf16w_card_emulator import exact_linear_f32
from railnet.runtime.card_lm_head import CardArgmax, card_topk


def _bf16(x) -> np.ndarray:
    """float -> BF16 bit patterns, round to nearest even."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _card_logits(rows: np.ndarray, hn: np.ndarray) -> np.ndarray:
    """The card's LM head logits, as Bf16wCardEmulator.linear computes them."""
    from railnet.runtime.bf16_tile_model import rail_scale_exp

    q, scale = block_fixed(hn)
    f32, e0 = exact_linear_f32(rows, q[None], "bf16")
    return (f32.astype(np.float64) * 2.0 ** (e0 - rail_scale_exp("bf16")) * scale)[0]


def test_card_topk_is_the_largest_first_the_earlier_row_on_a_tie():
    z = np.array([1.0, 3.0, -0.0, 3.0, 0.0, -2.0, 3.0])
    ids, vals = card_topk(z, 6)
    assert ids.tolist() == [1, 3, 6, 0, 4, 2]  # ties: earlier first; +0.0 above -0.0
    assert vals.tolist() == [3.0, 3.0, 3.0, 1.0, 0.0, -0.0]
    assert card_topk(z, 99)[0].size == z.size


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(5)
    e = rng.standard_normal((3000, 64)) * 0.05
    e[100] = e[2000]  # an exact tie: the earlier row is the token
    e[2001] = e[7] * (1 + 2.0**-12)  # near-ties
    e[2002] = e[7]
    e[9] = e[7] * (1 - 2.0**-9)
    return _bf16(e)


def test_the_certified_token_is_the_hosts(table):
    head = CardArgmax(table, k=16)
    rng = np.random.default_rng(6)
    e = table.astype(np.uint32) << 16
    rows_f = e.view(np.float32).astype(np.float64)
    hs = [rng.standard_normal(64) * s for s in (0.1, 1.0, 30.0) for _ in range(40)]
    hs += [rows_f[2000] * 3.0, rows_f[7] * 2.0, rows_f[9], np.zeros(64)]
    for hn in hs:
        want = int(np.argmax(tied_logits(table, hn)))
        ids, vals = card_topk(_card_logits(table, hn), head.k)
        got = head.token(hn, ids, vals)
        assert got is None or got == want, (got, want)
    assert head.stats["certified"] >= len(hs) - 2, head.stats
    # the exact tie of rows 100 and 2000: the first is the host's token
    hn = rows_f[2000] * 3.0
    assert int(np.argmax(tied_logits(table, hn))) == 100
    assert head.token(hn, *card_topk(_card_logits(table, hn), 16)) == 100


def test_a_tie_at_the_last_returned_row_is_not_certified(table):
    """Rows 100 and 2000 are equal and the largest: with two rows returned, a third equal
    one could have been left out -- not certified; with three, the tie is inside and the
    earlier row is the token. A gap of a few ulps of BF16 is certified (rows 2001 / 7)."""
    rows_f = (table.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    hn = rows_f[2000] * 3.0
    z = _card_logits(table, hn)
    head = CardArgmax(table, k=2)
    assert head.token(hn, *card_topk(z, 2)) is None
    assert head.stats["certified"] == 0
    assert CardArgmax(table, k=3).token(hn, *card_topk(z, 3)) == 100
    hn = rows_f[7] * 2.0
    want = int(np.argmax(tied_logits(table, hn)))
    assert want == 2001
    assert head.token(hn, *card_topk(_card_logits(table, hn), 2)) == want


def test_greedy_decoding_with_the_lm_head_on_the_card_gives_the_hosts_tokens(tmp_path):
    from railnet.compiler.model import compile_model
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.transformer import RailNetModel
    from tests.exactness.test_end_to_end_runtime import _build_model

    src, _ = _build_model(np.random.default_rng(0), tmp_path)
    out = tmp_path / "compiled"
    report = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
    )
    assert report["verdict"] == "PASS"
    toks = {}
    for on_card in (False, True):
        model = RailNetModel.load(str(out))
        model.attach_card(Bf16wCardEmulator(str(src)), lm_head=on_card, lm_head_k=8)
        rows = []
        for prompt in ([3, 17, 5], [1, 2, 3, 4, 5, 6, 7], [11]):
            caches: list = [None] * model.n_layers
            h, _ = model.run_layers(model.embed(prompt), caches, 0, backend="card")
            pos, seq = len(prompt), []
            for _ in range(8):
                t = model.next_token(h)
                seq.append(t)
                h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
                pos += 1
            rows.append(seq)
        toks[on_card] = rows
        if on_card:
            assert model._card_head.stats["calls"] == 24
            assert model._card_head.stats["certified"] > 0
    assert toks[True] == toks[False]
