"""Drafted tokens verified in chunks give generate()'s tokens exactly.

railnet/runtime/speculative.py runs the last token and a few guessed ones through the model
as one chunk (one batched card pass) and keeps the guesses the model agrees with. That is
only lossless if every row of the chunk gets the bits a one-token step would: the chunk's
attention gives each row the bits of a one-token step (the host's softmax ignores the keys
a row does not see; TransformerContext.row_exact runs it row by row), and the exact backends compute
each row of a linear on its own.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.compiler.model import compile_model
from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
from railnet.runtime.speculative import generate_speculative, propose
from railnet.runtime.transformer import RailNetModel
from railnet.transformer import KVCache, truncate_cache
from tests.exactness.test_end_to_end_runtime import _build_model


def test_propose_continues_the_latest_earlier_occurrence_of_the_tail():
    ctx = [1, 2, 3, 4, 9, 1, 2, 3, 5, 6, 1, 2, 3]
    assert propose(ctx, 2) == [5, 6]  # the latest [1, 2, 3] before the tail
    assert propose(ctx, 5, ngram=1) == [5, 6, 1, 2, 3]  # [3] was last followed by 5
    assert propose([7, 8, 9], 3) == []  # nothing repeats
    assert propose(ctx, 0) == []
    assert propose([4, 4, 4], 3) == [4]  # [4, 4] occurred at 0, followed by one 4


def test_truncate_cache_keeps_the_first_positions():
    c = KVCache(2, 4)
    k = np.arange(2 * 5 * 4, dtype=np.float64).reshape(2, 5, 4)
    c.update(k, -k)
    assert truncate_cache(c, 3).len == 3
    k2, _ = c.update(k[:, :1], -k[:, :1])
    np.testing.assert_array_equal(k2, np.concatenate([k[:, :3], k[:, :1]], axis=1))
    d = truncate_cache({"K": k, "V": -k}, 2)
    assert d["K"].shape == (2, 2, 4)
    with pytest.raises(ValueError):
        truncate_cache(c, 9)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    root = tmp_path_factory.mktemp("speculative")
    src, _ = _build_model(np.random.default_rng(0), root)
    out = root / "compiled"
    assert (
        compile_model(
            str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
        )["verdict"]
        == "PASS"
    )
    return src, out


def _model(src, out, card: bool):
    model = RailNetModel.load(str(out))
    if card:
        model.attach_card(Bf16wCardEmulator(str(src)))
    return model


@pytest.mark.parametrize("row_exact", [False, True])
@pytest.mark.parametrize("backend", ["rail", "card"])
def test_a_chunk_gives_every_row_the_bits_of_one_token_steps(compiled, backend, row_exact):
    """As a whole chunk (the host's softmax ignores keys a row does not see) and row by row."""
    src, out = compiled
    model = _model(src, out, backend == "card")
    prompt, chunk = [3, 1, 4, 1, 5], [9, 2, 6, 5]
    caches: list = [None] * model.n_layers
    model.run_layers(model.embed(prompt), caches, 0, backend=backend)
    one = []
    for j, t in enumerate(chunk):
        h, _ = model.run_layers(model.embed([t]), caches, len(prompt) + j, backend=backend)
        one.append(model.logits(h))
    caches = [None] * model.n_layers
    model.run_layers(model.embed(prompt), caches, 0, backend=backend)
    model.ctx.row_exact = row_exact
    try:
        h, _ = model.run_layers(model.embed(chunk), caches, len(prompt), backend=backend)
    finally:
        model.ctx.row_exact = False
    for j in range(len(chunk)):
        np.testing.assert_array_equal(model.logits(h[j : j + 1]), one[j])


@pytest.mark.parametrize("backend", ["rail", "card"])
def test_speculative_decoding_gives_generates_tokens(compiled, backend):
    src, out = compiled
    prompts = [[3, 1, 4, 1, 5, 3, 1, 4], [9, 2], [6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8]]
    totals = {"steps": 0, "accepted": 0, "drafted": 0, "tokens": 0}
    for p in prompts:
        plain = _model(src, out, backend == "card").generate(p, max_new_tokens=12, backend=backend)[
            "tokens"
        ]
        for draft in (1, 3):
            spec = generate_speculative(
                _model(src, out, backend == "card"),
                p,
                max_new_tokens=12,
                backend=backend,
                draft=draft,
            )
            assert spec["tokens"] == plain, (p, draft)
            if draft == 3:
                totals["steps"] += spec["steps"]
                totals["accepted"] += spec["accepted"]
                totals["drafted"] += spec["drafted"]
                totals["tokens"] += len(spec["tokens"])
    # the guesses were exercised both ways: some kept, some replaced
    assert 0 < totals["accepted"] < totals["drafted"], totals
    assert totals["steps"] < totals["tokens"] - len(prompts), totals  # fewer passes than tokens


def test_the_dense_backend_is_refused(compiled):
    src, out = compiled
    with pytest.raises(ValueError, match="dense"):
        generate_speculative(_model(src, out, False), [1, 2], backend="dense")


def test_logits_of_every_row_at_once_equal_one_row_at_a_time(compiled):
    """RailNetModel.logits_rows (the LM head's table read once for all rows) against
    logits(h[j : j + 1]) per row: bit for bit."""
    src, out = compiled
    model = _model(src, out, False)
    caches: list = [None] * model.n_layers
    h, _ = model.run_layers(model.embed([3, 1, 4, 1, 5, 9]), caches, 0, backend="rail")
    rows = model.logits_rows(h)
    for j in range(len(h)):
        np.testing.assert_array_equal(rows[j], model.logits(h[j : j + 1]))
