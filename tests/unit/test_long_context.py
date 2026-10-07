"""Long context: a sliding-window layer's KV cache keeps about a window of keys
(railnet/transformer.py KVCache.trim) -- and every bit is what the whole cache gives.

The tiny Gemma3 model is given a window of 12 on layer 0 (layer 1 stays global), and runs
far past it: prompts whole, in pieces and token by token, generate() greedy and sampled,
speculative decoding, the serving engine with its prefix cache -- each against the same
run with every key kept (railnet.transformer._KV_WINDOW off).
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet import transformer
from railnet.runtime.serving import Engine, Request
from railnet.runtime.transformer import RailNetModel
from railnet.transformer import KVCache

WINDOW = 12


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    from railnet.compiler.model import compile_model
    from tests.exactness.test_end_to_end_runtime import _build_model

    root = tmp_path_factory.mktemp("long")
    src, _ = _build_model(np.random.default_rng(5), root)
    out = root / "compiled"
    report = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
    )
    assert report["verdict"] == "PASS"
    return out


def _model(compiled):
    m = RailNetModel.load(str(compiled), backend="cpp")
    m.ctx.sliding_window = WINDOW  # layer 0 local, layer 1 global
    m.ctx.sliding_window_pattern = 2
    return m


@pytest.fixture
def full_cache(monkeypatch):
    """Every key kept: the reference."""

    def on():
        monkeypatch.setattr(transformer, "_KV_WINDOW", False)

    def off():
        monkeypatch.setattr(transformer, "_KV_WINDOW", True)

    return on, off


PROMPT = [int(t) for t in np.random.default_rng(1).integers(0, 23, 90)]


def _run(model, ids, chunk):
    caches: list = [None] * model.n_layers
    rows = []
    for pos in range(0, len(ids), chunk):
        h, _ = model.run_layers(model.embed(ids[pos : pos + chunk]), caches, pos)
        rows.append(h)
    return np.concatenate(rows), caches


@pytest.mark.parametrize("chunk", [90, 7, 1])
def test_a_windowed_cache_gives_the_whole_caches_bits(compiled, full_cache, chunk):
    on, off = full_cache
    model = _model(compiled)
    on()
    want, ref = _run(model, PROMPT, 90)
    off()
    got, caches = _run(model, PROMPT, chunk)
    np.testing.assert_array_equal(got, want)  # every row, every bit
    local, glob = caches
    assert local.window == WINDOW and glob.window is None
    # the next step drops what no query can see any more (a whole prompt's run keeps its
    # keys until then)
    model.run_layers(model.embed([5]), caches, len(PROMPT))
    assert local.start > 0 and local.start % 8 == 0  # dropped keys, a multiple of 8
    assert local.len < 3 * WINDOW and glob.len == len(PROMPT) + 1
    # the keys it holds are the whole cache's, at the same positions
    n = len(PROMPT) - local.start  # the reference ran the prompt only
    np.testing.assert_array_equal(local.k[:, :n], ref[0].k[:, local.start : len(PROMPT)])
    np.testing.assert_array_equal(local.v[:, :n], ref[0].v[:, local.start : len(PROMPT)])


@pytest.mark.parametrize(
    "sampling", [{}, {"temperature": 0.9, "seed": 4}, {"temperature": 1.3, "top_k": 5, "seed": 8}]
)
def test_generate_far_past_the_window(compiled, full_cache, sampling):
    on, off = full_cache
    model = _model(compiled)
    on()
    want = model.generate(PROMPT[:30], max_new_tokens=60, **sampling)["tokens"]
    off()
    got = model.generate(PROMPT[:30], max_new_tokens=60, **sampling)["tokens"]
    assert got == want


def test_speculative_decoding_with_a_windowed_cache(compiled):
    from railnet.runtime.speculative import generate_speculative

    model = _model(compiled)
    ids = [3, 1, 4, 1, 5, 9, 2, 6] * 6  # repeats: drafts get accepted and rejected
    want = model.generate(ids, max_new_tokens=40)["tokens"]
    got = generate_speculative(model, ids, max_new_tokens=40, draft=6)
    assert got["tokens"] == want and got["drafted"] > 0


def test_the_engine_serves_a_long_chat_with_the_prefix_cache(compiled):
    """Turns that run far past the window: each starts from the last turn's caches (the
    local layer's holding only its window), and gets generate()'s tokens."""
    model = _model(compiled)
    engine = Engine(_model(compiled), max_batch=2, prefill_chunk=8, max_step_tokens=8)
    try:
        history = PROMPT[:25]
        for turn in range(3):
            r = engine.generate(history, max_tokens=20, temperature=0.8, seed=turn)
            assert (
                r.tokens
                == model.generate(history, max_new_tokens=20, temperature=0.8, seed=turn)["tokens"]
            )
            if turn:
                assert r.cached_tokens > WINDOW  # the history came from the cache
            history = history + r.tokens + [7, 7, 2]
    finally:
        engine.close()


def test_trim_keeps_positions_and_drops_whole_lanes():
    rng = np.random.default_rng(0)
    c = KVCache(1, 2, initial_capacity=16, window=10)
    keys = rng.standard_normal((1, 100, 2))
    for p in range(100):
        c.trim(p)
        c.update(keys[:, p : p + 1], keys[:, p : p + 1])
        assert c.start % 8 == 0 and c.start <= max(0, p - 10 + 1)
        np.testing.assert_array_equal(c.k[:, : c.len], keys[:, c.start : c.end])
    assert c.end == 100 and c.len < 30
    head = c.prefix(95)
    assert (head.start, head.end) == (c.start, 95)
    with pytest.raises(ValueError):
        c.prefix(c.start - 1)
    transformer.truncate_cache(c, 97)
    assert c.end == 97
    with pytest.raises(ValueError):
        transformer.truncate_cache(c, c.start - 1)


def test_the_prefix_cache_does_not_reuse_a_prefix_its_window_has_left(compiled):
    """A finished request's local cache no longer holds the keys a prompt that diverges
    early would need: that prefix is not reused (the prompt runs whole)."""
    engine = Engine(_model(compiled), max_batch=1)
    model = _model(compiled)
    try:
        engine.generate(PROMPT[:60], max_tokens=4)
        early = PROMPT[:10] + [1, 2, 3]  # shares 10 tokens, long before the window's start
        r = engine.generate(early, max_tokens=5)
        assert r.cached_tokens == 0
        assert r.tokens == model.generate(early, max_new_tokens=5)["tokens"]
        late = PROMPT[:60] + [1, 2]
        r2 = engine.generate(late, max_tokens=5)
        assert r2.cached_tokens > 0
        assert r2.tokens == model.generate(late, max_new_tokens=5)["tokens"]
    finally:
        engine.close()


def test_request_isolation_is_kept(compiled):
    """Served together, requests long and short get the tokens they get alone."""
    model = _model(compiled)
    prompts = [PROMPT[:70], PROMPT[5:15], PROMPT[20:61]]
    want = [model.generate(p, max_new_tokens=25)["tokens"] for p in prompts]
    engine = Engine(_model(compiled), max_batch=3, max_step_tokens=16)
    try:
        reqs = [engine.submit(Request(p, max_tokens=25)) for p in prompts]
        got = [r.wait(120).tokens for r in reqs]
    finally:
        engine.close()
    assert got == want


def test_generate_runs_a_long_prompt_in_pieces_with_the_same_tokens(compiled, monkeypatch):
    """generate() prefills a prompt longer than PREFILL_CHUNK a piece at a time (bounded
    memory for the attention's scores): the tokens are those of the whole prompt at once."""
    from railnet.runtime import generation

    model = _model(compiled)
    want = model.generate(PROMPT, max_new_tokens=12, temperature=0.7, seed=3)["tokens"]
    monkeypatch.setattr(generation, "PREFILL_CHUNK", 16)
    calls = []
    real = model.run_layers

    def counting(h, *a, **kw):
        calls.append(len(h))
        return real(h, *a, **kw)

    monkeypatch.setattr(model, "run_layers", counting)
    got = model.generate(PROMPT, max_new_tokens=12, temperature=0.7, seed=3)["tokens"]
    assert got == want
    assert max(calls) <= 16 and calls[:5] == [16] * 5  # 90 tokens: five pieces of 16, then 10


def test_the_kv_budget_queues_what_does_not_fit_and_refuses_what_never_will(compiled):
    """kv_cache_mb: a request is admitted when its KV cache at prompt + max_tokens fits
    beside the running ones' (else it waits its turn); one that could never fit, or that
    runs past the model's context, is refused at once."""
    model = _model(compiled)
    engine = Engine(_model(compiled), max_batch=4, kv_cache_mb=1.0)
    try:
        one = engine.kv_bytes(60 + 40)
        assert engine.kv_bytes(10_000) < 10_000 * 2 * 8 * 4 * 2  # the local layer: a window
        engine.kv_budget = int(1.5 * one)  # room for one such request, not two
        reqs = [engine.submit(Request(PROMPT[i : i + 60], max_tokens=40)) for i in (0, 20)]
        got = [r.wait(120).tokens for r in reqs]
        assert engine.stats["max_active"] == 1 and engine.stats["kv_waits"] > 0
        assert got == [
            model.generate(PROMPT[i : i + 60], max_new_tokens=40)["tokens"] for i in (0, 20)
        ]
        assert engine.stats["kv_reserved_mb"] >= 0 and engine._kv_reserved == 0
        with pytest.raises(ValueError, match="KV cache"):
            engine.submit(Request(PROMPT, max_tokens=5000))
        engine.max_context = 100
        with pytest.raises(ValueError, match="context"):
            engine.submit(Request(PROMPT, max_tokens=20))
    finally:
        engine.close()
