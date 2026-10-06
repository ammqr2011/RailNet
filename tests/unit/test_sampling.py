"""Sampled decoding: exact top-k from the int8 LM head, a defined draw, seeded generate()."""

from __future__ import annotations

import numpy as np
import pytest

from railnet.embedding import Q8ArgmaxHead, _native_q8, tied_logits, topk_exact
from railnet.runtime.sampling import Sampler, make_sampler

NATIVE_Q8 = _native_q8() is not None


def _table(rng, vocab=3000, hidden=64):
    """A BF16 table with duplicate rows (equal logits: the id order decides)."""
    x = (rng.standard_normal((vocab, hidden)) * 0.05).astype(np.float32)
    x[1000:1010] = x[5]
    x[2000] = x[7]
    return (x.view(np.uint32) >> 16).astype(np.uint16)


@pytest.mark.skipif(not NATIVE_Q8, reason="needs the native library")
def test_int8_topk_is_the_full_heads_topk():
    rng = np.random.default_rng(0)
    rows = _table(rng)
    head = Q8ArgmaxHead(rows)
    hs = rng.standard_normal((20, rows.shape[1])) * 3
    hs[3] = 0.0  # every logit 0: the first k ids
    for k in (1, 2, 5, 17, 50, rows.shape[0]):
        ids, vals = head.topk_rows(hs, k)
        for j, h in enumerate(hs):
            want_ids, want_vals = topk_exact(tied_logits(rows, h), k)
            np.testing.assert_array_equal(ids[j], want_ids)
            np.testing.assert_array_equal(vals[j], want_vals)
    np.testing.assert_array_equal(
        head.argmax_rows(hs), [np.argmax(tied_logits(rows, h)) for h in hs]
    )
    head.stats["max_candidates"] = 0
    head.topk_rows(hs[:3], 50)
    assert head.stats["max_candidates"] < rows.shape[0] // 4  # a top 50 reads few rows


def test_topk_exact_order_and_argmax():
    x = np.array([1.0, 3.0, 3.0, 2.0, 3.0, -1.0])
    ids, vals = topk_exact(x, 3)
    assert list(ids) == [1, 2, 4] and list(vals) == [3.0, 3.0, 3.0]
    assert list(topk_exact(x, 4)[0]) == [1, 2, 4, 3]
    y = np.array([0.0, np.nan, np.inf, np.nan])
    assert topk_exact(y, 1)[0][0] == np.argmax(y) == 1


def test_the_draw_follows_the_distribution():
    p = np.array([0.5, 0.3, 0.2])
    ids, logits = np.array([4, 9, 2]), np.log(p)
    s = Sampler(temperature=1.0, seed=1)
    counts = np.bincount([s.choose(ids, logits) for _ in range(20000)], minlength=10)
    np.testing.assert_allclose(counts[[4, 9, 2]] / 20000, p, atol=0.015)
    # top_p 0.75: the shortest prefix reaching it is {4, 9}, renormalized 0.625 / 0.375
    s = Sampler(temperature=1.0, top_p=0.75, seed=2)
    counts = np.bincount([s.choose(ids, logits) for _ in range(20000)], minlength=10)
    assert counts[2] == 0
    np.testing.assert_allclose(counts[[4, 9]] / 20000, [0.625, 0.375], atol=0.015)
    # temperature 2 flattens: p^(1/2), renormalized
    s = Sampler(temperature=2.0, seed=3)
    counts = np.bincount([s.choose(ids, logits) for _ in range(20000)], minlength=10)
    q = np.sqrt(p) / np.sqrt(p).sum()
    np.testing.assert_allclose(counts[[4, 9, 2]] / 20000, q, atol=0.015)


def test_a_seed_gives_the_same_draws_and_edges_are_greedy():
    rng = np.random.default_rng(4)
    logits = np.sort(rng.standard_normal(100))[::-1]
    ids = np.arange(100)
    a = [Sampler(temperature=0.8, seed=7).choose(ids, logits) for _ in range(3)]
    b = Sampler(temperature=0.8, seed=7)
    c = Sampler(temperature=0.8, seed=7)
    assert [b.choose(ids, logits) for _ in range(50)] == [c.choose(ids, logits) for _ in range(50)]
    assert len(set(a)) == 1
    assert all(
        Sampler(temperature=5.0, top_p=1e-9, seed=s).choose(ids, logits) == 0 for s in range(20)
    )
    assert make_sampler(0.0) is None
    with pytest.raises(ValueError):
        make_sampler(0.0, top_k=5)
    with pytest.raises(ValueError):
        Sampler(temperature=1.0, top_p=0.0)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from railnet.compiler.model import compile_model
    from tests.exactness.test_end_to_end_runtime import _build_model

    root = tmp_path_factory.mktemp("sampling")
    src, _ = _build_model(np.random.default_rng(0), root)
    out = root / "compiled"
    report = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
    )
    assert report["verdict"] == "PASS"
    return out


def test_generate_samples_reproducibly(tiny_model):
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(str(tiny_model))
    prompt = [3, 1, 4, 1, 5]
    greedy = model.generate(prompt, max_new_tokens=8)["tokens"]
    one = model.generate(prompt, max_new_tokens=8, temperature=1.0, top_k=1, seed=0)
    assert one["tokens"] == greedy  # top_k 1 is the argmax
    assert one["sampling"]["top_k"] == 1
    runs = [
        model.generate(prompt, max_new_tokens=12, temperature=1.5, top_k=40, seed=11)["tokens"]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    full = model.generate(prompt, max_new_tokens=12, temperature=1.5, top_p=0.9, seed=11)
    assert len(full["tokens"]) >= 1
    seeds = {
        tuple(model.generate(prompt, max_new_tokens=12, temperature=3.0, seed=s)["tokens"])
        for s in range(6)
    }
    assert len(seeds) > 1  # the seed matters
