"""Shared activation sums (railnet/compiler/shared_sums.py): the regrouped Stage A gives the
same integer G as the plain route terms, and the same float32 bits as the exact tile."""

from pathlib import Path

import numpy as np
import pytest

from railnet.compiler.shared_sums import (
    SharedSumProgram,
    compile_shared_sums,
    load_compiled_tensor,
    route_terms,
    stage_b,
)
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
from railnet.runtime.bf16_tile_model import encode_terms, exact_tile_row, term_width

ROOT = Path(__file__).resolve().parents[2]


def _synthetic(seed=0, m=48, n=72, R=16, n_ids=40):
    """A tensor whose route ids repeat along rows (as a real codebook's do), so pairs recur."""
    rng = np.random.default_rng(seed)
    routes = {}
    for k in range(n_ids):
        lanes = int(rng.integers(1, 4))
        routes[str(k)] = [[int(rng.integers(R)), int(rng.choice([-1, 1]))] for _ in range(lanes)]
    # a few popular ids and some row-to-row reuse
    base = rng.integers(0, n_ids, size=n)
    ids = np.where(rng.random((m, n)) < 0.5, base[None, :], rng.integers(0, 6, size=(m, n)))
    rails = fp32_array_to_bf16_bits(
        (rng.standard_normal(R) * 2.0 ** rng.integers(-6, 2, R)).astype(np.float32)
    )
    return ids.astype(np.int64), routes, R, np.asarray(rails, np.int64)


def _x(rng, n, top=2**31 - 1):
    return rng.integers(-top, top + 1, size=n, dtype=np.int64)


def test_no_sharing_is_the_route_terms():
    ids, routes, R, _ = _synthetic()
    p = compile_shared_sums(ids, routes, R, levels=0)
    g, _, _ = route_terms(ids, routes, R)
    assert p.n_virtual == 0
    assert p.adds == p.terms_before == len(g)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shared_stage_a_equals_the_plain_sum_bit_for_bit(seed):
    ids, routes, R, _ = _synthetic(seed)
    plain = compile_shared_sums(ids, routes, R, levels=0)
    shared = compile_shared_sums(ids, routes, R, levels=6)
    assert shared.n_virtual > 0
    assert shared.adds < plain.adds
    rng = np.random.default_rng(10 + seed)
    for _ in range(4):
        x = _x(rng, ids.shape[1])
        assert np.array_equal(shared.stage_a(x), plain.stage_a(x))


def test_stage_a_against_a_dense_integer_matrix():
    ids, routes, R, _ = _synthetic(3)
    m, n = ids.shape
    C = np.zeros((m, R, n), np.int64)  # C[j, r, i]: coefficient of x_i in G_jr
    for j in range(m):
        for i in range(n):
            for r, s in routes[str(ids[j, i])]:
                C[j, r, i] += s
    x = _x(np.random.default_rng(4), n, top=2**20)
    assert np.array_equal(compile_shared_sums(ids, routes, R).stage_a(x), C @ x)


def test_extreme_activations_do_not_overflow():
    ids, routes, R, _ = _synthetic(5)
    p = compile_shared_sums(ids, routes, R)
    n = ids.shape[1]
    for x in (np.full(n, 2**31 - 1), np.full(n, -(2**31 - 1)), (2**31 - 1) * (-1) ** np.arange(n)):
        x = np.asarray(x, np.int64)
        assert np.array_equal(
            p.stage_a(x), compile_shared_sums(ids, routes, R, levels=0).stage_a(x)
        )


def test_outputs_match_the_exact_tile():
    ids, routes, R, rails = _synthetic(6, m=12, n=40)
    p = compile_shared_sums(ids, routes, R)
    tw = term_width(R)
    words = [encode_terms(routes[str(k)], tw) for k in range(len(routes))]
    rng = np.random.default_rng(7)
    for _ in range(3):
        x = _x(rng, ids.shape[1])
        got = stage_b(p.stage_a(x), rails)
        want = [exact_tile_row(x, ids[j], words, rails) for j in range(ids.shape[0])]
        assert got.tolist() == [int(w) for w in want]


def test_pair_budget_caps_the_virtual_inputs_and_stays_exact():
    ids, routes, R, _ = _synthetic(8)
    full = compile_shared_sums(ids, routes, R)
    plain = compile_shared_sums(ids, routes, R, levels=0)
    x = _x(np.random.default_rng(9), ids.shape[1])
    for k in (1, 5, full.n_virtual // 2):
        p = compile_shared_sums(ids, routes, R, max_pairs=k)
        assert p.n_virtual <= k
        assert p.adds <= plain.adds
        assert np.array_equal(p.stage_a(x), plain.stage_a(x))


def test_one_input_twice_on_one_rail():
    # a weight 2 x rail 0 (two terms on the same rail): its two terms never pair with each other
    routes = {"0": [[0, 1], [0, 1]], "1": [[0, 1], [1, -1]]}
    ids = np.array([[0, 1, 1], [0, 1, 1], [1, 0, 1]])
    p = compile_shared_sums(ids, routes, 2)
    x = np.array([3, 5, 7], np.int64)
    assert p.stage_a(x).tolist() == [
        [2 * 3 + 5 + 7, -5 - 7],
        [2 * 3 + 5 + 7, -5 - 7],
        [3 + 2 * 5 + 7, -3 - 7],
    ]


def test_save_and_load(tmp_path):
    ids, routes, R, _ = _synthetic(11)
    p = compile_shared_sums(ids, routes, R)
    p.save(tmp_path / "prog.npz")
    q = SharedSumProgram.load(tmp_path / "prog.npz")
    x = _x(np.random.default_rng(12), ids.shape[1])
    assert q.stats() == p.stats()
    assert np.array_equal(q.stage_a(x), p.stage_a(x))


def test_too_large_activations_are_refused():
    ids, routes, R, _ = _synthetic(13)
    p = compile_shared_sums(ids, routes, R)
    with pytest.raises(OverflowError):
        p.stage_a(np.full(ids.shape[1], 2**61, np.int64))


@pytest.mark.skipif(
    not (ROOT / "compiled_qwen" / "manifest.json").is_file(), reason="compiled Qwen2.5-0.5B absent"
)
def test_real_qwen_k_proj():
    ids, routes, R, rails = load_compiled_tensor(
        ROOT / "compiled_qwen", "model.layers.0.self_attn.k_proj.weight"
    )
    plain = compile_shared_sums(ids, routes, R, levels=0)
    shared = compile_shared_sums(ids, routes, R)
    assert shared.stats()["reduction"] > 0.15
    rng = np.random.default_rng(14)
    x = _x(rng, ids.shape[1])
    G = shared.stage_a(x)
    assert np.array_equal(G, plain.stage_a(x))
    assert np.array_equal(stage_b(G, rails), stage_b(plain.stage_a(x), rails))


needs_cc = pytest.mark.skipif(
    __import__("shutil").which("cc") is None and __import__("shutil").which("gcc") is None,
    reason="no C compiler",
)


@needs_cc
@pytest.mark.parametrize("batch", [1, 5])
def test_native_kernel_matches_the_reference(batch):
    from railnet.runtime.shared_sums_kernel import NativeSharedSums

    ids, routes, R, rails = _synthetic(15)
    shared = compile_shared_sums(ids, routes, R)
    plain = compile_shared_sums(ids, routes, R, levels=0)
    ks, kp = NativeSharedSums(shared), NativeSharedSums(plain)
    rng = np.random.default_rng(16)
    X = rng.integers(-(2**31) + 1, 2**31, size=(ids.shape[1], batch), dtype=np.int64)
    Gs, Gp = ks.stage_a(X), kp.stage_a(X)
    assert np.array_equal(Gs, Gp)
    for b in range(batch):
        assert np.array_equal(Gs[:, :, b], shared.stage_a(X[:, b]))
        assert ks.run(X[:, b], rails).tolist() == stage_b(shared.stage_a(X[:, b]), rails).tolist()
    assert np.array_equal(ks.run(X, rails), kp.run(X, rails))


@needs_cc
def test_native_stage_b_rounds_like_the_exact_tile():
    from railnet.runtime.shared_sums_kernel import NativeSharedSums

    ids, routes, R, rails = _synthetic(17, m=10, n=30)
    k = NativeSharedSums(compile_shared_sums(ids, routes, R))
    words = [encode_terms(routes[str(i)], term_width(R)) for i in range(len(routes))]
    rng = np.random.default_rng(18)
    for _ in range(5):
        x = _x(rng, ids.shape[1])
        want = [int(exact_tile_row(x, ids[j], words, rails)) for j in range(ids.shape[0])]
        assert k.run(x, rails).tolist() == want
