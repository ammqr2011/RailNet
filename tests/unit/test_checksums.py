"""Exact checksums of a linear layer's integer sums (railnet/verification/checksums.py)."""

from pathlib import Path

import numpy as np
import pytest

from railnet.compiler.shared_sums import compile_shared_sums, load_compiled_tensor
from railnet.verification.checksums import (
    PRIMES,
    LayerChecksum,
    exact_S,
    is_prime,
    rounding_mismatches,
)

from tests.unit.test_shared_sums import _synthetic

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def layer():
    ids, routes, R, rails = _synthetic(21, m=40, n=60)
    plain = compile_shared_sums(ids, routes, R, levels=0)
    ck = LayerChecksum(ids, routes, rails, seed=5)
    rng = np.random.default_rng(22)
    x = rng.integers(-(2**31) + 1, 2**31, size=ids.shape[1], dtype=np.int64)
    G = plain.stage_a(x)
    return ids, routes, R, rails, plain, ck, x, G


def test_primes():
    assert all(is_prime(p) for p in PRIMES)
    assert not is_prime(2**31 - 3)


def test_clean_sums_pass(layer):
    *_, rails, plain, ck, x, G = layer
    assert ck.verify_G(x, G)
    assert ck.verify_S(x, exact_S(G, rails))


def test_clean_batch_passes_and_one_bad_token_is_named(layer):
    ids, routes, R, rails, plain, ck, _, _ = layer
    rng = np.random.default_rng(23)
    X = rng.integers(-(2**31) + 1, 2**31, size=(ids.shape[1], 5), dtype=np.int64)
    G = np.stack([plain.stage_a(X[:, b]) for b in range(5)], axis=-1)
    assert ck.verify_G(X, G).tolist() == [True] * 5
    G[7, 3, 2] += 1
    assert ck.verify_G(X, G).tolist() == [True, True, False, True, True]


def test_every_single_bit_flip_in_stage_a_is_detected(layer):
    *_, rails, plain, ck, x, G = layer
    rng = np.random.default_rng(24)
    live = np.argwhere(np.ones_like(G, bool))
    for j, r in live[rng.choice(len(live), 40, replace=False)]:
        for b in range(0, 52):
            H = G.copy()
            H[j, r] ^= np.int64(1) << b
            assert not ck.verify_G(x, H), (j, r, b)


def test_every_single_bit_flip_in_the_exact_sum_is_detected(layer):
    *_, rails, plain, ck, x, G = layer
    S = exact_S(G, rails)
    for j in (0, 13, 39):
        for b in range(0, 113):
            T = list(S)
            T[j] ^= 1 << b
            assert not ck.verify_S(x, T), (j, b)


def test_random_multi_output_errors_are_detected(layer):
    *_, rails, plain, ck, x, G = layer
    rng = np.random.default_rng(25)
    for _ in range(500):
        H = G.copy()
        k = int(rng.integers(2, 9))
        for _ in range(k):
            j, r = int(rng.integers(G.shape[0])), int(rng.integers(G.shape[1]))
            H[j, r] += int(rng.integers(-(2**40), 2**40))
        if not np.array_equal(H, G):
            assert not ck.verify_G(x, H)


def test_the_documented_blind_spot(layer):
    # one output off by a multiple of p1 * p2 escapes both checks: the bound is real
    *_, rails, plain, ck, x, G = layer
    S = exact_S(G, rails)
    T = list(S)
    T[4] += PRIMES[0] * PRIMES[1]
    assert ck.verify_S(x, T)
    T[4] = S[4] + PRIMES[0]  # a multiple of one prime only: the other check catches it
    assert not ck.verify_S(x, T)


def test_a_wrong_route_read_is_detected(layer):
    ids, routes, R, rails, plain, ck, x, _ = layer
    bad = ids.copy()
    j, i = 5, 9
    bad[j, i] = (bad[j, i] + 1) % len(routes)
    G_bad = compile_shared_sums(bad, routes, R, levels=0).stage_a(x)
    if not np.array_equal(exact_S(G_bad, rails), exact_S(plain.stage_a(x), rails)):
        assert not ck.verify_G(x, G_bad)


def test_activations_received_wrong_are_detected(layer):
    *_, rails, plain, ck, x, G = layer
    y = x.copy()
    y[11] ^= 1 << 17  # a tile received a corrupted activation; the checker has the right one
    assert not ck.verify_G(x, plain.stage_a(y))


@pytest.mark.skipif(
    not (ROOT / "compiled_qwen" / "manifest.json").is_file(), reason="compiled Qwen2.5-0.5B absent"
)
def test_real_qwen_k_proj():
    ids, routes, R, rails = load_compiled_tensor(
        ROOT / "compiled_qwen", "model.layers.0.self_attn.k_proj.weight"
    )
    plain = compile_shared_sums(ids, routes, R, levels=0)
    ck = LayerChecksum(ids, routes, rails, seed=26)
    rng = np.random.default_rng(27)
    x = rng.integers(-(2**31) + 1, 2**31, size=ids.shape[1], dtype=np.int64)
    G = plain.stage_a(x)
    assert ck.verify_G(x, G)
    assert ck.verify_S(x, exact_S(G, rails))
    for b in (0, 20, 43):
        H = G.copy()
        H[17, int(np.flatnonzero(G[17])[0])] ^= np.int64(1) << b
        assert not ck.verify_G(x, H)


def test_rounding_check_finds_every_wrong_float32(layer):
    from railnet.compiler.shared_sums import stage_b
    from railnet.runtime.bf16_tile_model import int_to_f32_bits

    ids, routes, R, rails, plain, ck, x, G = layer
    S = exact_S(G, rails)
    y = np.array([int_to_f32_bits(s) for s in S], dtype=np.uint32)
    assert rounding_mismatches(S, y) == []
    assert stage_b(G, rails).tolist() == y.tolist()  # what the tile hands on
    rng = np.random.default_rng(8)
    for _ in range(200):
        bad = y.copy()
        k = int(rng.integers(len(bad)))
        bad[k] ^= np.uint32(1 << int(rng.integers(32)))
        assert rounding_mismatches(S, bad) == [k]
    # truncation instead of round to nearest even is caught where they differ
    trunc = []
    for s in S:
        m = abs(int(s))
        sh = max(0, m.bit_length() - 24)
        trunc.append(int_to_f32_bits((m >> sh << sh) * (1 if s >= 0 else -1)))
    differ = [j for j in range(len(S)) if trunc[j] != y[j]]
    assert differ and rounding_mismatches(S, trunc) == differ
