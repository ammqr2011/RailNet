"""railnet/verification/receipts.py: an honest receipt verifies, in both modes, and every
kind of forgery is rejected -- a wrong sum, a sum off by a multiple of a prime, a sum out of
range, a weight that is not the model's, a changed token, a missing or extra call."""

from __future__ import annotations

import json

import numpy as np
import pytest

from railnet.runtime.bf16_tile_model import block_fixed, int_to_f32_bits
from railnet.runtime.bf16w_card_emulator import (
    Bf16wCardEmulator,
    exact_linear_f32,
    exact_linear_s128,
    join_s128,
    s128_to_f32_bits,
    split_s128,
)
from railnet.verification import receipts as R

PROMPT = [3, 17, 5]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tests.exactness.test_end_to_end_runtime import _build_model

    tmp = tmp_path_factory.mktemp("receipts")
    src, _ = _build_model(np.random.default_rng(0), tmp)
    return str(src)


def _model(src):
    from railnet.runtime.transformer import RailNetModel

    return RailNetModel.from_source(src)


@pytest.fixture(scope="module")
def honest(tiny):
    return R.prove(_model(tiny), tiny, PROMPT, 6)


@pytest.fixture(scope="module")
def key(tiny):
    return R.make_key(tiny, seed=b"test-seed")


def _forged(rc, k, fn):
    """rc with call k's (lo, hi) replaced by fn(lo, hi)."""
    lo, hi = fn(rc.s_lo[k].copy(), rc.s_hi[k].copy())
    bad = R.Receipt(json.loads(json.dumps(rc.header)), list(rc.s_lo), list(rc.s_hi))
    bad.s_lo[k], bad.s_hi[k] = lo, hi
    return bad


def test_s128_kernel_equals_the_reference_and_rounds_as_the_card():
    rng = np.random.default_rng(1)
    w = (rng.standard_normal((40, 300)) * 2.0 ** rng.integers(-60, 0, (40, 300))).astype(np.float32)
    bits = (w.view(np.uint32) >> 16).astype(np.uint16)
    q = rng.integers(-(2**31) + 1, 2**31, (3, 300))
    f, e0 = exact_linear_f32(bits, q)
    for native in (None, False):
        f2, e2, lo, hi = exact_linear_s128(bits, q, native=native)
        assert e2 == e0
        assert np.array_equal(f2.view(np.uint32), f.view(np.uint32))
        tot = join_s128(lo, hi)
        assert all(
            int(f[t, j].view(np.uint32)) == int_to_f32_bits(int(tot[t, j]))
            for t, j in [(0, 0), (2, 39)]
        )
    vals = [(1 << 127) - 1, -(1 << 127), 0, 5, -5, (1 << 25) + 1, 3 << 24 | 1, -(3 << 60) - 7]
    lo, hi = split_s128(np.array(vals, dtype=object))
    for native in (None, False):
        got = s128_to_f32_bits(lo, hi, native=native)
        assert [int(g) for g in got] == [int_to_f32_bits(v) for v in vals]
    with pytest.raises(OverflowError):
        split_s128(np.array([1 << 127], dtype=object))


def test_block_fixed_takes_the_exponent_from_the_bits():
    """Just below a power of two, the scale is floor(log2) of the largest value exactly."""
    x = np.array([np.nextafter(2.0, 0.0), -0.5])
    q, s = block_fixed(x)
    assert s == 2.0**-30 and abs(int(q[0])) <= 2**31 - 1


def test_an_honest_receipt_verifies_in_both_modes(tiny, honest, key):
    plain = R.greedy_tokens(_model(tiny), Bf16wCardEmulator(tiny), PROMPT, 6)
    assert honest.header["tokens"] == plain
    v = R.verify(_model(tiny), honest, key)
    assert v["tokens"] == plain and v["checked_sums"] == sum(a.size for a in honest.s_lo)
    assert v["soundness_bits"] >= 60
    pub = R.verify(_model(tiny), honest, None, tiny)
    assert pub["tokens"] == plain and pub["primes"] == len(R.PUBLIC_PRIMES)


def test_a_receipt_round_trips_through_bytes(honest):
    back = R.Receipt.from_bytes(honest.to_bytes())
    assert back.header == honest.header and back.commitment() == honest.commitment()
    assert all(np.array_equal(a, b) for a, b in zip(back.s_lo, honest.s_lo, strict=True))
    assert all(np.array_equal(a, b) for a, b in zip(back.s_hi, honest.s_hi, strict=True))


def test_a_key_round_trips(tmp_path, key, honest, tiny):
    key.save(tmp_path / "key.npz")
    back = R.VerifierKey.load(tmp_path / "key.npz")
    assert back.seed == key.seed and back.primes == key.primes
    assert R.verify(_model(tiny), honest, back)["tokens"] == honest.header["tokens"]


@pytest.mark.parametrize("call", [0, 7, -1])
def test_one_wrong_bit_anywhere_is_rejected(tiny, honest, key, call):
    k = call % len(honest.s_lo)

    def flip(lo, hi):
        lo[0, 1] ^= np.uint64(1 << 9)
        return lo, hi

    with pytest.raises(R.VerificationError, match=f"call {k} "):
        R.verify(_model(tiny), _forged(honest, k, flip), key)


def test_a_sum_off_by_a_multiple_of_one_prime_is_rejected_by_the_others(tiny, honest, key):
    for p in key.primes[:2]:

        def shift(lo, hi, p=p):
            lo[0, 0] = lo[0, 0] + np.uint64(p)
            return lo, hi

        with pytest.raises(R.VerificationError, match="call 3 .*fails the check modulo"):
            R.verify(_model(tiny), _forged(honest, 3, shift), key)


def test_a_sum_off_by_the_product_of_primes_is_out_of_range(tiny, honest, key):
    """The blind spot of two-prime checksums (an error divisible by p1 p2) is closed by
    the range check: every sum of this model is below 2^46."""

    def shift(lo, hi):
        tot = join_s128(lo, hi)
        tot[0, 0] += key.primes[0] * key.primes[1] * key.primes[2] * key.primes[3]
        return split_s128(tot)

    with pytest.raises(R.VerificationError, match="call 4 .*out of range"):
        R.verify(_model(tiny), _forged(honest, 4, shift), key)


def test_a_weight_that_is_not_the_models_is_rejected(tiny, honest, key):
    """A prover that ran one weight one ulp off, claiming the model's digest."""
    liar = R.ProvingCard(tiny)
    name = "model.layers.1.mlp.up_proj.weight"
    w = liar._weight_bits(name).copy()
    w[2, 5] += 1
    liar._bits[name] = w
    forged = R.prove(_model(tiny), tiny, PROMPT, 6, card=liar)
    assert forged.header["model"] == honest.header["model"]
    with pytest.raises(R.VerificationError, match="up_proj.*fails the check"):
        R.verify(_model(tiny), forged, key)


def test_a_changed_token_or_prompt_is_rejected(tiny, honest, key):
    hdr = json.loads(json.dumps(honest.header))
    hdr["tokens"][-1] = (hdr["tokens"][-1] + 1) % 32
    with pytest.raises(R.VerificationError, match="tokens"):
        R.verify(_model(tiny), R.Receipt(hdr, honest.s_lo, honest.s_hi), key)
    hdr = json.loads(json.dumps(honest.header))
    hdr["prompt"][0] += 1
    with pytest.raises(R.VerificationError):
        R.verify(_model(tiny), R.Receipt(hdr, honest.s_lo, honest.s_hi), key)


def test_missing_or_extra_calls_are_rejected(tiny, honest, key):
    hdr = json.loads(json.dumps(honest.header))
    short = R.Receipt(dict(hdr, calls=hdr["calls"][:-1]), honest.s_lo[:-1], honest.s_hi[:-1])
    with pytest.raises(R.VerificationError, match="after the receipt's last call"):
        R.verify(_model(tiny), short, key)
    extra = R.Receipt(
        dict(hdr, calls=hdr["calls"] + hdr["calls"][-1:]),
        honest.s_lo + honest.s_lo[-1:],
        honest.s_hi + honest.s_hi[-1:],
    )
    with pytest.raises(R.VerificationError, match="too many"):
        R.verify(_model(tiny), extra, key)


def test_a_receipt_for_another_model_is_rejected(tiny, honest, key):
    hdr = dict(json.loads(json.dumps(honest.header)), model="0" * 64)
    with pytest.raises(R.VerificationError, match="another model"):
        R.verify(_model(tiny), R.Receipt(hdr, honest.s_lo, honest.s_hi), key)


def test_public_mode_binds_u_to_the_receipt(honest):
    """Fiat--Shamir: any change to the receipt changes the challenge."""
    bad = _forged(honest, 2, lambda lo, hi: (lo ^ np.uint64(1), hi))
    assert R.public_seed(bad) != R.public_seed(honest)
    hdr = dict(json.loads(json.dumps(honest.header)), tokens=[0])
    assert R.public_seed(R.Receipt(hdr, honest.s_lo, honest.s_hi)) != R.public_seed(honest)


def test_soundness_counts_the_primes_a_bounded_error_cannot_beat():
    ps = R.PRIME_POOL[:4]
    assert R.soundness_bits(ps, 30) == pytest.approx(4 * np.log2(ps[-1] - 1))
    assert R.soundness_bits(ps, 46) == pytest.approx(3 * np.log2(ps[-1] - 1))
    assert R.soundness_bits(ps, 80) == pytest.approx(2 * np.log2(ps[-1] - 1))
    assert R.soundness_bits(ps, 125) == 0.0
    assert all(R.is_prime(p) for p in R.PRIME_POOL) and len(set(R.PRIME_POOL)) == 8


def test_the_key_matches_the_weights(tiny, key):
    """w = u W (mod p) as exact integers, for one tensor, from the weight bits."""
    from railnet.runtime.bf16w_card_emulator import _TABLES, exponent_range
    from railnet.safetensors_reader import read_tensor_bits

    name = "model.layers.0.self_attn.k_proj.weight"
    raw, shape, fmt = read_tensor_bits(name, model_file=tiny)
    bits = np.asarray(raw, dtype=np.uint16).reshape(shape)
    sig, eeff, live = _TABLES[fmt][:3]
    e0, _ = exponent_range(bits, fmt)
    W = [[int(sig[b]) << int(eeff[b] - e0) if live[b] else 0 for b in row] for row in bits]
    lk = key.linears[name]
    for i, p in enumerate(key.primes):
        u = R.challenge(key.seed, name, p, shape[0])
        want = [sum(int(u[j]) * W[j][c] for j in range(shape[0])) % p for c in range(shape[1])]
        assert lk.w[i].tolist() == want
    bound = max(sum(abs(v) for v in row) for row in W) * (2**31 - 1)
    assert lk.s_bits >= bound.bit_length() + 1


@pytest.mark.parametrize("b", [1, 20, 46, 64, 65, 81, 128])
def test_the_checks_residues_are_python_integers(b):
    """Both sides of the check by exact float64 matrix products equal Python integers, at
    the edges of the range."""
    rng = np.random.default_rng(b)
    ps = R.PUBLIC_PRIMES
    T, m, n = 3, 400, 300
    vals = [int(v) for v in rng.integers(-(2**62), 2**62, T * m)]
    vals = [(v << (b - 63)) if b > 63 else v >> (64 - b) for v in vals]
    vals[0], vals[1] = (1 << (b - 1)) - 1, -(1 << (b - 1))
    lo, hi = split_s128(np.array(vals, dtype=object).reshape(T, m))
    assert R._check_range(lo, hi, b).all()
    if b < 128:  # just outside
        lo2, hi2 = split_s128(np.array([1 << (b - 1), -(1 << (b - 1)) - 1], dtype=object))
        assert not R._check_range(lo2, hi2, b).any()
    U = np.stack([R.challenge(b"x", "t", p, m) for p in ps])
    w = np.stack([rng.integers(0, p, n) for p in ps])
    q = rng.integers(-(2**31) + 1, 2**31, (T, n))
    lhs, rhs = R.residues_reference(U, lo, hi, w, q, ps)
    for native in (None, False):  # 128-bit native loops, exact float64 products of limbs
        assert np.array_equal(R.sum_residues(U, lo, hi, b, ps, native=native), lhs)
    assert np.array_equal(R.input_residues(w, q, ps), rhs)


def test_the_native_key_is_the_reference_key():
    from railnet.runtime.linear import _load_cpp_module

    if _load_cpp_module() is None or R._native_key_fn() is None:
        pytest.skip("no native library")
    rng = np.random.default_rng(3)
    for shape, spread in [((300, 200), 0), ((70, 4500), 20)]:
        w = (rng.standard_normal(shape) * 2.0 ** rng.integers(-spread - 5, 0, shape)).astype(
            np.float32
        )
        bits = (w.view(np.uint32) >> 16).astype(np.uint16)
        bits[0, :3] = 0
        a = R.linear_key("t", bits, "bf16", b"s", R.PUBLIC_PRIMES, native=True)
        b = R.linear_key("t", bits, "bf16", b"s", R.PUBLIC_PRIMES, native=False)
        assert np.array_equal(a.w, b.w) and a.s_bits == b.s_bits and a.e0 == b.e0
    tiny = (rng.standard_normal((40, 64)) * 2.0**-122).astype(np.float32)
    bits = (tiny.view(np.uint32) >> 16).astype(np.uint16)
    bits[1, :2] = [0x0001, 0x8003]  # subnormal BF16 weights beside normal ones
    a = R.linear_key("s", bits, "bf16", b"s", R.PUBLIC_PRIMES, native=True)
    b = R.linear_key("s", bits, "bf16", b"s", R.PUBLIC_PRIMES, native=False)
    assert a.e0 == 1 and np.array_equal(a.w, b.w) and a.s_bits == b.s_bits
    wide = bits.copy()
    wide[0, 0] = 0x3F80  # 1.0: 127 binades above the subnormals, beyond the native range
    with pytest.raises(RuntimeError):
        R.linear_key("s", wide, "bf16", b"s", R.PUBLIC_PRIMES, native=True)
    k = R.linear_key("s", wide, "bf16", b"s", R.PUBLIC_PRIMES)  # falls back to the reference
    assert np.array_equal(
        k.w, R.linear_key("s", wide, "bf16", b"s", R.PUBLIC_PRIMES, native=False).w
    )
    h = (rng.standard_normal((50, 300)) * 0.05).astype(np.float16).view(np.uint16)
    a = R.linear_key("h", h, "fp16", b"s", R.DESIGNATED_PRIMES, native=True)
    b = R.linear_key("h", h, "fp16", b"s", R.DESIGNATED_PRIMES, native=False)
    assert np.array_equal(a.w, b.w) and a.s_bits == b.s_bits
