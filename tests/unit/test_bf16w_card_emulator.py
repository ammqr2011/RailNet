"""The BF16-weight card emulator is exact, and equals the card's golden model built from rails and routes."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from railnet.kernel import CompiledTensor
from railnet.runtime.bf16_tile_model import (
    bf16_bits_to_f32,
    block_fixed,
    encode_terms,
    exact_tile_row,
    f32_to_bf16_bits,
    int_to_f32_bits,
    rail_exp_base,
    term_width,
)
from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator, exact_linear_f32

ROOT = Path(__file__).resolve().parents[2]


def test_exact_linear_matches_rational_arithmetic():
    """Weights over ~60 binades with zeros and subnormals, full 32-bit activations."""
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((5, 300)) * 2.0 ** rng.integers(-60, 0, (5, 300))).astype(np.float32)
    w[0, :10] = 0.0
    bits = f32_to_bf16_bits(w)
    bits[1, :4] = [0x0001, 0x8005, 0x007F, 0x0040]  # subnormal BF16 weights
    q = rng.integers(-(2**31) + 1, 2**31, (3, 300))
    f32, e0 = exact_linear_f32(bits, q)
    wq = [[Fraction(float(v)) for v in row] for row in bf16_bits_to_f32(bits)]
    for t in range(3):
        for j in range(5):
            exact = sum(a * int(b) for a, b in zip(wq[j], q[t])) * Fraction(2) ** (134 - e0)
            assert exact.denominator == 1
            assert int(f32.view(np.uint32)[t, j]) == int_to_f32_bits(int(exact))


def _synthetic_exact_tensor(rng, out_f, in_f, rails=12, routes=25):
    """Rails k * 2^-10 with small k, so every route sum (<= 4 terms) is a BF16 value."""
    k = rng.integers(1, 16, rails) * rng.choice([-1, 1], rails)
    rail_vals = (k * 2.0**-10).astype(np.float32)
    lens = rng.integers(1, 5, routes)
    route_rail = np.concatenate([rng.choice(rails, n, replace=False) for n in lens])
    ct = CompiledTensor.from_parts(
        name="exact_synth",
        dtype="bf16",
        rail_count=rails,
        max_terms=4,
        rails=f32_to_bf16_bits(rail_vals),
        route_keys=np.arange(routes),
        route_len=lens,
        route_rail=route_rail.astype(np.uint8),
        route_neg=rng.random(int(lens.sum())) < 0.5,
        route_ids=rng.integers(0, routes, (out_f, in_f)),
        shape=(out_f, in_f),
    )
    vals = np.zeros(routes)
    for g in range(routes):
        for t in np.flatnonzero(ct.term_active[g]):
            vals[g] += ct.term_sign[g, t] * ct.rails_f64[ct.term_rail[g, t]]
    w = vals[np.asarray(ct.route_ids)]
    bits = f32_to_bf16_bits(w.astype(np.float32))
    assert np.array_equal(bf16_bits_to_f32(bits).astype(np.float64), w)  # the premise
    return ct, bits


def _golden_rows(ct, q):
    bits_r = f32_to_bf16_bits(np.asarray(ct.rails_f64, dtype=np.float32))
    tw = term_width(ct.rail_count)
    words = [
        encode_terms(
            [
                (int(ct.term_rail[g, t]), int(ct.term_sign[g, t]))
                for t in np.flatnonzero(ct.term_active[g])
            ],
            tw,
        )
        for g in range(ct.term_rail.shape[0])
    ]
    base = rail_exp_base(bits_r)
    f32 = (
        np.array(
            [exact_tile_row(q, r, words, bits_r, lanes=4) for r in np.asarray(ct.route_ids)],
            dtype=np.uint32,
        )
        .view(np.float32)
        .astype(np.float64)
    )
    return f32 * 2.0 ** (base - 134)


def test_emulator_equals_the_rail_golden_model():
    rng = np.random.default_rng(1)
    ct, bits = _synthetic_exact_tensor(rng, 7, 50)

    class _Emu(Bf16wCardEmulator):
        def _weight_bits(self, name):
            return bits

    x = rng.standard_normal(50) * 2.0 ** rng.integers(-10, 4, 50)
    y = _Emu("unused").linear("t", x)[0]
    q, scale = block_fixed(x)
    np.testing.assert_array_equal(y, _golden_rows(ct, q) * scale)


def test_emulator_on_real_gemma_weights_equals_the_golden_model():
    """8 x 128 of layer-0 gate_proj: the emulator reads the checkpoint's BF16 bits, the
    golden model the compiled rails and routes; the card's results must agree."""
    import json

    manifest = ROOT / "compiled" / "manifest.json"
    if not manifest.exists():
        pytest.skip("Gemma compiled artifact not present")
    # the checkpoint compiled/ was built from, else model_data's (a Git LFS pointer is none)
    src = json.loads(manifest.read_text(encoding="utf-8")).get("source_model")
    model = next(
        (
            p
            for p in (Path(src) if src else None, ROOT / "model_data" / "model.safetensors")
            if p is not None and p.exists() and p.stat().st_size > 1 << 20
        ),
        None,
    )
    if model is None:
        pytest.skip("Gemma checkpoint not present (model_data is a Git LFS pointer)")

    from railnet.artifacts.route_packing import load_tensor_route_ids
    from railnet.safetensors_reader import read_tensor_raw

    name = "model.layers.0.mlp.gate_proj.weight"
    data = json.loads(
        (ROOT / "compiled" / "layers" / "layer_00" / "gate_proj.json").read_text(encoding="utf-8")
    )
    ids = load_tensor_route_ids(ROOT / "compiled", name)[:8, :128]
    keys = sorted(int(k) for k in np.unique(ids))
    terms = [data["routes"][str(k)] for k in keys]
    ct = CompiledTensor.from_parts(
        name="slice",
        dtype="bf16",
        rail_count=data["rail_count"],
        max_terms=4,
        rails=np.asarray(data["rails"], dtype=np.uint16),
        route_keys=np.arange(len(keys)),
        route_len=np.array([len(t) for t in terms]),
        route_rail=np.array([r for t in terms for r, _ in t], dtype=np.uint8),
        route_neg=np.array([s < 0 for t in terms for _, s in t]),
        route_ids=np.vectorize({k: i for i, k in enumerate(keys)}.get)(ids),
        shape=(8, 128),
    )
    raw, shape = read_tensor_raw(name, model_file=str(model))
    bits = np.asarray(raw, dtype=np.uint16).reshape(shape)[:8, :128]

    class _Emu(Bf16wCardEmulator):
        def _weight_bits(self, n):
            return bits

    rng = np.random.default_rng(2)
    x = rng.standard_normal(128) * 2.0 ** rng.integers(-6, 3, 128)
    q, scale = block_fixed(x)
    np.testing.assert_array_equal(_Emu(str(model)).linear(name, x)[0], _golden_rows(ct, q) * scale)


def _finite(rng, shape, fmt):
    """Random 16-bit patterns of the format, every exponent but the non-finite one."""
    w = rng.integers(0, 1 << 16, shape).astype(np.uint16)
    if fmt == "bf16":
        return np.where(((w >> 7) & 0xFF) == 0xFF, w & 0x807F, w).astype(np.uint16)
    return np.where(((w >> 10) & 0x1F) == 0x1F, w & 0x83FF, w).astype(np.uint16)


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
def test_the_native_kernel_gives_the_numpy_references_bits(fmt):
    """railnet_exact_linear_f32 (integer buckets per exponent, a 384-bit sum, one rounding)
    against the numpy reference: patterns over every exponent -- subnormals, zeros of both
    signs, spans of 250 binades whose sums round to infinity -- full 32-bit activations,
    several tokens at once."""
    from railnet.runtime.bf16w_card_emulator import _native_exact

    if _native_exact() is None:
        pytest.skip("native library not built")
    rng = np.random.default_rng(7)
    for trial in range(12):
        o, i, t = int(rng.integers(1, 40)), int(rng.integers(1, 400)), int(rng.integers(1, 7))
        w = _finite(rng, (o, i), fmt)
        if trial % 3 == 0:  # a narrow band, as in a real layer
            w = (w & 0x80FF) | (0x3C00 if fmt == "bf16" else 0x3000)
        q = rng.integers(-(1 << 31) + 1, 1 << 31, (t, i))
        q[:, : i // 4] = 0  # zeros and small values too
        q[0, -1] = (1 << 31) - 1
        ref, e0_ref = exact_linear_f32(w, q, fmt, native=False)
        got, e0 = exact_linear_f32(w, q, fmt, native=True)
        assert e0 == e0_ref
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
    # every sum at or above 2^128 is infinity, as int_to_f32_bits has it
    w = np.array([[0x7F00, 0x0080]], dtype=np.uint16)  # 2^127 and the smallest normal
    got, e0 = exact_linear_f32(w, np.array([[1 << 30, 1]]), "bf16", native=True)
    ref, _ = exact_linear_f32(w, np.array([[1 << 30, 1]]), "bf16", native=False)
    assert got.view(np.uint32)[0, 0] == ref.view(np.uint32)[0, 0] == 0x7F800000


def test_the_native_kernel_refuses_what_it_cannot_sum_exactly():
    from railnet.runtime.bf16w_card_emulator import _native_exact

    if _native_exact() is None:
        pytest.skip("native library not built")
    w = np.ones((2, 8), dtype=np.uint16)
    with pytest.raises(ValueError, match="2\\^31"):
        exact_linear_f32(w, np.full((1, 8), 1 << 31), "bf16", native=True)
    with pytest.raises(ValueError, match="8192"):
        exact_linear_f32(np.ones((1, 8193), dtype=np.uint16), np.ones((1, 8193)), "bf16")
