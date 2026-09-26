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
    model = ROOT / "model_data" / "model.safetensors"
    if not (model.exists() and (ROOT / "compiled" / "manifest.json").exists()):
        pytest.skip("Gemma checkpoint or compiled artifact not present")
    import json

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
