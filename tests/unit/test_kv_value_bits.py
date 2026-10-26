"""The KV cache's values in four bytes, exactly: a value vector is a linear's output on the
card, Stage B's one rounding of an exact integer -- RNE32(S_j), an integer-valued float32 --
times the vector's power of two. So every value has at most 24 significant bits and one
exponent per vector puts them all in float32 (research/main_design.py's KV_VALUE_BYTES).
Checked on Gemma3 1B's v_proj through the card's arithmetic (Bf16wCardEmulator)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "model_data" / "model.safetensors"


def _as_float32_with_one_exponent(v: np.ndarray) -> np.ndarray | None:
    """float32 values w and k with v == w * 2^k exactly, or None."""
    nz = v[v != 0]
    if not nz.size:
        return np.zeros(v.shape, np.float32)
    _, e = np.frexp(nz)
    k = int(e.min()) - 1  # the smallest value's leading bit at 2^0 after the shift
    w = np.ldexp(v, -k)
    f = w.astype(np.float32)
    return f if np.array_equal(f.astype(np.float64), w) else None


def test_the_check_refuses_a_value_with_more_bits():
    v = np.array([1.0, 1.0 + 2.0**-30, 0.0])
    assert _as_float32_with_one_exponent(v) is None
    assert _as_float32_with_one_exponent(np.array([3.0, 0.5, -1.25e6, 0.0])) is not None


@pytest.mark.skipif(
    not MODEL.exists() or MODEL.stat().st_size < 1 << 20, reason="Gemma3 1B checkpoint not present"
)
@pytest.mark.parametrize("layer", [0, 13, 25])
def test_a_value_vector_is_float32_times_one_power_of_two(layer):
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator

    card = Bf16wCardEmulator(str(MODEL))
    rng = np.random.default_rng(layer)
    # normed activations of the model's scale, and ones far apart in magnitude
    x = rng.standard_normal((4, 1152)) * np.array([[1.0], [30.0], [1e-3], [1.0]])
    x[3] *= 2.0 ** rng.integers(-20, 20, 1152)
    v = card.linear(f"model.layers.{layer}.self_attn.v_proj.weight", x)
    assert v.shape == (4, 256)
    sig = np.frexp(v)[0] * 2.0**24  # the significand to 24 bits: an integer if it fits
    assert np.array_equal(sig, np.round(sig)), "a value with more than 24 significant bits"
    for row in v:
        f = _as_float32_with_one_exponent(row)
        assert f is not None
