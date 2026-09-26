"""Every exact backend returns bit-identical float64 results.

railnet/kernel.py defines one accumulation order (element-major Stage A,
sequential Stage B, no fused multiply-add). The numpy reference, its prepared
fast path, the C++ fp64 kernel and the numba fp64 kernel all follow it, so
`backend="auto"` inherits every exactness result measured with the reference.
These tests compare raw float64 bits, not values within a tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.kernel import CompiledTensor, rail_linear, rail_linear_fast
from railnet.runtime.linear import (
    auto_backend,
    cpp_rail_linear,
    is_cpp_available,
    is_cpp_exact,
    rail_linear_batch,
    rail_linear_dispatch,
)
from railnet.runtime.numba_kernel import is_numba_available, numba_rail_linear


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _random_tensor(rng, out_f, in_f, rails=96, max_terms=4, routes=700, scale=1.0):
    lens = rng.integers(1, max_terms + 1, routes)
    rail_bits = np.concatenate(
        [rng.integers(14000, 15950, rails // 2), rng.integers(46800, 48750, rails - rails // 2)]
    ).astype(np.uint16)
    rail_bits[rng.integers(0, rails)] = 0x8000  # a -0.0 rail
    route_rail = np.concatenate([rng.choice(rails, n, replace=False) for n in lens])
    return CompiledTensor.from_parts(
        name="t",
        dtype="bf16",
        rail_count=rails,
        max_terms=max_terms,
        rails=rail_bits,
        route_keys=np.arange(routes),
        route_len=lens,
        route_rail=route_rail.astype(np.uint8),
        route_neg=rng.random(int(lens.sum())) < 0.5,
        route_ids=rng.integers(0, routes, (out_f, in_f)),
        shape=(out_f, in_f),
        scale=scale,
    )


def _inputs(rng, n):
    """Values across ~16 orders of magnitude, signed zeros included -- the cases
    where a different summation order actually changes the rounding."""
    x = rng.standard_normal(n) * np.exp(rng.uniform(-18, 18, n))
    x[:3] = [0.0, -0.0, 1e-300]
    return x


CASES = [
    dict(out_f=37, in_f=131),
    dict(out_f=5, in_f=1152, routes=3000),
    dict(out_f=64, in_f=17, max_terms=2, routes=200),
    dict(out_f=9, in_f=300, rails=24, routes=150),
    dict(out_f=11, in_f=64, scale=0.0078125),
]


@pytest.fixture(params=range(len(CASES)), ids=[str(c) for c in CASES])
def case(request):
    rng = np.random.default_rng(1000 + request.param)
    ct = _random_tensor(rng, **CASES[request.param])
    return ct, _inputs(rng, ct.in_features)


def test_prepared_fast_path_is_bit_identical(case):
    ct, x = case
    np.testing.assert_array_equal(_bits(rail_linear_fast(x, ct)), _bits(rail_linear(x, ct)))


@pytest.mark.skipif(not is_cpp_available(), reason="C++ kernel not buildable here")
def test_cpp_fp64_is_bit_identical(case):
    ct, x = case
    assert is_cpp_exact(), "loaded C++ library does not implement the exact order (stale build?)"
    np.testing.assert_array_equal(
        _bits(cpp_rail_linear(x, ct, precision="fp64")), _bits(rail_linear(x, ct))
    )


@pytest.mark.skipif(not is_numba_available(), reason="numba not installed")
def test_numba_fp64_is_bit_identical(case):
    ct, x = case
    np.testing.assert_array_equal(
        _bits(numba_rail_linear(x, ct, precision="fp64")), _bits(rail_linear(x, ct))
    )


def test_auto_at_default_precision_is_bit_identical(case):
    ct, x = case
    np.testing.assert_array_equal(_bits(rail_linear_dispatch(x, ct)), _bits(rail_linear(x, ct)))


@pytest.mark.skipif(not is_cpp_available(), reason="C++ kernel not buildable here")
@pytest.mark.parametrize("n_tokens", [2, 15, 16, 17, 40])
def test_cpp_batched_prefill_is_bit_identical(case, n_tokens):
    """railnet_linear_fp64_batch == one reference call per token, bit for bit,
    across token-block boundaries (16) and partial last blocks."""
    from railnet.runtime.linear import _load_cpp_module

    # Otherwise rail_linear_batch silently takes the per-row path and this passes vacuously.
    assert hasattr(_load_cpp_module(), "railnet_linear_fp64_batch"), "stale C++ build"
    ct, x = case
    rng = np.random.default_rng(n_tokens)
    xs = np.stack([x] + [_inputs(rng, ct.in_features) for _ in range(n_tokens - 1)])
    got = rail_linear_batch(xs, ct, backend="cpp", precision="fp64")
    assert got.shape == (n_tokens, ct.out_features)
    want = np.stack([rail_linear(row, ct) for row in xs])
    np.testing.assert_array_equal(_bits(got), _bits(want))


def test_batched_linear_falls_back_to_per_row_calls(case):
    ct, x = case
    xs = np.stack([x, x[::-1].copy()])
    got = rail_linear_batch(xs, ct, backend="numpy")
    np.testing.assert_array_equal(_bits(got), _bits(np.stack([rail_linear(r, ct) for r in xs])))


def test_chunking_does_not_change_the_order(monkeypatch):
    """Stage A is processed in row chunks to bound memory; chunk size must not
    matter, since a chunk never splits one output row."""
    import railnet.kernel as kernel

    rng = np.random.default_rng(7)
    ct = _random_tensor(rng, 23, 97)
    x = _inputs(rng, 97)
    expected = rail_linear(x, ct)
    for elements in (1, 50, 97, 98, 1000):
        monkeypatch.setattr(kernel, "_CHUNK_ELEMENTS", elements)
        ct2 = _random_tensor(np.random.default_rng(7), 23, 97)
        np.testing.assert_array_equal(_bits(kernel.rail_linear(x, ct2)), _bits(expected))
        kernel.prepare(ct2)
        np.testing.assert_array_equal(_bits(kernel.rail_linear_fast(x, ct2)), _bits(expected))


def test_reference_matches_dense_float64_within_rounding():
    """Sanity: the defined order is still the same linear map (it only fixes
    rounding), checked against x @ W.T built from the decoded weights."""
    from railnet.verification.source import _decode_compiled_tensor

    rng = np.random.default_rng(3)
    ct = _random_tensor(rng, 40, 200)
    x = rng.standard_normal(200)
    W = _decode_compiled_tensor(ct).reshape(ct.shape)
    np.testing.assert_allclose(rail_linear(x, ct), W @ x, rtol=1e-12, atol=1e-12)


def test_auto_resolves_to_an_exact_backend():
    resolved = auto_backend("fp64")
    if is_cpp_available():
        assert resolved == (
            "cpp" if is_cpp_exact() else ("numba" if is_numba_available() else "numpy")
        )
    assert auto_backend("fp64") in ("cpp", "numba", "numpy")


def test_a_library_without_the_order_symbol_is_not_trusted():
    from railnet.csrc.builder import exact_order_version

    class OldBuild:  # a DLL built before the exact order existed
        pass

    assert exact_order_version(OldBuild()) == 0


def test_model_forward_auto_equals_numpy_bit_for_bit(tmp_path):
    """End to end on a synthetic model: logits through backend='auto' at the
    default precision are the reference logits, bit for bit."""
    import json
    import struct

    from railnet.compiler.model import compile_model
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
    from railnet.runtime.transformer import RailNetModel

    cfg = {
        "model_type": "gemma3_text",
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 24,
        "rms_norm_eps": 1e-6,
        "query_pre_attn_scalar": 4,
        "rope_local_base_freq": 10000.0,
        "eos_token_id": [23],
    }
    rng = np.random.default_rng(9)

    def w(*shape):
        return (np.round(rng.standard_normal(shape) * 40.0) / 512.0).astype(np.float32)

    t = {"model.embed_tokens.weight": w(24, 8), "model.norm.weight": w(8)}
    for n in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ):
        t[f"model.layers.0.{n}.weight"] = w(8)
    t.update(
        {
            "model.layers.0.self_attn.q_proj.weight": w(8, 8),
            "model.layers.0.self_attn.k_proj.weight": w(4, 8),
            "model.layers.0.self_attn.v_proj.weight": w(4, 8),
            "model.layers.0.self_attn.o_proj.weight": w(8, 8),
            "model.layers.0.self_attn.q_norm.weight": w(4),
            "model.layers.0.self_attn.k_norm.weight": w(4),
            "model.layers.0.mlp.gate_proj.weight": w(16, 8),
            "model.layers.0.mlp.up_proj.weight": w(16, 8),
            "model.layers.0.mlp.down_proj.weight": w(8, 16),
        }
    )
    header, blob, off = {}, bytearray(), 0
    for name, arr in t.items():
        b = fp32_array_to_bf16_bits(arr).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(b)],
        }
        blob += b
        off += len(b)
    hj = json.dumps(header).encode()
    st = tmp_path / "model.safetensors"
    st.write_bytes(struct.pack("<Q", len(hj)) + hj + bytes(blob))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    out = tmp_path / "compiled"
    compile_model(str(st), out_dir=str(out), rails=96, max_terms=4, verbose=False)

    tokens = [1, 5, 3, 7, 2]
    ref = RailNetModel.load(str(out), backend="numpy").forward(tokens)
    auto = RailNetModel.load(str(out), backend="auto").forward(tokens)
    np.testing.assert_array_equal(_bits(auto), _bits(ref))
