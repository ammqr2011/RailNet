"""FP16 weights compile losslessly: rails are fp16 values, and every weight's route
reconstructs its checkpoint value exactly (railnet/rails/codec.py).

The rail learner, route search and repair passes are format-generic through the rail
codec; BF16 stays the default and bit-identical to the code before codecs. These
tests pin both: the BF16 codec against the legacy helpers on every 16-bit pattern,
the FP16 codec's stricter exactness rule, a full compile of FP16 tensors whose
weights use the whole 11-bit significand, compile_model on an F16 safetensors
checkpoint (format detected, artifacts verified bit for bit against the source),
and the runtime kernels on a compiled FP16 tensor.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from railnet.compiler.compiler import RailNetCompiler
from railnet.compiler.model import compile_model, verify_compiled
from railnet.dtypes.bf16 import (
    bf16_array_to_float32,
    bf16_bits_to_float32,
    float32_to_bf16_bits,
    fp32_array_to_bf16_bits,
)
from railnet.kernel import CompiledTensor, rail_linear
from railnet.rails.codec import BF16_CODEC, FP16_CODEC, codec_for, current_codec, use_codec
from railnet.verification.source import verify_against_source

ALL = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


# ---------------------------------------------------------------- codecs


def test_bf16_codec_is_the_legacy_helpers_on_every_pattern():
    np.testing.assert_array_equal(
        BF16_CODEC.to_f32(ALL).view(np.uint32), bf16_array_to_float32(ALL).view(np.uint32)
    )
    with np.errstate(invalid="ignore"):  # the NaN patterns
        vals = bf16_array_to_float32(ALL).astype(np.float64)
    finite = np.isfinite(vals)
    np.testing.assert_array_equal(
        BF16_CODEC.encode_array(vals[finite]), fp32_array_to_bf16_bits(vals[finite])
    )
    for b in (0x0000, 0x8000, 0x3F80, 0xBF80, 0x0001, 0x7F7F):
        assert BF16_CODEC.bits_to_f64(b) == float(bf16_bits_to_float32(b))
        v = float(bf16_bits_to_float32(b))
        assert BF16_CODEC.encode(v) == float32_to_bf16_bits(v)
        assert BF16_CODEC.exact(b, v)


def test_fp16_codec_round_trips_every_finite_pattern():
    vals = FP16_CODEC.to_f64(ALL)
    finite = np.isfinite(vals)
    assert finite.sum() == 65536 - 2 * 1024  # exponent all ones: 2 infinities, 2,046 NaNs
    np.testing.assert_array_equal(FP16_CODEC.encode_array(vals[finite]), ALL[finite])
    assert FP16_CODEC.exact_array(ALL[finite], vals[finite]).all()
    for b in ALL[finite][::997]:
        assert FP16_CODEC.bits_to_f64(int(b)) == float(vals[int(b)])
        assert FP16_CODEC.encode(float(vals[int(b)])) == int(b)


def test_fp16_exactness_is_equality_not_rounding():
    one = 0x3C00
    assert FP16_CODEC.exact(one, 1.0)
    assert not FP16_CODEC.exact(one, 1.0 + 2.0**-20)  # rounds to 1.0 in fp16, but is not 1.0
    assert FP16_CODEC.encode(1.0 + 2.0**-20) == one
    assert FP16_CODEC.exact(0x8000, -0.0) and not FP16_CODEC.exact(0x0000, -0.0)
    assert FP16_CODEC.exact(0x0000, 0.0) and not FP16_CODEC.exact(0x8000, 0.0)
    assert not FP16_CODEC.exact(0x7C00, np.inf)  # never exact: weights are finite
    assert not FP16_CODEC.exact(one, 1e6)  # overflows fp16 -> not a match, no warning
    mask = FP16_CODEC.exact_array(
        np.array([one, one, 0x8000, 0x0000], np.uint16), np.array([1.0, 1.0 + 2.0**-20, -0.0, -0.0])
    )
    assert mask.tolist() == [True, False, True, False]


def test_codec_context_nests_and_restores():
    assert current_codec() is BF16_CODEC
    with use_codec("fp16") as c:
        assert c is FP16_CODEC and current_codec() is FP16_CODEC
        with use_codec(BF16_CODEC):
            assert current_codec() is BF16_CODEC
        assert current_codec() is FP16_CODEC
    assert current_codec() is BF16_CODEC
    with pytest.raises(NotImplementedError, match="fp32"):
        codec_for("fp32")


# ---------------------------------------------------------------- compile_tensor


def _fp16_weights(rng, shape, spread=40.0):
    """Weights using the whole fp16 significand, in the range real linears have."""
    w = rng.standard_normal(shape) * (spread / 512.0)
    return w.astype(np.float16)


def _route_value(route, rails_f64):
    terms = [s * rails_f64[r] for r, s in route]
    v = terms[0]
    for t in terms[1:]:
        v += t
    return v


def test_fp16_tensor_compiles_losslessly_with_fp16_rails():
    rng = np.random.default_rng(5)
    w16 = _fp16_weights(rng, (24, 40))
    w16.reshape(-1)[:3] = [0.0, -0.0, 6.1e-5]  # signed zeros and a subnormal
    bits = w16.view(np.uint16).reshape(-1)
    t = RailNetCompiler().compile_tensor(
        w16, dtype="fp16", rails=96, max_terms=4, name="t", shape=w16.shape
    )
    assert t.dtype == "fp16"
    rails_f64 = FP16_CODEC.to_f64(t.rails_bits)
    for b in np.unique(bits):
        v = _route_value(t.routes[int(b)], rails_f64)
        assert FP16_CODEC.exact(int(b), v), hex(int(b))
    assert current_codec() is BF16_CODEC  # the context did not leak


def test_bf16_compile_is_unchanged_by_codecs():
    """The same float32 weights compile to the same BF16 result as before codecs:
    default dtype, same basis, same routes (the compiler is deterministic)."""
    rng = np.random.default_rng(6)
    w = (np.round(rng.standard_normal((8, 16)) * 40.0) / 512.0).astype(np.float32)
    a = RailNetCompiler().compile_tensor(w, rails=32, max_terms=4, name="t", shape=w.shape)
    b = RailNetCompiler().compile_tensor(
        fp32_array_to_bf16_bits(w.reshape(-1)),
        dtype="bf16",
        rails=32,
        max_terms=4,
        name="t",
        shape=w.shape,
    )
    assert a.dtype == b.dtype == "bf16"
    np.testing.assert_array_equal(a.rails_bits, b.rails_bits)
    assert a.routes == b.routes


# ---------------------------------------------------------------- compile_model on F16


def _write_safetensors(path, tensors: dict[str, np.ndarray], st_dtype: str) -> None:
    header, blob, offset = {}, bytearray(), 0
    for name, arr in tensors.items():
        if st_dtype == "F16":
            raw = arr.astype(np.float16).tobytes()
        else:
            raw = fp32_array_to_bf16_bits(arr.astype(np.float32)).tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blob += raw
        offset += len(raw)
    hjson = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(blob)


def _model_tensors(rng):
    tensors = {}
    for b in range(2):
        tensors[f"model.layers.{b}.self_attn.q_proj.weight"] = _fp16_weights(rng, (8, 16))
        tensors[f"model.layers.{b}.mlp.down_proj.weight"] = _fp16_weights(rng, (16, 12))
    return tensors


@pytest.fixture(scope="module")
def fp16_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("fp16_model")
    st = root / "model.safetensors"
    _write_safetensors(st, _model_tensors(np.random.default_rng(8)), "F16")
    (root / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}))
    return st


@pytest.fixture(scope="module")
def fp16_compiled(fp16_checkpoint, tmp_path_factory):
    out = tmp_path_factory.mktemp("fp16_compiled")
    man = compile_model(
        str(fp16_checkpoint), out_dir=str(out), rails=96, max_terms=4, verbose=False
    )
    return out, man


def test_compile_model_detects_f16_and_verifies_bit_for_bit(fp16_checkpoint, fp16_compiled):
    out, man = fp16_compiled
    assert man["verdict"] == "PASS" and man["dtype"] == "fp16"
    assert {e["dtype"] for e in man["tensors"].values()} == {"fp16"}
    assert all(e["route_bit_width"] for e in man["tensors"].values())  # compact, bit-packed
    assert verify_compiled(str(out))["ok"]
    rep = verify_against_source(str(out), str(fp16_checkpoint), verbose=False)
    assert rep["ok"] and rep["tensors_checked"] == 4
    assert rep["bit_mismatches"] == 0 and rep["weights_checked"] == 2 * (8 * 16 + 16 * 12)


def test_a_corrupted_fp16_rail_is_caught_by_source_verification(
    fp16_checkpoint, fp16_compiled, tmp_path
):
    import shutil

    from railnet.artifacts.manifest import checksum_manifest

    out, man = fp16_compiled
    bad = tmp_path / "bad"
    shutil.copytree(out, bad)
    entry = next(iter(man["tensors"].values()))
    art = bad / entry["artifact"]
    data = json.loads(art.read_text())
    data.pop("checksum_sha256")
    data["rails"][0] ^= 1  # one ulp of one rail
    data["checksum_sha256"] = checksum_manifest(data)
    art.write_text(json.dumps(data))
    rep = verify_against_source(str(bad), str(fp16_checkpoint), verbose=False)
    assert not rep["ok"] and rep["bit_mismatches"] > 0


def test_runtime_kernels_run_a_compiled_fp16_tensor(fp16_checkpoint, fp16_compiled):
    from railnet.artifacts.route_packing import load_route_ids
    from railnet.runtime.linear import cpp_rail_linear, is_cpp_available, rail_linear_batch
    from railnet.safetensors_reader import read_tensor_bits

    out, man = fp16_compiled
    name = "model.layers.1.mlp.down_proj.weight"
    entry = man["tensors"][name]
    ct = CompiledTensor(
        str(out / entry["artifact"]), load_route_ids(out, entry), tuple(entry["shape"])
    )
    assert ct.dtype == "fp16"
    bits, shape, fmt = read_tensor_bits(name, model_file=str(fp16_checkpoint))
    assert fmt == "fp16"
    w = bits.view(np.float16).astype(np.float64).reshape(shape)
    x = np.random.default_rng(1).standard_normal(ct.in_features)
    y = rail_linear(x, ct)
    np.testing.assert_allclose(y, w @ x, rtol=1e-12, atol=1e-12)
    if is_cpp_available():  # v3 (plan), v2 (plan=False): the reference's bits
        np.testing.assert_array_equal(_bits(cpp_rail_linear(x, ct, precision="fp64")), _bits(y))
        np.testing.assert_array_equal(
            _bits(cpp_rail_linear(x, ct, precision="fp64", plan=False)), _bits(y)
        )
        X = np.stack([x, -x, 0.5 * x])
        np.testing.assert_array_equal(
            _bits(rail_linear_batch(X, ct, backend="cpp", precision="fp64")),
            _bits(np.stack([rail_linear(r, ct) for r in X])),
        )


def test_compile_dtype_must_match_the_checkpoint(fp16_checkpoint, tmp_path):
    with pytest.raises(ValueError, match="fp16"):
        compile_model(
            str(fp16_checkpoint), out_dir=str(tmp_path / "a"), dtype="bf16", verbose=False
        )
    with pytest.raises(NotImplementedError, match="BF16"):
        compile_model(
            str(fp16_checkpoint), out_dir=str(tmp_path / "b"), mixed_precision=True, verbose=False
        )


def test_bf16_readers_refuse_f16_instead_of_misreading(fp16_checkpoint):
    from railnet.safetensors_reader import read_tensor_bits, read_tensor_raw

    name = "model.layers.0.self_attn.q_proj.weight"
    with pytest.raises(ValueError, match="F16"):
        read_tensor_raw(name, model_file=str(fp16_checkpoint))
    bits, shape, fmt = read_tensor_bits(name, model_file=str(fp16_checkpoint))
    assert fmt == "fp16" and bits.dtype == np.uint16 and tuple(shape) == (8, 16)


def test_bf16_checkpoint_still_compiles_as_bf16_by_default(tmp_path):
    st = tmp_path / "model.safetensors"
    rng = np.random.default_rng(9)
    _write_safetensors(
        st,
        {
            "model.layers.0.self_attn.q_proj.weight": (
                np.round(rng.standard_normal((4, 8)) * 40) / 512
            )
        },
        "BF16",
    )
    man = compile_model(str(st), out_dir=str(tmp_path / "c"), rails=32, verbose=False)
    assert man["dtype"] == "bf16" and man["verdict"] == "PASS"
    assert verify_against_source(str(tmp_path / "c"), str(st), verbose=False)["bit_mismatches"] == 0
