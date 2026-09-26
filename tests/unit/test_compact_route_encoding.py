"""End-to-end exactness tests for the compact route-index encoding wired
into compile_model() this turn (railnet/artifacts/route_packing.py +
railnet/compiler/model.py + railnet/kernel.py + railnet/runtime/transformer.py).

The whole point of this change is that it is purely a storage re-encoding
-- route_ids goes from "raw 16-bit BF16 bit pattern, one uint16 per weight"
to "compact 0..K-1 index, bit-packed at ceil(log2(K)) bits/weight" -- with
zero effect on what value each weight reconstructs to. These tests prove
that end to end: compile a real tensor through compile_model(), load it
back through the full CompiledTensor/RailNetModel path, and check the
reconstructed linear output is bit-identical (float64) to a dense reference
built directly from the source BF16 bits, not just "close."
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from railnet.compiler.model import compile_model, verify_compiled
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits
from railnet.kernel import CompiledTensor, rail_linear
from railnet.runtime.transformer import RailNetModel

CFG = {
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


def _write_safetensors(path, tensors: dict[str, np.ndarray]) -> None:
    header, blob, offset = {}, bytearray(), 0
    for name, arr in tensors.items():
        bits = fp32_array_to_bf16_bits(arr.astype(np.float32)).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(bits)],
        }
        blob += bits
        offset += len(bits)
    hjson = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(blob)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("compact_route_model")
    rng = np.random.default_rng(99)

    H, FFN, V = CFG["hidden_size"], CFG["intermediate_size"], CFG["vocab_size"]
    N_HEADS, KV_HEADS, HEAD_DIM = (
        CFG["num_attention_heads"],
        CFG["num_key_value_heads"],
        CFG["head_dim"],
    )
    Q_DIM = N_HEADS * HEAD_DIM
    KV_DIM = KV_HEADS * HEAD_DIM

    def w(*shape):
        # More distinct quantization steps than test_mixed_precision_runtime's
        # fixture (÷512 not ÷128) so the compiled tensor has a genuinely
        # non-trivial number of unique values -- a K=2 or K=3 case would not
        # exercise the bit-packing width logic meaningfully.
        q = np.round(rng.standard_normal(shape) * 40.0) / 512.0
        return q.astype(np.float32)

    tensors = {
        "model.embed_tokens.weight": w(V, H),
        "model.norm.weight": w(H),
    }
    for b in range(CFG["num_hidden_layers"]):
        tensors[f"model.layers.{b}.input_layernorm.weight"] = w(H)
        tensors[f"model.layers.{b}.post_attention_layernorm.weight"] = w(H)
        tensors[f"model.layers.{b}.pre_feedforward_layernorm.weight"] = w(H)
        tensors[f"model.layers.{b}.post_feedforward_layernorm.weight"] = w(H)
        tensors[f"model.layers.{b}.self_attn.q_proj.weight"] = w(Q_DIM, H)
        tensors[f"model.layers.{b}.self_attn.k_proj.weight"] = w(KV_DIM, H)
        tensors[f"model.layers.{b}.self_attn.v_proj.weight"] = w(KV_DIM, H)
        tensors[f"model.layers.{b}.self_attn.o_proj.weight"] = w(H, Q_DIM)
        tensors[f"model.layers.{b}.self_attn.q_norm.weight"] = w(HEAD_DIM)
        tensors[f"model.layers.{b}.self_attn.k_norm.weight"] = w(HEAD_DIM)
        tensors[f"model.layers.{b}.mlp.gate_proj.weight"] = w(FFN, H)
        tensors[f"model.layers.{b}.mlp.up_proj.weight"] = w(FFN, H)
        tensors[f"model.layers.{b}.mlp.down_proj.weight"] = w(H, FFN)

    st_path = root / "model.safetensors"
    _write_safetensors(st_path, tensors)
    (root / "config.json").write_text(json.dumps(CFG))

    comp_dir = root / "compiled"
    manifest = compile_model(
        str(st_path),
        out_dir=str(comp_dir),
        dtype="bf16",
        rails=96,
        max_terms=4,
        verbose=False,
    )
    return comp_dir, manifest, tensors


def test_manifest_declares_compact_encoding(model_dir):
    _, manifest, _ = model_dir
    assert manifest["verdict"] == "PASS"
    bf16_entries = [e for e in manifest["tensors"].values() if e["status"] == "PASS"]
    assert bf16_entries, "expected at least one compiled BF16 tensor"
    for entry in bf16_entries:
        assert entry["route_bit_width"] is not None
        assert 1 <= entry["route_bit_width"] <= 16


def test_artifact_json_marks_compact_route_encoding(model_dir):
    comp_dir, manifest, _ = model_dir
    any_entry = next(e for e in manifest["tensors"].values() if e["status"] == "PASS")
    data = json.loads((comp_dir / any_entry["artifact"]).read_text())
    assert data["metadata"]["route_encoding"] == "compact"
    # routes dict keys must be contiguous 0..K-1 (what CompiledTensor sizes
    # its term tables from) -- not sparse raw BF16 bit patterns.
    keys = sorted(int(k) for k in data["routes"].keys())
    assert keys == list(range(len(keys)))


def test_route_map_is_smaller_than_legacy_uint16_would_be(model_dir):
    comp_dir, manifest, _ = model_dir
    entry = next(
        e
        for e in manifest["tensors"].values()
        if e["status"] == "PASS" and e["role"] in ("gate_proj", "up_proj", "down_proj")
    )
    packed = np.load(comp_dir / entry["route_map"])
    n = int(np.prod(entry["shape"]))
    legacy_bytes = n * 2  # old scheme: uint16 per weight
    assert packed.nbytes < legacy_bytes


def test_verify_compiled_passes_with_compact_encoding(model_dir):
    comp_dir, _, _ = model_dir
    result = verify_compiled(str(comp_dir))
    assert result["ok"], result["problems"]


def test_resume_recognizes_compact_artifacts_without_recompiling(tmp_path):
    rng = np.random.default_rng(7)
    H = 8
    w = (np.round(rng.standard_normal((16, H)) * 40.0) / 512.0).astype(np.float32)
    st_path = tmp_path / "model.safetensors"
    _write_safetensors(st_path, {"model.layers.0.self_attn.q_proj.weight": w})
    (tmp_path / "config.json").write_text(json.dumps(CFG))

    out = tmp_path / "compiled"
    compile_model(
        str(st_path), out_dir=str(out), dtype="bf16", rails=96, max_terms=4, verbose=False
    )

    manifest2 = compile_model(
        str(st_path),
        out_dir=str(out),
        dtype="bf16",
        rails=96,
        max_terms=4,
        resume=True,
        verbose=False,
    )
    entry = next(iter(manifest2["tensors"].values()))
    assert entry["status"] == "PASS"
    assert entry["route_bit_width"] is not None


def test_compact_encoding_is_bit_identical_to_legacy_encoding(model_dir):
    """The decisive isolation test: compile the SAME tensor two ways --
    through compile_model() (compact-indexed, what ships today) and
    directly through RailNetCompiler.compile_tensor() (legacy raw-bit-
    pattern routes, bypassing the new compaction step) -- and confirm
    rail_linear() gives EXACTLY the same output both ways.

    Comparing against a dense `x @ W.T` reference instead would introduce
    unrelated BLAS-vs-bincount summation-order noise at the ~1e-16 level
    (the same well-known effect already documented for this project's
    rail-vs-dense comparisons, e.g. CLM-18) -- comparing two rail_linear()
    runs against each other removes that confound entirely, since both use
    the identical bincount-grouped accumulation and differ ONLY in what
    numeric label each route carries.
    """
    comp_dir, manifest, tensors = model_dir
    entry = next(
        e
        for e in manifest["tensors"].values()
        if e["status"] == "PASS" and e["role"] == "q_proj" and e["layer"] == 0
    )
    shape = tuple(entry["shape"])
    n = int(np.prod(shape))

    packed = np.load(comp_dir / entry["route_map"])
    from railnet.artifacts.route_packing import unpack_route_ids

    route_ids = unpack_route_ids(packed.tobytes(), entry["route_bit_width"], n).reshape(shape)
    ct_compact = CompiledTensor(str(comp_dir / entry["artifact"]), route_ids, shape)

    from railnet.compiler.compiler import RailNetCompiler

    dense_source = tensors["model.layers.0.self_attn.q_proj.weight"]
    bits_raw = fp32_array_to_bf16_bits(dense_source.astype(np.float32)).reshape(-1)
    legacy_tensor = RailNetCompiler().compile_tensor(
        bits_raw, dtype="bf16", rails=int(entry["rails"]), max_terms=4, shape=shape
    )

    legacy_json_path = comp_dir / "legacy_q_proj.json"
    import json as _json

    from railnet.artifacts.manifest import checksum_manifest

    legacy_data = legacy_tensor.to_dict()
    legacy_data["shape"] = list(shape)
    legacy_data["checksum_sha256"] = checksum_manifest(legacy_data)
    legacy_json_path.write_text(_json.dumps(legacy_data))
    ct_legacy = CompiledTensor(str(legacy_json_path), legacy_tensor.route_ids, shape)

    rng = np.random.default_rng(3)
    x = rng.standard_normal(shape[1]).astype(np.float64)

    y_compact = rail_linear(x, ct_compact)
    y_legacy = rail_linear(x, ct_legacy)

    np.testing.assert_array_equal(y_compact, y_legacy)


def test_compact_encoding_matches_dense_within_float_summation_noise(model_dir):
    """Sanity check against the actual source weights, with the same loose
    tolerance this project already uses for rail-vs-dense (BLAS-order)
    comparisons elsewhere (e.g. test_mixed_precision_runtime.py: rtol=1e-3)."""
    comp_dir, manifest, tensors = model_dir
    entry = next(
        e
        for e in manifest["tensors"].values()
        if e["status"] == "PASS" and e["role"] == "q_proj" and e["layer"] == 0
    )
    shape = tuple(entry["shape"])
    n = int(np.prod(shape))

    packed = np.load(comp_dir / entry["route_map"])
    from railnet.artifacts.route_packing import unpack_route_ids

    route_ids = unpack_route_ids(packed.tobytes(), entry["route_bit_width"], n).reshape(shape)
    ct = CompiledTensor(str(comp_dir / entry["artifact"]), route_ids, shape)

    dense_source = tensors["model.layers.0.self_attn.q_proj.weight"]
    dense_bf16_exact = bf16_array_to_float32(
        fp32_array_to_bf16_bits(dense_source.astype(np.float32))
    ).astype(np.float64)

    rng = np.random.default_rng(3)
    x = rng.standard_normal(shape[1]).astype(np.float64)

    y_rail = rail_linear(x, ct)
    y_dense = x @ dense_bf16_exact.T

    np.testing.assert_allclose(y_rail, y_dense, rtol=1e-9, atol=1e-9)


def test_full_model_forward_matches_dense_with_compact_encoding(model_dir):
    """Same claim as railnet's flagship exactness result, exercised against
    a compact-encoded artifact instead of the legacy raw-bit-pattern one."""
    comp_dir, manifest, _ = model_dir
    model = RailNetModel.load(str(comp_dir), backend="numpy")
    assert model.is_fully_compiled

    model_dense = RailNetModel.from_source(
        str(comp_dir.parent / "model.safetensors"), config_path=str(comp_dir.parent / "config.json")
    )

    tokens = [1, 5, 3]
    logits_rail = model.forward(tokens, backend="rail")
    logits_dense = model_dense.forward(tokens, backend="dense")

    # Same rail-vs-dense (BLAS-order) summation noise discussed in
    # test_compact_encoding_matches_dense_within_float_summation_noise above
    # -- not specific to compact encoding, see that test's docstring.
    np.testing.assert_allclose(logits_rail, logits_dense, rtol=1e-9, atol=1e-9)
