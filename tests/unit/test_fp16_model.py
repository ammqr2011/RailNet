"""An FP16 model end to end: every tensor of the checkpoint is F16 (linears, norms,
embedding), the linears compile to fp16 rails, and the rail forward pass equals the
dense reference bit for bit, layer by layer -- from the compiled directory and from a
.rnmodel, referenced or self-contained.

The weights use the whole 11-bit fp16 significand, so nothing here is a BF16 model in
disguise; the runtime decodes norms, embedding, tied LM head and the dense reference
in each tensor's own format (railnet/embedding.py, RailNetModel._raw_f64).
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from railnet.artifacts.rnmodel import RnModelFile, pack_compiled_dir
from railnet.compiler.model import compile_model, verify_compiled
from railnet.runtime.transformer import RailNetModel
from railnet.verification import verify_forward
from railnet.verification.source import verify_against_source, verify_rnmodel_against_source

CFG = {
    "model_type": "gemma3_text",
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "vocab_size": 24,
    "rms_norm_eps": 1e-6,
    "query_pre_attn_scalar": 4,
    "rope_local_base_freq": 10000.0,
    "eos_token_id": [23],
}
TOKENS = [1, 5, 3, 7, 2]


def _write_f16_safetensors(path, tensors: dict[str, np.ndarray]) -> None:
    header, blob, offset = {}, bytearray(), 0
    for name, arr in tensors.items():
        raw = arr.astype(np.float16).tobytes()
        header[name] = {
            "dtype": "F16",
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


def _f16_bits(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).astype(np.float16).view(np.uint16)


@pytest.fixture(scope="module")
def fp16_model(tmp_path_factory):
    root = tmp_path_factory.mktemp("fp16_model_e2e")
    rng = np.random.default_rng(43)
    H, FFN, V = CFG["hidden_size"], CFG["intermediate_size"], CFG["vocab_size"]
    Q = CFG["num_attention_heads"] * CFG["head_dim"]
    KV = CFG["num_key_value_heads"] * CFG["head_dim"]

    def w(*shape):  # full fp16 mantissas
        return (rng.standard_normal(shape) * 0.08).astype(np.float16)

    t = {"model.embed_tokens.weight": w(V, H), "model.norm.weight": w(H)}
    for b in range(CFG["num_hidden_layers"]):
        for n in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            t[f"model.layers.{b}.{n}.weight"] = w(H)
        t[f"model.layers.{b}.self_attn.q_proj.weight"] = w(Q, H)
        t[f"model.layers.{b}.self_attn.k_proj.weight"] = w(KV, H)
        t[f"model.layers.{b}.self_attn.v_proj.weight"] = w(KV, H)
        t[f"model.layers.{b}.self_attn.o_proj.weight"] = w(H, Q)
        t[f"model.layers.{b}.self_attn.q_norm.weight"] = w(CFG["head_dim"])
        t[f"model.layers.{b}.self_attn.k_norm.weight"] = w(CFG["head_dim"])
        t[f"model.layers.{b}.mlp.gate_proj.weight"] = w(FFN, H)
        t[f"model.layers.{b}.mlp.up_proj.weight"] = w(FFN, H)
        t[f"model.layers.{b}.mlp.down_proj.weight"] = w(H, FFN)
    st = root / "model.safetensors"
    _write_f16_safetensors(st, t)
    (root / "config.json").write_text(json.dumps(CFG))
    out = root / "compiled"
    man = compile_model(str(st), out_dir=str(out), rails=96, max_terms=4, verbose=False)
    return st, out, man, t


def test_compiles_as_fp16_and_matches_the_checkpoint(fp16_model):
    st, out, man, _t = fp16_model
    assert man["dtype"] == "fp16" and man["verdict"] == "PASS" and man["pass_count"] == 14
    assert verify_compiled(str(out))["ok"]
    rep = verify_against_source(str(out), str(st), verbose=False)
    assert rep["ok"] and rep["bit_mismatches"] == 0 and rep["tensors_checked"] == 14


def test_rail_forward_equals_dense_bit_for_bit(fp16_model):
    _st, out, _man, _t = fp16_model
    model = RailNetModel.load(str(out), backend="numpy")
    rep = verify_forward(model, TOKENS, per_layer=True)
    assert rep["verdict"] == "PASS" and rep["all_layers_exact"], rep
    rail = model.forward(TOKENS, backend="rail")
    dense = model.forward(TOKENS, backend="dense")
    np.testing.assert_array_equal(_f16_bits(rail), _f16_bits(dense))  # fp16 granularity too


def test_the_runtime_decodes_fp16_norms_and_embedding(fp16_model):
    """The reference itself must read the F16 tensors as fp16: the embedding row of a
    token is the checkpoint's fp16 row, exactly."""
    _st, out, _man, t = fp16_model
    model = RailNetModel.load(str(out), backend="numpy")
    emb = t["model.embed_tokens.weight"].astype(np.float64)
    np.testing.assert_array_equal(model._emb.rows_f64([3, 7]), emb[[3, 7]])
    np.testing.assert_array_equal(model._final_norm, t["model.norm.weight"].astype(np.float64))
    h = np.random.default_rng(2).standard_normal(CFG["hidden_size"])
    np.testing.assert_allclose(model._emb.logits_chunked(h), emb @ h, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("include_embedding", [False, True])
def test_rnmodel_runs_the_fp16_model(fp16_model, tmp_path, include_embedding):
    st, out, _man, _t = fp16_model
    path = tmp_path / "m.rnmodel"
    pack_compiled_dir(
        str(out), str(path), source_model=str(st), include_embedding=include_embedding
    )
    rn = RnModelFile(str(path))
    assert {t["dtype"] for t in rn.header["tensors"].values()} == {"fp16"}
    assert rn.raw_format("model.norm.weight") == "fp16"
    src = None if include_embedding else str(st)
    a = RailNetModel.load(str(out), backend="numpy").forward(TOKENS)
    b = RailNetModel.load(str(path), backend="numpy", source_model=src).forward(TOKENS)
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))
    rep = verify_rnmodel_against_source(str(path), str(st), verbose=False)
    assert rep["ok"] and rep["bit_mismatches"] == 0 and rep["tensors_checked"] == 14
