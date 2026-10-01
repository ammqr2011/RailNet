"""The single-file .rnmodel v2 container (railnet/artifacts/rnmodel.py).

Packing must be lossless: every term table, route-id map and rail basis the
runtime builds from the file must be identical to what it builds from the
compiled directory, and so must the logits. The file must also refuse to run
when any byte of it, or the external embedding it references, has changed.
"""

from __future__ import annotations

import json
import shutil
import struct

import numpy as np
import pytest

from railnet.artifacts.rnmodel import RnModelFile, is_rnmodel_v2, pack_compiled_dir
from railnet.compiler.model import compile_model
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
from railnet.runtime.transformer import RailNetModel
from railnet.verification.source import verify_rnmodel_against_source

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
def compiled(tmp_path_factory):
    root = tmp_path_factory.mktemp("rnmodel")
    rng = np.random.default_rng(41)
    H, FFN, V = CFG["hidden_size"], CFG["intermediate_size"], CFG["vocab_size"]
    Q = CFG["num_attention_heads"] * CFG["head_dim"]
    KV = CFG["num_key_value_heads"] * CFG["head_dim"]

    def w(*shape):
        return (np.round(rng.standard_normal(shape) * 40.0) / 512.0).astype(np.float32)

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
    _write_safetensors(st, t)
    (root / "config.json").write_text(json.dumps(CFG))
    out = root / "compiled"
    compile_model(str(st), out_dir=str(out), rails=96, max_terms=4, verbose=False)
    return root, out, st


@pytest.fixture(scope="module")
def packed(compiled, tmp_path_factory):
    _root, out, st = compiled
    path = tmp_path_factory.mktemp("packed") / "model.rnmodel"
    summary = pack_compiled_dir(str(out), str(path), source_model=str(st))
    return path, summary


def test_pack_summary_and_header(packed):
    path, summary = packed
    assert is_rnmodel_v2(str(path))
    assert summary["tensors"] == 14
    assert not summary["embedding_included"]
    rn = RnModelFile(str(path))  # verifies every section
    assert len(rn.header["tensors"]) == 14
    assert not rn.self_contained


def test_a_closed_file_refuses_access_with_a_clear_error(packed):
    path, _ = packed
    rn = RnModelFile(str(path))
    name = next(iter(rn.header["sections"]))
    rn.close()
    with pytest.raises(ValueError, match="closed"):
        rn.section(name)
    with pytest.raises(ValueError, match="closed"):
        rn.verify()


def test_every_compiled_tensor_is_identical_to_the_directory(compiled, packed):
    """Lossless packing, checked on the objects the kernel actually uses."""
    _root, out, st = compiled
    path, _ = packed
    from_dir = RailNetModel.load(str(out), backend="numpy")
    from_file = RailNetModel.load(str(path), backend="numpy", source_model=str(st))
    for b in range(CFG["num_hidden_layers"]):
        for role, a in from_dir._linears[b].items():
            f = from_file._linears[b][role]
            active = a.term_active
            assert f.term_active.shape[0] <= active.shape[0]
            k = f.term_active.shape[0]
            np.testing.assert_array_equal(f.term_active, active[:k])
            np.testing.assert_array_equal(f.term_rail, a.term_rail[:k])
            np.testing.assert_array_equal(f.term_sign, a.term_sign[:k])
            np.testing.assert_array_equal(f.route_ids, a.route_ids)
            np.testing.assert_array_equal(f.rails_f64, a.rails_f64)
            assert f.scale == a.scale and f.shape == a.shape


def test_logits_are_bit_identical_to_the_directory(compiled, packed):
    _root, out, st = compiled
    path, _ = packed
    tokens = [1, 5, 3, 7]
    a = RailNetModel.load(str(out), backend="numpy").forward(tokens)
    b = RailNetModel.load(str(path), backend="numpy", source_model=str(st)).forward(tokens)
    np.testing.assert_array_equal(a, b)


def test_self_contained_file_runs_without_the_checkpoint(compiled, tmp_path):
    """--include-embedding: norms, embedding and routes all inside; the source
    safetensors is not needed at all."""
    _root, out, st = compiled
    path = tmp_path / "solo.rnmodel"
    summary = pack_compiled_dir(str(out), str(path), source_model=str(st), include_embedding=True)
    assert summary["embedding_included"]

    expected = RailNetModel.load(str(out), backend="numpy").forward([2, 4, 6])
    lonely = tmp_path / "elsewhere"
    lonely.mkdir()
    moved = lonely / "solo.rnmodel"
    shutil.move(str(path), moved)
    model = RailNetModel.load(str(moved), backend="numpy")
    assert model.source_model is None
    np.testing.assert_array_equal(model.forward([2, 4, 6]), expected)


def test_a_referenced_embedding_from_a_different_checkpoint_is_refused(compiled, packed, tmp_path):
    _root, _out, st = compiled
    path, _ = packed
    other = tmp_path / "model.safetensors"
    data = bytearray(st.read_bytes())
    header_len = struct.unpack("<Q", bytes(data[:8]))[0]
    header = json.loads(bytes(data[8 : 8 + header_len]))
    start = 8 + header_len + header["model.embed_tokens.weight"]["data_offsets"][0]
    data[start] ^= 0x01  # one bit of the embedding differs
    other.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        RailNetModel.load(str(path), backend="numpy", source_model=str(other))


def test_verify_false_hashes_nothing_and_verify_true_checks_the_embedding(
    compiled, packed, tmp_path
):
    """verify=False opens without hashing -- the referenced embedding included (on Gemma3
    1B that hash was ~2.5 s of a 3 s open, paid even with verify=False). The default,
    verify=True, still refuses an embedding that differs from the packed checkpoint's."""
    _root, _out, st = compiled
    path, _ = packed
    other = tmp_path / "model.safetensors"
    data = bytearray(st.read_bytes())
    header_len = struct.unpack("<Q", bytes(data[:8]))[0]
    header = json.loads(bytes(data[8 : 8 + header_len]))
    start = 8 + header_len + header["model.embed_tokens.weight"]["data_offsets"][0]
    data[start] ^= 0x01
    other.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        RailNetModel.load(str(path), backend="numpy", source_model=str(other), verify=True)
    RailNetModel.load(
        str(path), backend="numpy", source_model=str(other), verify=False
    )  # no hashing


def test_the_embedding_is_a_view_on_the_mapping_not_a_copy(compiled, packed):
    """Slicing an mmap object returns bytes: the row lookup used to read the whole table
    into memory at load. It must be a view on the mapping."""
    import mmap

    from railnet.embedding import MmapRowLookup

    _root, _out, st = compiled
    lookup = MmapRowLookup("model.embed_tokens.weight", model_file=str(st))
    base = lookup._rows
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, memoryview):
        base = base.obj
    assert isinstance(base, mmap.mmap), type(base)  # was bytes: a 604 MB copy on Gemma3 1B
    lookup.close()


@pytest.mark.parametrize("region", ["section", "header"])
def test_any_changed_byte_is_detected(packed, tmp_path, region):
    path, _ = packed
    bad = tmp_path / "bad.rnmodel"
    data = bytearray(path.read_bytes())
    if region == "section":
        data[-1] ^= 0x01
        match = "checksum"
    else:
        # inside the JSON header: change one digit of a recorded shape
        idx = data.find(b'"rail_count":96')
        assert idx > 0
        data[idx + len(b'"rail_count":9')] = ord("7")
        match = "header checksum"
    bad.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=match):
        RnModelFile(str(bad))


def test_verify_source_decodes_every_weight_from_the_file(compiled, packed):
    _root, _out, st = compiled
    path, _ = packed
    report = verify_rnmodel_against_source(str(path), str(st), verbose=False)
    assert report["ok"], report.get("failed_tensors")
    assert report["bf16_bit_mismatches"] == 0
    assert report["tensors_checked"] == 14


def test_binary_routing_table_is_much_smaller_than_the_json_one(compiled, packed):
    _root, out, _st = compiled
    path, summary = packed
    json_bytes = sum(p.stat().st_size for p in (out / "layers").rglob("*.json"))
    rn = RnModelFile(str(path))
    table_bytes = sum(
        rn.header["sections"][t["sections"][k]]["length"]
        for t in rn.header["tensors"].values()
        for k in ("rails", "route_keys", "route_len", "route_rail", "route_neg")
    )
    assert table_bytes * 10 < json_bytes


def test_packing_refuses_a_directory_that_does_not_verify(compiled, tmp_path):
    _root, out, st = compiled
    broken = tmp_path / "broken"
    shutil.copytree(out, broken)
    art = next((broken / "layers").rglob("*.json"))
    data = json.loads(art.read_text())
    data["rails"][0] = int(data["rails"][0]) ^ 1  # checksum no longer matches
    art.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="does not verify"):
        pack_compiled_dir(str(broken), str(tmp_path / "x.rnmodel"), source_model=str(st))


def test_embedded_tokenizer_is_used(compiled, tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    root, out, st = compiled
    from tokenizers import models

    tok = tokenizers.Tokenizer(
        models.WordLevel({"hello": 1, "world": 2, "[UNK]": 0}, unk_token="[UNK]")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    work = tmp_path / "compiled"
    shutil.copytree(out, work)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    from railnet.artifacts.manifest import checksum_manifest, verify_checksum

    _ok, manifest = verify_checksum(str(work / "manifest.json"))
    manifest["tokenizer"] = str(tok_path)
    manifest.pop("checksum_sha256")
    manifest["checksum_sha256"] = checksum_manifest(manifest)
    (work / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    path = tmp_path / "tok.rnmodel"
    pack_compiled_dir(str(work), str(path), source_model=str(st))
    tok_path.unlink()  # the file must not need it any more
    model = RailNetModel.load(str(path), backend="numpy", source_model=str(st))
    assert model.get_tokenizer().encode("hello world").ids == [1, 2]


def test_the_tokenizer_is_loaded_once_per_model(monkeypatch):
    """generate() / generate_batch() asked the model for its tokenizer per call and per
    prompt, and every ask parsed tokenizer.json again (seconds for Gemma3)."""
    import threading

    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.__new__(RailNetModel)
    loads = []
    monkeypatch.setattr(RailNetModel, "_load_tokenizer", lambda self: loads.append(1) or object())
    model.prefetch_tokenizer()
    tokens = [None] * 4

    def ask(i):
        tokens[i] = model.get_tokenizer()

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1 and all(t is tokens[0] for t in tokens)
