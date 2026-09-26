"""Tests for `railnet verify-source` (railnet/verification/source.py).

This checks the on-disk artifact against the checkpoint it was compiled from,
so the tests cover both the happy path and the ways it must *fail*: a corrupted
rail basis, a corrupted route map, and a checkpoint that cannot be located.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from railnet.artifacts.manifest import checksum_manifest, verify_checksum
from railnet.artifacts.migrate import migrate_compiled_dir
from railnet.compiler.model import compile_model
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
from railnet.verification.source import resolve_source_model, verify_against_source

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
def compiled_model(tmp_path_factory):
    root = tmp_path_factory.mktemp("verify_source")
    rng = np.random.default_rng(23)

    H, FFN, V = CFG["hidden_size"], CFG["intermediate_size"], CFG["vocab_size"]
    Q_DIM = CFG["num_attention_heads"] * CFG["head_dim"]
    KV_DIM = CFG["num_key_value_heads"] * CFG["head_dim"]

    def w(*shape):
        return (np.round(rng.standard_normal(shape) * 40.0) / 512.0).astype(np.float32)

    tensors = {"model.embed_tokens.weight": w(V, H), "model.norm.weight": w(H)}
    for b in range(CFG["num_hidden_layers"]):
        for suffix in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[f"model.layers.{b}.{suffix}.weight"] = w(H)
        tensors[f"model.layers.{b}.self_attn.q_proj.weight"] = w(Q_DIM, H)
        tensors[f"model.layers.{b}.self_attn.k_proj.weight"] = w(KV_DIM, H)
        tensors[f"model.layers.{b}.self_attn.v_proj.weight"] = w(KV_DIM, H)
        tensors[f"model.layers.{b}.self_attn.o_proj.weight"] = w(H, Q_DIM)
        tensors[f"model.layers.{b}.self_attn.q_norm.weight"] = w(CFG["head_dim"])
        tensors[f"model.layers.{b}.self_attn.k_norm.weight"] = w(CFG["head_dim"])
        tensors[f"model.layers.{b}.mlp.gate_proj.weight"] = w(FFN, H)
        tensors[f"model.layers.{b}.mlp.up_proj.weight"] = w(FFN, H)
        tensors[f"model.layers.{b}.mlp.down_proj.weight"] = w(H, FFN)

    st_path = root / "model.safetensors"
    _write_safetensors(st_path, tensors)
    (root / "config.json").write_text(json.dumps(CFG))

    comp_dir = root / "compiled"
    compile_model(
        str(st_path), out_dir=str(comp_dir), dtype="bf16", rails=96, max_terms=4, verbose=False
    )
    return comp_dir, st_path


def test_every_weight_reconstructs_to_the_source_bf16_bits(compiled_model):
    comp_dir, st_path = compiled_model
    report = verify_against_source(str(comp_dir), str(st_path), verbose=False)

    assert report["ok"], report.get("failed_tensors") or report.get("error")
    assert report["bf16_bit_mismatches"] == 0
    assert report["tensors_checked"] == 7  # q/k/v/o + gate/up/down for one layer
    assert report["weights_checked"] > 0
    for rep in report["per_tensor"].values():
        assert rep["route_encoding"] == "compact"


def test_detects_a_corrupted_rail_basis(compiled_model, tmp_path):
    import shutil
    from collections import Counter

    comp_dir, st_path = compiled_model
    work = tmp_path / "compiled"
    shutil.copytree(comp_dir, work)

    art = work / "layers" / "layer_00" / "q_proj.json"
    data = json.loads(art.read_text())
    usage = Counter(int(rid) for terms in data["routes"].values() for rid, _s in terms)
    busiest = usage.most_common(1)[0][0]
    data["rails"][busiest] = int(data["rails"][busiest]) ^ 0x0080  # flip an exponent bit
    data.pop("checksum_sha256")
    data["checksum_sha256"] = checksum_manifest(data)
    art.write_text(json.dumps(data, indent=2), encoding="utf-8")

    report = verify_against_source(str(work), str(st_path), verbose=False)

    assert not report["ok"]
    assert report["bf16_bit_mismatches"] > 0
    assert "model.layers.0.self_attn.q_proj.weight" in report["failed_tensors"]
    assert report["per_tensor"]["model.layers.0.self_attn.q_proj.weight"]["examples"]


def test_detects_a_permuted_route_map(compiled_model, tmp_path):
    """The hard corruption case: every route id stays valid, only their
    positions move. The weights still decode to real values from the real
    basis -- just the wrong value at each position -- so nothing but a
    per-position comparison against the checkpoint can catch it."""
    import shutil

    from railnet.artifacts.route_packing import load_route_ids, pack_route_ids

    comp_dir, st_path = compiled_model
    work = tmp_path / "compiled"
    shutil.copytree(comp_dir, work)

    name = "model.layers.0.mlp.gate_proj.weight"
    _ok, manifest = verify_checksum(str(work / "manifest.json"))
    entry = manifest["tensors"][name]
    ids = load_route_ids(work, entry).reshape(-1)
    assert np.unique(ids).size > 1, "fixture must have >1 distinct route to permute"

    reversed_ids = ids[::-1].copy()
    packed, bit_width, _n = pack_route_ids(reversed_ids)
    assert bit_width == entry["route_bit_width"]
    with open(work / entry["route_map"], "wb") as fh:
        np.save(fh, np.frombuffer(packed, dtype=np.uint8))

    report = verify_against_source(str(work), str(st_path), verbose=False)

    assert not report["ok"]
    assert name in report["failed_tensors"]
    assert report["per_tensor"][name]["bf16_bit_mismatches"] > 0


def test_a_route_map_that_does_not_index_the_table_is_reported_not_raised(compiled_model, tmp_path):
    """Garbage route ids must come back as a failed report, so one bad tensor
    cannot abort verification of the other 181."""
    import shutil

    comp_dir, st_path = compiled_model
    work = tmp_path / "compiled"
    shutil.copytree(comp_dir, work)

    name = "model.layers.0.mlp.gate_proj.weight"
    _ok, manifest = verify_checksum(str(work / "manifest.json"))
    entry = manifest["tensors"][name]
    packed_path = work / entry["route_map"]
    packed = np.load(packed_path)
    with open(packed_path, "wb") as fh:
        np.save(fh, packed[::-1].copy())  # reverse the BYTES, not the ids

    report = verify_against_source(str(work), str(st_path), verbose=False)

    assert not report["ok"]
    assert name in report["failed_tensors"]
    assert "absent from the routing table" in report["per_tensor"][name]["error"]
    # the other tensors were still checked
    assert report["tensors_checked"] == 7
    assert sum(1 for r in report["per_tensor"].values() if r["ok"]) == 6


def test_reports_a_missing_checkpoint_instead_of_passing_vacuously(compiled_model, tmp_path):
    comp_dir, _st_path = compiled_model
    report = verify_against_source(str(comp_dir), str(tmp_path / "nope.safetensors"), verbose=False)
    assert not report["ok"]
    assert report["error"] == "source checkpoint not found"


def test_resolve_source_model_falls_back_to_local_model_data(tmp_path):
    """The manifest records an absolute path from the compiling machine, which
    is routinely wrong elsewhere (the real Gemma3 1B artifact records a macOS
    /Volumes/... path). Resolution must fall back to model_data/<name> beside
    the compiled directory rather than silently skipping the check."""
    root = tmp_path / "repo"
    (root / "model_data").mkdir(parents=True)
    (root / "compiled").mkdir()
    local = root / "model_data" / "model.safetensors"
    local.write_bytes(b"x" * 32)

    manifest = {"source_model": "/Volumes/SSD/elsewhere/model_data/model.safetensors"}

    assert resolve_source_model(manifest, root / "compiled") == local
    assert resolve_source_model({"source_model": None}, root / "compiled") is None
    assert resolve_source_model(manifest, root / "compiled", str(local)) == local
    assert resolve_source_model(manifest, root / "compiled", str(tmp_path / "missing")) is None


def test_works_on_a_legacy_encoded_directory_too(compiled_model, tmp_path):
    """Encoding-agnostic by construction: the same checker must accept a
    legacy artifact and the compact one migrated from it, with identical
    weight counts and zero mismatches either way."""
    import shutil

    comp_dir, st_path = compiled_model
    compact = verify_against_source(str(comp_dir), str(st_path), verbose=False)

    # Rebuild a legacy-format copy by un-compacting: routes keyed by raw BF16
    # pattern, route_ids as a plain uint16 array.
    from railnet.artifacts.route_packing import load_route_ids

    work = tmp_path / "legacy"
    shutil.copytree(comp_dir, work)
    _ok, manifest = verify_checksum(str(work / "manifest.json"))
    for name, entry in manifest["tensors"].items():
        if entry.get("status") != "PASS":
            continue
        route_ids = load_route_ids(work, entry)
        art = work / entry["artifact"]
        data = json.loads(art.read_text())
        rails = np.array(data["rails"], dtype=np.uint16)
        from railnet.dtypes.bf16 import bf16_array_to_float32, float32_to_bf16_bits
        from railnet.verification.exact import reconstruct_value

        rails_f64 = bf16_array_to_float32(rails).astype(np.float64)
        raw_of_compact = {
            int(k): float32_to_bf16_bits(reconstruct_value(tuple(map(tuple, v)), rails_f64))
            for k, v in data["routes"].items()
        }
        data["routes"] = {str(raw_of_compact[int(k)]): v for k, v in data["routes"].items()}
        data["metadata"] = {
            k: v for k, v in data.get("metadata", {}).items() if k != "route_encoding"
        }
        if not data["metadata"]:
            data.pop("metadata")
        data.pop("checksum_sha256")
        data["checksum_sha256"] = checksum_manifest(data)
        art.write_text(json.dumps(data, indent=2), encoding="utf-8")

        raw_ids = np.vectorize(raw_of_compact.get)(route_ids).astype(np.uint16)
        np.save(work / entry["route_map"], raw_ids.reshape(tuple(entry["shape"])))
        entry["route_bit_width"] = None
        entry["sha256"] = data["checksum_sha256"]
    manifest.pop("checksum_sha256", None)
    manifest["checksum_sha256"] = checksum_manifest(manifest)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    legacy = verify_against_source(str(work), str(st_path), verbose=False)

    assert legacy["ok"], legacy.get("failed_tensors")
    assert legacy["bf16_bit_mismatches"] == 0
    assert legacy["weights_checked"] == compact["weights_checked"]
    assert {r["route_encoding"] for r in legacy["per_tensor"].values()} == {"legacy"}

    # ...and migrating that legacy copy back reproduces a clean compact result.
    migrate_compiled_dir(str(work), check_source=False, verbose=False)
    remigrated = verify_against_source(str(work), str(st_path), verbose=False)
    assert remigrated["ok"]
    assert remigrated["weights_checked"] == compact["weights_checked"]
