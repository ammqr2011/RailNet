"""Tests for legacy -> compact route-index migration (railnet/artifacts/migrate.py).

The migration's whole value depends on it being lossless, so these tests do not
stop at "it ran and the manifest changed": they build a genuinely legacy-format
artifact directory, migrate it, and check that the runtime produces EXACTLY the
same linear output through the migrated artifact as through the legacy one --
and that a corrupted migration is refused rather than written.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from railnet.artifacts.manifest import checksum_manifest, verify_checksum
from railnet.artifacts.migrate import migrate_compiled_dir, migrate_tensor_artifact
from railnet.artifacts.route_packing import load_route_ids
from railnet.compiler.compiler import RailNetCompiler
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits
from railnet.kernel import CompiledTensor, rail_linear

SHAPE = (12, 16)


@pytest.fixture(scope="module")
def compiled_once():
    """Compile the fixture tensor exactly once for the whole module.

    The rail-basis search is the expensive part and is identical for every
    test here, so each test writes a fresh directory from this cached result
    instead of recompiling.
    """
    rng = np.random.default_rng(5)
    dense = (np.round(rng.standard_normal(SHAPE) * 40.0) / 512.0).astype(np.float32)
    bits_raw = fp32_array_to_bf16_bits(dense).reshape(-1)
    tensor = RailNetCompiler().compile_tensor(
        bits_raw,
        dtype="bf16",
        rails=96,
        max_terms=4,
        name="model.layers.0.self_attn.q_proj.weight",
        shape=SHAPE,
    )
    data = tensor.to_dict()
    data["shape"] = list(SHAPE)
    data["checksum_sha256"] = checksum_manifest(data)
    return dense, bits_raw, data, tensor.route_ids.astype(np.uint16).reshape(SHAPE)


def _legacy_dir(tmp_path, compiled_once, *, shape=SHAPE):
    """Write a compiled directory in the pre-compaction on-disk format.

    compile_model() can no longer emit this, so it is constructed the way the
    old compiler did: routes keyed by raw BF16 bit pattern, route_ids stored as
    a 2D uint16 array of those same patterns.
    """
    dense, bits_raw, data, route_ids = compiled_once
    data = json.loads(json.dumps(data))  # per-test copy; tests mutate it on disk

    out = tmp_path / "compiled"
    art_path = out / "layers" / "layer_00" / "q_proj.json"
    map_path = out / "layers" / "layer_00" / "q_proj.routeids.npy"
    art_path.parent.mkdir(parents=True, exist_ok=True)

    art_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    np.save(map_path, route_ids)

    manifest = {
        "model": "gemma3_text",
        "dtype": "bf16",
        "source_model": str(tmp_path / "missing.safetensors"),
        "tensors": {
            "model.layers.0.self_attn.q_proj.weight": {
                "status": "PASS",
                "layer": 0,
                "role": "q_proj",
                "dtype": "bf16",
                "shape": list(shape),
                "rails": 96,
                "artifact": "layers/layer_00/q_proj.json",
                "route_map": "layers/layer_00/q_proj.routeids.npy",
                "sha256": data["checksum_sha256"],
            }
        },
        "pass_count": 1,
        "fail_count": 0,
        "verdict": "PASS",
    }
    manifest["checksum_sha256"] = checksum_manifest(manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out, dense, bits_raw


def _rail_output(compiled_dir, x):
    """Run the tensor through the real runtime load path and kernel."""
    _ok, manifest = verify_checksum(str(compiled_dir / "manifest.json"))
    entry = next(iter(manifest["tensors"].values()))
    route_ids = load_route_ids(compiled_dir, entry)
    ct = CompiledTensor(str(compiled_dir / entry["artifact"]), route_ids, tuple(entry["shape"]))
    return rail_linear(x, ct)


def test_migration_output_is_bit_identical_to_legacy(tmp_path, compiled_once):
    """The decisive test: identical float64 kernel output before and after."""
    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    x = np.random.default_rng(11).standard_normal(SHAPE[1]).astype(np.float64)

    y_legacy = _rail_output(out, x)
    report = migrate_compiled_dir(str(out), check_source=False, verbose=False)
    y_compact = _rail_output(out, x)

    assert report["ok"] and report["migrated"] == 1
    np.testing.assert_array_equal(y_legacy, y_compact)


def test_migration_reports_a_real_storage_reduction(tmp_path, compiled_once):
    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    report = migrate_compiled_dir(str(out), check_source=False, verbose=False)
    assert report["route_map_bytes_compact"] < report["route_map_bytes_legacy"]
    assert 0 < report["route_map_ratio"] < 1.0


def test_dry_run_changes_nothing_on_disk(tmp_path, compiled_once):
    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    art = out / "layers" / "layer_00" / "q_proj.json"
    before_json = art.read_bytes()
    before_map = (out / "layers" / "layer_00" / "q_proj.routeids.npy").read_bytes()

    report = migrate_compiled_dir(str(out), check_source=False, dry_run=True, verbose=False)

    assert report["migrated"] == 1
    assert report["per_tensor"]["model.layers.0.self_attn.q_proj.weight"]["status"] == "DRY_RUN"
    assert art.read_bytes() == before_json
    assert (out / "layers" / "layer_00" / "q_proj.routeids.npy").read_bytes() == before_map


def test_migration_is_idempotent(tmp_path, compiled_once):
    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    migrate_compiled_dir(str(out), check_source=False, verbose=False)
    after_first = (out / "layers" / "layer_00" / "q_proj.json").read_bytes()

    second = migrate_compiled_dir(str(out), check_source=False, verbose=False)

    assert second["migrated"] == 0
    assert second["already_compact"] == 1
    assert (out / "layers" / "layer_00" / "q_proj.json").read_bytes() == after_first


def test_migrated_manifest_and_artifact_checksums_are_rewritten(tmp_path, compiled_once):
    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    migrate_compiled_dir(str(out), check_source=False, verbose=False)

    ok_man, manifest = verify_checksum(str(out / "manifest.json"))
    assert ok_man, "manifest checksum must be valid after migration"
    entry = next(iter(manifest["tensors"].values()))
    assert entry["route_bit_width"] is not None

    ok_art, data = verify_checksum(str(out / entry["artifact"]))
    assert ok_art, "artifact checksum must be valid after migration"
    assert data["metadata"]["route_encoding"] == "compact"
    assert entry["sha256"] == data["checksum_sha256"]
    keys = sorted(int(k) for k in data["routes"])
    assert keys == list(range(len(keys))), "compact route keys must be contiguous 0..K-1"


def test_verify_compiled_accepts_the_migrated_directory(tmp_path, compiled_once):
    from railnet.compiler.model import verify_compiled

    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    migrate_compiled_dir(str(out), check_source=False, verbose=False)
    result = verify_compiled(str(out))
    assert result["ok"], result["problems"]


def test_source_check_catches_a_tampered_rail_basis(tmp_path, compiled_once):
    """If the artifact's rails no longer reconstruct the checkpoint's weights,
    the source check must refuse the migration instead of writing it."""
    out, dense, bits_raw = _legacy_dir(tmp_path, compiled_once)
    art = out / "layers" / "layer_00" / "q_proj.json"
    before = art.read_bytes()

    data = json.loads(art.read_text())
    # Perturb a rail the routes actually reference -- the basis can contain
    # rails this tensor never uses, and corrupting one of those would (rightly)
    # change nothing. Flipping an exponent bit guarantees a different value.
    from collections import Counter

    usage = Counter(int(rid) for terms in data["routes"].values() for rid, _s in terms)
    busiest = usage.most_common(1)[0][0]
    data["rails"][busiest] = int(data["rails"][busiest]) ^ 0x0080
    data.pop("checksum_sha256")
    data["checksum_sha256"] = checksum_manifest(data)
    art.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="do not reconstruct to the source BF16 bits"):
        migrate_tensor_artifact(
            art,
            out / "layers" / "layer_00" / "q_proj.routeids.npy",
            SHAPE,
            source_bits=bits_raw,
        )
    assert art.read_bytes() != before  # only the deliberate tamper above
    assert json.loads(art.read_text()).get("metadata", {}).get("route_encoding") != "compact"


def test_source_check_passes_on_a_clean_artifact(tmp_path, compiled_once):
    out, _dense, bits_raw = _legacy_dir(tmp_path, compiled_once)
    report = migrate_tensor_artifact(
        out / "layers" / "layer_00" / "q_proj.json",
        out / "layers" / "layer_00" / "q_proj.routeids.npy",
        SHAPE,
        source_bits=bits_raw,
    )
    assert report["source_check"]["bf16_bit_mismatches"] == 0
    assert report["source_check"]["weights"] == SHAPE[0] * SHAPE[1]


def test_migration_refuses_an_artifact_with_a_bad_checksum(tmp_path, compiled_once):
    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    art = out / "layers" / "layer_00" / "q_proj.json"
    data = json.loads(art.read_text())
    data["checksum_sha256"] = "0" * 64
    art.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="checksum mismatch"):
        migrate_tensor_artifact(
            art, out / "layers" / "layer_00" / "q_proj.routeids.npy", SHAPE
        )


def test_unused_routes_are_dropped_and_counted(tmp_path, compiled_once):
    """Routes unreachable through route_ids are removed; the count is reported
    rather than silently absorbed into the storage win."""
    out, _dense, _bits = _legacy_dir(tmp_path, compiled_once)
    art = out / "layers" / "layer_00" / "q_proj.json"
    data = json.loads(art.read_text())
    legacy_route_count = len(data["routes"])

    report = migrate_tensor_artifact(
        art, out / "layers" / "layer_00" / "q_proj.routeids.npy", SHAPE, dry_run=True
    )
    used = np.unique(np.load(out / "layers" / "layer_00" / "q_proj.routeids.npy")).size
    assert report["routes_compact"] == used
    assert report["dropped_unused_routes"] == legacy_route_count - used


def test_weights_reconstruct_to_the_source_bf16_bits_after_migration(tmp_path, compiled_once):
    """End-to-end restatement of the exactness claim against the migrated
    artifact: decode every weight from rails+routes and require the exact
    BF16 bit pattern of the original tensor."""
    out, dense, bits_raw = _legacy_dir(tmp_path, compiled_once)
    migrate_compiled_dir(str(out), check_source=False, verbose=False)

    _ok, manifest = verify_checksum(str(out / "manifest.json"))
    entry = next(iter(manifest["tensors"].values()))
    route_ids = load_route_ids(out, entry)
    ct = CompiledTensor(str(out / entry["artifact"]), route_ids, tuple(entry["shape"]))

    g = ct.route_ids.reshape(-1)
    recon = np.zeros(g.size, dtype=np.float64)
    for t in range(ct.max_terms):
        act = ct.term_active[g, t]
        contrib = ct.term_sign[g[act], t] * ct.rails_f64[ct.term_rail[g[act], t]]
        # The first term initializes rather than adds, so a route encoding -0.0
        # keeps its sign (IEEE-754: 0.0 + -0.0 == +0.0). Same convention as
        # railnet/rails/_compile.py: _route_value.
        if t == 0:
            recon[act] = contrib
        else:
            recon[act] += contrib

    got = fp32_array_to_bf16_bits(recon.astype(np.float32))
    assert np.array_equal(got, bits_raw)
    np.testing.assert_array_equal(
        bf16_array_to_float32(got).reshape(SHAPE).astype(np.float64),
        bf16_array_to_float32(fp32_array_to_bf16_bits(dense)).astype(np.float64),
    )


def test_signed_zero_weights_survive_reconstruction():
    """Regression: a -0.0 weight must reconstruct to BF16 0x8000, not 0x0000.

    A route encoding -0.0 is a single +1 term on a rail whose value is -0.0.
    Reconstructing it by adding terms into a 0.0 seed silently flips the sign
    (IEEE-754: `0.0 + -0.0 == +0.0`), which made the route test as if it
    encoded +0.0. The real Gemma3 1B checkpoint happens to contain no signed
    zeros at all (0 of 697,761,792 weights), so this never affected the
    headline exactness result -- but the predicate has to be correct on its
    own terms, not correct by luck of the checkpoint.
    """
    from railnet.rails._compile import _exact_bf16_equal, _route_value

    rails = np.array([0x8000, 0x3F80], dtype=np.uint16)  # -0.0, +1.0

    assert _route_value(((0, 1),), rails) == 0.0  # value compares equal ...
    assert np.signbit(_route_value(((0, 1),), rails)), "sign of -0.0 must survive"
    assert _exact_bf16_equal(0x8000, _route_value(((0, 1),), rails))
    assert _exact_bf16_equal(0x0000, _route_value(((0, -1),), rails))
    assert not _exact_bf16_equal(0x0000, _route_value(((0, 1),), rails))

    # Ordinary routes are unaffected: 0.0 + x == x for every non-zero x.
    assert _route_value(((1, 1),), rails) == 1.0
    assert _route_value(((1, 1), (0, 1)), rails) == 1.0
    assert _route_value((), rails) == 0.0
