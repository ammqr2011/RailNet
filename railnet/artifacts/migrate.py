"""In-place migration of a legacy compiled artifact directory to compact route indexing.

Why this exists
---------------
`compile_model()` emits compact, bit-packed route indices as of the
compact-route-indexing change (see `railnet/artifacts/route_packing.py` and
`docs/research/ENGINEERING_RESEARCH_2026-09-15.md`). Artifact directories
compiled before that change store the legacy encoding: one raw 16-bit BF16
bit pattern per weight, with the routing table keyed by that same pattern.

Recompiling a real 1B checkpoint from scratch to pick up the new encoding is a
multi-hour-per-tensor operation (measured: 31m16s for a single (256, 1152)
tensor), because the expensive part is the rail-basis search -- and that search
output is exactly what the compact encoding does *not* touch. Compaction is a
pure relabeling of an already-solved routing table:

    legacy:  route_ids[w] = raw_bf16_bits ;  routes[raw_bf16_bits] -> terms
    compact: route_ids[w] = k             ;  routes[k]             -> terms
             where remap_table[k] == raw_bf16_bits

Every weight still reconstructs through the identical `(rail, sign)` term list,
so the migration is lossless by construction -- and this module *proves* that
per tensor rather than asserting it, in two independent ways:

1. `internal`   -- reconstruct every weight's float64 value from the legacy
                   table and from the compact table and require the two arrays
                   to be bit-identical (compared as raw uint64, so -0.0 and NaN
                   cannot slip through a `==`).
2. `source`     -- (optional, needs the source safetensors) re-derive every
                   weight from the compact artifact and require it to round to
                   exactly the BF16 bit pattern in the original checkpoint.
                   This is the project's definition of "exact"
                   (`railnet/rails/_compile.py: _exact_bf16_equal`,
                   `docs/EXACTNESS.md`) re-checked end to end against real
                   weights, not a self-consistency check.

Unused routes
-------------
A legacy routing table can contain entries for values the tensor does not
actually use (the basis search emits a route for every rail's own value and its
negation, whether or not the tensor contains it). Those entries are dropped:
they are unreachable through `route_ids` by definition, so dropping them cannot
change any reconstructed weight. The count is reported per tensor as
`dropped_unused_routes` so the shrink is auditable rather than silent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from railnet.artifacts.manifest import checksum_manifest, verify_checksum
from railnet.artifacts.route_packing import (
    bits_for,
    compact_remap,
    pack_route_ids,
    unpack_route_ids,
)
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits

__all__ = ["is_compact_artifact", "migrate_compiled_dir", "migrate_tensor_artifact"]


def is_compact_artifact(data: dict) -> bool:
    """True iff this artifact JSON already declares the compact route encoding."""
    return data.get("metadata", {}).get("route_encoding") == "compact"


def _rail_values(data: dict) -> np.ndarray:
    """The artifact's rail basis as float64 -- the same conversion the runtime
    kernel uses (`railnet/kernel.py: CompiledTensor`)."""
    return bf16_array_to_float32(np.array(data["rails"], dtype=np.uint16)).astype(np.float64)


def _route_value_table(routes: dict, rails_f64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct the float64 value each route encodes.

    Returns (keys, values) as parallel arrays sorted by key, where
    ``values[i] == sum(sign * rail_value)`` over the terms of ``routes[keys[i]]``.
    """
    by_int = {int(k): v for k, v in routes.items()}
    keys = np.array(sorted(by_int), dtype=np.int64)
    values = np.zeros(keys.size, dtype=np.float64)
    for i, key in enumerate(keys):
        # First term initializes the accumulator -- same convention (and same
        # signed-zero reason) as railnet/rails/_compile.py: _route_value.
        terms = [float(sign) * float(rails_f64[int(rid)]) for rid, sign in by_int[int(key)]]
        total = terms[0] if terms else 0.0
        for term in terms[1:]:
            total += term
        values[i] = total
    return keys, values


def _values_per_weight(keys: np.ndarray, values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Map a per-weight id array through a (sparse) key->value table."""
    flat = ids.reshape(-1)
    pos = np.searchsorted(keys, flat)
    # searchsorted returns keys.size for ids past the last key; clip before the
    # lookup so the membership check below is what reports the error, not an
    # IndexError from the probe itself.
    if not np.array_equal(keys[np.clip(pos, 0, keys.size - 1)], flat):
        missing = np.setdiff1d(np.unique(flat), keys)
        raise ValueError(f"route_ids reference {missing.size} id(s) absent from the routing table")
    return values[pos]


def _bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact float64 equality compared as raw bits, so -0.0 != 0.0 and NaN == NaN."""
    return bool(
        np.array_equal(
            np.ascontiguousarray(a, dtype=np.float64).view(np.uint64),
            np.ascontiguousarray(b, dtype=np.float64).view(np.uint64),
        )
    )


def migrate_tensor_artifact(
    art_path: Path,
    map_path: Path,
    shape: tuple[int, ...],
    *,
    source_bits: np.ndarray | None = None,
    dry_run: bool = False,
) -> dict:
    """Migrate one legacy tensor artifact (JSON + .routeids.npy) to compact encoding.

    `source_bits`, when given, is the tensor's raw BF16 bit pattern read back
    from the original checkpoint; it enables the independent `source` check.

    Returns a per-tensor report. Raises on any verification failure -- a partial
    or unproven migration is worse than none, so this never degrades to a warning.
    """
    ok, data = verify_checksum(str(art_path))
    if not ok:
        raise ValueError(f"{art_path}: artifact checksum mismatch, refusing to migrate")
    if is_compact_artifact(data):
        return {"status": "ALREADY_COMPACT", "route_bit_width": bits_for(len(data["routes"]))}
    if data.get("dtype", "bf16") != "bf16":
        return {"status": "SKIPPED_NON_BF16", "dtype": data.get("dtype")}

    shape = tuple(int(d) for d in shape)
    n = int(np.prod(shape))

    legacy_ids = np.load(map_path)
    if tuple(legacy_ids.shape) != shape:
        raise ValueError(
            f"{map_path}: legacy route map shape {tuple(legacy_ids.shape)} "
            f"!= manifest shape {shape}"
        )
    legacy_ids = legacy_ids.astype(np.int64)

    rails_f64 = _rail_values(data)
    legacy_keys, legacy_values = _route_value_table(data["routes"], rails_f64)
    w_legacy = _values_per_weight(legacy_keys, legacy_values, legacy_ids)

    compact_ids, remap_table = compact_remap(legacy_ids.reshape(-1))
    compact_routes = {
        str(i): data["routes"][str(int(raw))] for i, raw in enumerate(remap_table)
    }
    compact_keys, compact_values = _route_value_table(compact_routes, rails_f64)
    w_compact = _values_per_weight(compact_keys, compact_values, compact_ids)

    # --- check 1: internal, every weight reconstructs to the identical float64
    if not _bitwise_equal(w_legacy, w_compact):
        bad = int(np.count_nonzero(w_legacy != w_compact))
        raise ValueError(f"{art_path}: compaction changed {bad}/{n} reconstructed weights")

    # --- check 2: bit-pack round trip recovers the exact index array
    packed_bytes, bit_width, packed_count = pack_route_ids(compact_ids)
    if packed_count != n:
        raise ValueError(f"{art_path}: packed {packed_count} ids for a {n}-weight tensor")
    if not np.array_equal(unpack_route_ids(packed_bytes, bit_width, n), compact_ids):
        raise ValueError(f"{art_path}: bit-pack round trip did not recover the index array")

    # --- check 3: source, every weight still rounds to the checkpoint's BF16 bits
    source_check = None
    if source_bits is not None:
        target = np.asarray(source_bits, dtype=np.uint16).reshape(-1)
        if target.size != n:
            raise ValueError(f"{art_path}: source tensor has {target.size} weights, expected {n}")
        got = fp32_array_to_bf16_bits(w_compact.astype(np.float32))
        mismatches = int(np.count_nonzero(got != target))
        source_check = {"weights": n, "bf16_bit_mismatches": mismatches}
        if mismatches:
            raise ValueError(
                f"{art_path}: {mismatches}/{n} weights do not reconstruct to the source BF16 bits"
            )

    legacy_bytes = int(legacy_ids.size) * 2
    report = {
        "status": "MIGRATED",
        "weights": n,
        "routes_legacy": len(data["routes"]),
        "routes_compact": len(compact_routes),
        "dropped_unused_routes": len(data["routes"]) - len(compact_routes),
        "route_bit_width": bit_width,
        "route_map_bytes_legacy": legacy_bytes,
        "route_map_bytes_compact": len(packed_bytes),
        "internal_bit_identical": True,
        "source_check": source_check,
    }
    if dry_run:
        report["status"] = "DRY_RUN"
        return report

    data["routes"] = compact_routes
    metadata = dict(data.get("metadata") or {})
    metadata["route_encoding"] = "compact"
    metadata["migrated_from"] = "legacy_bf16_bit_pattern"
    data["metadata"] = metadata
    data.pop("checksum_sha256", None)
    data["checksum_sha256"] = checksum_manifest(data)

    tmp_map = map_path.with_name(map_path.name + ".tmp")
    # np.save() appends ".npy" to a path that lacks it, which would silently
    # write beside the temp name instead of to it -- hand it an open file object
    # so the name on disk is exactly the one we replace from.
    with open(tmp_map, "wb") as fh:
        np.save(fh, np.frombuffer(packed_bytes, dtype=np.uint8))
    tmp_art = art_path.with_suffix(".json.tmp")
    tmp_art.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Replace the JSON last: until it declares "compact", a reader treats the
    # pair as legacy, so an interrupt between the two leaves a detectably
    # inconsistent artifact rather than a silently misread one.
    tmp_map.replace(map_path)
    tmp_art.replace(art_path)

    report["sha256"] = data["checksum_sha256"]
    return report


def migrate_compiled_dir(
    compiled_dir: str,
    *,
    source_model: str | None = None,
    check_source: bool = True,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict:
    """Migrate every legacy BF16 tensor in a compile_model() output directory.

    `check_source=True` additionally re-verifies each migrated tensor against
    the original checkpoint (skipped, with a printed note, when it cannot be
    found on this machine -- the manifest records an absolute path from the
    compiling machine, so `source_model` is often needed to point at it here).
    """
    from railnet.verification.source import resolve_source_model

    out = Path(compiled_dir)
    man_path = out / "manifest.json"
    ok_manifest, manifest = verify_checksum(str(man_path))
    if not ok_manifest:
        return {"ok": False, "error": f"manifest checksum mismatch or unreadable: {man_path}"}

    src = resolve_source_model(manifest, out, source_model) if check_source else None
    source_available = src is not None
    if check_source and not source_available and verbose:
        print(
            f"source checkpoint not found (manifest records {manifest.get('source_model')!r}) — "
            "skipping source re-verification; pass --source to enable it",
            flush=True,
        )

    entries = [(n, e) for n, e in manifest.get("tensors", {}).items() if e.get("status") == "PASS"]
    per_tensor: dict[str, dict] = {}
    migrated = already = skipped = 0
    legacy_bytes = compact_bytes = 0
    source_weights_checked = 0

    for i, (name, entry) in enumerate(entries):
        art_path = out / entry["artifact"]
        map_path = out / entry["route_map"]
        shape = tuple(entry["shape"])

        source_bits = None
        if source_available and entry.get("dtype", "bf16") == "bf16":
            from railnet.safetensors_reader import read_tensor_raw

            source_bits, src_shape = read_tensor_raw(name, model_file=src)
            if tuple(src_shape) != shape:
                raise ValueError(f"{name}: checkpoint shape {tuple(src_shape)} != manifest {shape}")

        rep = migrate_tensor_artifact(
            art_path, map_path, shape, source_bits=source_bits, dry_run=dry_run
        )
        per_tensor[name] = rep

        if rep["status"] in ("MIGRATED", "DRY_RUN"):
            migrated += 1
            legacy_bytes += rep["route_map_bytes_legacy"]
            compact_bytes += rep["route_map_bytes_compact"]
            if rep.get("source_check"):
                source_weights_checked += rep["source_check"]["weights"]
            if not dry_run:
                entry["route_bit_width"] = rep["route_bit_width"]
                entry["sha256"] = rep["sha256"]
        elif rep["status"] == "ALREADY_COMPACT":
            already += 1
        else:
            skipped += 1

        if verbose and (i + 1) % 10 == 0:
            print(f"  [{i + 1}/{len(entries)}] {name} — {rep['status']}", flush=True)

    if migrated and not dry_run:
        manifest.pop("checksum_sha256", None)
        manifest["route_encoding"] = "compact"
        manifest["checksum_sha256"] = checksum_manifest(manifest)
        tmp = man_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(man_path)

    return {
        "ok": True,
        "compiled_dir": str(out),
        "dry_run": dry_run,
        "tensors_total": len(entries),
        "migrated": migrated,
        "already_compact": already,
        "skipped": skipped,
        "route_map_bytes_legacy": legacy_bytes,
        "route_map_bytes_compact": compact_bytes,
        "route_map_ratio": (compact_bytes / legacy_bytes) if legacy_bytes else None,
        "source_verified": source_available,
        "source_weights_checked": source_weights_checked,
        "per_tensor": per_tensor,
    }
