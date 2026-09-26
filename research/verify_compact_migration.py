"""Verify a compact-encoded artifact directory end to end, and record the result.

    python research/verify_compact_migration.py --compiled compiled \
        --source model_data/model.safetensors

Three independent checks, from cheapest to strongest:

  1. `verify_compiled`      -- structural: manifest + per-artifact checksums,
                               route maps present and sized correctly for the
                               encoding each artifact declares, no route
                               referencing a rail id outside its table.
  2. `verify_against_source`-- Tier 1 weight exactness on the real checkpoint:
                               decode EVERY weight from rails+routes+route_ids
                               as stored on disk and require the exact BF16 bit
                               pattern from the source safetensors.
  3. storage accounting     -- what the compact route index actually costs
                               versus the dense BF16 tensor it replaces, and
                               versus the legacy raw-bit-pattern encoding.

Writes results/compact_migration_verification.json.

This is deliberately NOT a forward pass: it isolates "is the stored artifact a
faithful encoding of the checkpoint" from "does the runtime graph compute the
same logits as a dense reference", which `research/reproduce_gemma.py` covers.
A regression in either one should be diagnosable without the other.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from railnet.artifacts.manifest import verify_checksum
from railnet.compiler.model import verify_compiled
from railnet.verification.source import resolve_source_model, verify_against_source

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiled", default=str(ROOT / "compiled"))
    ap.add_argument("--source", default=None, help="source .safetensors (auto-resolved if omitted)")
    ap.add_argument("--out", default=str(ROOT / "results/compact_migration_verification.json"))
    args = ap.parse_args()

    compiled_dir = Path(args.compiled)
    ok_man, manifest = verify_checksum(str(compiled_dir / "manifest.json"))
    if not ok_man:
        raise SystemExit(f"manifest checksum mismatch or unreadable: {compiled_dir}")

    src = resolve_source_model(manifest, compiled_dir, args.source)
    if src is None:
        raise SystemExit(
            f"source checkpoint not found (manifest records {manifest.get('source_model')!r}); "
            "pass --source"
        )

    report: dict = {
        "compiled_dir": str(compiled_dir),
        "source_model": str(src),
        "manifest_verdict": manifest.get("verdict"),
        "manifest_route_encoding": manifest.get("route_encoding"),
    }

    print("[1/3] structural verification ...", flush=True)
    t0 = time.time()
    report["verify_compiled"] = verify_compiled(str(compiled_dir))
    report["verify_compiled"]["elapsed_sec"] = round(time.time() - t0, 2)
    print(
        f"      ok={report['verify_compiled']['ok']} ({report['verify_compiled']['elapsed_sec']}s)",
        flush=True,
    )

    print("[2/3] weight exactness vs the source checkpoint ...", flush=True)
    t0 = time.time()
    src_report = verify_against_source(str(compiled_dir), str(src))
    per_tensor = src_report.pop("per_tensor", {})
    src_report["elapsed_sec"] = round(time.time() - t0, 2)
    report["verify_against_source"] = src_report
    print(
        f"      ok={src_report['ok']}  weights={src_report.get('weights_checked', 0):,}  "
        f"mismatches={src_report.get('bf16_bit_mismatches')}  "
        f"({src_report['elapsed_sec']}s)",
        flush=True,
    )

    print("[3/3] storage accounting ...", flush=True)
    dense_bytes = route_bytes = legacy_bytes = json_bytes = 0
    routes_binary_bytes = 0
    weights = tensors = 0
    widths: dict[int, int] = {}
    for name, entry in manifest.get("tensors", {}).items():
        if entry.get("status") != "PASS" or entry.get("dtype", "bf16") != "bf16":
            continue
        tensors += 1
        n = 1
        for d in entry["shape"]:
            n *= int(d)
        weights += n
        dense_bytes += n * 2  # the BF16 tensor this replaces
        legacy_bytes += n * 2  # the pre-compaction encoding: one uint16 per weight
        bw = entry.get("route_bit_width")
        if bw is None:
            route_bytes += n * 2
        else:
            route_bytes += (n * bw + 7) // 8
            widths[int(bw)] = widths.get(int(bw), 0) + 1

        art = compiled_dir / entry["artifact"]
        if art.exists():
            json_bytes += art.stat().st_size
        ok_art, art_data = verify_checksum(str(art))
        if ok_art:
            # What the routing table would cost in a packed binary artifact:
            # one byte per term (7-bit rail id + sign), plus 2 bytes per rail.
            terms = sum(len(v) for v in art_data["routes"].values())
            routes_binary_bytes += terms + len(art_data["rails"]) * 2

    total_bytes = route_bytes + json_bytes
    report["storage"] = {
        "tensors": tensors,
        "weights": weights,
        "dense_bf16_bytes": dense_bytes,
        "legacy_route_map_bytes": legacy_bytes,
        "route_map_bytes": route_bytes,
        "routing_table_json_bytes": json_bytes,
        "routing_table_binary_bytes_estimate": routes_binary_bytes,
        "railnet_bytes_total": total_bytes,
        "ratio_route_map_only_vs_dense": (
            round(route_bytes / dense_bytes, 4) if dense_bytes else None
        ),
        "ratio_vs_dense": round(total_bytes / dense_bytes, 4) if dense_bytes else None,
        "ratio_vs_dense_binary_routing_table": (
            round((route_bytes + routes_binary_bytes) / dense_bytes, 4) if dense_bytes else None
        ),
        "route_bit_width_histogram": dict(sorted(widths.items())),
        "note": "Three ratios, because the honest number depends on what you count. "
        "ratio_route_map_only_vs_dense is the per-weight index cost alone -- the figure the "
        "compact-indexing work was measured against. ratio_vs_dense is the compiled directory "
        "AS IT EXISTS ON DISK, including each tensor's rails+routes as indent=2 JSON; that "
        "JSON is a debuggable development format, not a shipping one. "
        "ratio_vs_dense_binary_routing_table estimates the same artifact with the routing "
        "table packed binary (1 byte/term + 2 bytes/rail), which is what an .rnmodel or a "
        "hardware route-table load would actually carry.",
    }
    s = report["storage"]
    print(
        f"      {weights:,} weights | route map alone {s['ratio_route_map_only_vs_dense']}x dense"
        f" | on-disk incl. JSON routing table {s['ratio_vs_dense']}x"
        f" | with binary routing table {s['ratio_vs_dense_binary_routing_table']}x",
        flush=True,
    )

    report["ok"] = bool(report["verify_compiled"]["ok"] and src_report["ok"])
    report["per_tensor"] = per_tensor

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nverdict: {'PASS' if report['ok'] else 'FAIL'}  ->  {out}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
