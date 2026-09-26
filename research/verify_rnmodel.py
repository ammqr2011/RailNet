"""Verify a packed .rnmodel against the compiled directory and the checkpoint.

    python research/verify_rnmodel.py --rnmodel compiled.rnmodel --compiled compiled \
        --source model_data/model.safetensors

Three checks, cheapest first:

  1. container   -- header SHA-256 and every section's SHA-256.
  2. equivalence -- for every compiled tensor, the CompiledTensor the runtime
                    builds from the file equals the one it builds from the
                    compiled directory: term tables, route ids, rail values,
                    scale, shape. Tensor by tensor, so a full 1B model never
                    has to be resident twice.
  3. source      -- every weight decoded from the file's term tables rounds to
                    the checkpoint's exact BF16 bits (railnet verify-source).

(2) is what lets the file inherit the compiled directory's forward-pass
results (0 / 262,144 logit bits vs the dense reference): the runtime sees
identical inputs.

Writes results/rnmodel_verification.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from railnet.artifacts.manifest import verify_checksum
from railnet.artifacts.rnmodel import RnModelFile
from railnet.artifacts.route_packing import load_route_ids
from railnet.kernel import CompiledTensor
from railnet.verification.source import verify_rnmodel_against_source

ROOT = Path(__file__).resolve().parent.parent


def _same(a: CompiledTensor, f: CompiledTensor) -> list[str]:
    """Differences between the directory-built and file-built tensor (empty = equal).

    The directory path sizes term tables by route count for compact artifacts,
    the file path by max key + 1 -- identical for compact keys 0..K-1, and a
    prefix otherwise; unused rows are inactive either way.
    """
    diffs = []
    k = f.term_active.shape[0]
    if a.term_active.shape[0] < k or a.term_active[k:].any():
        diffs.append("term table rows")
    for attr in ("term_active", "term_rail", "term_sign"):
        if not np.array_equal(getattr(f, attr), getattr(a, attr)[:k]):
            diffs.append(attr)
    if not np.array_equal(f.route_ids, a.route_ids):
        diffs.append("route_ids")
    if not np.array_equal(f.rails_f64.view(np.uint64), a.rails_f64.view(np.uint64)):
        diffs.append("rails")
    if (f.scale, f.shape, f.max_terms, f.rail_count) != (
        a.scale,
        a.shape,
        a.max_terms,
        a.rail_count,
    ):
        diffs.append("scale/shape/max_terms/rail_count")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rnmodel", default=str(ROOT / "compiled.rnmodel"))
    ap.add_argument("--compiled", default=str(ROOT / "compiled"))
    ap.add_argument("--source", default=str(ROOT / "model_data/model.safetensors"))
    ap.add_argument("--out", default=str(ROOT / "results/rnmodel_verification.json"))
    args = ap.parse_args()

    report: dict = {"rnmodel": args.rnmodel, "compiled": args.compiled, "source": args.source}
    path = Path(args.rnmodel)

    print("[1/3] container checksums ...", flush=True)
    t0 = time.perf_counter()
    rn = RnModelFile(str(path), verify=True)
    report["container"] = {
        "ok": True,
        "bytes": path.stat().st_size,
        "sections": len(rn.header["sections"]),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    print(
        f"      ok, {len(rn.header['sections'])} sections, {report['container']['seconds']}s",
        flush=True,
    )

    print("[2/3] file == directory, tensor by tensor ...", flush=True)
    cdir = Path(args.compiled)
    _ok, manifest = verify_checksum(str(cdir / "manifest.json"))
    mismatched: dict[str, list[str]] = {}
    t0 = time.perf_counter()
    names = sorted(rn.header["tensors"])
    for i, name in enumerate(names):
        entry = manifest["tensors"][name]
        a = CompiledTensor(
            str(cdir / entry["artifact"]), load_route_ids(cdir, entry), tuple(entry["shape"])
        )
        diffs = _same(a, rn.compiled_tensor(name))
        if diffs:
            mismatched[name] = diffs
        if (i + 1) % 30 == 0:
            print(f"      {i + 1}/{len(names)} compared, {len(mismatched)} differ", flush=True)
    report["equivalence"] = {
        "ok": not mismatched,
        "tensors_compared": len(names),
        "tensors_differing": len(mismatched),
        "differences": mismatched,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"      {len(names)} compared, {len(mismatched)} differ", flush=True)

    print("[3/3] every weight vs the checkpoint ...", flush=True)
    t0 = time.perf_counter()
    src = verify_rnmodel_against_source(str(path), args.source)
    src.pop("per_tensor", None)
    src["seconds"] = round(time.perf_counter() - t0, 1)
    report["source"] = src
    print(
        f"      ok={src['ok']} weights={src.get('weights_checked', 0):,} "
        f"mismatches={src.get('bf16_bit_mismatches')}",
        flush=True,
    )

    sizes = {}
    for key in ("rails", "route_keys", "route_len", "route_rail", "route_neg", "route_map"):
        sizes[key] = sum(
            rn.header["sections"][t["sections"][key]]["length"]
            for t in rn.header["tensors"].values()
        )
    dense = sum(int(np.prod(t["shape"])) * 2 for t in rn.header["tensors"].values())
    linear_bytes = sum(sizes.values())
    report["storage"] = {
        "file_bytes": path.stat().st_size,
        "dense_bf16_bytes_of_compiled_linears": dense,
        "linear_section_bytes": sizes,
        "routing_table_bytes": linear_bytes - sizes["route_map"],
        "ratio_linears_vs_dense": round(linear_bytes / dense, 4),
        "embedding_included": rn.self_contained,
        "note": "linear_section_bytes excludes 64-byte alignment padding; the file also "
        "holds norms, config and (optionally) the tokenizer and embedding.",
    }

    report["ok"] = report["equivalence"]["ok"] and src["ok"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nverdict: {'PASS' if report['ok'] else 'FAIL'} -> {out}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
