"""Compare a from-scratch recompile of one real tensor against the migrated artifact.

    python -m railnet.cli compile model_data/model.safetensors \
        --only model.layers.0.self_attn.k_proj.weight --out scratch/fresh_k_proj
    python research/compare_fresh_vs_migrated.py

`railnet migrate` re-encodes an existing artifact rather than recompiling it, so
the natural question is whether a *fresh* compile with today's code would give
the same thing. This answers it on a real tensor at three levels:

  representation -- are the rail basis and routing table byte-identical?
  indexing       -- are the per-weight compact route ids identical?
  semantics      -- does every weight reconstruct to the identical float64
                    value, and does every route reconstruct its target's exact
                    float64 value (not merely a value that rounds to the same
                    BF16 pattern)?

Writes results/fresh_vs_migrated_comparison.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from railnet.artifacts.manifest import verify_checksum
from railnet.artifacts.route_packing import load_route_ids
from railnet.dtypes.bf16 import bf16_array_to_float32
from railnet.safetensors_reader import read_tensor_raw
from railnet.verification.exact import reconstruct_value
from railnet.verification.source import _reconstruct_weights

ROOT = Path(__file__).resolve().parent.parent


def _load(compiled_dir: Path, name: str) -> tuple[dict, dict, np.ndarray]:
    ok, manifest = verify_checksum(str(compiled_dir / "manifest.json"))
    if not ok:
        raise SystemExit(f"manifest checksum mismatch: {compiled_dir}")
    entry = manifest["tensors"][name]
    ok, data = verify_checksum(str(compiled_dir / entry["artifact"]))
    if not ok:
        raise SystemExit(f"artifact checksum mismatch: {compiled_dir / entry['artifact']}")
    return entry, data, load_route_ids(compiled_dir, entry).reshape(-1)


def _route_exactness(data: dict, ids: np.ndarray, source_bits: np.ndarray) -> dict:
    """Per route: does its float64 value equal its target's exact float64 value?"""
    rails = bf16_array_to_float32(np.array(data["rails"], dtype=np.uint16)).astype(np.float64)
    target_of: dict[int, int] = {}
    for cid, bits in zip(ids.tolist(), source_bits.tolist()):
        target_of.setdefault(int(cid), int(bits))
    exact = rounds_only = 0
    terms_hist: dict[int, int] = {}
    for key, terms in data["routes"].items():
        route = tuple((int(r), int(s)) for r, s in terms)
        value = reconstruct_value(route, rails)
        target = float(bf16_array_to_float32(np.array([target_of[int(key)]], dtype=np.uint16))[0])
        terms_hist[len(route)] = terms_hist.get(len(route), 0) + 1
        if np.float64(value).view(np.uint64) == np.float64(target).view(np.uint64):
            exact += 1
        else:
            rounds_only += 1
    return {
        "routes": len(data["routes"]),
        "exact_float64": exact,
        "rounds_to_bf16_only": rounds_only,
        "terms_per_route_histogram": dict(sorted(terms_hist.items())),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensor", default="model.layers.0.self_attn.k_proj.weight")
    ap.add_argument("--fresh", default=str(ROOT / "scratch/fresh_k_proj"))
    ap.add_argument("--migrated", default=str(ROOT / "compiled"))
    ap.add_argument("--source", default=str(ROOT / "model_data/model.safetensors"))
    ap.add_argument("--out", default=str(ROOT / "results/fresh_vs_migrated_comparison.json"))
    args = ap.parse_args()

    ef, df, idf = _load(Path(args.fresh), args.tensor)
    em, dm, idm = _load(Path(args.migrated), args.tensor)
    source_bits, _shape = read_tensor_raw(args.tensor, model_file=args.source)
    source_bits = source_bits.reshape(-1)

    rf, rm = np.array(df["rails"], dtype=np.uint16), np.array(dm["rails"], dtype=np.uint16)
    wf, wm = _reconstruct_weights(df, idf), _reconstruct_weights(dm, idm)

    report = {
        "tensor": args.tensor,
        "shape": ef["shape"],
        "weights": int(idf.size),
        "representation": {
            "rail_count": [df["rail_count"], dm["rail_count"]],
            "rails_differing_by_position": int(np.count_nonzero(rf != rm)),
            "rail_multiset_identical": sorted(rf.tolist()) == sorted(rm.tolist()),
            "routes_identical": df["routes"] == dm["routes"],
            "artifact_sha256_identical": df["checksum_sha256"] == dm["checksum_sha256"],
        },
        "indexing": {
            "distinct_routes": [len(df["routes"]), len(dm["routes"])],
            "route_bit_width": [ef["route_bit_width"], em["route_bit_width"]],
            "route_ids_identical": bool(np.array_equal(idf, idm)),
        },
        "semantics": {
            "reconstructed_weights_bit_identical_float64": bool(
                np.array_equal(wf.view(np.uint64), wm.view(np.uint64))
            ),
            "fresh_route_exactness": _route_exactness(df, idf, source_bits),
            "migrated_route_exactness": _route_exactness(dm, idm, source_bits),
        },
        "note": "The migrated artifact was compiled 2026-08-29 on a different machine (its "
        "manifest records a macOS /Volumes/... source path); the fresh one on this host with "
        "the 2026-09-21 tree. The compiler is deterministic run-to-run on one host and revision "
        "(same rails and routes on a repeated compile), and git shows no change to the basis-"
        "learning sources (railnet/rails/_optimize.py, _analysis.py) since 2026-08-29 -- so "
        "the representation difference is NOT explained by randomness or by a recorded code "
        "change. Plausible causes are platform numerics (numpy/BLAS version, reduction order "
        "in coordinate descent) or the artifact having been built with pre-cleanup code the "
        "same day; neither is verified. What is verified is that the difference is purely "
        "representational: every weight reconstructs identically.",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
