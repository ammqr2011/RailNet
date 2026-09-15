"""Experiment: does replacing route_ids (raw 16-bit BF16 bit pattern per weight)
with a compact per-tensor index (ceil(log2(unique_values_in_this_tensor)) bits)
actually shrink storage below dense, losslessly?

Motivation (see docs/research/route_table_compression.md for the write-up):
compile_int8_tensor / compile_tensor store `route_ids` as the raw BF16 bit
pattern of each weight (railnet/compiler/compiler.py: `route_ids=bits_raw`).
Since the routing table is keyed by that same 16-bit pattern, every weight
costs exactly 16 bits regardless of how many DISTINCT values the tensor
actually uses -- which is why README already documents "no compression,
~1.23x dense". This experiment measures, per tensor and in aggregate over
the real compiled Gemma3 1B artifact, what a compact local index would cost
instead. Nothing in the compiler/runtime is changed by this script -- it is
a read-only measurement over the existing compiled/ directory.

Usage:
    python research/experiments/17_compact_route_indexing.py [--compiled-dir compiled] [--out results/route_compression_experiment.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def analyze_tensor(entry: dict, compiled_dir: Path) -> dict | None:
    if entry.get("status") != "PASS":
        return None
    route_map_path = compiled_dir / entry["route_map"]
    ids = np.load(route_map_path)
    n = int(ids.size)
    unique_vals, counts = np.unique(ids, return_counts=True)
    unique = int(unique_vals.size)
    rails = int(entry["rails"])
    max_terms = 4  # railnet/compiler/compiler.py default; see manifest["compiler"]["max_terms"]

    dtype = entry.get("dtype", "bf16")
    dense_bits_per_weight = 8 if dtype == "int8" else 16

    # Current scheme: route_ids stores the raw dense_bits_per_weight-wide key
    # per weight, PLUS a table keyed by that same value (key + max_terms
    # (rail_idx + sign) per unique value).
    rail_idx_bits = max(1, math.ceil(math.log2(max(rails, 2))))
    term_bits = rail_idx_bits + 1  # +1 sign bit
    current_table_bits = unique * (dense_bits_per_weight + max_terms * term_bits)
    current_total_bits = n * dense_bits_per_weight + current_table_bits

    # Proposed: compact per-tensor index, no key needed in the table (index
    # IS the key), route_ids narrowed to ceil(log2(unique)) bits/weight.
    compact_idx_bits = max(1, math.ceil(math.log2(max(unique, 2))))
    compact_table_bits = unique * (max_terms * term_bits)
    compact_total_bits = n * compact_idx_bits + compact_table_bits

    # Entropy bound: if route usage is non-uniform (it is -- weight
    # distributions cluster near zero), Shannon entropy of the per-weight
    # index distribution is a lower bound on what real entropy coding
    # (e.g. Huffman, like Deep Compression's third stage) could reach.
    probs = counts / n
    entropy_bits_per_weight = float(-np.sum(probs * np.log2(probs)))
    entropy_total_bits = n * entropy_bits_per_weight + compact_table_bits

    dense_total_bits = n * dense_bits_per_weight

    return {
        "n_weights": n,
        "unique_values": unique,
        "rails": rails,
        "dtype": dtype,
        "dense_bytes": dense_total_bits // 8,
        "railnet_current_bytes": current_total_bits // 8,
        "railnet_compact_index_bytes": compact_total_bits // 8,
        "railnet_entropy_coded_bytes_lower_bound": int(entropy_total_bits // 8),
        "compact_index_bits_per_weight": compact_idx_bits,
        "entropy_bits_per_weight": round(entropy_bits_per_weight, 3),
        "current_vs_dense_ratio": round(current_total_bits / dense_total_bits, 4),
        "compact_vs_dense_ratio": round(compact_total_bits / dense_total_bits, 4),
        "entropy_vs_dense_ratio": round(entropy_total_bits / dense_total_bits, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiled-dir", default="compiled")
    ap.add_argument("--out", default="results/route_compression_experiment.json")
    args = ap.parse_args()

    compiled_dir = Path(args.compiled_dir)
    manifest = json.loads((compiled_dir / "manifest.json").read_text())

    per_tensor = {}
    for name, entry in manifest["tensors"].items():
        stats = analyze_tensor(entry, compiled_dir)
        if stats is not None:
            per_tensor[name] = stats

    if not per_tensor:
        raise SystemExit("No PASS tensors found -- is --compiled-dir correct?")

    dense_total = sum(t["dense_bytes"] for t in per_tensor.values())
    current_total = sum(t["railnet_current_bytes"] for t in per_tensor.values())
    compact_total = sum(t["railnet_compact_index_bytes"] for t in per_tensor.values())
    entropy_total = sum(t["railnet_entropy_coded_bytes_lower_bound"] for t in per_tensor.values())

    summary = {
        "model": manifest.get("model", "unknown"),
        "tensors_analyzed": len(per_tensor),
        "total_weights": sum(t["n_weights"] for t in per_tensor.values()),
        "dense_bytes_total": dense_total,
        "railnet_current_bytes_total": current_total,
        "railnet_compact_index_bytes_total": compact_total,
        "railnet_entropy_coded_bytes_total_lower_bound": entropy_total,
        "current_vs_dense_ratio": round(current_total / dense_total, 4),
        "compact_index_vs_dense_ratio": round(compact_total / dense_total, 4),
        "entropy_coded_vs_dense_ratio_lower_bound": round(entropy_total / dense_total, 4),
        "compact_index_savings_vs_current_pct": round(100 * (1 - compact_total / current_total), 2),
        "entropy_coded_savings_vs_current_pct_lower_bound": round(100 * (1 - entropy_total / current_total), 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "per_tensor": per_tensor}, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
