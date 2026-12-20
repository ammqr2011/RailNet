"""How many rails a tensor should have: the same real tensors compiled at several rail counts.

Rails trade against route terms. A row of K inputs costs, per token:
  multiplies  = R            (Stage B: one per rail; dense: K)
  adds        = K * t + R    (Stage A: t route terms a weight, then Stage B's sum; dense: K)
  accumulators per row = R   (the tile's rail sums: its SRAM, most of a tile's area)
More rails: fewer terms a weight (fewer adds) but more multiplies, more accumulator memory,
and a longer Stage B. Fewer rails: the reverse, until the tensor can no longer be written
exactly in at most `--terms` terms a weight. This measures t, exactness and the rail table's
reach on real checkpoint tensors at each rail count.

    python3.13 research/rail_count_sweep.py --model model_data_gemma3_1b/model.safetensors \
        --tensor model.layers.0.self_attn.q_proj.weight --tensor model.layers.0.mlp.down_proj.weight \
        --out results/rail_count_sweep.json

MEASURED (the compiler on real BF16 tensors); per-row operation counts follow from it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_data_gemma3_1b/model.safetensors")
    ap.add_argument("--tensor", action="append", default=[])
    ap.add_argument("--rails", default="32,64,128,256,512,1024")
    ap.add_argument("--terms", type=int, default=3)
    ap.add_argument("--max-iters", type=int, default=300)
    ap.add_argument("--out", default="results/rail_count_sweep.json")
    a = ap.parse_args()
    tensors = a.tensor or ["model.layers.0.self_attn.q_proj.weight"]

    from railnet.compiler.compiler import RailNetCompiler
    from railnet.safetensors_reader import read_tensor_bits

    rows = []
    for name in tensors:
        raw, shape, fmt = read_tensor_bits(name, model_file=a.model)
        out_f, in_f = int(shape[0]), int(shape[1])
        distinct = int(np.unique(np.asarray(raw, dtype=np.uint16)).size)
        for R in [int(x) for x in a.rails.split(",")]:
            t0 = time.perf_counter()
            row = {"tensor": name, "shape": [out_f, in_f], "distinct_values": distinct, "rails": R}
            try:
                comp = RailNetCompiler(model="generic", default_dtype=fmt)
                t = comp.compile_tensor(
                    raw,
                    dtype=fmt,
                    rails=R,
                    max_terms=a.terms,
                    name=name,
                    shape=(out_f, in_f),
                    max_iters=a.max_iters,
                )
                ids = np.asarray(t.route_ids).reshape(-1)
                terms = {int(k): len(v) for k, v in t.routes.items()}
                uniq, counts = np.unique(ids, return_counts=True)
                tw = np.array([terms[int(u)] for u in uniq])
                mean_t = float((tw * counts).sum() / counts.sum())
                hist = {
                    str(k): round(float(counts[tw == k].sum() / counts.sum()), 4)
                    for k in sorted(set(tw.tolist()))
                }
                row.update(
                    {
                        "exact": True,
                        "mean_terms": round(mean_t, 4),
                        "terms_histogram": hist,
                        "per_row_dense": {"mul": in_f, "add": in_f},
                        "per_row_rail": {"mul": R, "add": round(in_f * mean_t + R, 1)},
                        "mul_saving": round(1 - R / in_f, 4),
                        "add_ratio": round((in_f * mean_t + R) / in_f, 3),
                    }
                )
            except Exception as exc:  # the compiler refuses: not exact in `terms` terms at R rails
                row.update({"exact": False, "error": str(exc)[:200]})
            row["s"] = round(time.perf_counter() - t0, 1)
            rows.append(row)
            print(json.dumps(row), flush=True)

    out = {
        "description": "Rail count against route terms on real tensors: exactness, terms a weight, and the "
        "per-row multiplies and adds that follow (Stage B one multiply per rail; Stage A t adds a weight).",
        "evidence_tier": "MEASURED (compiler on real BF16 tensors); per-row counts derived",
        "model": a.model,
        "max_terms": a.terms,
        "rows": rows,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
