"""How wide Stage A's rail accumulators must be, measured on every compiled tensor.

The tile's rail accumulators are ACC_W = 48 bits wide (hardware/rtl/bf16w_tile.py:
"32-bit activations summed over up to 2^15 inputs, with margin"). Lane t of a row's rail r
adds one activation for every weight of the row whose route's t-th term is on rail r, so
the accumulator holds a sum of n such activations and, with 32-bit signed activations,
never needs more than 32 + ceil(log2 n) bits. n is fixed by the compiled routes, not by
the data: this counts it, for every row, lane and rail of every compiled tensor of every
model given, and gives the width each tensor, model and the whole set need.

Exact for any activations: the bound holds for every input vector, so a card built with
the measured width gives the same bits as a 48-bit one on these models.

    python3.13 research/accumulator_width.py --out results/accumulator_width.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ACT_W = 32
DEFAULT_DIRS = [
    "compiled_smollm2_135m",
    "compiled_smollm2_360m",
    "compiled_gemma3_270m",
    "compiled",
    "compiled_gemma3_4b",
    "compiled_qwen",
    "compiled_qwen2_5_1_5b",
    "compiled_qwen3_0_6b",
    "compiled_qwen3_1_7b",
    "compiled_tinyllama_1_1b",
    "compiled_mistral_7b",
    "compiled_smollm2_135m_energy",
    "compiled_qwen3_0_6b_energy",
]


def tensor_counts(comp: Path, entry: dict, rows_a_chunk: int = 512) -> dict:
    """The largest number of terms any (row, lane, rail) of this tensor adds."""
    from railnet.artifacts.route_packing import load_route_ids

    art = json.loads((comp / entry["artifact"]).read_text(encoding="utf-8"))
    R = int(art["rail_count"])
    routes = art["routes"]
    n_ids = max(int(k) for k in routes) + 1
    lanes = max(len(v) for v in routes.values())
    term_rail = np.full((lanes, n_ids), -1, dtype=np.int32)
    for k, v in routes.items():
        for t, term in enumerate(v):
            term_rail[t, int(k)] = int(term[0])
    ids = np.asarray(load_route_ids(comp, entry))
    out_f, in_f = ids.shape
    worst = [0] * lanes
    for s in range(0, out_f, rows_a_chunk):
        block = ids[s : s + rows_a_chunk]
        nb = block.shape[0]
        base = (np.arange(nb, dtype=np.int64) * R)[:, None]
        for t in range(lanes):
            r = term_rail[t][block]
            hit = r >= 0
            flat = (base + r)[hit]
            if flat.size:
                worst[t] = max(worst[t], int(np.bincount(flat, minlength=nb * R).max()))
    n = max(worst)
    return {
        "rails": R,
        "K": int(in_f),
        "rows": int(out_f),
        "lanes": lanes,
        "max_terms_a_lane_rail": worst,
        "max_terms": n,
        "acc_bits": ACT_W + max(1, int(np.ceil(np.log2(max(n, 2))))),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=DEFAULT_DIRS)
    ap.add_argument("--out", default="results/accumulator_width.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    models = {}
    for d in a.dirs:
        comp = Path(d)
        mf = comp / "manifest.json"
        if not mf.exists():
            print(f"skip {d}", flush=True)
            continue
        man = json.loads(mf.read_text(encoding="utf-8"))
        rows = {}
        s = time.perf_counter()
        for name, e in man["tensors"].items():
            if e.get("status") != "PASS" or "artifact" not in e:
                continue
            rows[name] = tensor_counts(comp, e)
        widths = [r["acc_bits"] for r in rows.values()]
        worst = max(rows.items(), key=lambda kv: kv[1]["max_terms"])
        models[d] = {
            "model": man.get("model"),
            "tensors": len(rows),
            "acc_bits_max": max(widths),
            "acc_bits_histogram": {str(w): widths.count(w) for w in sorted(set(widths))},
            "widest_tensor": {
                "name": worst[0],
                **{k: worst[1][k] for k in ("K", "rails", "max_terms", "acc_bits")},
            },
            "lm_head": next(
                (
                    {"name": n, **{k: r[k] for k in ("K", "rails", "max_terms", "acc_bits")}}
                    for n, r in rows.items()
                    if man["tensors"][n].get("role") == "lm_head"
                ),
                None,
            ),
            "linears_acc_bits_max": max(
                r["acc_bits"] for n, r in rows.items() if man["tensors"][n].get("role") != "lm_head"
            ),
            "s": round(time.perf_counter() - s, 1),
            "per_tensor": rows,
        }
        print(
            json.dumps(
                {
                    k: models[d][k]
                    for k in (
                        "model",
                        "tensors",
                        "acc_bits_max",
                        "linears_acc_bits_max",
                        "acc_bits_histogram",
                        "widest_tensor",
                        "s",
                    )
                }
            ),
            flush=True,
        )
    overall = max(m["acc_bits_max"] for m in models.values())
    overall_lin = max(m["linears_acc_bits_max"] for m in models.values())
    out = {
        "description": "Stage A rail-accumulator width each compiled tensor needs: 32-bit signed activations, n terms "
        "a (row, lane, rail) at most, so 32 + ceil(log2 n) bits; counted on every row of every tensor.",
        "evidence_tier": "MEASURED (compiled routes; the bound holds for any activations)",
        "act_bits": ACT_W,
        "rtl_acc_bits": 48,
        "acc_bits_needed_all_models": overall,
        "acc_bits_needed_linears": overall_lin,
        "models": models,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"acc_bits_needed_all_models": overall, "linears": overall_lin}), "->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
