"""Route terms, busiest rail and per-token traffic by tensor class.

The paper's mean of 1.88 route terms a weight is one number over a whole model. This
breaks it down by tensor class (q, k, v, o, gate, up, down, LM head) for each compiled
model and measures what the card's datapath sees in each class:

* terms     -- the share of weights whose route has one, two and three terms;
* routes    -- distinct routes (codebook entries) a tensor needs, mean and max;
* 3-term    -- the most three-term weights in one output row (what the two-lane tile's
               deferral FIFO absorbs);
* busiest   -- for each output row j and rail r the number of route terms that add into
  rail        the accumulator G_jr; the largest over the class bounds |G_jr| by
               count * 2^31 and so fixes the accumulator width a tensor needs
               (32 + ceil(log2 count) bits, sign included); rail_load_max_over_mean is the
               busiest rail's share of a tensor's terms against an even spread;
* traffic   -- bits a token moves for the class at batch 1: the coded route stream (the
               card's code: the 1,024 most frequent routes as a flag + 10 bits, the rest
               as a flag + 13 bits), the codebook (30-bit words, three 10-bit term fields)
               and rails (256 x 16 bits) programmed once per layer and pass, 32-bit
               activations in and float32 results out -- against dense BF16 weights
               (16 bits each) with the same activations.

All numbers are counts over the compiled artifacts (MEASURED); nothing is simulated.

    python research/route_terms_by_class.py [--models compiled compiled_qwen ...]
        -> results/route_terms_by_class.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from railnet.artifacts.route_packing import load_route_ids  # noqa: E402

CLASSES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head")
SHORT_W, LONG_W = 10, 13  # the card's coded stream (hardware/rtl/route_code.py)
CB_WORD_BITS = 30  # three 10-bit fields: rail | negative | active
RAIL_BITS = 16
ACT_BITS = 32
OUT_BITS = 32
ROW_CHUNK = 4096


def route_tables(routes: dict) -> tuple:
    """(terms per route, rail of term slot t per route with 256 = none)."""
    n = len(routes)
    terms = np.zeros(n, dtype=np.int64)
    rail = np.full((3, n), 256, dtype=np.int64)
    for key, tl in routes.items():
        i = int(key)
        terms[i] = len(tl)
        for t, (r, _s) in enumerate(tl):
            rail[t, i] = int(r)
    return terms, rail


def tensor_stats(compiled_dir: Path, entry: dict) -> dict:
    art = json.loads((compiled_dir / entry["artifact"]).read_text())
    terms_of, rail_of = route_tables(art["routes"])
    ids = load_route_ids(compiled_dir, entry)
    out_f, in_f = ids.shape
    counts = np.bincount(ids.ravel(), minlength=len(terms_of)).astype(np.int64)
    w = int(counts.sum())
    by_terms = [int(counts[terms_of == k].sum()) for k in (1, 2, 3)]
    used = int(np.count_nonzero(counts))
    # the card's coded stream: the 1,024 most frequent routes short
    order = np.sort(counts)[::-1]
    short = int(order[: 1 << SHORT_W].sum())
    coded_bits = short * (1 + SHORT_W) + (w - short) * (1 + LONG_W)
    three = (terms_of == 3)[ids]
    three_row_max = int(three.sum(axis=1).max())
    # busiest rail of each output row
    busiest_row = np.zeros(out_f, dtype=np.int64)
    rail_total = np.zeros(257, dtype=np.int64)
    for r0 in range(0, out_f, ROW_CHUNK):
        blk = ids[r0 : r0 + ROW_CHUNK]
        rows = blk.shape[0]
        base = (np.arange(rows, dtype=np.int64) * 257)[:, None]
        acc = np.zeros(rows * 257, dtype=np.int64)
        for t in range(3):
            acc += np.bincount((base + rail_of[t][blk]).ravel(), minlength=rows * 257)
        acc = acc.reshape(rows, 257)
        rail_total += acc.sum(axis=0)
        busiest_row[r0 : r0 + rows] = acc[:, :256].max(axis=1)
    live = rail_total[:256]
    live = live[live > 0]
    return {
        "tensor": entry.get("name"),
        "shape": [int(out_f), int(in_f)],
        "weights": w,
        "terms_1_2_3": by_terms,
        "routes": used,
        "three_term_row_max": three_row_max,
        "busiest_rail_max": int(busiest_row.max()),
        "busiest_rail_median_row": float(np.median(busiest_row)),
        "rail_load_max_over_mean": float(live.max() / live.mean()),
        "coded_bits": int(coded_bits),
        "codebook_bits": used * CB_WORD_BITS,
        "rail_bits": int(art["rail_count"]) * RAIL_BITS,
        "act_in_bits": int(in_f) * ACT_BITS,
        "result_bits": int(out_f) * OUT_BITS,
    }


def class_summary(rows: list) -> dict:
    w = sum(r["weights"] for r in rows)
    t = np.array([r["terms_1_2_3"] for r in rows]).sum(axis=0)
    coded = sum(r["coded_bits"] for r in rows)
    cb = sum(r["codebook_bits"] for r in rows)
    rails = sum(r["rail_bits"] for r in rows)
    acts = sum(r["act_in_bits"] + r["result_bits"] for r in rows)
    busiest = max(r["busiest_rail_max"] for r in rows)
    railnet_bits = coded + cb + rails
    return {
        "tensors": len(rows),
        "weights": int(w),
        "terms_share_1_2_3": [round(float(x) / w, 5) for x in t],
        "mean_terms": round(float((t * np.array([1, 2, 3])).sum()) / w, 4),
        "routes_mean": round(float(np.mean([r["routes"] for r in rows])), 1),
        "routes_max": int(max(r["routes"] for r in rows)),
        "three_term_row_max": int(max(r["three_term_row_max"] for r in rows)),
        "busiest_rail_max": int(busiest),
        "busiest_rail_median_row_median": float(
            np.median([r["busiest_rail_median_row"] for r in rows])
        ),
        "accumulator_bits_needed": 32 + math.ceil(math.log2(max(busiest, 1))),
        "rail_load_max_over_mean_max": round(
            float(max(r["rail_load_max_over_mean"] for r in rows)), 3
        ),
        "traffic_bits_per_token": {
            "route_stream_coded": int(coded),
            "codebook": int(cb),
            "rails": int(rails),
            "activations_and_results": int(acts),
            "railnet_weight_side": int(railnet_bits),
            "dense_bf16_weights": int(16 * w),
        },
        "weight_side_bits_per_weight": round(railnet_bits / w, 4),
        "route_stream_bits_per_weight": round(coded / w, 4),
        "codebook_and_rails_bits_per_weight": round((cb + rails) / w, 4),
        "railnet_over_dense_bf16": round(railnet_bits / (16 * w), 4),
    }


def model_stats(compiled_dir: Path) -> dict:
    manifest = json.loads((compiled_dir / "manifest.json").read_text())
    per_class: dict = {c: [] for c in CLASSES}
    t0 = time.time()
    for name, entry in manifest["tensors"].items():
        if entry.get("status") != "PASS" or entry.get("role") not in per_class:
            continue
        entry = dict(entry, name=name)
        per_class[entry["role"]].append(tensor_stats(compiled_dir, entry))
    out = {
        "model": manifest.get("model"),
        "source": Path(str(manifest.get("source_model"))).parent.name,
    }
    out["classes"] = {c: class_summary(rows) for c, rows in per_class.items() if rows}
    linears = [r for c, rows in per_class.items() if c != "lm_head" for r in rows]
    everything = [r for rows in per_class.values() for r in rows]
    out["linears_without_lm_head"] = class_summary(linears)
    out["all_with_lm_head"] = class_summary(everything)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--models", nargs="+", default=["compiled", "compiled_qwen", "compiled_smollm2_360m"]
    )
    ap.add_argument("--out", default="results/route_terms_by_class.json")
    args = ap.parse_args()
    result = {
        "description": "Route terms, busiest rail and per-token traffic by tensor class (compiled artifacts).",
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED (counts over the compiled artifacts)",
        "stream_code": {"short_bits": SHORT_W, "long_bits": LONG_W, "flag_bits": 1},
        "codebook_word_bits": CB_WORD_BITS,
        "models": {},
    }
    for d in args.models:
        print(f"{d} ...", flush=True)
        result["models"][d] = model_stats(ROOT / d)
        m = result["models"][d]
        for c, s in m["classes"].items():
            print(
                f"  {c:10s} w={s['weights']:>11,} terms={s['terms_share_1_2_3']} mean={s['mean_terms']}"
                f" busiest={s['busiest_rail_max']} acc_bits={s['accumulator_bits_needed']}"
                f" wbits={s['weight_side_bits_per_weight']} vs16 ratio={s['railnet_over_dense_bf16']}",
                flush=True,
            )
        print(
            f"  all: {m['all_with_lm_head']['mean_terms']} {m['all_with_lm_head']['railnet_over_dense_bf16']} ({m['seconds']} s)"
        )
    Path(ROOT / args.out).write_text(json.dumps(result, indent=1))
    print("->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
