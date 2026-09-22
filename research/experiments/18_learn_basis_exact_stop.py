"""Exact-stop in learn_basis: speed and quality on real Gemma3 1B tensors.

    python research/experiments/18_learn_basis_exact_stop.py [--mode best|first] [--only SUBSTR]

learn_basis's "Full exact stop" tested GREEDY coverage, which on real tensors
sits near half while the finalized basis is already exhaustively exact -- so
every compile ran all 300 iterations (~30 min/tensor). learn_basis now checks
exhaustive exactness at power-of-two checkpoints; --mode picks the policy:
"best" (the default: best exact basis within a 64-iteration refinement budget,
exactness search unbounded) or "first" (first exact checkpoint).

For each sampled tensor this runs the same rail escalation ladder compile_model
uses, with the new default, and compares against the SHIPPED artifact in
compiled/ (learned with every iteration):

  * time and the iteration it stopped at, per ladder level
  * final rail count          -- must not get worse
  * weight exactness          -- every weight must decode to the source BF16 bits
  * terms per route           -- a quicker basis may need longer routes, which
                                 would cost routing-table size and Stage-A adds

Writes results/learn_basis_exact_stop_<mode>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from railnet.artifacts.manifest import verify_checksum
from railnet.compiler.compiler import RailNetCompiler
from railnet.compiler.model import RAIL_LADDER
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits
from railnet.safetensors_reader import read_tensor_raw
from railnet.verification.exact import reconstruct_value

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SAMPLE = [
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    # Every tensor the shipped artifact had to escalate above 96 rails. With the
    # old loop these never reached exactness at 96; whether they do now is the
    # question this experiment exists to answer.
    "model.layers.3.self_attn.q_proj.weight",
    "model.layers.6.mlp.down_proj.weight",
    "model.layers.8.mlp.down_proj.weight",
    "model.layers.13.mlp.gate_proj.weight",
    "model.layers.17.mlp.gate_proj.weight",
    "model.layers.18.self_attn.q_proj.weight",
    "model.layers.20.mlp.down_proj.weight",
]


def _terms_histogram(routes: dict) -> dict[int, int]:
    hist: dict[int, int] = {}
    for terms in routes.values():
        hist[len(terms)] = hist.get(len(terms), 0) + 1
    return dict(sorted(hist.items()))


def _mean_terms(hist: dict[int, int]) -> float:
    total = sum(hist.values())
    return sum(k * v for k, v in hist.items()) / total if total else 0.0


def _weighted_mean_terms(routes: dict, bits_raw: np.ndarray) -> float:
    """Terms per WEIGHT (frequency-weighted) -- what rail_linear and a Stage-A
    gather actually execute: one accumulate per term per weight."""
    keys, counts = np.unique(bits_raw, return_counts=True)
    terms = np.array([len(routes[int(k)]) for k in keys], dtype=np.float64)
    return float(np.dot(terms, counts) / counts.sum())


def _shipped_weighted_mean_terms(shipped_dir: Path, entry: dict, shipped: dict) -> float:
    from railnet.artifacts.route_packing import load_route_ids

    ids = load_route_ids(shipped_dir, entry).reshape(-1)
    keys, counts = np.unique(ids, return_counts=True)
    terms = np.array([len(shipped["routes"][str(int(k))]) for k in keys], dtype=np.float64)
    return float(np.dot(terms, counts) / counts.sum())


def _compile_with_ladder(bits_raw: np.ndarray, shape: tuple, start_rails: int, mode) -> dict:
    compiler = RailNetCompiler()
    ladder = [start_rails, *[r for r in RAIL_LADDER if r > start_rails]]
    levels = []
    for rails in ladder:
        t0 = time.perf_counter()
        try:
            tensor = compiler.compile_tensor(
                bits_raw, dtype="bf16", rails=rails, max_terms=4, shape=shape, exact_stop=mode
            )
        except RuntimeError as exc:
            levels.append({"rails": rails, "exact": False, "seconds": time.perf_counter() - t0,
                           "error": str(exc)})
            continue
        levels.append({"rails": rails, "exact": True, "seconds": time.perf_counter() - t0})
        return {"tensor": tensor, "levels": levels}
    return {"tensor": None, "levels": levels}


def _save(out: Path, rows: list[dict]) -> None:
    """Merge rows into `out` by tensor name and rewrite it, in sample order.

    Called after every tensor so an interrupted run keeps what it measured
    (the first full run of this experiment lost 8 finished rows by saving only
    at the end).
    """
    merged = {}
    if out.exists():
        merged = {r["tensor"]: r for r in json.loads(out.read_text()).get("rows", [])}
    merged.update({r["tensor"]: r for r in rows})
    ordered = [merged[n] for n in DEFAULT_SAMPLE if n in merged]
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"rows": ordered}, indent=2), encoding="utf-8")
    tmp.replace(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="substring filter on the sample")
    ap.add_argument("--source", default=str(ROOT / "model_data/model.safetensors"))
    ap.add_argument("--shipped", default=str(ROOT / "compiled"))
    ap.add_argument("--mode", choices=("best", "first"), default="best")
    ap.add_argument("--out", default=None, help="default results/learn_basis_exact_stop_<mode>.json")
    ap.add_argument("--resume", action="store_true",
                    help="skip tensors already recorded in --out (it is saved after every tensor)")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(ROOT / f"results/learn_basis_exact_stop_{args.mode}.json")

    _ok, manifest = verify_checksum(str(Path(args.shipped) / "manifest.json"))
    sample = [n for n in DEFAULT_SAMPLE if not args.only or args.only in n]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        done = {r["tensor"] for r in json.loads(out.read_text()).get("rows", [])}

    rows = []
    for name in sample:
        if name in done:
            print(f"{name}  (already recorded, skipped)", flush=True)
            continue
        raw, shape = read_tensor_raw(name, model_file=args.source)
        bits_raw = raw.reshape(-1)
        print(f"{name} {tuple(shape)} ...", flush=True)

        t0 = time.perf_counter()
        res = _compile_with_ladder(bits_raw, tuple(shape), 96, args.mode)
        total = time.perf_counter() - t0
        tensor = res["tensor"]

        entry = manifest["tensors"][name]
        shipped = json.loads((Path(args.shipped) / entry["artifact"]).read_text())
        shipped_hist = _terms_histogram(shipped["routes"])

        row = {
            "tensor": name,
            "mode": args.mode,
            "shape": list(shape),
            "distinct_values": int(np.unique(bits_raw).size),
            "seconds_total": round(total, 1),
            "levels": [{**lv, "seconds": round(lv["seconds"], 1)} for lv in res["levels"]],
            "shipped_rails": int(entry["rails"]),
            "shipped_terms_histogram": shipped_hist,
            "shipped_mean_terms": round(_mean_terms(shipped_hist), 4),
            "shipped_weighted_mean_terms": round(
                _shipped_weighted_mean_terms(Path(args.shipped), entry, shipped), 4
            ),
        }
        if tensor is None:
            row["new_rails"] = None
            row["exact"] = False
        else:
            rails_f64 = bf16_array_to_float32(
                np.asarray(tensor.rails_bits, dtype=np.uint16)
            ).astype(np.float64)
            value_of = {int(k): reconstruct_value(v, rails_f64) for k, v in tensor.routes.items()}
            recon = np.array([value_of[int(b)] for b in bits_raw], dtype=np.float64)
            mismatches = int(np.count_nonzero(fp32_array_to_bf16_bits(recon.astype(np.float32))
                                              != bits_raw))
            used = {int(b) for b in np.unique(bits_raw)}
            new_hist = _terms_histogram({k: v for k, v in tensor.routes.items() if k in used})
            row.update({
                "new_rails": int(tensor.rail_count),
                "exact": mismatches == 0,
                "bf16_bit_mismatches": mismatches,
                "new_terms_histogram": new_hist,
                "new_mean_terms": round(_mean_terms(new_hist), 4),
                "new_weighted_mean_terms": round(_weighted_mean_terms(tensor.routes, bits_raw), 4),
            })
        rows.append(row)
        print(f"   rails {row['shipped_rails']} -> {row.get('new_rails')}  exact={row['exact']}  "
              f"{row['seconds_total']}s  mean terms {row['shipped_mean_terms']} -> "
              f"{row.get('new_mean_terms')}  | per weight {row['shipped_weighted_mean_terms']} -> "
              f"{row.get('new_weighted_mean_terms')}", flush=True)
        _save(out, [row])

    print(f"\n-> {out}")
    return 0 if all(r["exact"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
