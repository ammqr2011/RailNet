"""Compile time of one real tensor with the learner's fast paths on and off.

The rail-basis learner spends most of its time in two searches: the greedy router
(~15,000 calls per tensor, nearly all of them repair trials that replace one rail)
and the exhaustive exact route search. Both run in C++ when the native library has
them (railnet_greedy_routes, railnet_exhaustive_routes) and in the numpy / Python
reference otherwise; and a repair trial re-routes only the targets it can change
(railnet/rails/_optimize.py: _GreedyTrace) unless INCREMENTAL_REPAIRS is off. This
compiles the same tensor each way, in the same process state, checks the results are
identical (rails and every route, in order) and records the wall-clock time of each.

Run: python research/compile_speed.py [--tensor NAME] [--skip-reference] [--note ...]
Writes results/compile_speed.json (--out to change; the incremental-repair run is
results/compile_speed_incremental.json).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument(
        "--tensor",
        action="append",
        help="tensor name (repeatable); default: layer 0's k_proj and q_proj",
    )
    ap.add_argument("--rails", type=int, default=96)
    ap.add_argument("--note", default="")
    ap.add_argument(
        "--skip-reference",
        action="store_true",
        help="skip the numpy/Python reference compile (minutes per tensor)",
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "compile_speed.json"))
    args = ap.parse_args()

    import railnet.rails._compile as comp
    import railnet.rails._optimize as opt
    from railnet.compiler.compiler import RailNetCompiler
    from railnet.safetensors_reader import read_tensor_bits

    if comp._native_greedy() is None or comp._native_exhaustive() is None:
        raise SystemExit("the native library (with both searches) is not available")
    names = args.tensor or [
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ]
    native = (comp._native_greedy, comp._native_exhaustive)

    def compile_once(bits, shape, fmt, use_native: bool, incremental: bool):
        if use_native:
            comp._native_greedy, comp._native_exhaustive = native
        else:
            comp._native_greedy = comp._native_exhaustive = lambda: None
        opt.INCREMENTAL_REPAIRS = incremental
        try:
            t0 = time.perf_counter()
            t = RailNetCompiler().compile_tensor(
                bits, dtype=fmt, rails=args.rails, max_terms=4, name="t", shape=tuple(shape)
            )
            return t, time.perf_counter() - t0
        finally:
            comp._native_greedy, comp._native_exhaustive = native
            opt.INCREMENTAL_REPAIRS = True

    def same(a, b) -> bool:
        return bool(
            np.array_equal(a.rails_bits, b.rails_bits)
            and list(a.routes.items()) == list(b.routes.items())
        )

    rows = []
    for name in names:
        bits, shape, fmt = read_tensor_bits(name, model_file=args.model)
        fast, t_fast = compile_once(bits, shape, fmt, True, True)
        full, t_full = compile_once(bits, shape, fmt, True, False)
        row = {
            "tensor": name,
            "shape": list(shape),
            "dtype": fmt,
            "distinct_values": int(np.unique(bits).size),
            "seconds_native_incremental": round(t_fast, 1),
            "seconds_native_full_reroute": round(t_full, 1),
            "speedup_incremental": round(t_full / t_fast, 2),
            "identical_incremental_vs_full": same(fast, full),
        }
        if not args.skip_reference:
            ref, t_ref = compile_once(bits, shape, fmt, False, False)
            row["seconds_reference"] = round(t_ref, 1)
            row["speedup_vs_reference"] = round(t_ref / t_fast, 2)
            row["identical_vs_reference"] = same(fast, ref)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if not all(v for k, v in row.items() if k.startswith("identical")):
            raise SystemExit(f"{name}: the compiles differ")

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": (
            "each tensor compiled in one process: native searches with incremental repair "
            "trials, then with full re-routes, then (unless skipped) the numpy/Python "
            "reference; rails and routes compared (routes in insertion order); wall clock "
            "of compile_tensor, one rung of the ladder"
        ),
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "note": args.note,
        },
        "rails": args.rails,
        "tensors": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
