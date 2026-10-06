"""The batched exact kernel's eight-token blocks with AVX2 and with AVX-512, Gemma3 1B.

All 182 linears of Gemma3 1B at 1, 4, 8, 16, 64 and 256 rows, the two instruction sets
alternated rep by rep in one process (``railnet_v3_avx512``), every result compared bit
for bit between them.

    python research/kernel_avx512_ab.py [--reps 3] -> results/kernel_avx512_ab.json

MEASURED on CPU (this container; run it with nothing else running).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rows", default="1,4,8,16,64,256")
    ap.add_argument("--out", default=str(ROOT / "results" / "kernel_avx512_ab.json"))
    args = ap.parse_args()

    import numpy as np

    from railnet.runtime.linear import _load_cpp_module
    from railnet.runtime.transformer import RailNetModel

    dll = _load_cpp_module()
    if not dll.railnet_v3_avx512(1):
        print("no AVX-512 on this machine")
        return 1
    model = RailNetModel.load(str(ROOT / "compiled"))
    model.build_plans_ahead()
    if model._plan_thread is not None:
        model._plan_thread.join()
    lins = [(b, role) for b in range(model.n_layers) for role in model._linears[b]]
    rng = np.random.default_rng(0)
    rows_out = []
    same = True
    for n in (int(r) for r in args.rows.split(",")):
        xs = {}
        for b, role in lins:
            c = model._linears[b][role]
            xs[(b, role)] = rng.standard_normal((n, c.in_features))
        times: dict = {"avx2": [], "avx512": []}
        outs: dict = {}
        for _ in range(args.reps):
            for isa in ("avx2", "avx512"):
                dll.railnet_v3_avx512(1 if isa == "avx512" else 0)
                t = time.perf_counter()
                res = [model._rail_backend(b)(role, xs[(b, role)]) for b, role in lins]
                times[isa].append(time.perf_counter() - t)
                outs.setdefault(isa, res)
        ok = all(a.tobytes() == b.tobytes() for a, b in zip(outs["avx2"], outs["avx512"]))
        same = same and ok
        row = {
            "rows": n,
            "avx2_s": round(statistics.median(times["avx2"]), 3),
            "avx512_s": round(statistics.median(times["avx512"]), 3),
            "bit_identical": ok,
        }
        row["speedup"] = round(row["avx2_s"] / row["avx512_s"], 2)
        rows_out.append(row)
        print(json.dumps(row), flush=True)
    dll.railnet_v3_avx512(1)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": f"all {len(lins)} linears per timing, the medians of {args.reps} reps, the "
        "two instruction sets alternated; random rows; every output compared bit for bit",
        "cpu": {"logical_cpus": os.cpu_count()},
        "rows": rows_out,
        "bit_identical": same,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
