"""Route cost and exactness at every learn_basis checkpoint, on real tensors.

    python research/experiments/19_learn_basis_checkpoint_curves.py --tensor NAME

Runs learn_basis exactly as the pre-2026-09-21 compiler did (exact_stop=False,
max_iters=300: every iteration, one finalization at the end) while tracing each
power-of-two checkpoint (trace=[...], which never changes the result). One run
therefore yields both:

  * the OLD path's final basis at 96 rails -- exact or not, on this host, which
    is the control for "did the old loop force a needless rail escalation?"
  * the curve (iteration -> exhaustive exact?, terms per weight) that any early
    stopping policy would be choosing from, so policies can be compared offline
    instead of by guesswork.

Writes results/learn_basis_curve_<layer>_<role>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from railnet.rails._analysis import analyze_unique_values
from railnet.rails._compile import compile_exact_routes_exhaustive
from railnet.rails._optimize import _terms_per_weight, learn_basis
from railnet.safetensors_reader import read_tensor_raw

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensor", required=True)
    ap.add_argument("--rails", type=int, default=96)
    ap.add_argument("--max-iters", type=int, default=300)
    ap.add_argument("--source", default=str(ROOT / "model_data/model.safetensors"))
    args = ap.parse_args()

    raw, shape = read_tensor_raw(args.tensor, model_file=args.source)
    bits, counts, vals = analyze_unique_values(raw.reshape(-1))

    t0 = time.perf_counter()

    class _Clock(list):
        """Timestamp each checkpoint record as it is appended."""

        def append(self, item):
            item["elapsed_s"] = round(time.perf_counter() - t0, 1)
            super().append(item)
            print(f"  iter {item['iteration']:4}: exact={item['exact']} "
                  f"({item['exhaustive_exact']}/{len(bits)})  "
                  f"terms/weight={item['terms_per_weight']}  t={item['elapsed_s']}s", flush=True)

    trace = _Clock()
    out = learn_basis(vals, bits, counts, args.rails, 4, max_iters=args.max_iters,
                      exact_stop=False, trace=trace)
    total = time.perf_counter() - t0

    table = compile_exact_routes_exhaustive(bits, out["rails"], 4)
    cov = sum(1 for b in bits if int(b) in table)
    end = {
        "iteration": len(out["history"]),
        "exhaustive_exact": cov,
        "exact": cov == len(bits),
        "terms_per_weight": _terms_per_weight(table, bits, counts) if cov == len(bits) else None,
        "elapsed_s": round(total, 1),
    }
    print(f"  END {end['iteration']}: exact={end['exact']} ({cov}/{len(bits)}) "
          f"terms/weight={end['terms_per_weight']}  t={end['elapsed_s']}s", flush=True)

    parts = args.tensor.split(".")
    tag = f"{parts[2]}_{parts[-2]}"
    out_path = ROOT / f"results/learn_basis_curve_{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "tensor": args.tensor,
        "shape": list(shape),
        "rails": args.rails,
        "distinct_values": int(len(bits)),
        "old_path_end": end,
        "checkpoints": list(trace),
    }, indent=2), encoding="utf-8")
    print(f"-> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
