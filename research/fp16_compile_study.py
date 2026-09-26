"""FP16 compile of real-model weights: does a 96-rail basis stay lossless when every
weight uses the full 11-bit fp16 significand?

No FP16 checkpoint of a supported architecture is available here, so the study builds
one tensor's worth from Gemma3 1B: each BF16 weight is jittered uniformly within its
own BF16 ulp and rounded to fp16. That keeps the layer's value distribution and gives
the weights full fp16 mantissas -- ~5x the distinct values of the BF16 original, the
hard case for a rail basis (a plain BF16->FP16 cast keeps BF16's 8-bit mantissas and
is nearly as easy as BF16).

The compile runs the rail-count escalation ladder of compile_model, then every
distinct weight's route is decoded and checked with the FP16 exactness rule (float64
reconstruction equal to the fp16 value, signed zeros told apart).

Run: python research/fp16_compile_study.py [--tensor NAME] [--rails 96]
Writes results/fp16_compile_study.json.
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
    ap.add_argument("--tensor", default="model.layers.0.self_attn.k_proj.weight")
    ap.add_argument("--rails", type=int, default=96)
    ap.add_argument("--terms", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "fp16_compile_study.json"))
    args = ap.parse_args()

    from railnet.compiler.compiler import RailNetCompiler
    from railnet.compiler.model import RAIL_LADDER
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.rails.codec import FP16_CODEC
    from railnet.safetensors_reader import read_tensor_raw

    if Path(args.model).stat().st_size < 1_000_000:
        raise SystemExit(f"{args.model} looks like a git-lfs pointer: run `git lfs pull`")
    raw, shape = read_tensor_raw(args.tensor, model_file=args.model)
    w = bf16_array_to_float32(raw).astype(np.float64).reshape(shape)
    rng = np.random.default_rng(args.seed)
    jitter = rng.uniform(-0.5, 0.5, w.shape) * np.abs(w) * 2.0**-8  # within one BF16 ulp
    w16 = (w + jitter).astype(np.float16)
    bits = w16.view(np.uint16).reshape(-1)
    distinct = np.unique(bits)

    report: dict = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "tensor": args.tensor,
        "shape": list(shape),
        "weights": int(bits.size),
        "distinct_values": {"fp16": int(distinct.size), "bf16_source": int(np.unique(raw).size)},
        "construction": "each BF16 weight + uniform jitter within its BF16 ulp, rounded to fp16",
        "seed": args.seed,
        "max_terms": args.terms,
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "note": args.note,
        },
        "attempts": [],
    }
    tensor = None
    for rails in [args.rails, *[r for r in RAIL_LADDER if r > args.rails]]:
        t0 = time.perf_counter()
        try:
            tensor = RailNetCompiler().compile_tensor(
                bits,
                dtype="fp16",
                rails=rails,
                max_terms=args.terms,
                name=args.tensor,
                shape=tuple(shape),
            )
            report["attempts"].append(
                {"rails": rails, "exact": True, "seconds": round(time.perf_counter() - t0, 1)}
            )
            break
        except RuntimeError as exc:
            report["attempts"].append(
                {
                    "rails": rails,
                    "exact": False,
                    "error": str(exc),
                    "seconds": round(time.perf_counter() - t0, 1),
                }
            )

    if tensor is not None:
        rails_f64 = FP16_CODEC.to_f64(tensor.rails_bits)
        not_exact, terms = 0, []
        for b in distinct:
            route = tensor.routes.get(int(b))
            if not route:
                not_exact += 1
                continue
            vals = [s * rails_f64[r] for r, s in route]
            v = vals[0]
            for t in vals[1:]:
                v += t
            not_exact += not FP16_CODEC.exact(int(b), v)
            terms.append(len(route))
        counts = dict(zip(*np.unique(np.asarray(terms), return_counts=True)))
        report["result"] = {
            "rails": int(len(tensor.rails_bits)),
            "distinct_values_not_exact": int(not_exact),
            "terms_per_distinct_value": {int(k): int(v) for k, v in counts.items()},
            "verdict": "LOSSLESS" if not_exact == 0 else "NOT LOSSLESS",
        }
    else:
        report["result"] = {"verdict": "NOT LOSSLESS at any rung of the ladder"}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"-> {out}")
    return 0 if report["result"]["verdict"] == "LOSSLESS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
