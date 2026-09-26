"""The whole model's float64 logits with the v3 kernel equal the v2 kernel's, bit for bit.

The v3 kernel's tests compare it with v1 tensor by tensor on adversarial term tables;
this runs a full compiled model twice in one process -- once with v3 plans (the
default), once lean (no plans: the v2 kernel) -- on the same prompt and compares the
raw float64 logits as uint64. research/reproduce_gemma.py already checks the v3 run
against the dense reference at BF16 granularity; this is the stronger, kernel-level
statement for the end-to-end forward pass.

Run: python research/v3_full_model_identity.py [--artifact compiled]
Writes results/v3_full_model_identity.json. Forward times include building the v3
plans (first use) and loading every layer's routes, so they are not a speed figure.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--tokens", default="2,9259,506,861", help="comma-separated prompt token ids")
    ap.add_argument("--out", default=str(ROOT / "results" / "v3_full_model_identity.json"))
    args = ap.parse_args()

    from railnet.runtime.transformer import RailNetModel

    ids = [int(t) for t in args.tokens.split(",")]
    runs = {}
    for name, lean in (("v3", False), ("v2", True)):
        model = RailNetModel.load(args.artifact, backend="cpp", precision="fp64")
        model.lean = lean
        t0 = time.perf_counter()
        logits = np.array(model.forward(ids, backend="rail"), dtype=np.float64)
        seconds = time.perf_counter() - t0
        plans = sum(
            getattr(c, "_v3_plan", None) is not None
            for layer in model._linears
            for c in layer.values()
        )
        runs[name] = {"logits": logits, "seconds": seconds, "plans": int(plans)}
        print(f"{name}: forward {seconds:.1f} s, {plans} v3 plans", flush=True)
        del model

    a, b = runs["v3"]["logits"], runs["v2"]["logits"]
    differing = int(np.count_nonzero(a.view(np.uint64) != b.view(np.uint64)))
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": str(args.artifact),
        "tokens": ids,
        "logits": int(a.size),
        "differing_float64_logits": differing,
        "fp64_bit_identical": differing == 0,
        "v3_plans_built": runs["v3"]["plans"],
        "v2_run_plans_built": runs["v2"]["plans"],
        "forward_seconds_including_setup": {
            "v3": round(runs["v3"]["seconds"], 1),
            "v2": round(runs["v2"]["seconds"], 1),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0 if differing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
