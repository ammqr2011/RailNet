"""Where a serving step's time goes: Gemma3 1B, N sequences decoding together on the CPU path.

N sequences (N = 1, 2, 4, 8) each prefilled with its own prompt, then decoded together
through ``RailNetModel.run_layers_multi`` (what the serving engine runs a step) and the
LM head's batched argmax. Per step, split into: the exact kernel's linears (all 182 of a
token, every sequence's rows in one call each), attention (per sequence, over its own
cache), the rest of the host's work in the layers (norms, GELU, residuals, the stacking),
and the LM head.

    python research/serving_step_profile.py [--steps 8] -> results/serving_step_profile.json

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

PROMPTS = [
    "The capital of Turkey is",
    "Write a short poem about the sea.",
    "Explain why the sky is blue in one sentence.",
    "List three prime numbers:",
    "Translate 'good morning' into French:",
    "The first person to walk on the moon was",
    "A haiku about autumn:",
    "def fibonacci(n):",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--out", default=str(ROOT / "results" / "serving_step_profile.json"))
    args = ap.parse_args()

    import numpy as np

    from railnet.embedding import q8_argmax_rows
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(
        str(ROOT / "compiled"), source_model=str(ROOT / "model_data" / "model.safetensors")
    )
    model.build_plans_ahead()
    if model._plan_thread is not None:
        model._plan_thread.join()
    q8_argmax_rows(model._lm_head, np.zeros((1, model._lm_head.hidden)), wait=True)
    tok = model.get_tokenizer()
    ids = [list(tok.encode(p).ids) for p in PROMPTS]

    clock = {"linear": 0.0, "attention": 0.0}
    rail = model._rail_backend

    def timed_backend(b):
        lin = rail(b)

        def timed(short, x):
            t = time.perf_counter()
            out = lin(short, x)
            clock["linear"] += time.perf_counter() - t
            return out

        return timed

    model._rail_backend = timed_backend
    attention = model.ctx.self_attention

    def timed_attention(*a, **kw):
        t = time.perf_counter()
        out = attention(*a, **kw)
        clock["attention"] += time.perf_counter() - t
        return out

    model.ctx.self_attention = timed_attention

    rows = []
    for n in (int(c) for c in args.concurrency.split(",")):
        caches = [[None] * model.n_layers for _ in range(n)]
        pos = [len(ids[i]) for i in range(n)]
        hs = model.run_layers_multi([model.embed(ids[i]) for i in range(n)], caches, [0] * n)
        nxt = model.argmax_rows(np.vstack([h[-1:] for h in hs]))
        steps = []
        for _ in range(args.steps):
            clock["linear"] = clock["attention"] = 0.0
            t0 = time.perf_counter()
            hs = model.run_layers_multi([model.embed([int(t)]) for t in nxt], caches, pos)
            t1 = time.perf_counter()
            nxt = model.argmax_rows(np.vstack(hs))
            t2 = time.perf_counter()
            pos = [p + 1 for p in pos]
            steps.append(
                {
                    "layers_s": t1 - t0,
                    "linear_s": clock["linear"],
                    "attention_s": clock["attention"],
                    "lm_head_s": t2 - t1,
                    "step_s": t2 - t0,
                }
            )
        med = {k: statistics.median(s[k] for s in steps) for k in steps[0]}
        row = {
            "sequences": n,
            "step_ms": round(1e3 * med["step_s"], 1),
            "tokens_per_s": round(n / med["step_s"], 2),
            "linear_ms": round(1e3 * med["linear_s"], 1),
            "attention_ms": round(1e3 * med["attention_s"], 1),
            "other_layer_host_ms": round(
                1e3 * (med["layers_s"] - med["linear_s"] - med["attention_s"]), 1
            ),
            "lm_head_ms": round(1e3 * med["lm_head_s"], 1),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": f"medians of {args.steps} decode steps after each sequence's prompt; "
        "greedy; the plans and the int8 LM head built before timing; linears and attention "
        "timed by wrapping the model's rail backend and the context's self_attention",
        "cpu": {"logical_cpus": os.cpu_count()},
        "rows": rows,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
