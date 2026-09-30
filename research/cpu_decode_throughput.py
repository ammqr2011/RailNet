"""Decoding Gemma3 1B on the exact CPU path: one sequence, speculatively, and several at once.

The exact kernel (v3) walks a layer's plan whatever the number of activation rows, so a call
with several rows costs about what a call with one does. Two ways to use that, both giving
exactly the tokens of plain greedy decoding:

* speculative verification (railnet/runtime/speculative.py): the last token and a few
  guessed ones (prompt lookup) as one chunk per step;
* several sequences at once (railnet/runtime/batched_generation.py, backend "rail"): every
  sequence's row in one kernel call per linear, one LM head pass per step.

This times each against plain ``generate`` on the same prompts, after the plans are built
(steady state: the first token's prefill is timed apart), and checks the tokens.

    python research/cpu_decode_throughput.py [--new 48] -> results/cpu_decode_throughput.json

MEASURED on this repository's CPU (the machine's core count and memory bandwidth set the
absolute numbers).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = [
    "The capital of France is",
    "Here are the days of the week: Monday, Tuesday,",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Once upon a time, in a small village by the sea, there lived",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--new", type=int, default=48)
    ap.add_argument("--draft", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "cpu_decode_throughput.json"))
    args = ap.parse_args()

    from railnet.runtime.batched_generation import generate_batch
    from railnet.runtime.generation import generate
    from railnet.runtime.speculative import generate_speculative
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(args.artifact, source_model=args.model)
    tok = model.get_tokenizer()
    model.preload()
    plans = model.build_plans_ahead()
    if plans is not None:
        plans.join()  # steady state: every layer's v3 plan built
    generate(model, "warm", max_new_tokens=2, tokenizer=tok, backend="rail")

    plain, spec, rows = {}, {}, []
    t_plain = t_spec = 0.0
    n_plain = n_spec = 0
    for p in PROMPTS:
        t0 = time.perf_counter()
        a = generate(model, p, max_new_tokens=args.new, tokenizer=tok, backend="rail")
        dt_a = time.perf_counter() - t0
        t1 = time.perf_counter()
        b = generate_speculative(
            model, p, max_new_tokens=args.new, tokenizer=tok, backend="rail", draft=args.draft
        )
        dt_b = time.perf_counter() - t1
        plain[p], spec[p] = a["tokens"], b["tokens"]
        t_plain += dt_a
        t_spec += dt_b
        n_plain += len(a["tokens"])
        n_spec += len(b["tokens"])
        rows.append(
            {
                "prompt": p,
                "tokens": len(a["tokens"]),
                "plain_s": round(dt_a, 2),
                "speculative_s": round(dt_b, 2),
                "speculative_identical": a["tokens"] == b["tokens"],
                "verification_passes": b["steps"],
            }
        )
        print(json.dumps(rows[-1]), flush=True)

    t2 = time.perf_counter()
    together = generate_batch(
        model, PROMPTS, max_new_tokens=args.new, tokenizer=tok, backend="rail"
    )
    t_batch = time.perf_counter() - t2
    batch_identical = [r["tokens"] for r in together["results"]] == [plain[p] for p in PROMPTS]
    n_batch = sum(len(r["tokens"]) for r in together["results"])

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "cpu": {"logical_cpus": os.cpu_count()},
        "new_tokens_per_prompt": args.new,
        "note": "each run includes its prompt's prefill and first token; plans built beforehand",
        "plain": {
            "tokens": n_plain,
            "seconds": round(t_plain, 2),
            "tok_s": round(n_plain / t_plain, 2),
        },
        "speculative": {
            "draft": args.draft,
            "tokens": n_spec,
            "seconds": round(t_spec, 2),
            "tok_s": round(n_spec / t_spec, 2),
            "speedup": round((n_spec / t_spec) / (n_plain / t_plain), 2),
            "all_identical": all(r["speculative_identical"] for r in rows),
        },
        "four_sequences_together": {
            "tokens": n_batch,
            "seconds": round(t_batch, 2),
            "tok_s": round(n_batch / t_batch, 2),
            "speedup": round((n_batch / t_batch) / (n_plain / t_plain), 2),
            "all_identical": batch_identical,
        },
        "per_prompt": rows,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("plain", "speculative", "four_sequences_together")}, indent=2
        )
    )
    print(f"-> {args.out}")
    ok = report["speculative"]["all_identical"] and batch_identical
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
