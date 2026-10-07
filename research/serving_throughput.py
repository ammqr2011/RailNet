"""Gemma3 1B served to several users at once on the exact CPU path (railnet/runtime/serving.py).

N requests at a time (N = 1, 2, 4, 8), each 32 new tokens from its own prompt (greedy and
sampled alternating, sampled ones with their own seeds), through the continuous-batching
engine; then every request alone through ``generate()``. Reported per N: aggregate tokens
per second, per-request tokens per second, time to first token, and whether every request
got exactly the tokens it gets alone (batch invariance).

    python research/serving_throughput.py [--tokens 32] -> results/serving_throughput.json

MEASURED on CPU (this container; run it with nothing else running).
"""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--max-step-tokens", type=int, default=32, help="0: unbounded")
    ap.add_argument("--out", default=str(ROOT / "results" / "serving_throughput.json"))
    args = ap.parse_args()

    from railnet.runtime.serving import Engine, Request
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(
        str(ROOT / "compiled"), source_model=str(ROOT / "model_data" / "model.safetensors")
    )
    tok = model.get_tokenizer()
    ids = [list(tok.encode(p).ids) for p in PROMPTS]

    def sampling(i: int) -> dict:
        return (
            {} if i % 2 == 0 else {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "seed": 1000 + i}
        )

    engine = Engine(
        model,
        max_batch=max(int(c) for c in args.concurrency.split(",")),
        max_step_tokens=args.max_step_tokens or 10**9,
    )
    # warm up: plans built (or mapped from the plan cache), the int8 LM head copy built
    if model._plan_thread is not None:
        model._plan_thread.join()
    from railnet.embedding import q8_argmax_rows

    import numpy as np
    from _host import cpu_info

    q8_argmax_rows(model._lm_head, np.zeros((1, model._lm_head.hidden)), wait=True)
    engine.generate(ids[0], max_tokens=2)

    rows = []
    served: dict = {}
    for n in (int(c) for c in args.concurrency.split(",")):
        reqs = [Request(ids[i], max_tokens=args.tokens, **sampling(i)) for i in range(n)]
        t0 = time.perf_counter()
        for r in reqs:
            engine.submit(r)
        for r in reqs:
            r.wait()
        wall = time.perf_counter() - t0
        toks = sum(len(r.tokens) for r in reqs)
        for i, r in enumerate(reqs):
            served.setdefault(i, r.tokens)
            assert served[i] == r.tokens, "a request's tokens changed with the batch size"
        row = {
            "concurrent_requests": n,
            "tokens": toks,
            "wall_s": round(wall, 2),
            "aggregate_tok_s": round(toks / wall, 2),
            "per_request_tok_s": round(
                statistics.median(len(r.tokens) / (r.finished_at - r.submitted) for r in reqs), 2
            ),
            "median_ttft_s": round(
                statistics.median(r.first_token_at - r.submitted for r in reqs), 2
            ),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    engine.close()

    # every request alone, through generate()
    alone = {}
    for i in served:
        kw = sampling(i)
        alone[i] = model.generate(ids[i], max_new_tokens=args.tokens, **kw)["tokens"]
    invariant = all(alone[i] == served[i] for i in served)
    base = rows[0]["aggregate_tok_s"]
    for r in rows:
        r["speedup_vs_one"] = round(r["aggregate_tok_s"] / base, 2)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "max_step_tokens": args.max_step_tokens or "unbounded",
        "method": f"{args.tokens} new tokens per request, greedy and sampled (temperature 0.8, "
        "top-k 40, top-p 0.95, a seed each) alternating, all submitted at once; the plans and "
        "the int8 LM head built before timing; tokens compared with generate() alone",
        "cpu": cpu_info(),
        "rows": rows,
        "same_tokens_as_alone": invariant,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"same_tokens_as_alone": invariant}), f"-> {args.out}")
    return 0 if invariant else 1


if __name__ == "__main__":
    raise SystemExit(main())
