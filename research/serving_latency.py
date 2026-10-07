"""How long users already generating wait for their next token when a long prompt arrives.

Gemma3 1B on the exact CPU path: four requests decoding (32 new tokens each, greedy);
once each has its first tokens, a request with a 256-token prompt arrives. Measured for
each step budget (``Engine(max_step_tokens=...)``; "unbounded" runs the whole prompt in one
step, as the engine did before the budget): the four requests' longest gap between two
tokens, their median gap, the long request's time to first token, and whether every
request got the tokens it gets alone.

    python research/serving_latency.py -> results/serving_latency.json

MEASURED on CPU (this container; run it with nothing else running).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = [
    "The capital of Turkey is",
    "Write a short poem about the sea.",
    "Explain why the sky is blue in one sentence.",
    "List three prime numbers:",
]
LONG = (
    "Summarize the following passage in one sentence. "
    + "The river rose through the night, and by morning the low fields were under water; "
    "the farmers moved their animals to the hill, and the town opened the school for "
    "the families whose houses stood nearest the bank. " * 6
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--budgets", default="0,32,16")  # 0: unbounded
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--out", default=str(ROOT / "results" / "serving_latency.json"))
    args = ap.parse_args()

    import numpy as np
    from _host import cpu_info

    from railnet.embedding import q8_argmax_rows
    from railnet.runtime.serving import Engine, Request
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(
        str(ROOT / "compiled"), source_model=str(ROOT / "model_data" / "model.safetensors")
    )
    tok = model.get_tokenizer()
    ids = [list(tok.encode(p).ids) for p in PROMPTS]
    long_ids = list(tok.encode(LONG).ids)[:256]
    model.build_plans_ahead()
    if model._plan_thread is not None:
        model._plan_thread.join()
    q8_argmax_rows(model._lm_head, np.zeros((1, model._lm_head.hidden)), wait=True)

    rows = []
    served = []
    for budget in (int(b) for b in args.budgets.split(",")):
        engine = Engine(model, max_batch=8, max_step_tokens=budget or 10**9)
        engine.generate(ids[0], max_tokens=2)  # warm
        stamps: dict = {i: [] for i in range(len(ids))}
        ready = threading.Event()  # set by the engine's thread: never block it

        def on_token(i):
            def f(q, t):
                stamps[i].append(time.perf_counter())
                if all(len(v) >= 2 for v in stamps.values()):
                    ready.set()

            return f

        reqs = [
            engine.submit(Request(p, max_tokens=args.tokens, on_token=on_token(i)))
            for i, p in enumerate(ids)
        ]
        assert ready.wait(600)  # every short request has two tokens
        long_req = engine.submit(Request(long_ids, max_tokens=4))
        for r in reqs + [long_req]:
            r.wait()
        engine.close()
        arrived = long_req.submitted
        gaps_after = [
            b - a
            for i in stamps
            for a, b in zip(stamps[i], stamps[i][1:])
            if b > arrived and len(stamps[i]) > 2
        ]
        row = {
            "max_step_tokens": budget or "unbounded",
            "long_prompt_tokens": len(long_ids),
            "max_gap_s": round(max(gaps_after), 2),
            "median_gap_s": round(statistics.median(gaps_after), 2),
            "long_request_ttft_s": round(long_req.first_token_at - long_req.submitted, 2),
            "max_step_rows": engine.stats["max_step_rows"],
        }
        served.append([r.tokens for r in reqs + [long_req]])
        rows.append(row)
        print(json.dumps(row), flush=True)

    alone = [model.generate(p, max_new_tokens=args.tokens)["tokens"] for p in ids]
    alone.append(model.generate(long_ids, max_new_tokens=4)["tokens"])
    for row, got in zip(rows, served):
        row["same_tokens_as_alone"] = got == alone
    same = all(got == alone for got in served)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": f"four greedy requests of {args.tokens} new tokens; when each has two, a "
        "request with a 256-token prompt (4 new tokens) arrives; gaps between consecutive "
        "tokens of the four after it arrived; the plans and the int8 LM head built before",
        "cpu": cpu_info(),
        "rows": rows,
        "same_tokens_as_alone": same,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"same_tokens_as_alone": same}), f"-> {args.out}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
