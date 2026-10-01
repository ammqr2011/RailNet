"""The LM head's greedy token from an int8 copy of its table, exactly: Gemma3 1B.

Greedy decoding needs only the largest logit, and the LM head is bound by reading its
table (604 MB of BF16). railnet/embedding.py: Q8ArgmaxHead reads an int8 copy (302 MB)
and bounds every logit's distance from its approximation (the row's quantization residual
by Cauchy-Schwarz, plus float32 rounding); only rows whose bound reaches the best are
computed exactly. This measures, on the real model's hidden states:

* identity: the token equals argmax of the full LM head's logits for every state (prefill
  positions of several texts -- prose, code, lists, Turkish -- and greedy decode steps);
* candidates: how many rows per state had to be computed exactly;
* time: one vector (a decode step) and four (a batched step or a speculative chunk), the
  full LM head against the int8 argmax, medians over repeats.

    python research/lm_head_argmax.py -> results/lm_head_argmax.json

MEASURED on CPU (run it with nothing else running for the timings).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEXTS = [
    "Alice was beginning to get very tired of sitting by her sister on the bank, and of "
    "having nothing to do: once or twice she had peeped into the book her sister was reading",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + "
    "fibonacci(n - 2)\n\nfor i in range(10):\n    print(",
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is",
    "Türkiye'nin başkenti Ankara'dır. En kalabalık şehri ise",
    "Here is a list of fruits: apple, banana, cherry, grape, orange, pear, plum,",
]
PROMPTS = ["The capital of France is", "Once upon a time, in a small village by the sea,"]


def _median_ms(fn, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return round(1e3 * statistics.median(times), 2)


def main() -> int:
    from railnet.runtime.generation import generate
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(
        ROOT / "compiled", source_model=ROOT / "model_data" / "model.safetensors"
    )
    tok = model.get_tokenizer()
    from railnet.embedding import q8_argmax_rows

    t0 = time.perf_counter()
    # the int8 copy builds in the background on first use; here, wait for it
    q8_argmax_rows(model._lm_head, np.zeros((1, model._lm_head.hidden)), wait=True)
    build_s = time.perf_counter() - t0

    states = []
    for text in TEXTS:
        ids = list(tok.encode(text).ids)
        caches: list = [None] * model.n_layers
        h, _ = model.run_layers(model.embed(ids), caches, 0, backend="dense")
        states.extend(h[j : j + 1] for j in range(len(h)))
    for p in PROMPTS:  # decode steps: the states greedy decoding takes its tokens from
        ids = list(tok.encode(p).ids)
        caches = [None] * model.n_layers
        h, _ = model.run_layers(model.embed(ids), caches, 0, backend="dense")
        pos = len(ids)
        for _ in range(24):
            states.append(h[-1:])
            nxt = int(np.argmax(model.logits(h)))
            h, _ = model.run_layers(model.embed([nxt]), caches, pos, backend="dense")
            pos += 1
    H = np.vstack(states)

    head = model._lm_head._q8_state["head"]
    head.stats.update(calls=0, candidates=0, max_candidates=0)
    full = np.argmax(model.logits_rows(H), axis=1)
    fast = model.argmax_rows(H)
    per_call = []
    for j in range(len(H)):  # candidates per state, one at a time
        before = head.stats["candidates"]
        model.argmax_rows(H[j : j + 1])
        per_call.append(head.stats["candidates"] - before)

    one, four = H[-1:], H[-4:]
    timing = {
        "full_lm_head_1_ms": _median_ms(lambda: model.logits(one), 15),
        "int8_argmax_1_ms": _median_ms(lambda: model.next_token(one), 15),
        "full_lm_head_4_ms": _median_ms(lambda: model.logits_rows(four), 9),
        "int8_argmax_4_ms": _median_ms(lambda: model.argmax_rows(four), 9),
    }
    timing["speedup_1"] = round(timing["full_lm_head_1_ms"] / timing["int8_argmax_1_ms"], 2)
    timing["speedup_4"] = round(timing["full_lm_head_4_ms"] / timing["int8_argmax_4_ms"], 2)

    # a whole greedy decode: same tokens, end to end
    os.environ["RAILNET_LM_HEAD_Q8"] = "1"
    a = generate(model, PROMPTS[0], max_new_tokens=24, tokenizer=tok, backend="dense")
    want = []
    ids = list(tok.encode(PROMPTS[0]).ids)
    caches = [None] * model.n_layers
    h, _ = model.run_layers(model.embed(ids), caches, 0, backend="dense")
    pos = len(ids)
    while len(want) < 24:
        want.append(int(np.argmax(model.logits(h))))
        h, _ = model.run_layers(model.embed([want[-1]]), caches, pos, backend="dense")
        pos += 1

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "cpu": {"logical_cpus": os.cpu_count()},
        "table": {
            "vocab": int(head.vocab),
            "hidden": int(head.hidden),
            "bf16_mb": round(2 * head.vocab * head.hidden / 1e6, 1),
            "int8_mb": round(head.vocab * head.hidden / 1e6, 1),
            "build_s": round(build_s, 2),
        },
        "states": int(len(H)),
        "tokens_identical": f"{int(np.sum(full == fast))}/{len(H)}",
        "candidates_per_state": {
            "median": float(np.median(per_call)),
            "p90": float(np.percentile(per_call, 90)),
            "max": int(max(per_call)),
            "mean": round(float(np.mean(per_call)), 2),
        },
        "timing": timing,
        "greedy_decode_identical": a["tokens"] == want,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    out = ROOT / "results" / "lm_head_argmax.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"-> {out}")
    return 0 if report["tokens_identical"].split("/")[0] == str(len(H)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
