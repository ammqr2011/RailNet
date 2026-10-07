"""A multi-turn chat with and without the prefix cache: Gemma3 1B, the exact CPU path.

Five turns of one conversation through the serving engine, rendered with the model's chat
template as ``railnet serve`` renders /v1/chat/completions: every turn sends the whole
history again. Reported per turn, with the prefix cache on and off: the prompt's tokens,
how many came from the cache, the time to the first token and the turn's whole time; and
whether every turn's reply is the same both ways (and the same as ``generate()``'s).

    python research/serving_prefix_cache.py -> results/serving_prefix_cache.json

MEASURED on CPU (run it with nothing else running).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TURNS = [
    "Hi! I am planning a trip to Istanbul. What are three places I should see?",
    "Which of those is best early in the morning?",
    "How long should I plan for it?",
    "Is there a good breakfast place nearby?",
    "Thanks. Can you sum up my morning plan in two sentences?",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", type=int, default=48, help="new tokens per turn at most")
    ap.add_argument("--out", default=str(ROOT / "results" / "serving_prefix_cache.json"))
    args = ap.parse_args()

    import numpy as np
    from _host import cpu_info

    from railnet.embedding import q8_argmax_rows
    from railnet.runtime.serving import Engine
    from railnet.runtime.transformer import RailNetModel
    from railnet.serve import RailNetServer

    model = RailNetModel.load(
        str(ROOT / "compiled"), source_model=str(ROOT / "model_data" / "model.safetensors")
    )
    tok = model.get_tokenizer()
    tc = json.loads((ROOT / "model_data" / "tokenizer_config.json").read_text(encoding="utf-8"))
    special = {k: tc[k] for k in ("bos_token", "eos_token") if isinstance(tc.get(k), str)}
    model.build_plans_ahead()
    if model._plan_thread is not None:
        model._plan_thread.join()
    q8_argmax_rows(model._lm_head, np.zeros((1, model._lm_head.hidden)), wait=True)

    runs: dict = {}
    for mode, mb in (("off", 0), ("on", 1024)):
        engine = Engine(model, max_batch=1, prefix_cache_mb=mb)
        server = RailNetServer(
            engine, tok, "gemma", chat_template=tc.get("chat_template"), special_tokens=special
        )
        messages: list = []
        turns = []
        for text in TURNS:
            messages.append({"role": "user", "content": text})
            ids = server.encode(server.render_chat(messages), special=False)
            req = engine.generate(ids, max_tokens=args.tokens)
            reply = tok.decode(req.tokens, skip_special_tokens=True).strip()
            messages.append({"role": "assistant", "content": reply})
            turns.append(
                {
                    "prompt_tokens": len(ids),
                    "cached_tokens": req.cached_tokens,
                    "new_tokens": len(req.tokens),
                    "ttft_s": round(req.first_token_at - req.submitted, 2),
                    "turn_s": round(req.finished_at - req.submitted, 2),
                    "ids": ids,
                    "tokens": req.tokens,
                }
            )
            print(
                mode,
                json.dumps({k: v for k, v in turns[-1].items() if k not in ("ids", "tokens")}),
                flush=True,
            )
        engine.close()
        runs[mode] = turns

    same = all(
        a["tokens"] == b["tokens"] and a["ids"] == b["ids"] for a, b in zip(runs["off"], runs["on"])
    )
    # the last turn alone, through generate()
    last = runs["on"][-1]
    alone = model.generate(last["ids"], max_new_tokens=args.tokens)["tokens"]
    same_as_generate = alone == last["tokens"]
    rows = []
    for i, (a, b) in enumerate(zip(runs["off"], runs["on"])):
        rows.append(
            {
                "turn": i + 1,
                "prompt_tokens": a["prompt_tokens"],
                "cached_tokens": b["cached_tokens"],
                "ttft_off_s": a["ttft_s"],
                "ttft_on_s": b["ttft_s"],
                "turn_off_s": a["turn_s"],
                "turn_on_s": b["turn_s"],
            }
        )
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": f"five turns of one conversation, at most {args.tokens} new tokens a turn, "
        "greedy, the model's chat template; the cache off, then on; the plans and the int8 "
        "LM head built before",
        "cpu": cpu_info(),
        "rows": rows,
        "total_off_s": round(sum(r["turn_off_s"] for r in rows), 1),
        "total_on_s": round(sum(r["turn_on_s"] for r in rows), 1),
        "same_tokens_on_and_off": same,
        "last_turn_same_as_generate": same_as_generate,
        "evidence_tier": "MEASURED on CPU",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "total_off_s",
                    "total_on_s",
                    "same_tokens_on_and_off",
                    "last_turn_same_as_generate",
                )
            }
        ),
        f"-> {args.out}",
    )
    return 0 if same and same_as_generate else 1


if __name__ == "__main__":
    raise SystemExit(main())
