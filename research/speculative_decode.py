"""Speculative (prompt-lookup) decoding on Gemma3 1B: tokens per verification pass, measured.

railnet/runtime/speculative.py guesses the next few tokens from the text so far and verifies
them with the last real token as one chunk -- on a batched card (batch=B), one pass for up to
B tokens. How many tokens a pass yields depends on the text. This runs real prompts through
the exact CPU path (backend "rail", whose tokens are the card's: CLM-61) with plain greedy
``generate`` and with ``generate_speculative`` at draft = B - 1 for B = 2 and 4, checks that
the tokens are identical, and reports verification passes, guesses kept and tokens per
pass. On a card that takes B tokens per pass at the cost of one (overlapped passes, every
Gemma3 1B layer: results/card_batched_passes.json), tokens per pass is the decode speed-up
for one sequence.

    python research/speculative_decode.py [--new 48] -> results/speculative_decode.json

MEASURED (acceptance, on the exact CPU path; greedy tokens identical by construction and
checked) + MODELLED (the card speed-up: tokens per pass times the measured pass cost ratio).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = {
    "fact": "The capital of France is",
    "list": "Here are the days of the week: Monday, Tuesday,",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "repeat": "Repeat after me exactly: the quick brown fox jumps over the lazy dog. "
    "The quick brown fox",
    "story": "Once upon a time, in a small village by the sea, there lived",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--new", type=int, default=48, help="new tokens per prompt")
    ap.add_argument("--batches", default="2,4", help="card tokens per pass (draft = B - 1)")
    ap.add_argument(
        "--plans",
        action="store_true",
        help="build the exact kernel's v3 plans (faster, several GB more memory; same bits)",
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "speculative_decode.json"))
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]

    from railnet.runtime.generation import generate
    from railnet.runtime.speculative import generate_speculative
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(args.artifact, source_model=args.model)
    tok = model.get_tokenizer()
    passes = json.loads((ROOT / "results" / "card_batched_passes.json").read_text())
    cost = {
        (r["batch"], r["overlap"]): r["layer_cycles"] / r["weight_passes_per_linear"]
        for r in passes["runs"]
    }
    report: dict = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": Path(args.artifact).name,
        "new_tokens": args.new,
        "prompts": {},
    }
    totals = {b: {"passes": 0, "tokens": 0, "drafted": 0, "accepted": 0} for b in batches}
    all_same = True
    for name, text in PROMPTS.items():
        t0 = time.perf_counter()
        plain = generate(
            model,
            text,
            max_new_tokens=args.new,
            tokenizer=tok,
            backend="rail",
            plans_ahead=args.plans,
        )
        row: dict = {
            "prompt": text,
            "text": plain.get("text"),
            "tokens": len(plain["tokens"]),
            "plain_s": round(time.perf_counter() - t0, 1),
        }
        for b in batches:
            t1 = time.perf_counter()
            spec = generate_speculative(
                model, text, max_new_tokens=args.new, tokenizer=tok, backend="rail", draft=b - 1
            )
            same = spec["tokens"] == plain["tokens"]
            all_same &= same
            n_passes = 1 + spec["steps"]  # the prefill's first token, then one per chunk
            row[f"batch_{b}"] = {
                "identical_to_generate": same,
                "verification_passes": spec["steps"],
                "drafted": spec["drafted"],
                "accepted": spec["accepted"],
                "tokens_per_pass": round(len(spec["tokens"]) / n_passes, 3),
                "wall_s": round(time.perf_counter() - t1, 1),
            }
            tt = totals[b]
            tt["passes"] += n_passes
            tt["tokens"] += len(spec["tokens"])
            tt["drafted"] += spec["drafted"]
            tt["accepted"] += spec["accepted"]
        report["prompts"][name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "text"}), flush=True)

    summary = {}
    for b, tt in totals.items():
        per_pass = tt["tokens"] / tt["passes"]
        # a pass of the B-token overlapped card against one token per pass of the B = 1
        # overlapped card, from the measured layer cycles
        pass_ratio = cost[(1, True)] / cost[(b, True)] if (b, True) in cost else None
        summary[f"batch_{b}"] = {
            "draft": b - 1,
            "tokens": tt["tokens"],
            "passes": tt["passes"],
            "tokens_per_pass": round(per_pass, 3),
            "guesses_kept": round(tt["accepted"] / max(1, tt["drafted"]), 3),
            "card_pass_cost_vs_batch1_overlapped": None
            if pass_ratio is None
            else round(1 / pass_ratio, 3),
            "modelled_decode_speedup_vs_batch1_overlapped_card": None
            if pass_ratio is None
            else round(per_pass * pass_ratio, 3),
        }
    report["summary"] = summary
    report["all_identical_to_generate"] = all_same
    report["evidence_tier"] = (
        "MEASURED (tokens per verification pass on the exact CPU path, identical tokens "
        "checked) + MODELLED (card decode speed-up from the measured pass cycles)"
    )
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"-> {args.out}")
    return 0 if all_same else 1


if __name__ == "__main__":
    raise SystemExit(main())
