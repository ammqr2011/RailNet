"""The whole Gemma3 1B model through the BF16-weight card's arithmetic, against the exact CPU result.

Every linear runs as the BF16-weight card computes it (railnet/runtime/bf16w_card_emulator.py:
the model's exact BF16 weights, 32-bit block-fixed activations, the exact sum rounded once
to float32 -- bit for bit what the RTL returns); norms, attention, embedding and LM head
stay in float64 on the host, as they would with a card. The reference is the dense float64
forward pass, which the exact rail path matches at BF16 bits (0 / 262,144 logits differ,
CLM-23). research/int8_quality.py measures the INT8 card the same way.

Per prompt: how many of the 262,144 prompt-end logits land on different BF16 bits (the
metric the rail path is held to), the largest logit difference, top-1 agreement, KL, and
greedy tokens over the continuation.

    python research/bf16w_card_quality.py [--steps 8]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT))

from int8_quality import PROMPTS, generate, next_token_stats  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--out", default=str(ROOT / "results" / "bf16w_card_quality.json"))
    args = ap.parse_args()

    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.from_source(args.model)
    model.attach_card(Bf16wCardEmulator(args.model))
    tok = model.get_tokenizer()

    rows = []
    t0 = time.perf_counter()
    for prompt in PROMPTS[: args.prompts]:
        ids = list(tok.encode(prompt).ids)
        ref_first, ref_tokens = generate(model, ids, args.steps, "dense")
        first, tokens = generate(model, ids, args.steps, "card")
        diff_bits = int(np.count_nonzero(fp32_array_to_bf16_bits(first.astype(np.float32))
                                         != fp32_array_to_bf16_bits(ref_first.astype(np.float32))))
        agree = sum(a == b for a, b in zip(ref_tokens, tokens))
        row = {
            "prompt": prompt,
            "reference_text": tok.decode(ref_tokens),
            "card_text": tok.decode(tokens),
            "logits_on_different_bf16_bits": f"{diff_bits}/{first.size}",
            "max_abs_logit_difference": float(np.max(np.abs(first - ref_first))),
            **next_token_stats(ref_first, first),
            "greedy_tokens_matching": f"{agree}/{len(ref_tokens)}",
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    total_bits = sum(int(r["logits_on_different_bf16_bits"].split("/")[0]) for r in rows)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "model": "Gemma3 1B",
        "emulation": "every linear: exact BF16 weights x 32-bit block-fixed activations, exact sum rounded "
                     "once to float32 (Bf16wCardEmulator, bit-exact to the RTL's golden model); the rest float64",
        "reference": "dense float64 forward pass (matches the exact rail path at BF16 bits, CLM-23)",
        "prompts": len(rows),
        "greedy_steps": args.steps,
        "summary": {
            "top1_match": f"{sum(r['top1_match'] for r in rows)}/{len(rows)}",
            "mean_kl": float(np.mean([r["kl"] for r in rows])),
            "greedy_tokens_matching": f"{sum(int(r['greedy_tokens_matching'].split('/')[0]) for r in rows)}/"
                                      f"{len(rows) * args.steps}",
            "logits_on_different_bf16_bits": f"{total_bits}/{sum(int(r['logits_on_different_bf16_bits'].split('/')[1]) for r in rows)}",
            "max_abs_logit_difference": max(r["max_abs_logit_difference"] for r in rows),
        },
        "per_prompt": rows,
        "wall_s": round(time.perf_counter() - t0, 1),
        "evidence_tier": "MEASURED on CPU (bit-exact emulation of the card's arithmetic)",
        "notes": "Few prompts: an indication, not a benchmark score. Compare results/int8_quality.json "
                 "for the INT8 card on the same prompts.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
