"""What a card leaves the host to do per token: Gemma3 1B's work outside the linears.

With a card, every linear runs there; the host still embeds the token, applies the norms,
rotates and attends over the KV cache, applies GELU, and runs the LM head over the
262,144-token vocabulary, and one sequence's token needs all of it between the card's
passes. The card throughput models (research/card_throughput_model_bf16w.py) count the
linears only. This measures the rest: decode steps with every linear answered at once by a
stand-in card (zeros of the right shape -- the host's operations cost the same whatever
the values), at several context lengths, on this machine's CPU.

    python research/host_step_cost.py [--contexts 16,256,1024] -> results/host_step_cost.json

MEASURED on CPU (this container's; a board's host differs).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _InstantCard:
    """A card whose linears cost nothing: zeros of the output shape."""

    def __init__(self, model):
        from railnet.runtime.transformer import _weight_name

        self.out = {
            _weight_name(b, role): int(c.out_features)
            for b in range(model.n_layers)
            for role, c in model._linears[b].items()
        }
        self.calls = 0

    def linear(self, name, x):
        self.calls += 1
        return np.zeros((np.atleast_2d(x).shape[0], self.out[name]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--contexts", default="16,256,1024")
    ap.add_argument("--steps", type=int, default=8, help="timed decode steps per context")
    ap.add_argument("--out", default=str(ROOT / "results" / "host_step_cost.json"))
    args = ap.parse_args()

    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(args.artifact, source_model=args.model)
    model.preload()  # also starts building the LM head's int8 copy, in the background
    from railnet.embedding import q8_argmax_rows

    # Greedy decoding's token comes from that copy (CLM-67). Wait for it: steps timed while
    # it builds would time the full LM head instead, on a CPU shared with the build.
    q8_argmax_rows(model._lm_head, np.zeros((1, model._lm_head.hidden)), wait=True)
    card = _InstantCard(model)
    model.attach_card(card)
    rows = []
    for ctx in (int(c) for c in args.contexts.split(",")):
        caches: list = [None] * model.n_layers
        ids = [2] + [9259] * (ctx - 1)
        model.run_layers(model.embed(ids), caches, 0, backend="card")  # the context
        pos, tok = ctx, 9259
        split = {"layers_ms": [], "lm_head_ms": [], "q8_next_tok_ms": []}
        calls0 = card.calls
        for _ in range(args.steps + 1):  # the first is a warm-up
            t0 = time.perf_counter()
            h, _ = model.run_layers(model.embed([tok]), caches, pos, backend="card")
            t1 = time.perf_counter()
            logits = model.logits(h)
            tok_logits = int(np.argmax(logits))
            t2 = time.perf_counter()
            tok_q8 = int(model.next_token(h))
            t3 = time.perf_counter()
            assert tok_logits == tok_q8, f"token mismatch: logits={tok_logits}, q8={tok_q8}"
            tok = tok_logits
            split["layers_ms"].append((t1 - t0) * 1e3)
            split["lm_head_ms"].append((t2 - t1) * 1e3)
            split["q8_next_tok_ms"].append((t3 - t2) * 1e3)
            pos += 1
        layers = float(np.median(split["layers_ms"][1:]))
        head = float(np.median(split["lm_head_ms"][1:]))
        q8_head = float(np.median(split["q8_next_tok_ms"][1:]))
        row = {
            "context": ctx,
            "embed_norms_attention_gelu_ms": round(layers, 2),
            "lm_head_and_argmax_ms": round(head, 2),
            "lm_head_q8_exact_ms": round(q8_head, 2),
            # what greedy decoding costs (next_token: the int8 copy); the throughput models
            # read this one
            "host_ms_per_token": round(layers + q8_head, 2),
            "host_ms_per_token_full_lm_head": round(layers + head, 2),
            "card_linear_calls_per_token": (card.calls - calls0) // (args.steps + 1),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "cpu": {
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
        },
        "method": "decode steps of Gemma3 1B with every linear answered at once (zeros): what "
        "is left is the host's per-token work; medians of the timed steps",
        "per_context": rows,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
