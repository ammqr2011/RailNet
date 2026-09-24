"""How much model quality does the INT8 card path cost against BF16?

The tile grid computes W8A16: int8 weights, int16 activations, a 32-bit
saturating result (StageBInt8 clamps its 48-bit accumulator to int32). This
runs the full Gemma3 1B forward pass on the CPU with every linear replaced by
an exact emulation of that arithmetic -- the RTL co-simulations show the card
returns exactly these integers -- and compares with the BF16 model:

* weights: per-tensor scale (what compile_int8_tensor does today) or
  per-output-row scale (free on this hardware: the integer dot product is the
  same, the host multiplies each output by its own scale);
* activations: each input vector scaled so max|x| maps to A (32767 uses the
  full int16 range but risks int32 saturation on long rows; smaller A trades
  precision for headroom). Saturated outputs are counted.

Metrics per prompt, against the BF16 model: top-1 agreement and KL divergence
of the next-token distribution at the last prompt position, and greedy token
agreement over the generated continuation. Norms, attention, embedding and LM
head stay in float64 (they run on the host).

This measures the INT8 hardware path, not RailNet's lossless BF16 path (whose
exactness is established separately). Run: python research/int8_quality.py
Writes results/int8_quality.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1
PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "def fibonacci(n):",
]


class Int8Linears:
    """Per-(layer, role) int8 weights and scales, built lazily from the BF16 source."""

    def __init__(self, model, per_row: bool):
        self.model, self.per_row, self.cache = model, per_row, {}

    def get(self, layer: int, role: str):
        key = (layer, role)
        if key not in self.cache:
            w = self.model._dense_weight(layer, role)  # float64, exact BF16 values
            if self.per_row:
                s = np.max(np.abs(w), axis=1) / 127.0
                s[s == 0] = 1.0
                q = np.clip(np.round(w / s[:, None]), -128, 127).astype(np.int8)
            else:
                s = float(np.max(np.abs(w))) / 127.0 or 1.0
                q = np.clip(np.round(w / s), -128, 127).astype(np.int8)
            self.cache[key] = (q, s)
        return self.cache[key]


def int8_backend(model, weights: Int8Linears, act_max: int, stats: dict):
    def make(b: int):
        def lin(short: str, x: np.ndarray) -> np.ndarray:
            q, s = weights.get(b, short)
            xs = np.max(np.abs(x), axis=1, keepdims=True) / act_max
            xs[xs == 0] = 1.0
            x16 = np.clip(np.round(x / xs), -32768, 32767)
            # Integer products fit float64 exactly (|sum| < 2^53), so BLAS gives
            # the exact integer dot product the card computes.
            acc = x16 @ q.T.astype(np.float64)
            sat = (acc > INT32_MAX) | (acc < INT32_MIN)
            stats["saturated"] += int(sat.sum())
            stats["outputs"] += int(acc.size)
            acc = np.clip(acc, INT32_MIN, INT32_MAX)
            return acc * xs * (s[None, :] if np.ndim(s) else s)

        return lin

    return make


def next_token_stats(ref_logits, logits):
    p = np.exp(ref_logits - ref_logits.max()); p /= p.sum()
    q = np.exp(logits - logits.max()); q /= q.sum()
    kl = float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30))))
    return {"top1_match": bool(np.argmax(ref_logits) == np.argmax(logits)), "kl": kl}


def generate(model, ids, steps, backend_name):
    caches = [None] * model.n_layers
    h, caches = model.run_layers(model.embed(ids), caches, 0, backend=backend_name)
    first = model.logits(h)
    out, pos, tok = [], len(ids), int(np.argmax(first))
    for _ in range(steps):
        out.append(tok)
        h, caches = model.run_layers(model.embed([tok]), caches, pos, backend=backend_name)
        pos += 1
        tok = int(np.argmax(model.logits(h)))
    return first, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "int8_quality.json"))
    args = ap.parse_args()

    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.from_source(args.model)
    tok = model.get_tokenizer()
    base_backend = model._backend

    variants = {
        "per-tensor weights, A=32767": (False, 32767),
        "per-row weights, A=32767": (True, 32767),
        "per-row weights, A=4096": (True, 4096),
    }
    weight_sets = {False: Int8Linears(model, False), True: Int8Linears(model, True)}
    registry = {}
    stats = {name: {"saturated": 0, "outputs": 0} for name in variants}
    for name, (per_row, amax) in variants.items():
        registry[name] = int8_backend(model, weight_sets[per_row], amax, stats[name])
    model._backend = lambda n: registry[n] if n in registry else base_backend(n)

    rows = []
    t0 = time.perf_counter()
    for prompt in PROMPTS:
        ids = list(tok.encode(prompt).ids)
        ref_first, ref_tokens = generate(model, ids, args.steps, "dense")
        row = {"prompt": prompt, "bf16_text": tok.decode(ref_tokens), "variants": {}}
        for name in variants:
            first, tokens = generate(model, ids, args.steps, name)
            agree = sum(a == b for a, b in zip(ref_tokens, tokens))
            row["variants"][name] = {
                **next_token_stats(ref_first, first),
                "greedy_tokens_matching": f"{agree}/{len(ref_tokens)}",
                "text": tok.decode(tokens),
            }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = {}
    for name in variants:
        vs = [r["variants"][name] for r in rows]
        summary[name] = {
            "top1_match": f"{sum(v['top1_match'] for v in vs)}/{len(vs)}",
            "mean_kl": round(float(np.mean([v["kl"] for v in vs])), 5),
            "greedy_tokens_matching": f"{sum(int(v['greedy_tokens_matching'].split('/')[0]) for v in vs)}/"
                                      f"{len(vs) * args.steps}",
            "saturated_outputs": f"{stats[name]['saturated']}/{stats[name]['outputs']}",
        }
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "model": "Gemma3 1B",
        "emulation": "every linear: int8 weights x int16 activations, int32-saturated, dequantized on "
                     "the host; everything else float64",
        "prompts": len(PROMPTS),
        "greedy_steps": args.steps,
        "summary": summary,
        "per_prompt": rows,
        "wall_s": round(time.perf_counter() - t0, 1),
        "evidence_tier": "MEASURED on CPU (emulation of the card's integer arithmetic, which the RTL "
                         "co-simulations match exactly)",
        "notes": "Few prompts: this is an indication, not a benchmark score. INT8 quality is a property "
                 "of the INT8 hardware path; RailNet's BF16 path is lossless by construction.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
