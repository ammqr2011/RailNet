"""The exact card's arithmetic on Gemma3 1B over many prompts and a whole passage.

research/bf16w_card_quality.py compared the card with the exact CPU result on three prompts
(CLM-36): the card emulator took an hour for them. With the native emulator
(railnet_exact_linear_f32: the same bits, ~60x faster) this measures it at scale:

* **greedy decoding**, 24 prompts x 32 new tokens: every linear on the card
  (Bf16wCardEmulator, bit-exact to the card RTL) against the exact CPU path (backend
  "rail", the BF16 weights' exact product in float64, CLM-23); identical continuations,
  matching tokens, and at each prompt's end the logits on different BF16 bits, KL and
  top-1;
* **a whole passage, teacher-forced**: the opening of *Alice's Adventures in Wonderland*
  (public domain), every position's next-token distribution on the card and on the CPU:
  perplexity of each, top-1 agreement, KL, logits on different BF16 bits.

The card quantizes each activation vector to 32-bit block fixed point and rounds each
linear's output to float32 once; everything else (norms, attention, embedding, LM head)
is the host's float64, as on a board.

    python research/card_quality_wide.py [--steps 32] -> results/card_quality_wide.json
    python research/card_quality_wide.py --card int8 -> results/card_quality_wide_int8.json

``--card int8``: the INT8 card instead (CLM-29's per-row variant: int8 weights with one
scale per output row, int16 activations with one scale per vector, int32-saturated sums,
dequantized on the host -- the integers the INT8 card RTL returns).

MEASURED on CPU (bit-exact emulation of the card's arithmetic; the RTL equals it on all of
Gemma3 1B, CLM-61).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "def fibonacci(n):",
    "The three primary colors are",
    "In 1969, the first humans to walk on the Moon were",
    "import numpy as np\n\ndef softmax(x):",
    "The chemical formula for table salt is",
    "Photosynthesis is the process by which",
    "A haiku about autumn:\n",
    "Translate to French: 'Good morning, how are you?'\n",
    "The largest planet in our solar system is",
    "To make a cup of tea, first",
    "SELECT name, age FROM users WHERE",
    "The theory of relativity was developed by",
    "Türkiye'nin başkenti",
    "Die Hauptstadt von Deutschland ist",
    "2 + 2 = 4, 3 + 3 = 6, 4 + 4 =",
    "Once upon a time, in a small village by the sea, there lived",
    "The mitochondria is often called",
    "Here is a list of fruits: apple, banana,",
    "The quick brown fox jumps over",
    "Q: What is the boiling point of water in Fahrenheit?\nA:",
    "<html>\n<head>\n<title>",
    "The most important rule of machine learning is",
]

# Lewis Carroll, Alice's Adventures in Wonderland (1865), chapter I -- public domain
PASSAGE = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, and of "
    "having nothing to do: once or twice she had peeped into the book her sister was "
    "reading, but it had no pictures or conversations in it, 'and what is the use of a "
    "book,' thought Alice 'without pictures or conversations?' So she was considering in "
    "her own mind (as well as she could, for the hot day made her feel very sleepy and "
    "stupid), whether the pleasure of making a daisy-chain would be worth the trouble of "
    "getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran "
    "close by her. There was nothing so very remarkable in that; nor did Alice think it so "
    "very much out of the way to hear the Rabbit say to itself, 'Oh dear! Oh dear! I shall "
    "be late!' (when she thought it over afterwards, it occurred to her that she ought to "
    "have wondered at this, but at the time it all seemed quite natural); but when the "
    "Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then "
    "hurried on, Alice started to her feet, for it flashed across her mind that she had "
    "never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of "
    "it, and burning with curiosity, she ran across the field after it, and fortunately was "
    "just in time to see it pop down a large rabbit-hole under the hedge."
)


class Int8PerRowCard:
    """The INT8 card's arithmetic on the checkpoint's weights: per-row int8 weights (scale
    max |row| / 127), per-vector int16 activations (scale max |x| / act_max), the exact
    integer dot product saturated to int32, dequantized on the host
    (railnet/runtime/card_emulator.py: quantize_activations, dequantize)."""

    def __init__(self, model_file: str, act_max: int = 32767):
        self.model_file, self.act_max = model_file, act_max
        self._w: dict = {}
        self.saturated = self.outputs = 0

    def _weights(self, name: str):
        if name not in self._w:
            from railnet.embedding import _bits_to_f64
            from railnet.safetensors_reader import read_tensor_bits

            raw, shape, fmt = read_tensor_bits(name, model_file=self.model_file)
            w = _bits_to_f64(np.asarray(raw).reshape(shape), fmt)
            s = np.max(np.abs(w), axis=1) / 127.0
            s[s == 0] = 1.0
            self._w[name] = (np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8), s)
        return self._w[name]

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        from railnet.runtime.card_emulator import (
            INT32_MAX,
            INT32_MIN,
            dequantize,
            quantize_activations,
        )

        q, s = self._weights(name)
        x16, xs = quantize_activations(x, self.act_max)
        acc = x16 @ q.T.astype(np.float64)  # exact: |sums| < 2^53
        sat = (acc > INT32_MAX) | (acc < INT32_MIN)
        self.saturated += int(sat.sum())
        self.outputs += int(acc.size)
        y = dequantize(np.clip(acc, INT32_MIN, INT32_MAX), xs, s)
        return y[0] if np.ndim(x) == 1 else y


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def _kl(ref: np.ndarray, got: np.ndarray) -> float:
    lp, lq = _log_softmax(ref), _log_softmax(got)
    return float(np.sum(np.exp(lp) * (lp - lq)))


def _bf16_differ(a: np.ndarray, b: np.ndarray) -> int:
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits

    return int(
        np.count_nonzero(
            fp32_array_to_bf16_bits(np.asarray(a, dtype=np.float32))
            != fp32_array_to_bf16_bits(np.asarray(b, dtype=np.float32))
        )
    )


def _greedy(model, ids, steps, backend):
    caches: list = [None] * model.n_layers
    h, _ = model.run_layers(model.embed(ids), caches, 0, backend=backend)
    first = model.logits(h)
    out, pos, tok = [], len(ids), int(np.argmax(first))
    for _ in range(steps):
        out.append(tok)
        h, _ = model.run_layers(model.embed([tok]), caches, pos, backend=backend)
        pos += 1
        tok = int(np.argmax(model.logits(h)))
    return first, out


def _position_logits(model, ids, backend):
    """Every position's next-token logits for ``ids`` in one prefill."""
    caches: list = [None] * model.n_layers
    h, _ = model.run_layers(model.embed(ids), caches, 0, backend=backend)
    return model.logits_rows(h)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--card", choices=("bf16w", "int8"), default="bf16w")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    suffix = "" if args.card == "bf16w" else "_int8"
    args.out = args.out or str(ROOT / "results" / f"card_quality_wide{suffix}.json")

    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(args.artifact, source_model=args.model)
    card = Bf16wCardEmulator(args.model) if args.card == "bf16w" else Int8PerRowCard(args.model)
    model.attach_card(card)
    tok = model.get_tokenizer()
    t0 = time.perf_counter()

    rows = []
    for prompt in PROMPTS[: args.prompts]:
        ids = list(tok.encode(prompt).ids)
        ref_first, ref = _greedy(model, ids, args.steps, "rail")
        first, got = _greedy(model, ids, args.steps, "card")
        diverge = next((i for i, (a, b) in enumerate(zip(ref, got)) if a != b), None)
        row = {
            "prompt": prompt,
            "cpu_exact_text": tok.decode(ref),
            "card_text": tok.decode(got),
            "identical_continuation": diverge is None,
            "first_divergence": diverge,
            "tokens_matching": sum(a == b for a, b in zip(ref, got)),
            "prompt_end_logits_on_different_bf16_bits": _bf16_differ(first, ref_first),
            "prompt_end_kl": _kl(ref_first, first),
            "prompt_end_top1_match": bool(np.argmax(first) == np.argmax(ref_first)),
            "max_abs_logit_difference": float(np.max(np.abs(first - ref_first))),
        }
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if "text" not in k}), flush=True)

    ids = list(tok.encode(PASSAGE).ids)
    ref_l = _position_logits(model, ids, "rail")
    got_l = _position_logits(model, ids, "card")
    nxt = np.array(ids[1:])
    ref_lp = np.array([_log_softmax(z)[t] for z, t in zip(ref_l[:-1], nxt)])
    got_lp = np.array([_log_softmax(z)[t] for z, t in zip(got_l[:-1], nxt)])
    kls = np.array([_kl(r, g) for r, g in zip(ref_l, got_l)])
    passage = {
        "tokens": len(ids),
        "perplexity_cpu_exact": float(np.exp(-ref_lp.mean())),
        "perplexity_card": float(np.exp(-got_lp.mean())),
        "top1_agreement": f"{int(np.sum(ref_l.argmax(1) == got_l.argmax(1)))}/{len(ids)}",
        "mean_kl": float(kls.mean()),
        "max_kl": float(kls.max()),
        "logits_on_different_bf16_bits": f"{_bf16_differ(got_l, ref_l)}/{ref_l.size}",
        "max_abs_logit_difference": float(np.max(np.abs(got_l - ref_l))),
    }
    print(json.dumps(passage), flush=True)

    n = len(rows)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "model": "Gemma3 1B",
        "card": "every linear through Bf16wCardEmulator (32-bit block-fixed activations, exact "
        "sum of the BF16 weights, rounded once to float32 -- the card RTL's bits)"
        if args.card == "bf16w"
        else "every linear through the INT8 card's arithmetic (per-row int8 weights, per-vector "
        "int16 activations, int32-saturated sums, dequantized on the host)",
        "reference": "the exact CPU path (backend 'rail': the BF16 weights' exact product in "
        "float64; matches the dense forward at BF16 bits, CLM-23)",
        "greedy": {
            "prompts": n,
            "new_tokens_per_prompt": args.steps,
            "identical_continuations": f"{sum(r['identical_continuation'] for r in rows)}/{n}",
            "tokens_matching": f"{sum(r['tokens_matching'] for r in rows)}/{n * args.steps}",
            "prompt_end_top1_match": f"{sum(r['prompt_end_top1_match'] for r in rows)}/{n}",
            "prompt_end_mean_kl": float(np.mean([r["prompt_end_kl"] for r in rows])),
            "prompt_end_logits_on_different_bf16_bits": f"{sum(r['prompt_end_logits_on_different_bf16_bits'] for r in rows)}/{n * 262144}",
        },
        "passage": passage,
        "per_prompt": rows,
        "wall_s": round(time.perf_counter() - t0, 1),
        "evidence_tier": "MEASURED on CPU (bit-exact emulation of the card's arithmetic)",
    }
    if args.card == "int8":
        report["int32_saturated_outputs"] = f"{card.saturated}/{card.outputs}"
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(report["greedy"], indent=2))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
