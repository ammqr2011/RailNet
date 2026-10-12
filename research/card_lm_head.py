"""The LM head on the card: does the card's argmax pick the host's greedy token?

Moving the LM head (Gemma3 1B's tied embedding, 262,144 x 1,152 BF16 weights, 30 % of a
token's weights) onto the card is step 6 of the main design (docs/MAIN_DESIGN.md): the
host's 15.8 ms a token goes. But the card computes a different function: it quantizes the
normed hidden state to 32-bit block fixed point and rounds each logit's exact sum to
float32 once, where the host sums the float64 hidden state in a defined order
(railnet/embedding.py, LM_HEAD_ORDER_VERSION) and takes the exact argmax (CLM-67). This
measures whether the two agree on the greedy token, in greedy decoding with every linear
on the card (Bf16wCardEmulator, bit-exact to the card RTL) over the prompts of
research/card_quality_wide.py: at every step the host's token and the argmax of the card's
logits (the first index on a tie, as the card's argmax would), the card's top-2 gap, and
where they differ, both logits of both tokens. Decoding continues with the host's token,
so both see the same states. And the exact protocol (railnet/runtime/card_lm_head.py): at
k = 4, 8, 16 and 32, whether the card's top-k unit and the error bound certify the step,
how many candidates the host computes exactly, and that the certified token is the host's.

    python research/card_lm_head.py [--prompts 24] [--steps 16] -> results/card_lm_head.json

The report is rewritten after every prompt; a rerun keeps the prompts it already holds
(same steps) and runs the rest (a long run survives a restart).

MEASURED on CPU (the card's arithmetic emulated bit for bit; no card).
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
sys.path.insert(0, str(ROOT / "research"))

LM_HEAD = "model.embed_tokens.weight"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--prompts", type=int, default=24)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "results" / "card_lm_head.json"))
    args = ap.parse_args()

    from card_quality_wide import PROMPTS

    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_lm_head import CardArgmax, card_topk
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import rms_norm

    model = RailNetModel.load(args.artifact, source_model=args.model)
    model.preload()
    if model.ctx.final_softcap:
        raise SystemExit("a final logit softcap: the card's argmax would need it too")
    card = Bf16wCardEmulator(args.model)
    model.attach_card(card)
    tok = model.get_tokenizer()
    ks = (4, 8, 16, 32)
    heads = {kk: CardArgmax(model._lm_head._rows, model._lm_head.fmt, k=kk) for kk in ks}
    t0 = time.perf_counter()
    out = Path(args.out)
    rows, head_s = [], []
    if out.exists():  # a previous run's prompts, at the same number of steps
        prev = json.loads(out.read_text(encoding="utf-8"))
        rows = [r for r in prev.get("rows", []) if r["steps"] == args.steps and "cert" in r]
        head_s = list(prev.get("card_lm_head_emulation_s", []))
    done = {r["prompt"] for r in rows}
    for prompt in PROMPTS[: args.prompts]:
        if prompt in done:
            continue
        ids = list(tok.encode(prompt).ids)
        caches: list = [None] * model.n_layers
        h, _ = model.run_layers(model.embed(ids), caches, 0, backend="card")
        pos = len(ids)
        steps = []
        for _ in range(args.steps):
            host = int(model.next_token(h))
            hn = rms_norm(h[-1:], model._final_norm, model.ctx)[0]
            t = time.perf_counter()
            z = np.asarray(card.linear(LM_HEAD, hn)).reshape(-1)
            head_s.append(time.perf_counter() - t)
            order = np.argsort(-z, kind="stable")  # descending, the first index on a tie
            got = int(order[0])
            step = {
                "host": host,
                "card": got,
                "card_top2_gap": float(z[order[0]] - z[order[1]]),
            }
            if got != host:
                full = model.logits(h)
                step |= {
                    "host_logits_of_host_and_card_token": [float(full[host]), float(full[got])],
                    "card_logits_of_host_and_card_token": [float(z[host]), float(z[got])],
                }
            for kk, head in heads.items():
                c0 = head.stats["candidates"]
                got_k = head.token(hn, *card_topk(z, kk))
                if got_k is not None and got_k != host:
                    raise SystemExit(f"certified {got_k} but the host's token is {host}")
                step[f"cert_k{kk}"] = got_k is not None
                if kk == 16:
                    step["candidates_k16"] = head.stats["candidates"] - c0 if got_k else None
            steps.append(step)
            h, _ = model.run_layers(model.embed([host]), caches, pos, backend="card")
            pos += 1
        agree = sum(s["host"] == s["card"] for s in steps)
        cert = {f"k{kk}": sum(s[f"cert_k{kk}"] for s in steps) for kk in ks}
        rows.append(
            {"prompt": prompt, "steps": len(steps), "agree": agree, "cert": cert, "per_step": steps}
        )
        print(f"{prompt[:40]!r}: {agree}/{len(steps)} agree", flush=True)
        _write(out, rows, head_s, t0, complete=False)
    report = _write(out, rows, head_s, t0, complete=True)
    print(f"{report['agree']}/{report['steps']} steps agree -> {args.out}")
    return 0


def _write(out: Path, rows: list, head_s: list, t0: float, complete: bool) -> dict:
    total = sum(r["steps"] for r in rows)
    agree = sum(r["agree"] for r in rows)
    gaps = [s["card_top2_gap"] for r in rows for s in r["per_step"]]
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED on CPU (bit-exact card emulation)",
        "method": "greedy decoding with every linear on the card (Bf16wCardEmulator); at each "
        "step the host's exact greedy token (model.next_token) against the argmax of the "
        "card's LM head logits (normed hidden state, 32-bit block-fixed activations, each "
        "logit's exact sum rounded to float32); decoding continues with the host's token",
        "prompts": len(rows),
        "steps": total,
        "agree": agree,
        "agree_fraction": round(agree / total, 6) if total else None,
        "card_top2_gap_min": min(gaps) if gaps else None,
        "card_top2_gap_median": float(np.median(gaps)) if gaps else None,
        "certified": {
            kk: sum(r["cert"][kk] for r in rows) for kk in (rows[0]["cert"] if rows else {})
        },
        "candidates_k16_max": max(
            (s["candidates_k16"] or 0 for r in rows for s in r["per_step"]), default=None
        ),
        "card_lm_head_emulation_s_median": round(float(np.median(head_s)), 3) if head_s else None,
        "card_lm_head_emulation_s": [round(x, 3) for x in head_s],
        "wall_s_this_run": round(time.perf_counter() - t0, 1),
        "complete": complete,
        "rows": rows,
    }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    raise SystemExit(main())
