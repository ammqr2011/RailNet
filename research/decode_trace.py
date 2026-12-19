"""A small replayable decode trace with per-layer checkpoints.

Qwen2.5-0.5B-Instruct, the prompt ids the card's RTL decode steps were checked on
(785, 6722), then greedy tokens: at every position and after every decoder layer the
hidden row's SHA-256 (its float64 bits, little endian) on two paths --

* ``card``: every linear through the exact card's arithmetic (Bf16wCardEmulator: 32-bit
  block-fixed activations, exact integer sums, one float32 rounding a value), the
  reference the RTL is compared with bit for bit;
* ``host``: the host's exact rail path (float64 activations, the same weights).

For each layer the number of the row's values whose bits differ between the two paths and
the largest difference relative to the row's largest value (the layer-level agreement:
the two paths are different arithmetic contracts -- the card's block-fixed activations and
float32 results against float64 throughout -- so their bits differ by design and agree to
about float32 precision), then the final norm's digest, the card's top-8 LM-head rows
and values, the certificate (CardArgmax) and the host's greedy token (token agreement).
Anyone with the checkpoint can replay it and compare digests line by line; the RTL runs
(results/rtl_token_on_card_verilator_qwen*.json) matched the card path's hidden state and
final norm at positions 0 and 1 in 896 of 896 values.

    python research/decode_trace.py [--steps 4] -> results/decode_trace_qwen2_5_0_5b.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def head_values(x: np.ndarray, n: int = 3) -> list:
    return [f"{int(v):016x}" for v in np.asarray(x, dtype=np.float64).view(np.uint64)[:n]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifact", default="compiled_qwen")
    ap.add_argument("--model", default="model_data_qwen/model.safetensors")
    ap.add_argument("--ids", default="785,6722")
    ap.add_argument("--steps", type=int, default=4, help="positions in all (prompt + greedy)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default="results/decode_trace_qwen2_5_0_5b.json")
    args = ap.parse_args()

    from rtl_token_on_card_verilator import _load_head

    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_lm_head import CardArgmax
    from railnet.runtime.transformer import RailNetModel
    from railnet.transformer import rms_norm

    model = RailNetModel.load(str(ROOT / args.artifact), source_model=str(ROOT / args.model))
    emu = Bf16wCardEmulator(str(ROOT / args.model))
    model.attach_card(emu)
    head_dir = ROOT / args.artifact
    head = _load_head(head_dir)
    head_name = model._lm_head.name
    ctx = model.ctx
    L = model.n_layers
    ids = [int(t) for t in args.ids.split(",")]
    caches = {"card": [None] * L, "host": [None] * L}
    trace = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED (CPU execution of the card's arithmetic model and of the host's exact path)",
        "model": "Qwen2.5-0.5B-Instruct",
        "artifact": args.artifact,
        "digest": "SHA-256 of the row's float64 values, little endian",
        "prompt_ids": ids,
        "layers": L,
        "hidden": ctx.hidden,
        "steps": [],
    }
    del head  # the emulator holds the LM head it ranks with; the compiled one is not needed
    argmax = CardArgmax(model._lm_head._rows, model._lm_head.fmt, k=args.k)
    t0 = time.perf_counter()
    tokens = list(ids)
    for pos in range(args.steps):
        tok = tokens[pos]
        step: dict = {"position": pos, "token_in": tok, "layers": []}
        rows = {}
        for path, backend in (("card", "card"), ("host", "rail")):
            h, caches[path], hidden = model.run_layers(
                model.embed([tok]), caches[path], pos, backend=backend, capture_hidden=True
            )
            rows[path] = (h, hidden)
        for b in range(L):
            hc = rows["card"][1][b][-1]
            hh = rows["host"][1][b][-1]
            step["layers"].append({
                "layer": b,
                "card_sha256": digest(hc),
                "card_first_values_hex": head_values(hc),
                "host_sha256": digest(hh),
                "values_differing_card_vs_host": int(np.count_nonzero(
                    np.asarray(hc, np.float64).view(np.uint64) != np.asarray(hh, np.float64).view(np.uint64))),
                "max_abs_diff_over_max_abs": float(np.max(np.abs(hc - hh)) / np.max(np.abs(hh))),
            })  # fmt: skip
        h_card = rows["card"][0]
        hn = rms_norm(h_card[-1:], model._final_norm, ctx)[0]
        top_ids, top_vals = emu.lm_head_topk(head_name, hn[None], args.k)
        host_token = int(model.next_token(rows["host"][0]))
        card_token = int(model.next_token(h_card))
        certified = argmax.token(hn, top_ids[0], top_vals[0])
        step |= {
            "final_norm_sha256": digest(hn),
            "card_topk_ids": [int(x) for x in top_ids[0]],
            "card_topk_values": [float(v) for v in top_vals[0]],
            "card_argmax": int(top_ids[0][int(np.argmax(top_vals[0]))]),
            "certificate_margin": float(argmax.margin(hn)),
            "certified_token": certified,
            "greedy_token_card_path": card_token,
            "greedy_token_host_path": host_token,
            "tokens_agree": card_token == host_token,
            "layers_bit_identical": sum(1 for x in step["layers"] if x["values_differing_card_vs_host"] == 0),
        }  # fmt: skip
        trace["steps"].append(step)
        if pos + 1 >= len(tokens):
            tokens.append(card_token)
        print(f"pos {pos} tok {tok} -> {card_token} (host {host_token}); layers identical "
              f"{step['layers_bit_identical']}/{L}; values differing per layer max "
              f"{max(x['values_differing_card_vs_host'] for x in step['layers'])}; "
              f"{time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip
    trace["seconds"] = round(time.perf_counter() - t0, 1)
    out = ROOT / args.out
    out.write_text(json.dumps(trace, indent=1), encoding="utf-8")
    print("->", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
