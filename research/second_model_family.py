"""A second real model family end to end (K5): a compiled checkpoint, exact.

Qwen2.5-0.5B-Instruct (qwen2) and SmolLM2-360M-Instruct (llama) so far. After
``railnet compile <checkpoint> --out <compiled>``: every compiled weight decoded against
the checkpoint's own bits; the rail path's logits and every layer's hidden state
against the dense reference's (BF16 bits); greedy generation on both; a few chat prompts
through the model's chat template; and the same prompts served together through the
engine, each request's tokens against generate()'s alone.

    python research/second_model_family.py --compiled compiled_qwen \
        --source model_data_qwen/model.safetensors -> results/qwen2_5_0_5b_end_to_end.json
    python research/second_model_family.py --compiled compiled_smollm2 \
        --source model_data_smollm2/model.safetensors --out results/smollm2_360m_end_to_end.json

MEASURED on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHATS = [
    "What is the capital of Turkey? Answer in one word.",
    "Write a haiku about the sea.",
    "List three prime numbers.",
    "Explain in one sentence why the sky is blue.",
    "Translate 'good morning' into French.",
    "def fibonacci(n):  # complete this Python function",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compiled", default=str(ROOT / "compiled_qwen"))
    ap.add_argument("--source", default=str(ROOT / "model_data_qwen" / "model.safetensors"))
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--out", default=str(ROOT / "results" / "qwen2_5_0_5b_end_to_end.json"))
    ap.add_argument(
        "--light",
        choices=("auto", "on", "off"),
        default="auto",
        help="stream the layers (lean, one layer held) with fewer prompts and tokens; "
        "auto: on above 1.2 G compiled weights (a full run holds ~10 bytes a weight)",
    )
    args = ap.parse_args()

    from _host import cpu_info

    from railnet.runtime.serving import Engine, Request
    from railnet.runtime.transformer import RailNetModel
    from railnet.serve import RailNetServer
    from railnet.verification.model import verify_forward, verify_generation
    from railnet.verification.source import verify_against_source

    t0 = time.perf_counter()
    src = verify_against_source(args.compiled, args.source, verbose=False)
    source_check = {
        "ok": bool(src.get("ok")),
        "tensors_checked": src.get("tensors_checked"),
        "tensors_failed": src.get("tensors_failed"),
        "weights_checked": src.get("weights_checked"),
        "bf16_bit_mismatches": src.get("bf16_bit_mismatches"),
        "s": round(time.perf_counter() - t0, 1),
    }
    print("source:", json.dumps(source_check), flush=True)

    man = json.loads((Path(args.compiled) / "manifest.json").read_text(encoding="utf-8"))
    n_weights = 0
    for e in man.get("tensors", {}).values():
        if e.get("status") == "PASS":
            k = 1
            for d in e.get("shape", []):
                k *= int(d)
            n_weights += k
    light = args.light == "on" or (args.light == "auto" and n_weights > 1_200_000_000)
    model = RailNetModel.load(args.compiled, source_model=args.source)
    if light:
        model.stream_layers(keep=1)
    n_prompts, gen_tokens = (2, 8) if light else (3, 12)
    chats_used = CHATS[:2] if light else CHATS
    chat_tokens = 8 if light else args.tokens
    print(f"mode: {'light' if light else 'full'}, {n_weights:,} compiled weights", flush=True)
    tok = model.get_tokenizer()
    cfg_dir = Path(args.source).parent
    tc = json.loads((cfg_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    special = {k: tc[k] for k in ("bos_token", "eos_token") if isinstance(tc.get(k), str)}

    forwards = []
    for text in ["The capital of France is", "def add(a, b):\n    return", CHATS[1]][:n_prompts]:
        ids = list(tok.encode(text).ids)
        r = verify_forward(model, ids, per_layer=True)
        forwards.append(
            {
                "prompt": text,
                "prompt_len": r["prompt_len"],
                "vocab": r["vocab"],
                "logit_bf16_mismatch": r["logit_bf16_mismatch"],
                "all_layers_exact": r["all_layers_exact"],
                "first_divergent_layer": r["first_divergent_layer"],
            }
        )
        print("forward:", json.dumps(forwards[-1]), flush=True)
    gen = verify_generation(
        model, "The capital of France is", max_new_tokens=gen_tokens, tokenizer=tok
    )
    generation = {k: gen[k] for k in ("rail_tokens", "dense_tokens", "token_sequence_exact")}
    generation["rail_text"] = gen.get("rail_text")
    print("generation:", json.dumps(generation), flush=True)

    engine = Engine(model, max_batch=len(chats_used))
    server = RailNetServer(
        engine, tok, "qwen", chat_template=tc.get("chat_template"), special_tokens=special
    )
    prompts = [
        server.encode(server.render_chat([{"role": "user", "content": c}]), special=False)
        for c in chats_used
    ]
    alone = []
    for i, ids in enumerate(prompts):
        kw = {} if i % 2 == 0 else {"temperature": 0.7, "top_p": 0.9, "seed": 10 + i}
        alone.append(model.generate(ids, max_new_tokens=chat_tokens, **kw)["tokens"])
    reqs = []
    for i, ids in enumerate(prompts):
        kw = {} if i % 2 == 0 else {"temperature": 0.7, "top_p": 0.9, "seed": 10 + i}
        reqs.append(engine.submit(Request(ids, max_tokens=chat_tokens, **kw)))
    for r in reqs:
        r.wait()
    engine.close()
    chats = [
        {
            "prompt": c,
            "sampled": i % 2 == 1,
            "reply": tok.decode(alone[i], skip_special_tokens=True),
            "served_same_as_alone": reqs[i].tokens == alone[i],
        }
        for i, c in enumerate(chats_used)
    ]
    for c in chats:
        print("chat:", json.dumps(c), flush=True)

    report = {
        "description": __doc__.split("\n\n")[0].replace(
            "a compiled checkpoint",
            f"{Path(args.source).parent.name} ({model.config.get('model_type')})",
        ),
        "measured": time.strftime("%Y-%m-%d"),
        "model": model.config.get("_name_or_path") or Path(args.source).parent.name,
        "model_type": model.config.get("model_type"),
        "mode": "light (layers streamed, lean; 2 prompts, 8 tokens, 2 chats)" if light else "full",
        "compiled_weights": n_weights,
        "cpu": cpu_info(),
        "source_check": source_check,
        "forward_vs_dense": forwards,
        "generation_vs_dense": generation,
        "chats": chats,
        "all_exact": source_check["ok"]
        and all(f["logit_bf16_mismatch"] == 0 and f["all_layers_exact"] for f in forwards)
        and generation["token_sequence_exact"]
        and all(c["served_same_as_alone"] for c in chats),
        "evidence_tier": "MEASURED on CPU (real checkpoint)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_exact": report["all_exact"]}), f"-> {args.out}")
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
