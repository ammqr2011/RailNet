"""Long context on Gemma3 1B: the sliding-window KV cache against the whole cache.

``scaling``: one decode step at a context of N tokens (1k .. 32k), its 26 layers' caches
filled with N positions of random keys and values (prefilling 32k real tokens on the CPU
path would take hours; the attention's cost does not depend on the values). Per N, with
the windowed cache (the 22 local layers keep about 512 keys) and with every key kept:
the KV cache's bytes, the step's time and its attention's time -- and whether the two give
the same hidden state, bit for bit.

``prompts``: real long prompts (the repository's own documents, 600 to 3,000 tokens):
each generated with the windowed cache and with the whole cache -- the same tokens and
the same last hidden state? -- then all of them served together through the engine, each
request's tokens against generate()'s.

    python research/long_context.py scaling -> results/long_context_scaling.json
    python research/long_context.py prompts -> results/long_context_prompts.json

MEASURED on CPU (run it with nothing else running).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _model():
    import numpy as np

    from railnet.embedding import q8_argmax_rows
    from railnet.runtime.transformer import RailNetModel

    model = RailNetModel.load(
        str(ROOT / "compiled"), source_model=str(ROOT / "model_data" / "model.safetensors")
    )
    model.build_plans_ahead()
    if model._plan_thread is not None:
        model._plan_thread.join()
    q8_argmax_rows(model._lm_head, np.zeros((1, model._lm_head.hidden)), wait=True)
    return model


def _caches(model, n: int, windowed: bool, seed: int = 0):
    """Caches holding positions 0..n-1 of random keys and values (each layer's own
    stream: the windowed and whole caches hold the same values at the same positions)."""
    import numpy as np

    from railnet.transformer import KVCache

    ctx = model.ctx
    out = []
    for b in range(model.n_layers):
        window = ctx.attn_window(b) if windowed else None
        rng = np.random.default_rng(seed + b)
        k = rng.standard_normal((ctx.kv_heads, n, ctx.head_dim))
        v = rng.standard_normal((ctx.kv_heads, n, ctx.head_dim))
        if window is not None:  # what trim leaves before the query at n, in its own buffer
            keep = max(0, n - window + 1) // 8 * 8
            c = KVCache(ctx.kv_heads, ctx.head_dim, initial_capacity=n - keep + 64, window=window)
            c.start = keep
            c.update(k[:, keep:], v[:, keep:])
        else:
            c = KVCache(ctx.kv_heads, ctx.head_dim, initial_capacity=n + 64)
            c.update(k, v)
        out.append(c)
        del k, v
    return out


def scaling(args) -> dict:
    import numpy as np

    from _host import cpu_info

    model = _model()
    clock = {"attention": 0.0}
    attention = model.ctx.self_attention

    def timed(*a, **kw):
        t = time.perf_counter()
        out = attention(*a, **kw)
        clock["attention"] += time.perf_counter() - t
        return out

    model.ctx.self_attention = timed
    tok = model.get_tokenizer()
    probe = list(tok.encode(" the").ids)[-1:]
    rows = []
    for n in (int(x) for x in args.contexts.split(",")):
        row: dict = {"context": n}
        hs = {}
        for mode in ("windowed", "whole"):
            caches = _caches(model, n, mode == "windowed")
            row[f"{mode}_kv_mb"] = round(sum(c.nbytes for c in caches) / 2**20, 1)
            row[f"{mode}_kv_held_mb"] = round(
                sum(16 * c.len * c.head_dim * c.kv_heads for c in caches) / 2**20, 1
            )
            steps, att = [], []
            for i in range(args.steps):
                clock["attention"] = 0.0
                t = time.perf_counter()
                h, _ = model.run_layers(model.embed(probe), caches, n + i)
                steps.append(time.perf_counter() - t)
                att.append(clock["attention"])
                if i == 0:
                    hs[mode] = h.copy()
            row[f"{mode}_step_ms"] = round(1e3 * statistics.median(steps), 1)
            row[f"{mode}_attention_ms"] = round(1e3 * statistics.median(att), 1)
            del caches
        row["same_hidden_state"] = bool(np.array_equal(hs["windowed"], hs["whole"]))
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {
        "description": __doc__.split("\n\n")[0] + " -- scaling",
        "measured": time.strftime("%Y-%m-%d"),
        "method": f"one decode step at position N after N positions of random keys/values "
        f"in every layer; medians of {args.steps} steps; attention timed by wrapping the "
        "context's self_attention; held bytes = 16 B x positions held x head_dim x kv heads",
        "cpu": cpu_info(),
        "rows": rows,
        "all_same_hidden_state": all(r["same_hidden_state"] for r in rows),
        "evidence_tier": "MEASURED on CPU",
    }


def _documents(tok, lengths):
    """Prompts of about the given token counts from the repository's documents."""
    texts = []
    for name in [
        "README.md",
        "docs/SERVING.md",
        "docs/HARDWARE.md",
        "docs/RAILS.md",
        "docs/ARCHITECTURE.md",
        "CHANGELOG.md",
        "docs/project/ROADMAP.md",
        "docs/CARD_INTERFACE.md",
    ]:
        p = ROOT / name
        if p.is_file():
            texts.append((name, p.read_text(encoding="utf-8")))
    prompts = []
    for i, n in enumerate(lengths):
        name, text = texts[i % len(texts)]
        ids = list(tok.encode(text, add_special_tokens=False).ids)
        start = (i * 997) % max(1, len(ids) - n)
        body = ids[start : start + n]
        tail = list(
            tok.encode(
                "\n\nIn one sentence, the passage above is about", add_special_tokens=False
            ).ids
        )
        prompts.append((name, [2] + body + tail))
    return prompts


def prompts(args) -> dict:
    from _host import cpu_info

    from railnet import transformer
    from railnet.runtime.serving import Engine, Request

    model = _model()
    tok = model.get_tokenizer()
    lengths = [int(x) for x in args.lengths.split(",")]
    cases = _documents(tok, lengths)
    results = []
    for i, (name, ids) in enumerate(cases):
        sampling = {} if i % 2 == 0 else {"temperature": 0.8, "top_k": 40, "seed": 100 + i}
        runs = {}
        for mode in ("windowed", "whole"):
            transformer._KV_WINDOW = mode == "windowed"
            t = time.perf_counter()
            out = model.generate(ids, max_new_tokens=args.tokens, **sampling)
            runs[mode] = (out["tokens"], time.perf_counter() - t)
        transformer._KV_WINDOW = True
        row = {
            "document": name,
            "prompt_tokens": len(ids),
            "sampled": bool(sampling),
            "same_tokens": runs["windowed"][0] == runs["whole"][0],
            "windowed_s": round(runs["windowed"][1], 1),
            "whole_s": round(runs["whole"][1], 1),
            "text": tok.decode(runs["windowed"][0]),
            "tokens": runs["windowed"][0],
        }
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "tokens"}), flush=True)
    # all of them served together: each request's tokens are generate()'s
    engine = Engine(model, max_batch=len(cases))
    reqs = []
    for i, (_, ids) in enumerate(cases):
        sampling = {} if i % 2 == 0 else {"temperature": 0.8, "top_k": 40, "seed": 100 + i}
        reqs.append(engine.submit(Request(ids, max_tokens=args.tokens, **sampling)))
    t = time.perf_counter()
    for r in reqs:
        r.wait()
    served_s = time.perf_counter() - t
    engine.close()
    served_same = [r.tokens == row["tokens"] for r, row in zip(reqs, results)]
    report = {
        "description": __doc__.split("\n\n")[0] + " -- prompts",
        "measured": time.strftime("%Y-%m-%d"),
        "method": f"prompts cut from the repository's documents (then an instruction), "
        f"{args.tokens} new tokens each, greedy and sampled alternating; each generated with "
        "the windowed cache and with every key kept; then all served together",
        "cpu": cpu_info(),
        "rows": [{k: v for k, v in r.items() if k != "tokens"} for r in results],
        "all_same_tokens": all(r["same_tokens"] for r in results),
        "served_together_s": round(served_s, 1),
        "served_same_as_generate": served_same,
        "evidence_tier": "MEASURED on CPU",
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scaling")
    s.add_argument("--contexts", default="1024,4096,8192,16384,32768")
    s.add_argument("--steps", type=int, default=3)
    s.add_argument("--out", default=str(ROOT / "results" / "long_context_scaling.json"))
    p = sub.add_parser("prompts")
    p.add_argument("--lengths", default="600,1200,800,2000,1500,3000,1000,2500")
    p.add_argument("--tokens", type=int, default=24)
    p.add_argument("--out", default=str(ROOT / "results" / "long_context_prompts.json"))
    args = ap.parse_args()
    report = scaling(args) if args.cmd == "scaling" else prompts(args)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    ok = report.get("all_same_hidden_state", True) and report.get("all_same_tokens", True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
