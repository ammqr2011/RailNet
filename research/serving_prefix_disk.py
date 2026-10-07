"""A long document asked about twice, with a server restart between: the prefix cache on disk.

Gemma3 1B on the exact CPU path, through the serving engine and the model's chat template.
The first question about a document pays its prefill; the engine is closed (its prefix
cache in memory gone) and a new one started on the same ``--prefix-cache-dir``; the second
question -- the same document, the first exchange, then something new -- starts from the
keys and values on disk. Reported: each question's prompt tokens, tokens from the cache,
time to the first token and whole time, the disk entry's size, and whether the second
reply is the one ``generate()`` gives the whole prompt.

    python research/serving_prefix_disk.py [--doc docs/RAILS.md --doc-tokens 1500]
        -> results/serving_prefix_disk.json

MEASURED on CPU (run it with nothing else running).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--doc", default=str(ROOT / "docs" / "RAILS.md"))
    ap.add_argument("--doc-tokens", type=int, default=1500)
    ap.add_argument("--tokens", type=int, default=32, help="new tokens per question at most")
    ap.add_argument("--out", default=str(ROOT / "results" / "serving_prefix_disk.json"))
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

    text = Path(args.doc).read_text(encoding="utf-8")
    doc = tok.decode(tok.encode(text).ids[: args.doc_tokens])
    questions = [
        "Here is a document:\n\n" + doc + "\n\nWhat is a rail, in one sentence?",
        "What does the document say about exactness? One sentence.",
    ]
    cache_dir = Path(tempfile.mkdtemp(prefix="railnet_prefix_"))
    rows: list = []
    messages: list = []
    try:
        for i, q in enumerate(questions):  # a new engine each time: a restarted server
            engine = Engine(model, max_batch=1, prefix_cache_dir=str(cache_dir))
            server = RailNetServer(
                engine, tok, "gemma", chat_template=tc.get("chat_template"), special_tokens=special
            )
            messages.append({"role": "user", "content": q})
            ids = server.encode(server.render_chat(messages), special=False)
            req = engine.generate(ids, max_tokens=args.tokens)
            engine.close()  # the disk entry written
            reply = tok.decode(req.tokens, skip_special_tokens=True).strip()
            messages.append({"role": "assistant", "content": reply})
            rows.append(
                {
                    "question": i + 1,
                    "prompt_tokens": len(ids),
                    "cached_tokens": req.cached_tokens,
                    "ttft_s": round(req.first_token_at - req.submitted, 2),
                    "total_s": round(req.finished_at - req.submitted, 2),
                    "reply": reply,
                    "ids": ids,
                    "tokens": req.tokens,
                }
            )
            print(json.dumps({k: v for k, v in rows[-1].items() if k not in ("ids", "tokens")}))
        disk_mb = sum(f.stat().st_size for f in cache_dir.rglob("*.npz")) / 2**20
        alone = model.generate(rows[-1]["ids"], max_new_tokens=args.tokens)["tokens"]
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "document": str(Path(args.doc).relative_to(ROOT)),
        "method": f"{args.doc_tokens} tokens of the document, two questions in one chat (the "
        f"model's chat template), at most {args.tokens} new tokens each, greedy; a new engine "
        "for each on the same --prefix-cache-dir; plans and the int8 LM head built before",
        "cpu": cpu_info(),
        "rows": [{k: v for k, v in r.items() if k not in ("ids", "tokens")} for r in rows],
        "disk_entries_mb": round(disk_mb, 1),
        "second_reply_same_as_generate": alone == rows[-1]["tokens"],
        "evidence_tier": "MEASURED on CPU",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({k: report[k] for k in ("disk_entries_mb", "second_reply_same_as_generate")}),
        "->",
        args.out,
    )
    return 0 if report["second_reply_same_as_generate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
