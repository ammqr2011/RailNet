"""The v3 batch kernel's token-table budget: a 512-token prefill of Gemma3 1B at several
budgets -- the same bits at each (only the order of the token blocks changes), and the time.

    python research/table_budget_ab.py -> results/table_budget_ab_<host>.json

MEASURED on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--budgets-kb", default="512,0,1536,2048", help="0 = the default")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import numpy as np
    from _host import cpu_info
    from long_context import _model

    from railnet.runtime.linear import _load_cpp_module

    dll = _load_cpp_module()
    model = _model()
    tok = model.get_tokenizer()
    text = (ROOT / "docs" / "RAILS.md").read_text(encoding="utf-8")
    ids = list(tok.encode(text).ids)[: args.tokens]
    assert len(ids) == args.tokens

    rows = []
    for kb in [int(v) for v in args.budgets_kb.split(",")]:
        budget = int(dll.railnet_v3_table_budget(kb * 1024 if kb > 0 else 0))
        times, digest = [], None
        for _ in range(args.repeats):
            caches = [None] * model.n_layers
            t0 = time.perf_counter()
            h, _ = model.run_layers(model.embed(ids), caches, 0, backend="rail")
            times.append(time.perf_counter() - t0)
            d = hashlib.sha256(np.ascontiguousarray(h, dtype=np.float64).tobytes()).hexdigest()
            assert digest in (None, d)
            digest = d
        rows.append(
            {
                "budget_kb": budget // 1024,
                "default": kb == 0,
                "prefill_s": min(times),
                "tokens_per_s": round(args.tokens / min(times), 2),
                "hidden_sha256": digest,
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    dll.railnet_v3_table_budget(0)

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "cpu": cpu_info(),
        "prompt_tokens": args.tokens,
        "rows": rows,
        "same_bits": len({r["hidden_sha256"] for r in rows}) == 1,
        "evidence_tier": "MEASURED on CPU",
    }
    out = args.out or str(ROOT / "results" / "table_budget_ab.json")
    Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"same_bits": report["same_bits"]}), "->", out)
    return 0 if report["same_bits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
