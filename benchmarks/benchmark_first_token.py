"""Time to the first exact token: the v3 plans built on first use, ahead, or from the cache.

A fresh process per run: load the compiled model, then generation's own sequence --
optionally RailNetModel.build_plans_ahead(), the warm-up (load every layer, wake the
kernel), the prefill (first token), then decode steps -- each timed. With plans ahead,
linears whose plan is not ready run v2 (the same bits), so the tokens must not change.
"on_first_use" and "ahead" run with the plan cache off (RAILNET_PLAN_CACHE=0); "cached"
runs ahead with the plan cache (railnet/runtime/plan_cache.py) filled by a run before the
timed ones. Each run also reports its peak resident memory (VmHWM).

    python benchmarks/benchmark_first_token.py [--artifact compiled] [--steps 8] [--repeat 2]
        -> results/first_token_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, sys, time
import numpy as np
t0 = time.perf_counter()
from railnet.runtime.generation import _encode, _step_logits, _warmup_kernel
from railnet.runtime.transformer import RailNetModel
m = RailNetModel.load(sys.argv[1], backend="cpp", precision="fp64")
t_load = time.perf_counter()
if sys.argv[3] in ("ahead", "cached"):
    m.build_plans_ahead()
_warmup_kernel(m, "rail")
ids, _ = _encode(m, "The capital of France is", None)
caches = [None] * m.n_layers
logits = _step_logits(m, m.embed(ids), caches, 0, "rail")
t_first = time.perf_counter()
nxt, pos, steps, toks = int(np.argmax(logits)), len(ids), [], [int(np.argmax(logits))]
for _ in range(int(sys.argv[2])):
    s = time.perf_counter()
    logits = _step_logits(m, m.embed([nxt]), caches, pos, "rail")
    steps.append((time.perf_counter() - s) * 1000.0)
    nxt = int(np.argmax(logits)); toks.append(nxt); pos += 1
t_end = time.perf_counter()
hwm = 0
with open("/proc/self/status") as f:  # Linux; 0 elsewhere
    for line in f:
        if line.startswith("VmHWM:"):
            hwm = int(line.split()[1]) // 1024
print(json.dumps({"import_and_load_s": t_load - t0, "first_token_s": t_first - t_load,
                  "decode_ms": steps, "total_s": t_end - t_load, "tokens": toks,
                  "plans_pending_at_end": m.plans_pending, "peak_rss_mb": hwm}))
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "first_token_benchmark.json"))
    args = ap.parse_args()

    modes = ("on_first_use", "ahead", "cached")

    def child(mode: str) -> str:
        env = dict(os.environ)
        if mode == "cached":
            env.pop("RAILNET_PLAN_CACHE", None)
        else:
            env["RAILNET_PLAN_CACHE"] = "0"
        return subprocess.run(
            [sys.executable, "-c", CHILD, args.artifact, str(args.steps), mode],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    child("cached")  # fills the plan cache (a no-op when it is already filled)
    runs = []
    for rep in range(args.repeat):
        for mode in modes:
            out = child(mode)
            res = json.loads(out.strip().splitlines()[-1])
            res.update(mode=mode, repeat=rep)
            runs.append(res)
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "first_token_s": round(res["first_token_s"], 2),
                        "decode_ms": [round(t) for t in res["decode_ms"]],
                        "total_s": round(res["total_s"], 2),
                    }
                ),
                flush=True,
            )

    def med(mode, key):
        return round(statistics.median(r[key] for r in runs if r["mode"] == mode), 2)

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": (
            f"fresh process per run, modes alternated, {args.repeat} runs each; first_token_s = "
            "warm-up (every layer loaded) + prefill of the 6-token prompt, after the model is "
            f"opened; then {args.steps} decode steps; total_s = first token + decode"
        ),
        "same_tokens_in_every_run": len({tuple(r["tokens"]) for r in runs}) == 1,
        "median": {
            mode: {
                "first_token_s": med(mode, "first_token_s"),
                "total_s": med(mode, "total_s"),
                "peak_rss_mb": med(mode, "peak_rss_mb"),
            }
            for mode in modes
        },
        "runs": runs,
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "note": args.note,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["median"]), report["same_tokens_in_every_run"])
    return 0 if report["same_tokens_in_every_run"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
