"""Exact decode speed when something else keeps one core busy, by OpenMP spin-wait setting.

The exact kernels are OpenMP loops, ~180 calls per decode step. Between calls libgomp
keeps idle threads spinning (GOMP_SPINCOUNT, 300,000 by default when the thread count
does not exceed the CPUs). On an otherwise idle machine that is harmless; when another
process keeps a core busy, the spinning threads crowd out the ones doing the work.
railnet/csrc/builder.py now sets GOMP_SPINCOUNT=1000 before the library loads unless the
user chose a wait policy. This runs the real model's decode in fresh processes, idle and
next to one `yes` process, with libgomp's default spin count and with the library's.

    python research/openmp_contention.py [--artifact compiled] [--steps 8]
        -> results/openmp_contention.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, statistics, sys, time
import numpy as np
from railnet.runtime.generation import _encode, _step_logits
from railnet.runtime.transformer import RailNetModel
m = RailNetModel.load(sys.argv[1], backend="cpp", precision="fp64")
ids, _ = _encode(m, "The capital of France is", None)
caches = [None] * m.n_layers
logits = _step_logits(m, m.embed(ids), caches, 0, "rail")
nxt, pos, ms, toks = int(np.argmax(logits)), len(ids), [], []
for _ in range(int(sys.argv[2])):
    t0 = time.perf_counter()
    logits = _step_logits(m, m.embed([nxt]), caches, pos, "rail")
    ms.append((time.perf_counter() - t0) * 1000.0)
    nxt = int(np.argmax(logits)); toks.append(nxt); pos += 1
print(json.dumps({"median_ms": statistics.median(ms), "ms": ms, "tokens": toks}))
"""


def run(artifact: str, steps: int, spin: str, busy: bool) -> dict:
    env = dict(os.environ, GOMP_SPINCOUNT=spin)
    env.pop("OMP_WAIT_POLICY", None)
    hog = subprocess.Popen(["yes"], stdout=subprocess.DEVNULL) if busy else None
    try:
        time.sleep(0.5 if busy else 0)
        out = subprocess.run(
            [sys.executable, "-c", CHILD, artifact, str(steps)],
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    finally:
        if hog is not None:
            hog.kill()
            hog.wait()
    res = json.loads(out.strip().splitlines()[-1])
    res["median_ms"] = round(res["median_ms"], 1)
    res["ms"] = [round(t, 1) for t in res["ms"]]
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "openmp_contention.json"))
    args = ap.parse_args()

    rows = []
    for busy in (False, True):
        for label, spin in (("libgomp default", "300000"), ("railnet default", "1000")):
            res = run(args.artifact, args.steps, spin, busy)
            row = {"one_core_busy": busy, "setting": label, "GOMP_SPINCOUNT": int(spin), **res}
            rows.append(row)
            print(json.dumps({k: row[k] for k in row if k != "ms"}), flush=True)
    tokens = {tuple(r["tokens"]) for r in rows}
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": (
            f"a fresh process per row: load the compiled model, prefill the prompt, then "
            f"{args.steps} timed decode steps (layers + LM head, exact fp64); 'busy' runs one "
            "`yes` process alongside"
        ),
        "same_tokens_in_every_row": len(tokens) == 1,
        "rows": rows,
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "note": args.note,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0 if len(tokens) == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
