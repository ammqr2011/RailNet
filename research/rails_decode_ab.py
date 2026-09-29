"""Whole-model exact decode at two rail counts: the same Gemma3 1B, compiled at 96 and 256 rails.

Fresh processes, the artifacts alternated (A B A B ...), nothing else running: each loads
its compiled model (exact fp64, C++ v3 kernel), runs the warm-up (every layer loaded, every
v3 plan built), the 6-token prompt, then timed decode steps. Both artifacts are lossless
compiles of the same checkpoint, so the greedy tokens must agree.

    python research/rails_decode_ab.py --a compiled_r96 --b compiled [--steps 16] [--repeat 3]
        -> results/rails_decode_ab.json

--interleaved loads both models in one process instead and alternates them step by step
(A's decode step, then B's, each with its own KV cache), so a slow stretch of a shared VM
falls on both alike; separate processes on this 4-vCPU VM drifted by up to 25% between runs.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, statistics, sys, time
import numpy as np
from railnet.runtime.generation import _encode, _step_logits, _warmup_kernel
from railnet.runtime.transformer import RailNetModel
t0 = time.perf_counter()
m = RailNetModel.load(sys.argv[1], backend="cpp", precision="fp64")
_warmup_kernel(m, "rail")
t_warm = time.perf_counter()
ids, _ = _encode(m, "The capital of France is", None)
caches = [None] * m.n_layers
logits = _step_logits(m, m.embed(ids), caches, 0, "rail")
t_prefill = time.perf_counter()
nxt, pos, ms, toks = int(np.argmax(logits)), len(ids), [], [int(np.argmax(logits))]
for _ in range(int(sys.argv[2])):
    s = time.perf_counter()
    logits = _step_logits(m, m.embed([nxt]), caches, pos, "rail")
    ms.append((time.perf_counter() - s) * 1000.0)
    nxt = int(np.argmax(logits)); toks.append(nxt); pos += 1
print(json.dumps({"load_and_warmup_s": t_warm - t0, "prefill_ms": (t_prefill - t_warm) * 1e3,
                  "decode_ms": ms, "median_decode_ms": statistics.median(ms), "tokens": toks}))
"""


INTERLEAVED = r"""
import json, sys, time
import numpy as np
from railnet.runtime.generation import _encode, _step_logits, _warmup_kernel
from railnet.runtime.transformer import RailNetModel
paths, steps = sys.argv[1:3], int(sys.argv[3])
models = [RailNetModel.load(p, backend="cpp", precision="fp64") for p in paths]
state = []
for m in models:
    _warmup_kernel(m, "rail")
    ids, _ = _encode(m, "The capital of France is", None)
    caches = [None] * m.n_layers
    t = time.perf_counter()
    logits = _step_logits(m, m.embed(ids), caches, 0, "rail")  # builds every v3 plan too
    state.append({"caches": caches, "pos": len(ids), "nxt": int(np.argmax(logits)),
                  "tokens": [int(np.argmax(logits))], "ms": [],
                  "first_prefill_ms": (time.perf_counter() - t) * 1e3})
for k in range(steps):
    for j in ([0, 1] if k % 2 == 0 else [1, 0]):
        m, st = models[j], state[j]
        s = time.perf_counter()
        logits = _step_logits(m, m.embed([st["nxt"]]), st["caches"], st["pos"], "rail")
        st["ms"].append((time.perf_counter() - s) * 1000.0)
        st["nxt"] = int(np.argmax(logits)); st["tokens"].append(st["nxt"]); st["pos"] += 1
print(json.dumps([{k: v for k, v in st.items() if k != "caches"} for st in state]))
"""


def interleaved(args) -> int:
    out = subprocess.run(
        [sys.executable, "-c", INTERLEAVED, args.a, args.b, str(args.steps)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    a, b = json.loads(out.strip().splitlines()[-1])
    q = {
        label: [round(float(v), 1) for v in np.percentile(st["ms"], [25, 50, 75])]
        for label, st in (("a", a), ("b", b))
    }
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": (
            f"one process, both models loaded; after each one's warm-up and prompt, "
            f"{args.steps} decode steps each, alternated step by step (A B, B A, ...); "
            "exact fp64, C++ v3 kernel"
        ),
        "artifacts": {"a": args.a, "b": args.b},
        "decode_ms_quartiles": q,
        "b_vs_a_median": round(q["b"][1] / q["a"][1] - 1.0, 4),
        "same_tokens": a["tokens"] == b["tokens"],
        "runs": {"a": a, "b": b},
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "note": args.note,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decode_ms_quartiles": q,
                "b_vs_a_median": report["b_vs_a_median"],
                "same_tokens": report["same_tokens"],
            }
        )
    )
    return 0 if report["same_tokens"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", default=str(ROOT / "compiled_r96"))
    ap.add_argument("--b", default=str(ROOT / "compiled"))
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--note", default="")
    ap.add_argument("--interleaved", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "rails_decode_ab.json"))
    args = ap.parse_args()
    if args.interleaved:
        return interleaved(args)

    def rails_of(path):
        man = json.loads((Path(path) / "manifest.json").read_text(encoding="utf-8"))
        counts: dict[int, int] = {}
        for e in man["tensors"].values():
            counts[int(e["rails"])] = counts.get(int(e["rails"]), 0) + 1
        return counts

    runs = []
    for rep in range(args.repeat):
        for label, path in (
            (("a", args.a), ("b", args.b))
            if rep % 2 == 0
            else (
                ("b", args.b),
                ("a", args.a),
            )
        ):
            out = subprocess.run(
                [sys.executable, "-c", CHILD, path, str(args.steps)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            res = json.loads(out.strip().splitlines()[-1])
            res.update(artifact=label, repeat=rep)
            runs.append(res)
            print(
                json.dumps(
                    {
                        "artifact": label,
                        "median_decode_ms": round(res["median_decode_ms"], 1),
                        "prefill_ms": round(res["prefill_ms"]),
                    }
                ),
                flush=True,
            )

    def med(label, key):
        return round(statistics.median(r[key] for r in runs if r["artifact"] == label), 1)

    tokens = {tuple(r["tokens"]) for r in runs}
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "method": (
            f"fresh process per run, artifacts alternated, {args.repeat} runs each; exact fp64, "
            f"C++ v3 kernel; after the warm-up (every plan built): the 6-token prompt, then "
            f"{args.steps} timed decode steps (layers + LM head); median over steps, then "
            "median over runs"
        ),
        "artifacts": {
            "a": {"path": args.a, "rails_used": rails_of(args.a)},
            "b": {"path": args.b, "rails_used": rails_of(args.b)},
        },
        "median": {
            label: {
                "decode_ms_per_token": med(label, "median_decode_ms"),
                "prefill_ms_6_tokens": med(label, "prefill_ms"),
                "load_and_warmup_s": med(label, "load_and_warmup_s"),
            }
            for label in ("a", "b")
        },
        "same_tokens_in_every_run": len(tokens) == 1,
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
