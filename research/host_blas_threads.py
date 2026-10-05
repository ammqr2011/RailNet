"""The host's work per token by numpy's BLAS threads, on an idle CPU and with one core busy.

The host's small products (attention: (4, 256) x (256, context) per layer and token) go
through numpy's BLAS (OpenBLAS), which by default runs them on every core. With any core
busy -- another program, or the runtime's own background threads (the int8 LM head's
build, the plans built ahead) -- OpenBLAS's threads wait on each other. railnet/blas.py
sets one thread (RAILNET_BLAS_THREADS) when a model is made; this measures why:

* decode steps of Gemma3 1B with every linear answered at once (research/host_step_cost.py's
  stand-in card), at 256 and 1,024 tokens of context, for each thread count, idle and
  with a busy loop on one core;
* the bits: the hidden states of a 300-token prefill and two decode steps on the exact CPU
  path, hashed, for each thread count.

    python research/host_blas_threads.py -> results/host_blas_threads.json

MEASURED on CPU (run it with nothing else running).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_STEPS = r"""
import json, sys, time
sys.path.insert(0, ".")
import numpy as np
from research.host_step_cost import _InstantCard
from railnet.blas import blas_threads
from railnet.runtime.transformer import RailNetModel
model = RailNetModel.load("compiled", source_model="model_data/model.safetensors")
model.preload()
model.attach_card(_InstantCard(model))
out = {"blas_threads": blas_threads()}
for ctx in (256, 1024):
    caches = [None] * model.n_layers
    model.run_layers(model.embed([2] + [9259] * (ctx - 1)), caches, 0, backend="card")
    pos, ts = ctx, []
    for _ in range(9):
        t = time.perf_counter()
        model.run_layers(model.embed([9259]), caches, pos, backend="card")
        ts.append(time.perf_counter() - t)
        pos += 1
    out[f"step_ms_{ctx}"] = round(float(np.median(ts[1:])) * 1e3, 2)
print(json.dumps(out))
"""

_BITS = r"""
import hashlib, json, sys
sys.path.insert(0, ".")
import numpy as np
from railnet.runtime.transformer import RailNetModel
model = RailNetModel.load("compiled", source_model="model_data/model.safetensors")
caches = [None] * model.n_layers
h, _ = model.run_layers(model.embed(list(range(1000, 1300))), caches, 0, backend="rail")
hs = [h]
for i, pos in enumerate((300, 301)):
    h, _ = model.run_layers(model.embed([1234 + i]), caches, pos, backend="rail")
    hs.append(h)
digest = hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in hs))
print(json.dumps({"sha256": digest.hexdigest()[:16]}))
"""


def _run(code: str, threads: int) -> dict:
    env = dict(os.environ, RAILNET_BLAS_THREADS=str(threads))
    env.pop("OPENBLAS_NUM_THREADS", None)
    env.pop("OMP_NUM_THREADS", None)
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True
    )
    if res.returncode:
        raise RuntimeError(res.stderr[-2000:])
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    cpus = os.cpu_count() or 1
    rows = []
    for t in range(1, cpus + 1):
        row = {"threads": t, "idle": _run(_STEPS, t)}
        busy = subprocess.Popen([sys.executable, "-c", "while True: pass"])
        try:
            time.sleep(1.0)
            row["one_core_busy"] = _run(_STEPS, t)
        finally:
            busy.kill()
            busy.wait()
        row["bits"] = _run(_BITS, t)["sha256"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "cpu": {"logical_cpus": cpus},
        "method": "host work of a Gemma3 1B decode step (every linear answered at once), "
        "median of 8 steps; bits: SHA-256 of the hidden states of a 300-token prefill and "
        "two decode steps on the exact CPU path",
        "per_threads": rows,
        "evidence_tier": "MEASURED on CPU (this container)",
    }
    out = ROOT / "results" / "host_blas_threads.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
