"""The exact CPU path's memory: Gemma3 1B's process after a short greedy decode.

What a host needs to run the model on its CPU: the v3 kernel's plans, the route-id maps
they are built from, the LM head's tables. Runs a fresh process per setting -- the route ids
kept (RAILNET_KEEP_ROUTE_IDS=1, as before 2026-10-05) and let go once each plan is built
(the default) -- and records its peak (VmHWM) and final resident memory, anonymous and
file-backed, after an 8-token decode with every plan built.

    python research/host_memory.py -> results/host_memory.json

MEASURED (Linux /proc; this container).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_RUN = r"""
import json, sys
sys.path.insert(0, ".")
from railnet.runtime.transformer import RailNetModel
from railnet.runtime.generation import generate
model = RailNetModel.load("compiled", source_model="model_data/model.safetensors")
r = generate(model, "The capital of Türkiye is", max_new_tokens=8)
if model._plan_thread is not None:
    model._plan_thread.join()
plans = sum(c._v3_plan[0].nbytes + c._v3_plan[1].nbytes
            for layer in model._linears for c in layer.values() if getattr(c, "_v3_plan", None))
ids = sum(c.__dict__["_route_ids"].nbytes for layer in model._linears for c in layer.values()
          if c.__dict__.get("_route_ids") is not None)
with open("/proc/self/status") as f:
    st = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in f
          if l.startswith(("VmHWM", "VmRSS", "RssAnon", "RssFile"))}
print(json.dumps({"tokens": r["tokens"], "peak_mb": st["VmHWM"], "rss_mb": st["VmRSS"],
                  "anon_mb": st["RssAnon"], "file_mb": st["RssFile"],
                  "v3_plans_mb": round(plans / 2**20), "route_ids_held_mb": round(ids / 2**20)}))
"""


def _run(keep: bool) -> dict:
    env = dict(os.environ, RAILNET_KEEP_ROUTE_IDS="1" if keep else "0")
    res = subprocess.run(
        [sys.executable, "-c", _RUN], cwd=ROOT, env=env, capture_output=True, text=True
    )
    if res.returncode:
        raise RuntimeError(res.stderr[-2000:])
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    kept, released = _run(True), _run(False)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "route_ids_kept": kept,
        "route_ids_released": released,
        "same_tokens": kept["tokens"] == released["tokens"],
        "evidence_tier": "MEASURED (Linux /proc; this container)",
    }
    out = ROOT / "results" / "host_memory.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["same_tokens"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
