"""AttnHead's cycles a cached key, measured on the unit alone, for the head shapes the models use.

One key-value head's attention (``AttnHead(d, heads=P, lanes=D)``, Amaranth simulator) at two
key counts; the cycles a key are their difference over the keys between. Gemma3 1B's heads
(256 wide, four query heads a key-value head) and Qwen2.5-32B's (128 wide, five): the 32B
projection (research/scale_32b.py) scales Gemma3 1B's measured layer by their ratio rather
than by a split of the cost into scores, mix and softmax.

    python research/attn_head_cycles.py -> results/attn_head_cycles.json

SIMULATED (AttnHead RTL, Amaranth simulator).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hardware" / "rtl"))
OUT = ROOT / "results" / "attn_head_cycles.json"
SHAPES = [(256, 4), (128, 5)]  # head width, query heads a key-value head


def main() -> int:
    from test_layer_unit import _attend_rtl

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lanes", type=int, nargs="+", default=[8])
    ap.add_argument("--keys", type=int, nargs=2, default=[8, 40])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    rng = np.random.default_rng(3)
    a, b = args.keys
    runs = []
    for lanes in args.lanes:
        for d, heads in SHAPES:
            cyc = {}
            for n in (a, b):
                q = rng.standard_normal((heads, d))
                k, v = rng.standard_normal((n, d)), rng.standard_normal((n, d))
                _, cyc[n] = _attend_rtl(q, k, v, 0, d**-0.5, lanes=lanes, n_max=b + 8)
            runs.append({"head_dim": d, "heads": heads, "lanes": lanes, "cycles": cyc,
                         "cycles_per_key": (cyc[b] - cyc[a]) / (b - a)})  # fmt: skip
            print(json.dumps(runs[-1]), flush=True)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (AttnHead RTL, Amaranth simulator)",
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
