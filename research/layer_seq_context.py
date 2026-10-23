"""A Gemma3 1B layer's cycles on the layer sequencer as the KV cache grows, per attention lanes.

Collects runs of ``research/layer_seq_cycles.py --pos P --lanes D`` (one JSON each) and fits,
for each lane count, the attention's cycles a layer as an intercept plus cycles a key, and the
rest of the layer math (norms, rotary, the cache write, GELU, adds) as a constant:

    python research/layer_seq_context.py RUN.json ... -> results/layer_seq_cycles_context.json

The sequencer before it was eight wide is kept under ``before``, and the fits of the file a
run replaces under ``previous``. SIMULATED (LayerSeq RTL, Amaranth simulator; linears
answered at once).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "layer_seq_cycles_context.json"


def fit(points: list[dict]) -> dict:
    """The attention's cycles a layer, intercept + per key, from the runs' fewest and most
    keys; the rest of the layer math from the fewest."""
    pts = sorted(points, key=lambda p: p["keys"])
    lo, hi = pts[0], pts[-1]
    per_key = (hi["attn_cycles_a_layer"] - lo["attn_cycles_a_layer"]) / (hi["keys"] - lo["keys"])
    return {
        "attention_fit": {
            "cycles_per_key_a_layer": round(per_key, 3),
            "intercept": round(lo["attn_cycles_a_layer"] - per_key * lo["keys"], 1),
        },
        "other_layer_math_a_layer": lo["layer_math_cycles_a_layer"] - lo["attn_cycles_a_layer"],
        "linear_side_a_layer": lo["by_op"]["LIN"],
        "points": pts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="research/layer_seq_cycles.py outputs")
    ap.add_argument("--rtl", default="", help="the RTL the runs measured (a commit)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    by_lanes: dict = defaultdict(list)
    for path in args.runs:
        r = json.loads(Path(path).read_text())
        lanes = int(r["model"].get("attn_lanes", 1))
        by_lanes[lanes].append(
            {
                "keys": r["model"]["pos"] + 1,
                "cycles_a_layer": r["cycles_a_layer"],
                "layer_math_cycles_a_layer": r["layer_math_cycles_a_layer"],
                "attn_cycles_a_layer": r["by_op"]["ATTN"],
                "by_op": r["by_op"],
            }
        )
    for lanes, pts in by_lanes.items():
        if len({p["keys"] for p in pts}) < 2:
            raise SystemExit(f"lanes {lanes}: runs at two positions at least are needed")
    old = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (LayerSeq RTL, Amaranth simulator; linears answered at once)",
        "rtl": args.rtl,
        "lanes": {str(d): fit(pts) for d, pts in sorted(by_lanes.items())},
        # the file this one replaces: its RTL's fits (without their points)
        "previous": (
            {
                "rtl": old.get("rtl", ""),
                "lanes": {
                    d: {k: v for k, v in f.items() if k != "points"}
                    for d, f in old["lanes"].items()
                },
            }
            if "lanes" in old
            else old.get("previous")
        ),
        "before": old.get("before", old),
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({d: {k: v for k, v in f.items() if k != "points"}
                      for d, f in report["lanes"].items()}, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
