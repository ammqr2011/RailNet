"""The two-lane exact tile on Gemma3 1B: how many bubbles its deferred route terms cost.

``RailNetBf16wTile(lanes=3, acc_lanes=2)`` adds a weight's third route term later, from a
FIFO of ``defer_depth`` entries, in a lane a later weight leaves free; the driver inserts
bubbles (railnet/runtime/defer_plan.py) where some row's FIFO would overflow and at the end
of a pass. Every row of a linear shares the bubbles (one activation vector a layer), so a
linear's bubbles are planned over all its rows and every one of its passes pays them.

For every linear of the compiled model and each FIFO depth: the bubbles inside the rows
and at their end, checked by running every row through the FIFO with them (no overflow,
empty at the end); and the cycles they add to a token against the card's pass cycles
(``in + per_group`` a group of output rows) on 12 tiles (the FPGA card) and 4,096.

    python research/two_lane_tile.py   -> results/two_lane_tile.json

MEASURED (a static property of the compiled route ids; the tile itself is checked against
the golden model in hardware/rtl/test_bf16w_tile.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEPTHS = (8, 16, 32, 64)
TILES = (12, 4096)
PER_GROUP = 9  # overlapped passes: in + 8, + 1 for registered route terms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--out", default=str(ROOT / "results" / "two_lane_tile.json"))
    args = ap.parse_args()

    from railnet.artifacts.route_packing import load_route_ids
    from railnet.runtime.defer_plan import check_plan, plan_bubbles

    artifact = Path(args.artifact)
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))["tensors"]
    rows_out = []
    t0 = time.time()
    for name, e in manifest.items():
        art = json.loads((artifact / e["artifact"]).read_text(encoding="utf-8"))
        n_terms = np.zeros(len(art["routes"]) + 1, dtype=np.int8)
        for k, v in art["routes"].items():
            n_terms[int(k)] = len(v)
        out_f, in_f = e["shape"]
        terms = n_terms[np.asarray(load_route_ids(artifact, e)).reshape(out_f, in_f)]
        row = {"tensor": name, "out": out_f, "in": in_f, "by_depth": {}}
        for depth in DEPTHS:
            before = plan_bubbles(terms, depth)
            run = check_plan(terms, depth, before)
            if run["overflows"] or run["left"]:
                raise SystemExit(f"{name} depth {depth}: the plan leaves {run}")
            row["by_depth"][str(depth)] = {
                "inside": int((before < in_f).sum()),
                "tail": int((before == in_f).sum()),
                "peak": run["peak"],
            }
        rows_out.append(row)
        print(name, row["by_depth"], f"{time.time() - t0:.0f} s", flush=True)

    summary = {}
    for depth in DEPTHS:
        d = str(depth)
        per_tiles = {}
        for n in TILES:
            base = sum(math.ceil(r["out"] / n) * (r["in"] + PER_GROUP) for r in rows_out)
            extra = sum(
                math.ceil(r["out"] / n) * (r["by_depth"][d]["inside"] + r["by_depth"][d]["tail"])
                for r in rows_out
            )
            per_tiles[str(n)] = {
                "pass_cycles": base,
                "bubble_cycles": extra,
                "overhead": round(extra / base, 5),
            }
        summary[d] = {
            "linears_with_inside_bubbles": sum(r["by_depth"][d]["inside"] > 0 for r in rows_out),
            "bubbles_inside_max": max(r["by_depth"][d]["inside"] for r in rows_out),
            "bubbles_tail_max": max(r["by_depth"][d]["tail"] for r in rows_out),
            "bubbles_mean_per_linear": round(
                float(
                    np.mean(
                        [
                            sum(r["by_depth"][d].values()) - r["by_depth"][d]["peak"]
                            for r in rows_out
                        ]
                    )
                ),
                2,  # fmt: skip
            ),
            "by_tiles": per_tiles,
        }
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": str(artifact.relative_to(ROOT) if artifact.is_relative_to(ROOT) else artifact),
        "evidence_tier": "MEASURED (static: every row of every linear run through the FIFO)",
        "summary_by_defer_depth": summary,
        "linears": rows_out,
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
