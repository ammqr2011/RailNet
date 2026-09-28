"""Cycles per layer on the exact card, with and without overlapped passes, by rail count.

The resident card (ResidentWeightTop(datapath="bf16w"), weights in card memory, the
on-card engine and layer sequencer) runs a whole linear from six register writes: one pass
per output group of ``num_tiles`` rows. Without overlap each pass streams its inputs, then
Stage B walks the rails, then the results go out, and only then does the next pass start:
a group costs in_features + rails + ~20 cycles. With overlap (RailNetTop(overlap=True):
two accumulator banks per lane) the next group streams while Stage B walks the previous
one's bank, so a group costs about its inputs and the rails are walked once per layer.

For each mode and rail count this runs layers of 2, 4 and 6 output groups through the real
driver in cycle-accurate simulation, checks every result against the golden model, and
fits the simulated cycles of a steady dispatch (the layer already loaded, the second of two
calls) to

    cycles = groups x (in_features + per_group) + per_layer

The count covers the host's six register writes, streaming the activations once and
reading the results -- everything a linear costs the card after its layer is loaded.

    python research/card_layer_cycles.py [--rails 96,256] [--in-features 512]
        -> results/card_layer_cycles.json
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


def measure(overlap: bool, rails: int, in_f: int, groups: int, lanes: int, seed: int) -> dict:
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    tiles = 4
    rng = np.random.default_rng(seed)
    ct = bf16_tensor(rng, tiles * groups, in_f, rails=rails, routes=48, max_terms=lanes)
    bridge = RtlSimBridge(
        num_tiles=tiles,
        rails=rails,
        codebook_depth=64,
        resident_words=tiles * groups * in_f,
        x_depth=in_f,
        prog_words=rails + 64,
        datapath="bf16w",
        lanes=lanes,
        codebook_banks=1,
        overlap=overlap,
        max_wait_cycles=200_000,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(ct)
        cycles = []
        for _ in range(2):
            x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-6, 3, in_f)
            c0 = bridge.cycles
            y = drv.dispatch_linear(x, ct)
            cycles.append(bridge.cycles - c0)
            if not np.array_equal(y, golden(ct, x, lanes=lanes)):
                raise SystemExit(f"overlap={overlap} rails={rails} groups={groups}: not golden")
    finally:
        bridge.close()
    return {"overlap": overlap, "rails": rails, "groups": groups, "cycles": cycles}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rails", default="96,256")
    ap.add_argument("--in-features", type=int, default=512)
    ap.add_argument("--groups", default="2,4,6")
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "card_layer_cycles.json"))
    args = ap.parse_args()
    rails_list = [int(r) for r in args.rails.split(",")]
    groups_list = [int(g) for g in args.groups.split(",")]
    in_f = args.in_features

    rows, fits = [], {}
    for rails in rails_list:
        for overlap in (False, True):
            pts = []
            for g in groups_list:
                row = measure(overlap, rails, in_f, g, args.lanes, seed=rails + g)
                row["steady_cycles"] = row["cycles"][1]
                rows.append(row)
                pts.append((g, row["steady_cycles"]))
                print(json.dumps(row), flush=True)
            slope, const = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
            fits[f"rails={rails}, overlap={overlap}"] = {
                "cycles_per_group": round(float(slope), 1),
                "per_group_beyond_inputs": round(float(slope) - in_f, 1),
                "per_layer": round(float(const), 1),
                "max_residual": round(
                    float(max(abs(c - (slope * g + const)) for g, c in pts)),
                    1,
                ),
            }
            print(
                json.dumps(
                    {f"rails={rails}, overlap={overlap}": fits[f"rails={rails}, overlap={overlap}"]}
                ),
                flush=True,
            )
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "design": (
            f"ResidentWeightTop(datapath='bf16w', num_tiles=4, lanes={args.lanes}, "
            "codebook_banks=1, weight_port='onchip'), layer sequencer; overlap=False / True"
        ),
        "method": (
            f"layers of {groups_list} output groups x {in_f} inputs, loaded resident; "
            "simulated cycles of the second of two dispatches (host writes, activation "
            "stream, results), every result equal to the golden model; fitted to "
            "groups x cycles_per_group + per_layer"
        ),
        "rows": rows,
        "fits": fits,
        "evidence_tier": "SIMULATED (cycle-accurate RTL simulation through the real driver)",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
