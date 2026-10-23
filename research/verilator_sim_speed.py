"""Verilator's cycles a second on a small layer card, the layer units on their clock enable
or on a gated clock (``LayerSeq(unit_clock=...)``).

The card: 4 exact tiles with the layer sequencer (hidden 64, a head of 64, two layers), as
tests/hardware/test_layer_card.py builds it. The sequencer idles -- its units off, as
through a linear, most of a token -- and the bench times 200,000 cycles. On the enable the
simulator still evaluates every unit's logic each cycle; on a gated clock it runs a unit's
logic only on the cycles its clock ticks.

    python research/verilator_sim_speed.py [--unit-clock gated enable] [--attn-lanes 1]
        -> results/verilator_sim_speed.json

MEASURED (wall clock of the simulation on this machine; SIMULATED RTL).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "verilator_sim_speed.json"


def measure(unit_clock: str, lanes: int, cycles: int) -> dict:
    from hardware.rtl.verilator_sim import VerilatorBridge

    seq = dict(hidden=64, inter=128, heads=4, kv_heads=1, head_dim=64, layers=2, n_max=4,
               vdepth=512, wdepth=256, pdepth=64, attn_lanes=lanes, unit_clock=unit_clock)  # fmt: skip
    card = dict(datapath="bf16w", lanes=3, acc_lanes=2, defer_depth=2, num_tiles=4, rails=256,
                codebook_depth=512, resident_words=4096, x_depth=128, prog_words=8192, topk=4)  # fmt: skip
    t0 = time.perf_counter()
    bridge = VerilatorBridge(layer_seq=seq, **card)
    build = time.perf_counter() - t0
    try:
        bridge.drain_results(1000)
        t0 = time.perf_counter()
        bridge.drain_results(cycles)
        run = time.perf_counter() - t0
    finally:
        bridge.close()
    return {
        "unit_clock": unit_clock,
        "attn_lanes": lanes,
        "build_s": round(build, 1),
        "cycles": cycles,
        "kcycles_per_s": round(cycles / run / 1e3, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--unit-clock", nargs="+", default=["gated", "enable"])
    ap.add_argument("--attn-lanes", type=int, default=1)
    ap.add_argument("--cycles", type=int, default=200_000)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    runs = [measure(u, args.attn_lanes, args.cycles) for u in args.unit_clock]
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED (Verilator simulation speed) of SIMULATED RTL",
        "cpus": os.cpu_count(),
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
