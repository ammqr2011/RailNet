"""How DRAM latency, bandwidth and prefetch depth affect the card, on the RTL.

ResidentWeightTop(weight_port="external") fetches weight words through a
request/response port with a prefetch FIFO; the co-sim bridge plays the DRAM
(in-order, fixed latency, at most one request per `interval` cycles). For one
layer (16 x 256: 4 output groups) this sweeps latency, interval and FIFO depth,
checks every run is exact, and reports cycles against the 1-cycle on-chip case.

Run: python research/dram_latency_sweep.py   Writes results/dram_latency_sweep.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.cosim_helpers import exact_product, int8_tensor

    rng = np.random.default_rng(0)
    ct = int8_tensor(rng, out_f=16, in_f=256)
    x = rng.integers(-100, 101, ct.in_features)
    want = exact_product(ct, x)
    rows = []
    for interval in (1, 2):
        for depth in (16, 64, 256):
            for latency in (1, 20, 50, 100, 200):
                card = RtlSimBridge(
                    num_tiles=4,
                    rails=32,
                    codebook_depth=64,
                    resident_words=4096,
                    x_depth=256,
                    weight_port="external",
                    fifo_depth=depth,
                    dram_latency=latency,
                    dram_interval=interval,
                )
                try:
                    d = RailNetPCIeDriver(bridge=card)
                    d.load_resident(ct)
                    c0 = card.cycles
                    y = d.dispatch_linear(x, ct)
                    cycles = card.cycles - c0
                finally:
                    card.close()
                exact = bool(np.array_equal(y, want))
                rows.append(
                    {
                        "dram_latency": latency,
                        "dram_interval": interval,
                        "fifo_depth": depth,
                        "cycles": cycles,
                        "exact": exact,
                    }
                )
                print(
                    f"interval={interval} fifo={depth:3d} latency={latency:3d}: {cycles} cycles exact={exact}",
                    flush=True,
                )
    base = next(
        r["cycles"]
        for r in rows
        if r["dram_latency"] == 1 and r["dram_interval"] == 1 and r["fifo_depth"] == 16
    )
    for r in rows:
        r["slowdown_vs_latency_1"] = round(r["cycles"] / base, 3)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "layer": {"out_features": 16, "in_features": 256, "output_groups": 4, "tiles": 4},
        "all_exact": all(r["exact"] for r in rows),
        "runs": rows,
        "reading": (
            "A prefetch FIFO at least as deep as latency x (words per cycle) hides the latency: the "
            "tiles consume one word per cycle, so bandwidth below one word per cycle (interval 2) "
            "slows every pass proportionally whatever the FIFO. Part of the first fetch of each "
            "pass overlaps the Stage-A flush. A card's DRAM must therefore deliver N x 16 bits per "
            "cycle for N tiles (N x 8 with 8-bit route ids), which is the weight-memory bound in "
            "the throughput model (CLM-27)."
        ),
        "evidence_tier": "SIMULATED (cycle-accurate RTL; the DRAM is a behavioural latency/bandwidth model)",
    }
    out = ROOT / "results" / "dram_latency_sweep.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"all exact: {report['all_exact']} -> {out}")
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
