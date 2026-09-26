"""Cycles per tile-grid pass, read from the RTL's own performance counter.

RailNetTop counts clock cycles from start to done (FLUSH, STREAM_IN, DRAIN,
reduction, STREAM_OUT) in REG_CYCLE_COUNT. This runs single-group passes of
growing length on the resident-weight design in RTL simulation -- recorded
(activations from the host, one beat per cycle) and replayed (activations from
the on-card buffer) -- reads the counter after each, and fits

    cycles = a * in_features + b

so a throughput model can use measured cycles instead of assumed ones. CSR
programming happens before the counter starts and is not included.

Run: python research/measure_pass_cycles.py
Writes results/pass_cycles.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.cosim_helpers import exact_product, int8_tensor

    tiles, rails = 4, 32
    lengths = (32, 128, 512, 1024)
    card = RtlSimBridge(
        num_tiles=tiles,
        rails=rails,
        codebook_depth=64,
        resident_words=2 * max(lengths) * 2,
        x_depth=max(lengths),
    )
    rng = np.random.default_rng(0)
    rows = []
    try:
        for in_f in lengths:
            ct = int8_tensor(rng, out_f=2 * tiles, in_f=in_f, rails=16, routes=48)
            driver = RailNetPCIeDriver(bridge=card)
            driver.load_resident(ct)
            x = rng.integers(-50, 51, in_f)

            # Group 0 records (host streams), group 1 replays: read the counter
            # after each by dispatching one group at a time.
            per_group = []
            orig = driver.read_results

            def read_and_count(n, scale=1.0, _orig=orig):
                out = _orig(n, scale=scale)
                per_group.append(driver.read_csr(REG_CYCLE_COUNT))
                return out

            driver.read_results = read_and_count
            y = driver.dispatch_linear(x, ct)
            if not np.array_equal(y, exact_product(ct, x)):
                raise SystemExit(f"in_features={in_f}: RTL result is not exact")
            rows.append(
                {
                    "in_features": in_f,
                    "recorded_pass_cycles": per_group[0],
                    "replayed_pass_cycles": per_group[1],
                }
            )
            print(
                f"in_f={in_f:5d}: recorded {per_group[0]:6d} cycles, replayed {per_group[1]:6d}",
                flush=True,
            )
    finally:
        card.close()

    fits = {}
    for key in ("recorded_pass_cycles", "replayed_pass_cycles"):
        a, b = np.polyfit([r["in_features"] for r in rows], [r[key] for r in rows], 1)
        fits[key] = {"cycles_per_input": round(float(a), 4), "fixed_cycles": round(float(b), 1)}
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "design": {"top": "ResidentWeightTop", "tiles": tiles, "rails": rails},
        "counter": "REG_CYCLE_COUNT (start to done; CSR programming excluded)",
        "passes": rows,
        "fit": fits,
        "evidence_tier": "SIMULATED (cycle-accurate RTL simulation)",
        "notes": (
            "One tile consumes one input (one weight of its row) per cycle; the fixed part is "
            "the Stage-A flush (rails + 3), drain, the Stage-B reduction over the rails and "
            "the result gather. Each pass covers num_tiles output rows."
        ),
    }
    out = ROOT / "results" / "pass_cycles.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(fits, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
