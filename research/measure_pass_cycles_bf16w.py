"""Cycles per pass of the BF16-weight grid, read from the RTL's own counter.

The same measurement as research/measure_pass_cycles.py, for RailNetTop(datapath="bf16w"):
single-group passes of growing length through the real driver (weight streaming,
96 rails as on Gemma3 1B, four lanes), REG_CYCLE_COUNT read after each, fitted to

    cycles = a * in_features + b

The fixed part is larger than the INT8 grid's: the Stage-A flush walks 96 rails, and the
exact Stage B walks them again through a five-stage pipeline plus a three-stage
conversion. Each result is also checked against the golden model.

Run: python research/measure_pass_cycles_bf16w.py   -> results/pass_cycles_bf16w.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    tiles, rails = 4, 96
    lengths = (32, 128, 512, 1024)
    rng = np.random.default_rng(0)
    rows = []
    card = RtlSimBridge(
        num_tiles=tiles,
        rails=rails,
        codebook_depth=64,
        route_depth=16,
        weight_stream=True,
        datapath="bf16w",
        lanes=4,
    )
    try:
        for in_f in lengths:
            ct = bf16_tensor(rng, tiles, in_f, rails=rails, routes=48)
            x = rng.standard_normal(in_f)
            y = RailNetPCIeDriver(bridge=card).dispatch_linear(x, ct)
            cycles = card.read_csr(REG_CYCLE_COUNT)
            if not np.array_equal(y, golden(ct, x)):
                raise SystemExit(f"in_features={in_f}: RTL result is not the golden model's")
            rows.append({"in_features": in_f, "pass_cycles": int(cycles)})
            print(f"in_f={in_f:5d}: {cycles:6d} cycles", flush=True)
    finally:
        card.close()

    a, b = np.polyfit([r["in_features"] for r in rows], [r["pass_cycles"] for r in rows], 1)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "design": {
            "top": "RailNetTop(datapath='bf16w', weight_stream=True)",
            "tiles": tiles,
            "rails": rails,
            "lanes": 4,
        },
        "counter": "REG_CYCLE_COUNT (start to done; CSR programming excluded)",
        "passes": rows,
        "fit": {"cycles_per_input": round(float(a), 4), "fixed_cycles": round(float(b), 1)},
        "evidence_tier": "SIMULATED (cycle-accurate RTL simulation)",
    }
    out = ROOT / "results" / "pass_cycles_bf16w.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["fit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
