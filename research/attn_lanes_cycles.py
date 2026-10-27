"""Attention's cycles a cached key against its lanes: AttnHead in Verilator, the host's bits.

At long contexts a decode step is mostly attention (Gemma3 1B at 4,096 keys: ~10 cycles a key
a layer on eight lanes, about a million cycles a token against ~0.3 M for its linears on
4,096 tiles). A head's keys and value columns split over D lanes (``AttnHead(lanes=D)``, at
most a head's chunks), so the scores and the mix take about 1/D of the cycles; this measures
the cycles a key at D = 8, 16 and 32 for Gemma3 1B's head (256 wide, four query heads on one
key-value head) and at 1-8 for Qwen2.5-0.5B's (64 wide, seven query heads on each of two),
from two key counts, every head's output against the host's ``attend``.

    python research/attn_lanes_cycles.py -> results/attn_lanes_cycles.json

SIMULATED (AttnHead RTL, Verilator).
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
sys.path.insert(0, str(ROOT / "research"))
OUT = ROOT / "results" / "attn_lanes_cycles.json"
SHAPES = {  # head width, query heads a key-value head, key-value heads, lanes
    "gemma3_1b": (256, 4, 1, (8, 16, 32)),
    "qwen2_5_0_5b": (64, 7, 2, (2, 4, 8)),
}


def main() -> int:
    from attn_overlap_cycles import _runs, attend_runs, host_attend

    from hardware.rtl.layer_unit import AttnHead
    from hardware.rtl.verilator_unit import VerilatedComponent

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keys", type=int, nargs=2, default=[24, 120])
    ap.add_argument("--models", nargs="+", default=list(SHAPES))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (AttnHead RTL, Verilator; every head the host's bits)",
        "keys": args.keys,
        "rows": [],
    }
    for name in args.models:
        d, heads, kv_heads, lane_set = SHAPES[name]
        q_scale = float(d**-0.5)
        for lanes in lane_set:
            t0 = time.perf_counter()
            dut = AttnHead(d, n_max=max(args.keys), slots=kv_heads, heads=heads, lanes=lanes)
            vc = VerilatedComponent(dut, top=f"attn_{name}_l{lanes}")
            build_s = time.perf_counter() - t0
            cyc, exact = {}, True
            try:
                for n in args.keys:
                    runs = _runs(np.random.default_rng([lanes, n]), kv_heads, heads, d, n)
                    got, c = attend_runs(vc, runs, q_scale, dut.chunks, heads)
                    cyc[n] = c
                    for r, (q, k, v, lo) in enumerate(runs):
                        want = host_attend(q, k, v, lo, q_scale).view(np.uint64)
                        exact &= all(np.array_equal(got[r][h], want[h]) for h in range(heads))
            finally:
                vc.close()
            a, b = args.keys
            row = {
                "model": name,
                "head_dim": d,
                "heads_a_kv_head": heads,
                "kv_heads": kv_heads,
                "lanes": lanes,
                "cycles": {str(n): c for n, c in cyc.items()},
                "cycles_per_key_a_kv_head": round((cyc[b] - cyc[a]) / (b - a) / kv_heads, 3),
                "hosts_bits": bool(exact),
                "build_s": round(build_s, 1),
            }
            report["rows"].append(row)
            print(json.dumps(row), flush=True)
            Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0 if all(r["hosts_bits"] for r in report["rows"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
