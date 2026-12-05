"""Attention at long contexts on the RTL, bit for bit: AttnHead at Gemma3 1B's head shape (4
query heads on one key-value head, 256 wide, eight lanes) compiled by Verilator, over caches
of up to 4,096 keys, each with the whole cache (a global layer) and with Gemma3's 512-key
sliding window (a local one), every head's output against the host's ``attend``.

The card has run whole decode steps only at the first positions (the cache two keys long);
here the unit that holds the cache and its softmax over every key is run at the lengths a
real conversation reaches, with the window's mask moving through the cache. It also gives
the cycles a key at length (the slope between lengths).

A windowed run walks only its window's keys (``AttnHead(trim=True)``, the default) or, with
``--no-trim``, the whole cache with the keys before the window masked, as the unit did
before (results/attn_long_context.json: a windowed run cost what a global one does).

    python research/attn_long_context.py [--ns 512 1024 2048 4096] [--window 512] [--no-trim]
        -> results/attn_long_context_trim.json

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
OUT = ROOT / "results" / "attn_long_context_trim.json"


def main() -> int:
    from attn_overlap_cycles import attend_runs, host_attend

    from hardware.rtl.layer_unit import AttnHead
    from hardware.rtl.verilator_unit import VerilatedComponent

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ns", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--no-trim", action="store_true", help="walk the whole cache, masked")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    d, heads = args.head_dim, args.heads
    q_scale = float(d**-0.5)
    t0 = time.perf_counter()
    trim = not args.no_trim
    dut = AttnHead(d, n_max=max(args.ns), slots=1, heads=heads, lanes=args.lanes, trim=trim)
    vc = VerilatedComponent(dut, top="attn_head_long" + ("_trim" if trim else ""))
    build_s = time.perf_counter() - t0
    rng = np.random.default_rng(args.seed)
    runs = []
    try:
        for n in args.ns:
            for lo in (0, max(0, n - args.window)):
                q = rng.standard_normal((heads, d)) * 3.0
                k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
                v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
                t1 = time.perf_counter()
                got, cycles = attend_runs(vc, [(q, k, v, lo)], q_scale, dut.chunks, heads)
                sim_s = time.perf_counter() - t1
                want = host_attend(q, k, v, lo, q_scale).view(np.uint64)
                equal = sum(int(np.count_nonzero(got[0][h] == want[h])) for h in range(heads))
                runs.append({
                    "keys": n,
                    "window_from": lo,
                    "keys_attended": n - lo,
                    "values_equal": equal,
                    "of": heads * d,
                    "cycles": cycles,
                    "sim_s": round(sim_s, 1),
                })  # fmt: skip
                print(json.dumps(runs[-1]), flush=True)
    finally:
        vc.close()
    glob = [r for r in runs if r["window_from"] == 0]
    slope = (glob[-1]["cycles"] - glob[0]["cycles"]) / (glob[-1]["keys"] - glob[0]["keys"])
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (AttnHead RTL, Verilator; outputs against the host's attend)",
        "shape": {"head_dim": d, "heads": heads, "kv_heads": 1, "lanes": args.lanes},
        "window": args.window,
        "trim": trim,
        "build_s": round(build_s, 1),
        "runs": runs,
        "all_bits_equal": all(r["values_equal"] == r["of"] for r in runs),
        "cycles_per_key_global": round(slope, 3),
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    loc = [r for r in runs if r["window_from"] > 0]
    if loc:  # a windowed run's cycles against the global run at the same length
        report["windowed_vs_global"] = [
            {"keys": r["keys"], "global": g["cycles"], "windowed": r["cycles"],
             "ratio": round(g["cycles"] / r["cycles"], 2)}
            for r in loc for g in glob if g["keys"] == r["keys"]
        ]  # fmt: skip
    print(json.dumps({k: report[k] for k in ("all_bits_equal", "cycles_per_key_global")}))
    return 0 if report["all_bits_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
