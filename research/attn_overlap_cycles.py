"""AttnHead's cycles a cached key with a layer's key-value heads back to back, one run at a
time (``banks=1``) or two in flight (``banks=2``: a head's scores and softmax under the one
before's mix) -- measured on the RTL compiled by Verilator, every head's output checked
against the host's ``attend`` bit for bit.

A layer of Qwen2.5-32B has 8 key-value heads of 5 query heads, 128 wide; Gemma3 1B one of
4, 256 wide. The bench writes every run's keys and values into its own slot, then issues
the runs as the layer sequencer does (queries while ``q_ready``, a start while ``ready``),
and counts the cycles from the first start to the last output, at two cache lengths: the
slope is the cycles a key a key-value head.

    python research/attn_overlap_cycles.py [--shapes 128,5,8 256,4,1] [--lanes 8]
        -> results/attn_overlap_cycles.json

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
OUT = ROOT / "results" / "attn_overlap_cycles.json"
LANES = 8  # float64 values a word


def _word(vals) -> int:
    return sum(
        int(b) << (64 * j) for j, b in enumerate(np.asarray(vals, np.float64).view(np.uint64))
    )


def _runs(rng, kv_heads, heads, d, n):
    runs = []
    for r in range(kv_heads):
        q = rng.standard_normal((heads, d)) * 3.0
        k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
        v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
        runs.append((q, k, v, n // 3 if r % 2 else 0))  # every other one with a window
    return runs


def attend_runs(vc, runs, q_scale, chunks, heads):
    """The runs through the Verilated AttnHead ``vc``: each run's output bits [head][d] and
    the cycles from the first start to the last output."""
    for s, (_, k, v, _) in enumerate(runs):
        vc.set("kv_slot", s)
        for t in range(len(k)):
            vc.set("kv_key", t)
            for c in range(chunks):
                for we, mat in ((1, k), (2, v)):
                    vc.set("kv_we", we)
                    vc.set("kv_chunk", c)
                    vc.set("kv_data", _word(mat[t, c * LANES : (c + 1) * LANES]))
                    vc.tick()
    vc.set("kv_we", 0)
    outs = []
    cycles = 0
    counting = False

    def step():
        nonlocal cycles
        vc.tick()
        cycles += counting
        if vc.get("y_valid"):
            outs.append(vc.get("y"))

    for s, (q, k, _, lo) in enumerate(runs):
        while not vc.get("q_ready"):
            step()
        for h in range(heads):
            vc.set("q_head", h)
            for c in range(chunks):
                vc.set("q_we", 1)
                vc.set("q_chunk", c)
                vc.set("q_data", _word(q[h, c * LANES : (c + 1) * LANES]))
                step()
        vc.set("q_we", 0)
        vc.set("n", len(k))
        vc.set("lo", lo)
        vc.set("slot", s)
        vc.set("scale", int(np.float64(q_scale).view(np.uint64)))
        while not vc.get("ready"):
            step()
        vc.set("start", 1)
        counting = True
        step()
        vc.set("start", 0)
    while vc.get("busy"):
        step()
        if cycles > 10_000_000:
            raise RuntimeError("AttnHead did not finish")
    if len(outs) != chunks * len(runs):
        raise RuntimeError(f"{len(outs)} output groups, expected {chunks * len(runs)}")
    mask = 2**64 - 1
    got = []
    for r in range(len(runs)):
        per = outs[r * chunks : (r + 1) * chunks]
        got.append(
            [
                np.array(
                    [(w >> (512 * h + 64 * j)) & mask for w in per for j in range(LANES)],
                    dtype=np.uint64,
                )
                for h in range(heads)
            ]
        )
    return got, cycles


def host_attend(q, k, v, lo, q_scale):
    from railnet import hostmath
    from railnet.transformer import causal_mask, softmax_last

    heads, d = q.shape
    n = len(k)
    scores = hostmath.attn_scores(q[:, None, :], np.broadcast_to(k, (heads, n, d))) * q_scale
    scores = causal_mask(scores, 1, n, n - 1, sliding_window=(n - lo) if lo else None)
    return hostmath.attn_mix(softmax_last(scores), np.broadcast_to(v, (heads, n, d)))[:, 0]


def measure(d, heads, kv_heads, lanes, ns, seed=1) -> dict:
    from hardware.rtl.layer_unit import AttnHead
    from hardware.rtl.verilator_unit import VerilatedComponent

    q_scale = float(d**-0.5)
    out = {"head_dim": d, "heads": heads, "kv_heads": kv_heads, "lanes": lanes, "banks": {}}
    for banks in (1, 2):
        t0 = time.perf_counter()
        dut = AttnHead(d, n_max=max(ns), slots=kv_heads, heads=heads, lanes=lanes, banks=banks)
        vc = VerilatedComponent(dut, top=f"attn_head_b{banks}")
        build_s = time.perf_counter() - t0
        cyc, exact = {}, True
        try:
            for n in ns:
                runs = _runs(np.random.default_rng([seed, n]), kv_heads, heads, d, n)
                got, c = attend_runs(vc, runs, q_scale, dut.chunks, heads)
                cyc[n] = c
                for r, (q, k, v, lo) in enumerate(runs):
                    want = host_attend(q, k, v, lo, q_scale).view(np.uint64)
                    exact &= all(np.array_equal(got[r][h], want[h]) for h in range(heads))
        finally:
            vc.close()
        n0, n1 = min(ns), max(ns)
        out["banks"][str(banks)] = {
            "cycles": {str(n): c for n, c in cyc.items()},
            "cycles_per_key_a_kv_head": round((cyc[n1] - cyc[n0]) / (n1 - n0) / kv_heads, 3),
            "hosts_bits": bool(exact),
            "build_s": round(build_s, 1),
        }
    b1, b2 = (out["banks"][b]["cycles_per_key_a_kv_head"] for b in ("1", "2"))
    out["speedup_per_key"] = round(b1 / b2, 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shapes", nargs="+", default=["128,5,8", "256,4,1"],
                    help="head_dim,heads,kv_heads")  # fmt: skip
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--ns", type=int, nargs=2, default=[8, 40])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    runs = []
    for shape in args.shapes:
        d, heads, kv = (int(x) for x in shape.split(","))
        runs.append(measure(d, heads, kv, args.lanes, args.ns))
        print(json.dumps(runs[-1]), flush=True)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (AttnHead RTL, Verilator; outputs against the host's attend)",
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0 if all(b["hosts_bits"] for r in runs for b in r["banks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
