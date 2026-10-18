"""Where a Gemma3 1B layer's cycles go on the layer unit's sequencer, instruction by instruction.

The card RTL runs a Gemma3 1B decode step in 103.5 M cycles on 12 tiles, 1.12 M of them --
43,000 a layer -- in the layer math, which runs one instruction after another
(research/rtl_token_on_card_verilator.py). With thousands of tiles the linears shrink by the
tile count and the layer math does not, so its cycles bound a token. This runs one Gemma3 1B
layer's program on ``LayerSeq`` at the model's sizes (hidden 1,152, intermediate 6,912, four
query heads on one key-value head of width 256, a 2-key cache) in Amaranth's simulator, the
linears answered at once (results back a word a cycle), and counts the cycles each
instruction takes (from the sequencer's program counter, ``perf_pc``):

    python research/layer_seq_cycles.py [--pos 0] -> results/layer_seq_cycles.json

SIMULATED (RTL in Amaranth's simulator). Timing does not depend on the values: they are
random, the norms' scales zero.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OPS = ("END", "NORM", "LIN", "ROPE", "KVW", "ATTN", "GELU", "ADD")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pos", type=int, default=0, help="the decode step's position (keys - 1)")
    ap.add_argument("--lanes", type=int, default=1, help="the attention's lanes a head")
    ap.add_argument("--out", default=str(ROOT / "results" / "layer_seq_cycles.json"))
    args = ap.parse_args()

    from amaranth.sim import Simulator

    from hardware.rtl.layer_seq import Gemma3Layout, LayerSeq, gemma3_program

    hidden, inter, heads, kv, hd = 1152, 6912, 4, 1, 256
    lay = Gemma3Layout(hidden, inter, heads, kv, hd, 1)
    prog = gemma3_program(lay, hd**-0.5, [512])
    n_max = max(2, args.pos + 1)
    dut = LayerSeq(hidden, inter, heads, kv, hd, 1, n_max=n_max, vdepth=1 << 15,
                   wdepth=1 << 13, pdepth=64, attn_lanes=args.lanes)  # fmt: skip
    rng = np.random.default_rng(0)
    per_pc: dict = defaultdict(int)
    total = [0]

    async def tb(ctx):
        async def write(we, addr, data, a, v):
            ctx.set(we, 1)
            ctx.set(addr, a)
            ctx.set(data, v)
            await ctx.tick()
            ctx.set(we, 0)

        for k, op in enumerate(prog):
            await write(dut.p_we, dut.p_addr, dut.p_data, k, op.word())
        vec = list(rng.standard_normal(hidden)) + list(rng.uniform(-1, 1, 2 * hd)) * 2
        addrs = (
            [lay.v["h"] + k for k in range(hidden)]
            + [lay.v["rope_local"] + k for k in range(2 * hd)]
            + [lay.v["rope_global"] + k for k in range(2 * hd)]
        )
        for a, x in zip(addrs, vec):
            await write(dut.host_we, dut.host_addr, dut.host_wdata, a,
                        int(np.float64(x).view(np.uint64)))  # fmt: skip
        ctx.set(dut.pos, args.pos)
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        ctx.set(dut.lin_ready, 1)
        while not ctx.get(dut.done):
            # DECODE has moved the program counter on: the instruction running is pc - 1
            # (the next one's two fetch cycles count to it too)
            pc = ctx.get(dut.perf_pc) - 1
            valid, last = ctx.get(dut.lin_valid), ctx.get(dut.lin_last)
            rows = ctx.get(dut.lin_rows)
            await ctx.tick()
            per_pc[pc] += 1
            total[0] += 1
            if valid and last:  # the linear's results at once, a word a cycle
                for _ in range(rows):
                    ctx.set(dut.res_data, 0)
                    ctx.set(dut.res_valid, 1)
                    await ctx.tick()
                    per_pc[pc] += 1
                    total[0] += 1
                ctx.set(dut.res_valid, 0)

    t0 = time.perf_counter()
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    wall = time.perf_counter() - t0

    rows = []
    by_op: dict = defaultdict(int)
    for k, op in enumerate(prog[:-1]):  # END ends the run
        name = OPS[op.op]
        c = per_pc.get(k, 0)
        by_op[name] += c
        rows.append({"pc": k, "op": name, "n": op.n, "m": op.m, "cycles": c})
    by_op["fetch"] = per_pc.get(-1, 0)  # the first instruction's fetch
    math = sum(c for name, c in by_op.items() if name != "LIN")
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (LayerSeq RTL, Amaranth simulator; linears answered at once)",
        "model": {
            "hidden": hidden,
            "inter": inter,
            "heads": heads,
            "kv_heads": kv,
            "head_dim": hd,
            "pos": args.pos,
            "n_max": n_max,
            "attn_lanes": args.lanes,
        },  # fmt: skip
        "cycles_a_layer": total[0],
        "layer_math_cycles_a_layer": math,
        "by_op": dict(by_op),
        "instructions": rows,
        "sim_wall_s": round(wall, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "instructions"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
