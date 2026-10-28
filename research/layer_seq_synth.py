"""What the layer sequencer and its float64 units cost in FPGA logic (Yosys, ECP5).

The card's layer unit (hardware/rtl/layer_seq.py: ``LayerSeq`` with RmsNorm for the hidden
width and the head width, Rope, GeluTanh, an adder, and AttnHead's dot product, softmax and
mix) runs a Gemma3 1B decode step's float64 math on the card (CLM-89), but has not been placed
and routed. This synthesizes it at Gemma3 1B's widths (hidden 1,152, intermediate 6,912, four
query heads on one key-value head of width 256) with small vector and scale memories (on a
board those would be card DRAM or SRAM macros, not FPGA block RAM: Gemma3 1B's norm scales
alone are 134,272 x 64 bits) and reports Yosys's cell counts, next to the 12-tile card's own.

The eight-wide unit (``--attn-lanes 8``: eight GELUs, rotaries and adders, an eight-wide
RMSNorm, eight attention lanes a head) is hundreds of float64 operators the same line for
line: with ``--hierarchy`` its RTLIL's identical modules are merged (verilator_sim.dedupe_rtlil)
and Yosys synthesizes each once, keeping the hierarchy (``synth_ecp5 -noflatten``; no
optimization across a module's ports, so the counts are if anything high), the totals
those of the whole hierarchy.

    python research/layer_seq_synth.py [--layers 1] [--attn-lanes 8 --hierarchy]
        -> results/layer_seq_synth_ecp5.json (_wide.json for the eight-wide unit)

SYNTHESIZED (Yosys synth_ecp5): no placement, routing or timing.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ECP5_85F = {"LUT4": 83640, "TRELLIS_FF": 83640, "MULT18X18D": 156, "DP16KD": 208}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layers", type=int, default=1, help="KV cache slots (layers x heads)")
    ap.add_argument("--vdepth", type=int, default=1 << 15, help="vector memory words")
    ap.add_argument("--wdepth", type=int, default=1 << 10, help="scale memory words")
    ap.add_argument("--attn-lanes", type=int, default=1)
    ap.add_argument("--hierarchy", action="store_true",
                    help="merge identical modules and synthesize without flattening")  # fmt: skip
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--native",
        action="store_true",
        help="the system's (64-bit) yosys instead of yowasp-yosys, whose WebAssembly heap of"
        " 4 GB the eight-lane sequencer exceeds",
    )
    ap.add_argument("--attn-only", action="store_true",
                    help="the sequencer's attention unit alone (AttnHead), for its share")  # fmt: skip
    args = ap.parse_args()
    if args.out is None:
        name = ("layer_seq_synth_ecp5" + ("_attn" if args.attn_only else "")
                + ("_wide" if args.attn_lanes > 1 else "") + ".json")  # fmt: skip
        args.out = str(ROOT / "results" / name)

    from amaranth.back import rtlil
    from yowasp_yosys import run_yosys

    from hardware.rtl.layer_seq import LayerSeq

    hidden, inter, heads, kv, hd = 1152, 6912, 4, 1, 256
    if args.attn_only:  # the attention unit as the sequencer builds it (heads // kv a run)
        from hardware.rtl.layer_unit import AttnHead

        dut = AttnHead(hd, 2, slots=args.layers * kv, heads=heads // kv, lanes=args.attn_lanes)
        top_name = "attn_head"
    else:
        dut = LayerSeq(hidden, inter, heads, kv, hd, args.layers, n_max=2, vdepth=args.vdepth,
                       wdepth=args.wdepth, pdepth=1024, attn_lanes=args.attn_lanes,
                       res_words=8 if args.attn_lanes > 1 else 1)  # fmt: skip
        top_name = "layer_seq"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # the RTLIL in a forked child: its gigabytes (~7 GB at eight lanes) leave with it
        # instead of sitting beside Yosys for the hours it runs
        pid = os.fork() if hasattr(os, "fork") else 0
        if pid == 0:
            code = 1
            try:
                il = rtlil.convert(dut, name=top_name)
                if args.hierarchy:
                    from hardware.rtl.verilator_sim import dedupe_rtlil

                    il = dedupe_rtlil(il)
                (work / "seq.il").write_text(il)
                code = 0
            finally:
                if hasattr(os, "fork"):
                    os._exit(code)
        else:
            _, status = os.waitpid(pid, 0)
            if status != 0:
                raise SystemExit(f"the RTLIL export failed in its child (status {status})")
        flat = " -noflatten" if args.hierarchy else ""
        top = f" -top {top_name}" if args.hierarchy else ""
        (work / "seq.ys").write_text(
            f"read_rtlil seq.il\nsynth_ecp5{flat} -top {top_name}\nstat{top}\n"
            f"tee -o stat.txt stat{top}\n"
        )
        if args.native:
            rc = subprocess.run(
                ["yosys", "-q", "-l", "yosys.log", "-s", "seq.ys"], cwd=work
            ).returncode
        else:
            with contextlib.chdir(work):  # yowasp-yosys sees only the working directory
                rc = run_yosys(["-q", "-l", "yosys.log", "-s", "seq.ys"])
        text = (work / "stat.txt").read_text() if (work / "stat.txt").exists() else ""
        log_tail = (work / "yosys.log").read_text()[-2000:] if rc else ""
    wall = time.perf_counter() - t0
    cells = {}
    for name in ("LUT4", "TRELLIS_FF", "MULT18X18D", "DP16KD", "CCU2C", "PFUMX", "L6MUX21",
                 "TRELLIS_DPR16X4", "ALU54B"):  # fmt: skip
        # "<count>   <cell>" (Yosys 0.4x) or "<cell>   <count>" (older)
        m = re.findall(rf"^\s*(\d+)\s+{name}\s*$", text, flags=re.M) or re.findall(
            rf"^\s*{name}\s+(\d+)\s*$", text, flags=re.M
        )
        if m:
            cells[name] = int(m[-1])
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "yosys": "native (system) yosys" if args.native else "yowasp-yosys",
        "evidence_tier": "SYNTHESIZED (Yosys synth_ecp5; no placement, routing or timing)",
        "design": {
            "hidden": hidden,
            "inter": inter,
            "heads": heads,
            "kv_heads": kv,
            "head_dim": hd,
            "kv_slots": args.layers * kv,
            "n_max": 2,
            "vdepth": args.vdepth,
            "wdepth": args.wdepth,
            "attn_lanes": args.attn_lanes,
            "attention_unit_only": bool(args.attn_only),
            "hierarchy_kept": bool(args.hierarchy),
        },  # fmt: skip
        "yosys_exit": rc,
        "cells": cells,
        "ecp5_85f": ECP5_85F,
        "fraction_of_ecp5_85f": {
            k: round(cells[k] / v, 3) for k, v in ECP5_85F.items() if k in cells
        },
        "card12_placed": {
            "LUT4": 52596,
            "DP16KD": 167,
            "MULT18X18D": 37,
            "source": "results/fpga_railnet_card12_bf16w_fp16_cbshare_code10_cg3_railshare_"
            "treg_rmwreg_abort_r256_l3_s1_router2_50mhz_pnr.json",
        },
        "synth_wall_s": round(wall, 1),
    }
    report["yosys_stat"] = text.strip().splitlines()[-40:]
    if rc:
        report["yosys_log_tail"] = log_tail
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
