"""A Stage A lane of the RTL, placed in sky130 with OpenROAD: area, timing, clock tree, power.

The energy A/Bs priced Stage A from gates without wires or a clock tree. This takes the
RTL's own lane (hardware/rtl/bf16w_tile.py ``StageALaneBatched``: the rail accumulators,
their read-modify-write, forwarding, flush and Stage B port), synthesizes it to the
sky130_fd_sc_hd library with Yosys (the accumulator memory as flip-flops and a read
multiplexer), and runs it through OpenROAD: floorplan, pin placement, global and detailed
placement, clock-tree synthesis, placement-based parasitics, static timing and power.
``--split 32`` builds the split-accumulator lane (CLM-122) for the same comparison.

Power here is vectorless (``--activity``, a toggle rate on every input, propagated by
OpenSTA; the clock at its frequency): the clock tree's and the flip-flops' clock power are
real, the data power an estimate. Evidence tier: PLACED (OpenROAD placement and CTS;
not routed), timing and power from placement parasitics.

    python3.13 research/sky130_lane_pnr.py --pdk <sky130A> --rails 128 --split 0
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sky130_power as sp  # noqa: E402

# sky130 routing tracks (offset, pitch in um), as the open flows give them
TRACKS = {
    "li1": (0.23, 0.46, 0.17, 0.34),
    "met1": (0.17, 0.34, 0.17, 0.34),
    "met2": (0.23, 0.46, 0.23, 0.46),
    "met3": (0.34, 0.68, 0.34, 0.68),
    "met4": (0.46, 0.92, 0.46, 0.92),
    "met5": (1.70, 3.40, 1.70, 3.40),
}


def synthesize(comp, name: str, work: Path, lib: Path, period_ns: float, clock_gate: bool) -> dict:
    from amaranth.back import rtlil

    work.mkdir(parents=True, exist_ok=True)
    (work / f"{name}.il").write_text(rtlil.convert(comp, name=name))
    local = work / lib.name
    if not local.exists():
        shutil.copyfile(lib, local)
    dont = " ".join(f"-dont_use {d}" for d in sp.DONT_USE)
    # clockgate: each set of flip-flops sharing an enable (an accumulator word's) behind one
    # clock gate, as ASIC flows do -- else every word's flip-flops are clocked every cycle
    gate = (
        "clockgate -pos sky130_fd_sc_hd__dlclkp_1 GATE:CLK:GCLK -min_net_size 4; "
        if clock_gate
        else ""
    )
    script = (
        # the adders as Kogge-Stone prefix trees, not ripple chains (a 44-bit ripple add alone
        # takes about 20 ns in sky130)
        f"read_liberty -lib {lib.name}; read_rtlil {name}.il; synth -flatten -top {name} -run :fine; "
        "opt -fast -full; memory_map; opt -full; techmap -map +/techmap.v -map +/choices/kogge-stone.v; "
        f"opt -fast; synth -top {name} -run check:; {gate}"
        f"dfflibmap -liberty {lib.name} {dont}; abc -D {int(period_ns * 1000)} -liberty {lib.name} {dont}; "
        "setundef -zero; "
        "hilomap -singleton -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO; "
        "splitnets; opt_clean -purge; insbuf -buf sky130_fd_sc_hd__buf_1 A X; "
        f"tee -o {name}.stat stat -liberty {lib.name}; write_verilog -noattr -noexpr -nohex -nodec {name}.v"
    )
    subprocess.run([sp.YOSYS, "-q", "-p", script], check=True, cwd=work)
    v = work / f"{name}.v"
    v.write_text(re.sub(r"\b(input|output|wire|reg)\s+signed\b", r"\1", v.read_text()))
    stat = (work / f"{name}.stat").read_text()
    m = re.search(r"Chip area for (?:top )?module '\\\\?" + name + r"':\s*([0-9.]+)", stat)
    counts = {
        c: int(n) for n, c in re.findall(r"^\s*([0-9]+)\s+\S+\s+(sky130_fd_sc_hd__\w+)", stat, re.M)
    }
    flops = sum(n for c, n in counts.items() if re.search(r"__e?df", c))
    gates = sum(n for c, n in counts.items() if "dlclkp" in c)
    return {
        "verilog": v,
        "area_um2": float(m.group(1)) if m else None,
        "cells": sum(counts.values()),
        "flops": flops,
        "enable_flops": sum(n for c, n in counts.items() if "__edf" in c),
        "clock_gates": gates,
    }


def openroad(
    verilog: Path,
    name: str,
    pdk: Path,
    lib: Path,
    period: float,
    util: float,
    activity: float,
    work: Path,
) -> dict:
    ref = pdk / "libs.ref" / "sky130_fd_sc_hd"
    tl = [
        f"read_lef {ref / 'techlef' / 'sky130_fd_sc_hd__nom.tlef'}",
        f"read_lef {ref / 'lef' / 'sky130_fd_sc_hd.lef'}",
        f"read_liberty {lib}",
        f"read_verilog {verilog}",
        f"link_design {name}",
        f"create_clock -name clk -period {period} [get_ports clk]",
        "set_input_delay 0 -clock clk [delete_from_list [all_inputs] [get_ports clk]]",
        "set_output_delay 0 -clock clk [all_outputs]",
        "set_wire_rc -signal -layer met2",
        "set_wire_rc -clock -layer met3",
        f"initialize_floorplan -utilization {util} -aspect_ratio 1 -core_space 5 -site unithd",
    ]
    for layer, (xo, xp, yo, yp) in TRACKS.items():
        tl.append(f"make_tracks {layer} -x_offset {xo} -x_pitch {xp} -y_offset {yo} -y_pitch {yp}")
    tl += [
        "place_pins -hor_layers met3 -ver_layers met2",
        "global_placement -density 0.6",
        "detailed_placement",
        "estimate_parasitics -placement",
        'puts "PRE_CTS_WNS [sta::worst_slack_cmd max]"',
        "clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 "
        "-buf_list {sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8} -sink_clustering_enable",
        "set_propagated_clock [all_clocks]",
        "detailed_placement",
        "estimate_parasitics -placement",
        "report_design_area",
        'puts "WNS [sta::worst_slack_cmd max]"',
        'puts "WHS [sta::worst_slack_cmd min]"',
        "report_clock_skew",
        f"set_power_activity -input -activity {activity} -duty 0.5",
        "report_power -digits 6",
        'puts "CTS_BUFS [llength [get_cells * -filter {ref_name =~ sky130_fd_sc_hd__clkbuf*}]]"',
        "exit",
    ]
    (work / "flow.tcl").write_text("\n".join(tl) + "\n")
    t0 = time.perf_counter()
    r = subprocess.run(
        [
            str(Path(sp.find_sta()).parent / "openroad"),
            "-no_init",
            "-no_splash",
            "-exit",
            str(work / "flow.tcl"),
        ],
        capture_output=True,
        text=True,
        timeout=7200,
        cwd=work,
    )
    out = r.stdout + r.stderr
    (work / "flow.log").write_text(out)

    def num(pat):
        m = re.search(pat, out, re.M)
        return float(m.group(1)) if m else None

    def ns(v):
        return None if v is None else round(v * 1e9, 3)

    groups = {}
    for g in ("Sequential", "Combinational", "Clock", "Total"):
        m = re.search(
            rf"^{g}\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)", out, re.M
        )
        if m:
            groups[g.lower()] = {
                k: float(v)
                for k, v in zip(("internal", "switching", "leakage", "total"), m.groups())
            }
    area = re.search(r"Design area\s+([0-9.]+)\s+u\^2\s+([0-9.]+)% utilization", out)
    return {
        "openroad_s": round(time.perf_counter() - t0, 1),
        "returncode": r.returncode,
        "design_area_um2": float(area.group(1)) if area else None,
        "utilization_pct": float(area.group(2)) if area else None,
        # OpenSTA's slack commands answer in seconds
        "wns_ns_pre_cts": ns(num(r"^PRE_CTS_WNS\s+([-0-9.eE+]+)")),
        "wns_ns": ns(num(r"^WNS\s+([-0-9.eE+]+)")),
        "whs_ns": ns(num(r"^WHS\s+([-0-9.eE+]+)")),
        "clock_buffers": num(r"^CTS_BUFS\s+([0-9]+)"),
        "power_w": groups,
        "errors": [ln for ln in out.splitlines() if re.match(r"\[?(ERROR|Error)", ln)][:5],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdk", required=True, help="the sky130A directory (libs.ref/sky130_fd_sc_hd)")
    ap.add_argument("--corner", default="tt_025C_1v80")
    ap.add_argument("--rails", type=int, default=128)
    ap.add_argument("--acc", type=int, default=44)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--period", type=float, default=10.0, help="clock period, ns")
    ap.add_argument("--util", type=float, default=50.0)
    ap.add_argument(
        "--activity",
        type=float,
        default=0.1,
        help="input toggles a clock period (vectorless power)",
    )
    ap.add_argument(
        "--no-clock-gate",
        action="store_true",
        help="leave the accumulator words' enables in the flip-flops",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from hardware.rtl.bf16w_tile import StageALaneBatched

    pdk = Path(a.pdk)
    lib = pdk / "libs.ref" / "sky130_fd_sc_hd" / "lib" / f"sky130_fd_sc_hd__{a.corner}.lib"
    name = (
        f"lane_r{a.rails}_a{a.acc}"
        + (f"_split{a.split}" if a.split else "")
        + ("_nocg" if a.no_clock_gate else "")
    )
    work = Path(os.environ.get("RAILNET_PNR_WORK", "/tmp")) / f"sky130_{name}"
    t0 = time.perf_counter()
    comp = StageALaneBatched(a.rails, 32, a.acc, 1, split_low=a.split)
    syn = synthesize(comp, name, work, lib, a.period, not a.no_clock_gate)
    print(
        json.dumps({"synth": {k: (str(v) if isinstance(v, Path) else v) for k, v in syn.items()}}),
        flush=True,
    )
    pnr = openroad(syn["verilog"], name, pdk, lib, a.period, a.util, a.activity, work)
    print(json.dumps(pnr), flush=True)
    out = {
        "description": "The RTL's Stage A lane (StageALaneBatched) synthesized to sky130_fd_sc_hd and placed with "
        "OpenROAD (floorplan, global and detailed placement, clock-tree synthesis), timing and power "
        "from placement parasitics.",
        "evidence_tier": "PLACED (OpenROAD placement + CTS, not routed); power vectorless (input activity "
        f"{a.activity} a period), clock power real",
        "lane": {"rails": a.rails, "act_w": 32, "acc_w": a.acc, "split_low": a.split, "batch": 1},
        "corner": a.corner,
        "period_ns": a.period,
        "utilization_target": a.util,
        "clock_gating": not a.no_clock_gate,
        "synthesis": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in syn.items() if k != "verilog"
        },
        "openroad": pnr,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    path = Path(a.out or f"results/sky130_{name}_pnr.json")
    path.write_text(json.dumps(out, indent=1))
    print("->", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
