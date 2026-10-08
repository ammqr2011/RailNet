"""Card blocks hardened in sky130 with OpenLane 2 (no Docker): export, then collect sign-off.

``export`` writes a block's Verilog (Amaranth -> RTLIL -> Yosys ``write_verilog``) under
hardware/asic/ol2/<block>/src; OpenLane 2 then runs there (scripts/setup_sky130_tools.sh
installs it and the tools; hardware/asic/ol2/README.md has the command). ``collect`` reads
the run's final metrics and writes results/sky130_<block>.json: cell count and area,
timing at every corner, routing, Magic DRC, Netgen LVS, antenna and IR results.

    python research/sky130_ol2.py export stage_b_exact
    python research/sky130_ol2.py collect stage_b_exact --run r2
    python research/sky130_ol2.py collect exact_tile_sram --run s11 --magic-drc <drc.rpt>

Evidence tier: SYNTHESIZED / PLACED AND ROUTED (open-source tools on the sky130A PDK; not
fabricated, no silicon).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OL2 = ROOT / "hardware" / "asic" / "ol2"


def _blocks() -> dict:
    from hardware.rtl.bf16w_tile import RailNetBf16wTile, StageBExact

    return {
        # the card's exact Stage B: rails decoded per layer (BF16 or FP16), the multiply,
        # the wide shift and the integer accumulator, the four-stage float conversion; the
        # rails read from the grid's shared memory (no memory in the block)
        "stage_b_exact": lambda: StageBExact(fp16_rails=True, external_rails=True),
        # a whole exact tile as the card places it: three lanes, the route terms from the
        # pair's shared decoder and the rails from the grid's memory, registered terms and
        # accumulator writes, FP16 rails; its lane accumulators (3 x 256 x 48 bits) mapped
        # to flip-flops by Yosys -- the same behavior, without SRAM macros
        "exact_tile": lambda: RailNetBf16wTile(
            fp16_rails=True,
            external_decoder=True,
            external_rails=True,
            term_reg=True,
            rmw_reg=True,
        ),
        # the same tile with its accumulators in OpenRAM's sky130 SRAM macros (two
        # sky130_sram_1kbyte_1rw1r_32x256_8 a lane); tested against the golden model with
        # the macro's simulation model (hardware/rtl/test_bf16w_tile.py)
        "exact_tile_sram": lambda: RailNetBf16wTile(
            fp16_rails=True,
            external_decoder=True,
            external_rails=True,
            term_reg=True,
            rmw_reg=True,
            sram="sky130",
        ),
        # the two-lane tile (two lanes for routes of up to three terms, a route's third
        # term deferred through a 16-entry FIFO to a lane a later weight leaves free): four
        # macros instead of six (hardware/rtl/bf16w_tile.py: acc_lanes)
        "exact_tile_sram2": lambda: RailNetBf16wTile(
            fp16_rails=True,
            external_decoder=True,
            external_rails=True,
            term_reg=True,
            rmw_reg=True,
            sram="sky130",
            acc_lanes=2,
            defer_depth=16,
        ),
    }


def export(block: str) -> Path:
    from amaranth.back import rtlil
    from yowasp_yosys import run_yosys

    src = OL2 / block / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / f"{block}.il").write_text(rtlil.convert(_blocks()[block](), name=block))
    (src / "export.ys").write_text(
        f"read_rtlil {block}.il\nhierarchy -top {block}\nproc\nopt -purge\n"
        f"write_verilog -noattr {block}.v\n"
    )
    with contextlib.chdir(src):  # yowasp-yosys sees only the working directory
        if run_yosys(["-q", "-s", "export.ys"]) != 0:
            raise SystemExit("yosys failed")
    return src / f"{block}.v"


KEYS = [
    "design__instance__count",
    "design__instance__area",
    "design__die__area",
    "design__core__area",
    "design__instance__utilization",
    "timing__setup__ws",
    "timing__hold__ws",
    "timing__setup_vio__count",
    "timing__hold_vio__count",
    "route__drc_errors",
    "route__wirelength",
    "magic__drc_error__count",
    "magic__illegal_overlap__count",
    "design__lvs_error__count",
    "design__lvs_device_difference__count",
    "design__lvs_net_difference__count",
    "design__lvs_unmatched_pin__count",
    "antenna__violating__nets",
    "antenna__violating__pins",
    "design__max_slew_violation__count",
    "design__max_cap_violation__count",
    "design__max_fanout_violation__count",
    "power__total",
    "ir__drop__worst",
    "clock__skew__worst_setup",
]


def _drc_total(report: Path) -> int:
    """The error count of hardware/asic/ol2/drc_macro_abstract.tcl's report."""
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.startswith("TOTAL\t"):
            return int(line.split("\t")[1])
    raise ValueError(f"{report}: no TOTAL line")


def collect(block: str, run: str, out: str | None, magic_drc: str | None = None) -> dict:
    final = OL2 / block / "runs" / run / "final"
    metrics = json.loads((final / "metrics.json").read_text())
    config = json.loads((OL2 / block / "config.json").read_text())
    picked = {k: metrics[k] for k in KEYS if k in metrics}
    drc_method = "Magic.DRC (OpenLane: the streamed GDS, full deck)"
    if magic_drc is not None:
        # a block with hard macros: Magic's full deck on the GDS with the macros as their
        # LEF abstracts (drc_macro_abstract.tcl; RUN_MAGIC_DRC off in its config)
        picked["magic__drc_error__count"] = _drc_total(Path(magic_drc))
        drc_method = (
            "hardware/asic/ol2/drc_macro_abstract.tcl: Magic's full deck on the streamed GDS, "
            "the hard macros as their LEF abstracts (their vendor-verified insides not checked)"
        )
    corners = {
        k: v for k, v in metrics.items() if re.match(r"timing__(setup|hold)__ws__corner:", k)
    }
    report = {
        "description": f"{block} hardened in sky130A (sky130_fd_sc_hd) with OpenLane 2, no Docker",
        "measured": time.strftime("%Y-%m-%d"),
        "block": block,
        "config": config,
        "flow": "OpenLane 2.0.8 Classic; OpenROAD 2.0-12381-g01bba3695, Magic 8.3.465, "
        "Netgen 1.5.272, Yosys 0.38 (litex-hub conda builds of 2024-02); sky130A from "
        "open_pdks 1.0.471 (litex-hub); KLayout stream-out and XOR skipped (not installed)",
        "metrics": picked,
        "timing_by_corner": corners,
        "magic_drc": drc_method,
        "signoff_clean": (
            picked.get("magic__drc_error__count") == 0
            and picked.get("design__lvs_error__count") == 0
            and picked.get("route__drc_errors") == 0
        ),
        "antenna_clean": picked.get("antenna__violating__nets") == 0,
        "timing_clean": (
            picked.get("timing__setup_vio__count") == 0
            and picked.get("timing__hold_vio__count") == 0
        ),
        "evidence_tier": "PLACED AND ROUTED (open-source tools, sky130A PDK; not fabricated)",
    }
    path = Path(out) if out else ROOT / "results" / f"sky130_{block}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(picked, indent=1), f"-> {path}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("block")
    c = sub.add_parser("collect")
    c.add_argument("block")
    c.add_argument("--run", required=True)
    c.add_argument("--out")
    c.add_argument(
        "--magic-drc",
        help="drc_macro_abstract.tcl's report, for a block whose config turns Magic.DRC off",
    )
    args = ap.parse_args()
    if args.cmd == "export":
        print(export(args.block))
    else:
        collect(args.block, args.run, args.out, args.magic_drc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
