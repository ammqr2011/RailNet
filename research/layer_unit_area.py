"""The card's layer unit in sky130: what its float64 units cost in standard cells.

Synthesizes hardware/rtl/fp64.py's adder and multiplier and hardware/rtl/layer_unit.py's
AttnDot8 (eight of each plus a seven-adder tree: eight multiply-adds a cycle in the host's
order) with Yosys and ABC onto sky130_fd_sc_hd (typical-corner liberty) and reports each
one's cell count and area, and the area per multiply-add a cycle. SYNTHESIZED: no placement,
no routing, no timing closure; a placed block is typically 1.5-2x its cell area.

    python research/layer_unit_area.py   -> results/layer_unit_area.json
"""

from __future__ import annotations

import argparse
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

LIB = "sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"


def synth(name: str, module, yosys: str, liberty: str, work: Path, abc_args: str = "") -> dict:
    from amaranth.back import rtlil

    il = work / f"{name}.il"
    il.write_text(rtlil.convert(module, name=name))
    script = work / f"{name}.ys"
    script.write_text(
        f"read_rtlil {il}\nhierarchy -top {name}\nsynth -flatten -top {name}\n"
        f"dfflibmap -liberty {liberty}\nabc {abc_args} -liberty {liberty}\nopt_clean\n"
        f"stat -liberty {liberty}\n"
    )
    log = subprocess.run(
        [yosys, "-q", "-s", str(script), "-l", str(work / f"{name}.log")],
        capture_output=True,
        text=True,
        check=True,
    )
    text = (work / f"{name}.log").read_text()
    area = float(re.findall(r"Chip area for module .*?: ([\d.]+)", text)[-1])
    cells = int(re.findall(r"Number of cells:\s+(\d+)", text)[-1])
    del log
    return {"cells": cells, "area_um2": round(area, 1), "area_mm2": round(area / 1e6, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--yosys", default="yosys")
    ap.add_argument(
        "--pdk-root",
        default=os.path.expanduser("~/.local/share/railnet-sky130/pdk/share/pdk"),
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "layer_unit_area.json"))
    args = ap.parse_args()

    from hardware.rtl.fp64 import Fp64Add, Fp64Div, Fp64Mul, Fp64Sqrt
    from hardware.rtl.layer_unit import LANES, AttnDot8, Fp64Exp

    liberty = str(Path(args.pdk_root) / LIB)
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        blocks = (
            ("fp64_add", Fp64Add()),
            ("fp64_mul", Fp64Mul()),
            ("fp64_div", Fp64Div()),
            ("fp64_sqrt", Fp64Sqrt()),
            ("fp64_exp", Fp64Exp()),
            ("attn_dot8", AttnDot8()),
        )
        for name, mod in blocks:
            t = time.time()
            rows[name] = synth(name, mod, args.yosys, liberty, Path(tmp))
            print(name, rows[name], f"{time.time() - t:.0f} s", flush=True)
    per_mac = rows["attn_dot8"]["area_mm2"] / LANES
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SYNTHESIZED (Yosys + ABC on sky130_fd_sc_hd, typical liberty; not placed)",
        "liberty": LIB,
        "blocks": rows,
        "attn_dot8_mm2_per_multiply_add_a_cycle": round(per_mac, 4),
        "note": "AttnDot8 = 8 multipliers + 8 lane adders + 7 tree adders: the host's eight-lane "
        "order, eight multiply-adds a cycle with three dot products interleaved",
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
