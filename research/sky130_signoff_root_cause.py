"""Why the 1-tile sky130 sign-off still fails LVS and Magic DRC: read from its own logs.

The run (hardware/asic/openlane/railnet_top_1tile_sram_signoff/runs/signoff2, CLM-17) left
LVS at 30 devices / 72 nets apart and Magic DRC at 14 violations of one rule. This script
reads that run's netgen log and DRC report -- no tools re-run -- and records:

* **LVS.** In netgen's device-mismatch section, how many layout instances have a body/power
  net (VPB, VNB, VPWR, VGND) with a tiny fanout -- a cell whose n-well is not tied to VPWR
  forms its own net -- by cell type, and the fanouts of the power nets on each side.
* **DRC.** Where the violations sit relative to the SRAM macros' footprints, from the
  macro placement and the macro LEF's SIZE.

    python research/sky130_signoff_root_cause.py  -> results/sky130_signoff_root_cause.json

Evidence tier: analysis of recorded tool output. The fix it points to is not verified
until the flow runs again (Docker).
"""

from __future__ import annotations

import collections
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "hardware/asic/openlane/railnet_top_1tile_sram_signoff"
LVS_LOG = RUN / "runs/signoff2/logs/signoff/38-railnet_top.lef.lvs.log"
DRC_RPT = RUN / "runs/signoff2/reports/signoff/drc.rpt"
RUN_CFG = RUN / "runs/signoff2/config.tcl"
MACRO_CFG = RUN / "macro_placement.cfg"
POWER = ("VPB", "VNB", "VPWR", "VGND")


def lvs_analysis() -> dict:
    lines = LVS_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    summary = {}
    for ln in lines:
        m = re.match(r"Number of (devices|nets): (\d+).*\|Number of \w+: (\d+)", ln)
        if m:
            summary[m.group(1)] = {"layout": int(m.group(2)), "schematic": int(m.group(3))}
        m = re.match(r"Class railnet_top \((\d)\):\s+Merged (\d+) parallel devices", ln)
        if m:
            summary.setdefault("merged_parallel_devices", {})[
                ("layout", "schematic")[int(m.group(1))]
            ] = int(m.group(2))
    start = next(i for i, ln in enumerate(lines) if ln.startswith("DEVICE mismatches"))
    small = collections.Counter()
    power_fanout: dict = {}
    inst, vals = None, {}

    def flush():
        tiny = {k: v for k, v in vals.items() if k in POWER and v < 1000}
        if inst and tiny:
            small[(inst, tuple(sorted(tiny)))] += 1

    for ln in lines[start:]:
        if ln.startswith("Netlists do not match"):
            break
        if ln.startswith("Instance:"):
            flush()
            inst, vals = ln.split("|")[0].replace("Instance:", "").strip().split(":")[0], {}
            continue
        left, _, right = ln.partition("|")
        m, n = re.match(r"\s+(\w+) = (\d+)", left), re.match(r"\s+(\w+) = (\d+)", right)
        if m:
            vals[m.group(1)] = int(m.group(2))
            if m.group(1) in POWER and int(m.group(2)) >= 1000:
                power_fanout.setdefault(m.group(1), {}).setdefault("layout", set()).add(
                    int(m.group(2))
                )
        if n and n.group(1) in POWER and int(n.group(2)) >= 1000:
            power_fanout.setdefault(n.group(1), {}).setdefault("schematic", set()).add(
                int(n.group(2))
            )
    flush()
    by_cell = collections.Counter()
    by_pin = collections.Counter()
    for (cell, pins), count in small.items():
        by_cell[cell] += count
        for p in pins:
            by_pin[p] += count
    return {
        "summary": summary,
        "power_net_fanout": {
            k: {s: sorted(v) for s, v in d.items()} for k, d in power_fanout.items()
        },
        "layout_instances_with_an_isolated_power_or_body_pin": sum(small.values()),
        "by_cell": dict(by_cell.most_common()),
        "by_pin": dict(by_pin),
    }


def drc_analysis() -> dict:
    lef = next(ROOT.glob("pdk_root/**/sky130_sram_1kbyte_1rw1r_8x1024_8.lef"), None)
    size = None
    if lef is not None:
        m = re.search(
            r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", lef.read_text(encoding="utf-8", errors="replace")
        )
        size = (float(m.group(1)), float(m.group(2))) if m else None
    macros = []
    for ln in MACRO_CFG.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 3:
            macros.append({"name": parts[0], "x": float(parts[1]), "y": float(parts[2])})
    rule, boxes = None, []
    for ln in DRC_RPT.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.findall(r"([\d.]+)um", ln)
        if len(m) == 4 and re.fullmatch(r"\s*([\d.]+um\s*){4}", ln):
            boxes.append([float(v) for v in m])
        elif re.search(r"\([\w.]+\)\s*$", ln):  # e.g. "Metal3 > 3um spacing ... (met3.3d)"
            rule = ln.strip()
    where = []
    for x0, y0, x1, y1 in boxes:
        spot = {"box_um": [x0, y0, x1, y1]}
        for mac in macros:
            if size is None:
                continue
            mx0, my0, mx1, my1 = mac["x"], mac["y"], mac["x"] + size[0], mac["y"] + size[1]
            if mx0 <= x0 <= mx1 and my0 <= y0 <= my1:
                spot.update(
                    macro=mac["name"],
                    inside_footprint=True,
                    distance_to_nearest_vertical_edge_um=round(min(x0 - mx0, mx1 - x1), 3),
                )
        where.append(spot)
    return {
        "rule": rule,
        "violations": len(boxes),
        "macro_size_um": size,
        "macros": macros,
        "locations": where,
    }


def run_settings() -> dict:
    keys = (
        "PL_MACRO_HALO",
        "PL_MACRO_CHANNEL",
        "FP_TAP_HORIZONTAL_HALO",
        "FP_TAP_VERTICAL_HALO",
        "FP_TAPCELL_DIST",
        "GRT_REPAIR_ANTENNAS",
        "MAGIC_DRC_USE_GDS",
    )
    out = {}
    for ln in RUN_CFG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r'set ::env\((\w+)\) "(.*)"', ln)
        if m and m.group(1) in keys:
            out[m.group(1)] = m.group(2)
    return out


def main() -> int:
    if not LVS_LOG.exists():
        print(f"missing {LVS_LOG}", file=sys.stderr)
        return 1
    res = {
        "description": __doc__.split("\n\n")[0],
        "evidence_tier": "ANALYSIS of recorded tool output (netgen log, Magic DRC report); no tool re-run",
        "measured": time.strftime("%Y-%m-%d"),
        "run": str(RUN.relative_to(ROOT) / "runs/signoff2"),
        "lvs": lvs_analysis(),
        "drc": drc_analysis(),
        "run_settings": run_settings(),
    }
    out = ROOT / "results" / "sky130_signoff_root_cause.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "lvs_summary": res["lvs"]["summary"],
                "isolated": res["lvs"]["layout_instances_with_an_isolated_power_or_body_pin"],
                "by_pin": res["lvs"]["by_pin"],
                "drc": {k: res["drc"][k] for k in ("rule", "violations")},
                "settings": res["run_settings"],
            },
            indent=2,
        )
    )
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
