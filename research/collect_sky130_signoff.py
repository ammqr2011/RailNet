"""Collect a sky130 OpenLane run's sign-off numbers into results/.

    python research/collect_sky130_signoff.py --run hardware/asic/openlane/\
railnet_top_1tile_sram_signoff/runs/signoff2

Reads the run's own reports (no re-running, no interpretation baked in):
TritonRoute DRC, Magic DRC, netgen LVS, and the config that produced them.
Writes results/sky130_signoff_1tile.json next to the previous full-GDS run
(results/sky130_sram_1tile_pnr.json) so the two are comparable.

Both numbers matter and mean different things:

* Magic DRC here runs with MAGIC_DRC_USE_GDS=0, i.e. the DEF read through
  maglef views, so the foundry SRAM macro is an abstract black box. That is
  standard practice for a hard macro -- the vendor verified its internals --
  and it is exactly what the earlier 708,145-violation run did NOT do.
  This check therefore covers RailNet's own layout and the macro boundary,
  not the macro's interior.
* LVS uses a copy of the PDK's own netgen setup with its filler-cell
  "ignore class" block made unconditional (the PDK gates it behind
  MAGIC_EXT_USE_GDS). Functional devices are all still compared.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _magic_drc(run: Path) -> dict:
    rpt = run / "reports/signoff/drc.rpt"
    text = _read(rpt)
    if not text:
        return {"available": False, "path": str(rpt)}
    m = re.search(r"\[INFO\]: COUNT: (\d+)", text)
    count = int(m.group(1)) if m else None
    # Rule-message lines sit between "----" separators and contain no coordinates
    # (a coordinate line always has "um"); the cell-name echo line is skipped too.
    # A coordinate line is four "<number>um" tokens; a rule-message line is text.
    coord_line = re.compile(r"^(-?\d+\.?\d*um\s*){4}$")
    rules: dict[str, int] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("[INFO]", "-", "railnet_top")) or coord_line.match(line):
            continue
        rules[line] = rules.get(line, 0) + 1
    return {
        "available": True,
        "violations": count,
        "path": str(rpt),
        "distinct_rule_messages": len(rules),
        "rule_messages": rules,
    }


def _tritonroute_drc(run: Path) -> dict:
    for name in ("reports/routing/drc.rpt", "logs/routing/*-detailed.log"):
        for p in sorted(run.glob(name)):
            text = _read(p)
            m = re.findall(r"violations? = (\d+)|number of violations = (\d+)", text)
            if m:
                last = [x for pair in m for x in pair if x]
                return {"available": True, "violations": int(last[-1]), "path": str(p)}
    rpt = run / "reports/signoff/drc.rpt"
    return {"available": rpt.is_file(), "violations": None, "note": "see routing logs"}


def _lvs(run: Path) -> dict:
    out: dict = {"available": False}
    candidates = sorted(run.glob("logs/signoff/*lvs*.log")) + sorted(
        run.glob("results/signoff/*lvs*")
    )
    for p in candidates:
        text = _read(p)
        if "Netlists match" not in text and "Netlists do not match" not in text:
            continue
        match = "Netlists do not match" not in text
        # Final device/net-count line: "Number of devices: N **Mismatch**|Number of
        # devices: M **Mismatch**" (or no "**Mismatch**" suffix when they agree).
        dev = re.findall(r"Number of devices:\s*(\d+)", text)
        net = re.findall(r"Number of nets:\s*(\d+)", text)
        pin_mismatches = len(re.findall(r"\*\*Mismatch\*\*\s*$", text, re.MULTILINE))
        out = {
            "available": True,
            "path": str(p),
            "match": match,
            "devices": dev[-2:] if len(dev) >= 2 else dev,
            "nets": net[-2:] if len(net) >= 2 else net,
            "pin_or_net_mismatch_lines": pin_mismatches,
        }
        if match:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(ROOT / "results/sky130_signoff_1tile.json"))
    args = ap.parse_args()

    run = Path(args.run)
    if not run.is_dir():
        raise SystemExit(f"no such run directory: {run}")
    cfg = json.loads(_read(run / "config.json") or "{}")

    report = {
        "design": "railnet_top (1 tile, sky130_sram_1kbyte_1rw1r_8x1024_8 route table)",
        "run": str(run),
        "openlane_image": "ghcr.io/the-openroad-project/openlane:ff5509f65b17bfa4068d5336495ab1718987ff69",
        "pdk": "sky130A (volare c6d73a35f524070e85faff4a6a9eef49553ebc2b)",
        "config_changes_vs_previous_run": {
            "MAGIC_DRC_USE_GDS": cfg.get("MAGIC_DRC_USE_GDS"),
            "NETGEN_SETUP_FILE": cfg.get("NETGEN_SETUP_FILE"),
            "why": "DRC: read the DEF through maglef views so the foundry SRAM macro is an "
            "abstract black box (its internals are vendor-verified; the previous run "
            "checked them against generic digital rules and reported 708,145 "
            "violations). LVS: the PDK's own filler-cell ignore-class block, which it "
            "gates behind MAGIC_EXT_USE_GDS, applied in LEF-extraction mode too.",
        },
        "tritonroute_drc": _tritonroute_drc(run),
        "magic_drc": _magic_drc(run),
        "lvs": _lvs(run),
        "previous_run_for_comparison": {
            "file": "results/sky130_sram_1tile_pnr.json",
            "tritonroute_violations": 0,
            "magic_drc_violations": 708145,
            "lvs_total_errors": 3831,
            "note": "same design and image, full-GDS DRC and stock netgen setup",
        },
        "scope": "1 tile. The 4-tile grid has still never been through P&R. Magic DRC here "
        "does not check the SRAM macro's interior by construction.",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k in ("tritonroute_drc", "magic_drc", "lvs")},
            indent=2,
        )
    )
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
