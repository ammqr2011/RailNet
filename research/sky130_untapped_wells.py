"""Which placed cells have an n-well that no well tap reaches -- read from a run's final DEF.

In sky130_fd_sc_hd every cell's n-well spans its full height and abuts its neighbours', so
along a placement row the n-well is continuous over a run of touching cells and breaks at a
gap. A run with no sky130_fd_sc_hd__tapvpwrvgnd_1 in it has a floating n-well (VPB tied to
nothing) -- what the netgen log of signoff2 shows for 85 cells (research/sky130_signoff_root_cause.py).
This finds those runs in the DEF: where they are, what they contain, and how far they are from
the SRAM macros.

    python research/sky130_untapped_wells.py <run dir>   -> results/sky130_untapped_wells.json
"""

from __future__ import annotations

import collections
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAP = "sky130_fd_sc_hd__tapvpwrvgnd_1"


def cell_widths() -> dict:
    lef = next(
        ROOT.glob("pdk_root/**/sky130_fd_sc_hd/techlef/../lef/sky130_fd_sc_hd.lef"), None
    ) or next(ROOT.glob("pdk_root/**/libs.ref/sky130_fd_sc_hd/lef/sky130_fd_sc_hd.lef"))
    widths, name = {}, None
    for ln in lef.read_text(encoding="utf-8", errors="replace").splitlines():
        t = ln.split()
        if len(t) >= 2 and t[0] == "MACRO":
            name = t[1]
        elif name and len(t) >= 4 and t[0] == "SIZE":
            widths[name] = float(t[1])
    return widths


def main() -> int:
    run = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT / "hardware/asic/openlane/railnet_top_1tile_sram_signoff/runs/signoff2"
    )
    defs = sorted((run / "results/final/def").glob("*.def")) or sorted(
        (run / "results").rglob("*.def")
    )
    text = defs[0].read_text(encoding="utf-8", errors="replace")
    dbu = int(re.search(r"UNITS DISTANCE MICRONS (\d+)", text).group(1))
    widths = cell_widths()
    comps = text[text.index("COMPONENTS") : text.index("END COMPONENTS")]
    rows = collections.defaultdict(list)
    macros = []
    # "- inst cell [+ SOURCE DIST ...] + PLACED ( x y ) N ;"
    for m in re.finditer(
        r"-\s+(\S+)\s+(\S+)[^;]*?\+\s+(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)", comps
    ):
        inst, cell, x, y = m.group(1), m.group(2), int(m.group(3)) / dbu, int(m.group(4)) / dbu
        if cell.startswith("sky130_fd_sc_hd__"):
            rows[y].append((x, x + widths.get(cell, 0.0), cell, inst))
        elif "sram" in cell:
            macros.append((inst, x, y))
    runs, untapped = 0, []
    for y, cells in rows.items():
        cells.sort()
        run_cells, end = [], None
        for c in cells + [(float("inf"), 0, None, None)]:
            if end is not None and c[0] > end + 1e-6:  # a gap: close the run
                runs += 1
                if not any(cell == TAP for _x0, _x1, cell, _i in run_cells):
                    untapped.append((y, run_cells))
                run_cells = []
            if c[2] is None:
                break
            run_cells.append(c)
            end = c[1]
    cells_in_untapped = collections.Counter(cell for _y, rc in untapped for _a, _b, cell, _i in rc)
    logic = {
        k: v
        for k, v in cells_in_untapped.items()
        if not k.startswith(
            ("sky130_fd_sc_hd__fill", "sky130_fd_sc_hd__decap", "sky130_ef_sc_hd__decap")
        )
    }

    def nearest_macro(x, y):
        best = None
        for inst, mx, my in macros:
            d = ((x - mx) ** 2 + (y - my) ** 2) ** 0.5
            best = min(best, d) if best is not None else d
        return best

    samples = []
    for y, rc in untapped[:40]:
        samples.append(
            {
                "y_um": y,
                "x_um": [rc[0][0], rc[-1][1]],
                "cells": [c for _a, _b, c, _i in rc],
                "instances": [i for _a, _b, _c, i in rc],
            }
        )
    res = {
        "description": __doc__.split("\n\n")[0],
        "run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),
        "def": defs[0].name,
        "measured": time.strftime("%Y-%m-%d"),
        "rows": len(rows),
        "contiguous_runs": runs,
        "untapped_runs": len(untapped),
        "cells_in_untapped_runs": dict(cells_in_untapped.most_common()),
        "non_filler_cells_in_untapped_runs": sum(logic.values()),
        "non_filler_by_cell": logic,
        "untapped_run_widths_um": sorted(round(rc[-1][1] - rc[0][0], 2) for _y, rc in untapped)[
            :60
        ],
        "macros": [{"inst": i, "x": x, "y": y} for i, x, y in macros],
        "samples": samples,
    }
    out = ROOT / "results" / "sky130_untapped_wells.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "rows",
                    "contiguous_runs",
                    "untapped_runs",
                    "non_filler_cells_in_untapped_runs",
                    "non_filler_by_cell",
                )
            },
            indent=1,
        )
    )
    for smp in samples[:6]:
        print(smp["y_um"], smp["x_um"], smp["cells"][:6])
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
