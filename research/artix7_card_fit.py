"""How many exact tiles fit an Artix-7 PCIe board? The card, technology-mapped for 7-series.

The open-source PCIe core LiteX offers (LitePCIe 2024.12) has PHYs for Xilinx 7-series and
UltraScale(+) and Intel Cyclone V -- none for ECP5 -- so a PCIe card built with it is an
Artix-7 board (XC7A100T / XC7A200T M.2 and PCIe boards). This maps the exact card as it is
placed and routed on ECP5 (hardware/rtl/export.py --exact-card: BF16 weights, 256 rails,
3 lanes, 8,192-entry codebooks shared by pairs of tiles, one bank, 13-bit route ids, FP16
rails, 10-bit short codes, one rail memory for every tile) through the board wrapper with Yosys synth_xilinx, at two tile
counts, and fits a line: resources = fixed + per_tile x tiles. From that, the tiles that fit
each part (LUTs at 85% usable, block RAM, DSP).

SYNTHESIZED: technology mapping only -- no placement, routing or timing (no Vivado here), and
not the PCIe core or DRAM controller, which a board top adds (a few thousand LUTs and ~10-20
block RAMs for LitePCIe + LiteDRAM, not counted).

    python research/artix7_card_fit.py [--tiles 2,4] -> results/artix7_card_fit.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXACT_CARD = dict(
    datapath="bf16w",
    rails=256,
    lanes=3,
    codebook_depth=8192,
    codebook_banks=1,
    route_w=13,
    fp16_rails=True,
    codebook_share=2,
    route_code_short=10,
    rail_share=True,
    term_reg=True,
)
# Xilinx 7-series parts on PCIe boards LiteX supports (DS180: LUTs, 36 Kb block RAMs, DSP48E1)
PARTS = {
    "XC7A100T": {"lut": 63400, "bram36": 135, "dsp": 240},
    "XC7A200T": {"lut": 133800, "bram36": 365, "dsp": 740},
}
USABLE_LUT = 0.85


# LUTs a distributed-RAM or shift-register cell occupies (UG474)
LUTRAM_LUTS = {
    "RAM32M": 4,
    "RAM64M": 4,
    "RAM32X1D": 2,
    "RAM64X1D": 2,
    "RAM128X1D": 4,
    "RAM32X1S": 1,
    "RAM64X1S": 1,
    "RAM128X1S": 2,
    "RAM256X1S": 4,
    "SRL16E": 1,
    "SRLC32E": 1,
}


def bram36(res: dict) -> float:
    return res.get("ramb36e1", 0) + res.get("ramb18e1", 0) / 2


def lut_total(res: dict) -> int:
    """Logic LUTs plus the LUTs distributed RAM and shift registers take."""
    cells = res.get("lutram_cells") or {}
    unknown = set(cells) - set(LUTRAM_LUTS)
    if unknown:
        raise SystemExit(f"LUT RAM cells of unknown size: {sorted(unknown)}")
    return res["lut"] + sum(LUTRAM_LUTS[k] * v for k, v in cells.items())


def main() -> int:
    from hardware.fpga.build_fpga import card_wrapper_artix7

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", default="2,4")
    ap.add_argument("--out", default=str(ROOT / "results" / "artix7_card_fit.json"))
    args = ap.parse_args()
    tiles = [int(t) for t in args.tiles.split(",")]
    runs = []
    for n in tiles:
        t0 = time.perf_counter()
        res = card_wrapper_artix7(
            part="xc7a200tfbg484-2", card_kwargs=dict(EXACT_CARD, num_tiles=n)
        )
        if res.get("status") != "SYNTHESIZED":
            raise SystemExit(f"{n} tiles: {res.get('status')}")
        r = res["resources"]
        runs.append(
            {
                "tiles": n,
                "lut": lut_total(r),
                "lut_logic": r["lut"],
                "ff": r["ff"],
                "bram36": bram36(r),
                "dsp": r.get("dsp48e1", 0),
                "lutram_cells": r.get("lutram_cells"),
                "wall_s": round(time.perf_counter() - t0, 1),
            }
        )
        print(json.dumps(runs[-1]), flush=True)
    a, b = runs[0], runs[-1]
    span = b["tiles"] - a["tiles"]
    per_tile = {k: (b[k] - a[k]) / span for k in ("lut", "bram36", "dsp")}
    fixed = {k: a[k] - per_tile[k] * a["tiles"] for k in ("lut", "bram36", "dsp")}
    fits = {}
    for part, cap in PARTS.items():
        limits = {
            "lut": (cap["lut"] * USABLE_LUT - fixed["lut"]) / per_tile["lut"],
            "bram36": (cap["bram36"] - fixed["bram36"]) / per_tile["bram36"],
            "dsp": (cap["dsp"] - fixed["dsp"]) / max(per_tile["dsp"], 1e-9),
        }
        n = int(min(limits.values()))
        n -= n % 2  # tiles come in pairs (codebook_share=2)
        fits[part] = {
            "tiles": n,
            "bound_by": min(limits, key=limits.get),
            "limits": {k: round(v, 1) for k, v in limits.items()},
        }
        print(part, json.dumps(fits[part]))
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SYNTHESIZED (Yosys synth_xilinx technology mapping of the card wrapper, "
        "out of context; no placement, routing or timing; PCIe core and DRAM controller not included)",
        "card": EXACT_CARD,
        "runs": runs,
        "per_tile": {k: round(v, 1) for k, v in per_tile.items()},
        "fixed": {k: round(v, 1) for k, v in fixed.items()},
        "usable_lut_fraction": USABLE_LUT,
        "parts": PARTS,
        "tiles_that_fit": fits,
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
