"""Write config.signoff4.json + macro_placement.signoff4.cfg: the two sign-off fixes.

LVS (research/sky130_untapped_wells.py on signoff3's DEF): with the macros at x=50 and the tap
halo FP_TAP_HORIZONTAL_HALO=10, every row across a macro keeps a ~9.2 um piece between the core
edge (x=30) and the halo (x=40). Tapcell puts no tap in a piece that short, and the buffers and
antenna diodes for the macros' left-edge pins land there with floating n-wells: the cells netgen
reports with an unconnected VPB (85 in signoff2: 22 antenna diodes, 63 others), its remaining
30-device / 72-net gap (results/sky130_signoff_root_cause.json). PL_MACRO_HALO, tried in signoff3,
only applies to automatic macro placement and changed nothing. Fix: MACRO_X = 40, so the halo
starts at the core edge and those pieces do not exist.

DRC (research/sky130_signoff_root_cause.py, signoff2/signoff3 DEFs): the SRAM macro's met3
obstructions start 0.62 um inside its left and right edges, and the router used that free strip to
reach edge pins -- e.g. clk0: met4 down at x=49.22, met3 into the macro and 4.8 um up the strip at
x=0.14 (local) to the pin. A 0.3 um wire there sits 0.33 um from the macro's wide (>3 um) met3,
under met3.3d's 0.4 um: all 14 Magic DRC violations of signoff2.

The obstructions cover that strip (x 0..0.62 and 454.68..455.3, local) on both macros, except a
window around each met3 edge pin wide enough for a straight horizontal entry (pin +/- 0.5 um: the
router keeps its minimum spacing to obstructions too). Everything is read from the macro LEF and
macro_placement.cfg (orientation N only).

    python hardware/asic/openlane/railnet_top_1tile_sram_signoff/make_edge_obs.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WINDOW = 0.5  # um kept free above and below each edge pin
MACRO_X = (
    40.0  # core x0 (30) + FP_TAP_HORIZONTAL_HALO (10): no untapped row piece left of the macros
)


def read_lef(path: Path):
    size, pins, obs = None, [], []
    pin = layer = None
    in_obs = False
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        t = ln.split()
        if not t:
            continue
        if t[0] == "SIZE":
            size = (float(t[1]), float(t[3]))
        elif t[0] == "PIN":
            pin = t[1]
        elif t[0] == "OBS":
            in_obs, pin = True, None
        elif t[0] == "LAYER":
            layer = t[1]
        elif t[0] == "RECT" and layer == "met3":
            box = tuple(map(float, t[1:5]))
            if in_obs:
                obs.append(box)
            else:
                pins.append((pin, box))
        elif t[0] == "END" and len(t) > 1 and t[1] == pin:
            pin = None
    return size, pins, obs


def edge_obstructions(size, pins, obs) -> list[tuple[float, float, float, float]]:
    """Local met3 rects covering each vertical edge strip, minus windows at the edge pins."""
    w, h = size
    left_strip = (0.0, min(b[0] for b in obs))  # up to the first macro obstruction
    right_strip = (max(b[2] for b in obs), w)
    rects = []
    for (x0, x1), on_edge in (
        (left_strip, lambda b: b[0] <= 0.01),
        (right_strip, lambda b: b[2] >= w - 0.01),
    ):
        cuts = sorted((b[1] - WINDOW, b[3] + WINDOW) for _p, b in pins if on_edge(b))
        y = 0.0
        for c0, c1 in cuts:
            if c0 > y:
                rects.append((x0, y, x1, c0))
            y = max(y, c1)
        if y < h:
            rects.append((x0, y, x1, h))
    return rects


def main() -> int:
    lef = next(ROOT.glob("pdk_root/**/sky130_sram_1kbyte_1rw1r_8x1024_8.lef"))
    size, pins, obs = read_lef(lef)
    local = edge_obstructions(size, pins, obs)
    macros, lines = [], []
    for ln in (HERE / "macro_placement.cfg").read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 4:
            if parts[3] != "N":
                raise SystemExit(f"{parts[0]}: orientation {parts[3]} not handled")
            macros.append((MACRO_X, float(parts[2])))
            lines.append(f"{parts[0]} {MACRO_X:g} {parts[2]} {parts[3]}")
    (HERE / "macro_placement.signoff4.cfg").write_text("\n".join(lines) + "\n", encoding="utf-8")
    obs_str = ", ".join(
        f"met3 {mx + x0:.3f} {my + y0:.3f} {mx + x1:.3f} {my + y1:.3f}"
        for mx, my in macros
        for x0, y0, x1, y1 in local
    )
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    cfg["MACRO_PLACEMENT_CFG"] = "dir::macro_placement.signoff4.cfg"
    cfg["GRT_OBS"] = obs_str
    (HERE / "config.signoff4.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(
        f"{len(pins)} met3 pin rects, {len(local)} strip rects per macro, {len(macros)} macros -> "
        f"{len(local) * len(macros)} obstructions; strips x 0..{local[0][2]} and "
        f"{local[-1][0]}..{size[0]} (local)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
