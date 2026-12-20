"""The exact checksum unit in sky130 standard cells, against the exact tile it would check.

Synthesizes hardware/rtl/exact_checksum.py with Yosys and ABC onto sky130_fd_sc_hd
(typical-corner liberty). The units with a 31 x 31 multiplier map with `abc -fast` (the full
ABC script's SAT sweeps stall on the multipliers; the fast map gives the larger, conservative
area); the serial units with the full script (each row says which). Variants: the output-side
unit (113-bit exact sums, one per tile) taking one value a cycle (ExactChecksum) or
digit-serial (ExactChecksumSerial, 1 or 4 multiplier bits a cycle: a tile yields one exact sum
per Stage B walk, rails / rate >= 32 cycles), and the input-side unit (32-bit activations,
one value a cycle, one per card and token of the batch); each with both primes and with one,
and the serial unit with the float32 rounding check (``round_check``: an unpipelined copy of
the tile's converter on the held S).
SYNTHESIZED: cell area, no placement or routing (a placed block is typically 1.5-2x its cell
area). The tile's figure is the placed-and-routed instance area of results/
sky130_exact_tile_sram.json (cells and SRAM macros).

    python research/checksum_area.py   -> results/checksum_area.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

from layer_unit_area import synth  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--yosys", default="yosys")
    ap.add_argument(
        "--liberty", default=str(ROOT / "hardware/asic/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib")
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "checksum_area.json"))
    a = ap.parse_args()
    from hardware.rtl.exact_checksum import ExactChecksum, ExactChecksumSerial

    tile = json.loads((ROOT / "results/sky130_exact_tile_sram.json").read_text())
    tile_area = float(tile["metrics"]["design__instance__area"])
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, width, cs, digit, rnd in (
            ("checksum_out_2p", 113, (1, 19), None, False),
            ("checksum_out_1p", 113, (1,), None, False),
            ("checksum_out_serial_d1_2p", 113, (1, 19), 1, False),
            ("checksum_out_serial_d4_2p", 113, (1, 19), 4, False),
            ("checksum_out_serial_d4_1p", 113, (1,), 4, False),
            ("checksum_out_serial_d4_2p_round", 113, (1, 19), 4, True),
            ("checksum_out_serial_d4_1p_round", 113, (1,), 4, True),
            ("checksum_in_2p", 32, (1, 19), None, False),
            ("checksum_in_1p", 32, (1,), None, False),
        ):
            t = time.time()
            unit = (
                ExactChecksum(v_width=width, cs=cs)
                if digit is None
                else ExactChecksumSerial(width, cs=cs, digit=digit, round_check=rnd)
            )
            abc = "-fast" if digit is None else ""
            r = synth(name, unit, a.yosys, a.liberty, Path(tmp), abc_args=abc)
            r["abc"] = abc or "full script"
            r["value_bits"] = width
            r["primes"] = [(1 << 31) - c for c in cs]
            r["cycles_per_value"] = 1 if digit is None else unit.cycles_per_value
            r["checks_rounding"] = rnd
            r["vs_tile_instance_area"] = round(r["area_um2"] / tile_area, 4)
            r["synth_s"] = round(time.time() - t, 1)
            rows[name] = r
            print(name, r, flush=True)
    report = {
        "what": "exact checksum unit (hardware/rtl/exact_checksum.py), sky130_fd_sc_hd cells",
        "evidence_tier": "SYNTHESIZED (Yosys + ABC, typical-corner liberty; no placement)",
        "tile": {
            "source": "results/sky130_exact_tile_sram.json",
            "instance_area_um2": tile_area,
            "evidence_tier": tile.get("evidence_tier"),
        },
        "placement": (
            "one output-side unit per tile; one input-side unit per card (activation "
            "broadcaster) and token of the batch"
        ),
        "units": rows,
    }
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
