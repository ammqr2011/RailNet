"""Place and route the BF16-weight tile on ECP5 next to the tiles it is compared with.

    python research/bf16w_tile_pnr.py --json-out results/bf16w_tile_pnr.json

Same flow and target as hardware/rtl/timing.py (Yosys synth_ecp5, nextpnr-ecp5, LFE5U-85F,
speed 8, 100 MHz target, the module's ports as pins), so the numbers compare with
results/rtl_timing.json. One tile each:

  bf16w_tile         RailNetBf16wTile, float32 Stage B: 96 BF16 rails, 256-entry codebook,
                     32-bit activations
  bf16w_exact_tile   the same with the exact integer Stage B (the default)
  bf16w_exact4_tile  exact Stage B, four lanes (four-term routes)
  bf16w_exact_fp16_tile, bf16w_exact4_fp16_tile
                     the same two built with fp16_rails=True (BF16 or FP16 rails per layer,
                     a register bit; the Stage B multiplier is 3 bits wider)
  int8_tile       RailNetInt8Tile: 32 int8 rails, 256-entry codebook (the grid's tile)
  full_bf16_tile  RailNetFullTile: the float32-accumulating BF16 tile, 96 rails, 64 entries
                  (re-measured with the rounding multiplier)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from amaranth.back import rtlil

from hardware.rtl.bf16_tile import RailNetFullTile
from hardware.rtl.bf16w_tile import RailNetBf16wTile
from hardware.rtl.int8_tile import RailNetInt8Tile
from hardware.rtl.timing import BUILD, _pnr_ecp5, _synth_ecp5

ROOT = Path(__file__).resolve().parent.parent

TILES = {
    "bf16w_tile": lambda: RailNetBf16wTile(rails=96, codebook_depth=256, stage_b="float"),
    "bf16w_exact_tile": lambda: RailNetBf16wTile(rails=96, codebook_depth=256, stage_b="exact"),
    "bf16w_exact4_tile": lambda: RailNetBf16wTile(
        rails=96, codebook_depth=256, stage_b="exact", lanes=4
    ),
    "bf16w_exact_fp16_tile": lambda: RailNetBf16wTile(
        rails=96, codebook_depth=256, stage_b="exact", fp16_rails=True
    ),
    "bf16w_exact4_fp16_tile": lambda: RailNetBf16wTile(
        rails=96, codebook_depth=256, stage_b="exact", lanes=4, fp16_rails=True
    ),
    "int8_tile": lambda: RailNetInt8Tile(rails=32, codebook_depth=256),
    "full_bf16_tile": lambda: RailNetFullTile(96, codebook_depth=64),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default=",".join(TILES))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    BUILD.mkdir(exist_ok=True)
    out = Path(args.json_out) if args.json_out else None
    report = {"device": "LFE5U-85F-8CABGA381", "target_freq_mhz": 100.0, "tiles": {}}
    if out and out.exists():  # --only reruns add to the existing report
        report = json.loads(out.read_text(encoding="utf-8"))
    for name in args.only.split(","):
        t0 = time.perf_counter()
        (BUILD / f"{name}.il").write_text(
            rtlil.convert(TILES[name](), name=name), encoding="utf-8", newline="\n"
        )
        res = _pnr_ecp5(name, _synth_ecp5(name), target_freq_mhz=100.0)
        log = (BUILD / f"{name}_pnr.log").read_text(encoding="utf-8", errors="replace")
        ebr = re.search(r"DP16KD:\s*(\d+)/", log)
        res["ecp5_ebr"] = int(ebr.group(1)) if ebr else 0
        res["seconds"] = round(time.perf_counter() - t0, 1)
        report["tiles"][name] = res
        print(name, res, flush=True)
        if out:  # after each tile, so a crash (or the D: drive dropping out) keeps the rest
            out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
