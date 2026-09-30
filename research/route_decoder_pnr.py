"""The coded-stream decoder alone on an ECP5-85F: how its area and clock grow with tiles.

RouteCodeDecoder (hardware/rtl/route_code.py) between registers -- words shift in from one
pin, the decoded ids XOR-fold to one pin -- so that only the decoder's own paths are
placed, routed and timed. The whole 12-tile card is the claim (CLM-56); this isolates the
piece that grows fastest with the tile count.

    python research/route_decoder_pnr.py --tiles 4,12 -> results/route_decoder_pnr.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import reduce
from operator import xor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def bench(tiles: int, route_w: int = 13, short_w: int = 10):
    from amaranth import Cat, Module, Signal
    from amaranth.lib import wiring
    from amaranth.lib.wiring import In, Out

    from hardware.rtl.route_code import RouteCodeDecoder

    class Bench(wiring.Component):
        def __init__(self):
            super().__init__({"din": In(1), "v": In(1), "r": In(1), "q": Out(1)})

        def elaborate(self, platform):
            m = Module()
            dec = RouteCodeDecoder(
                word_w=route_w * tiles, tiles=tiles, route_w=route_w, short_w=short_w
            )
            m.submodules.dec = dec
            sr = Signal(route_w * tiles)
            v, r, out = Signal(), Signal(), Signal()
            m.d.sync += [sr.eq(Cat(self.din, sr[:-1])), v.eq(self.v), r.eq(self.r)]
            m.d.comb += [dec.in_data.eq(sr), dec.in_valid.eq(v), dec.out_ready.eq(r)]
            bits = [dec.out_data[i] for i in range(len(dec.out_data))]
            m.d.sync += out.eq(reduce(xor, bits) ^ dec.out_valid ^ dec.in_ready)
            m.d.comb += self.q.eq(out)
            return m

    return Bench()


def main() -> int:
    from hardware.fpga.build_fpga import synth_and_pnr_ecp5

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", default="4,12")
    ap.add_argument("--freq", type=float, default=62.5)
    ap.add_argument("--out", default=str(ROOT / "results" / "route_decoder_pnr.json"))
    args = ap.parse_args()
    runs = []
    for tiles in (int(t) for t in args.tiles.split(",")):
        res = synth_and_pnr_ecp5(f"route_decoder_{tiles}t", bench(tiles), target_freq_mhz=args.freq)
        fmax = res.get("achieved_fmax_mhz")
        if fmax is None:  # a failed run: the clock the log reports
            for err in res.get("pnr_errors") or []:
                if "Max frequency" in err:
                    fmax = float(err.split("':")[1].split("MHz")[0])
        runs.append(
            {
                "tiles": tiles,
                "status": res["status"],
                "core_mhz": fmax,
                "lut4": res["resources"]["lut4"],
                "dff": res["resources"]["dff"],
            }
        )
        print(json.dumps(runs[-1]), flush=True)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "PLACED & ROUTED (nextpnr-ecp5, one seed; the decoder alone)",
        "target_mhz": args.freq,
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
