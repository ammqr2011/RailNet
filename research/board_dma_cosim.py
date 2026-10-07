"""The Acorn board top's PCIe path with the stock LitePCIe driver, simulated (K4).

hardware/fpga/board_sim.py: LitePCIe's endpoint, DMA engines, MSI, the LiteX bus, the
board's framing and loader and the card RTL, compiled with Verilator; TLP-level host memory
and root complex; a model of the stock kernel driver; railnet's transport and driver
unchanged over it. This runs:

* ``rings``: the driver's real ring (256 buffers of 8 KB), two layers loaded and dispatched
  again and again -- exact? and the cycles a load and a dispatch take (100 MHz host clock)
* ``spacers``: how many spacer buffers a host -> card frame needs (the DMA engine reads
  ahead of the gate; the transport sends 4)
* ``latency``: the host slow before each DMA read and write -- with the gate armed before its
  frame is written (the old order) the DMA engine overtakes the write and the frame is lost;
  written first, then armed (the transport now), nothing depends on the host's speed
* ``addr64``: 64-bit DMA addresses with the rings on both sides of 4 GB and a card-memory
  load streaming during the dispatches -- LitePCIe's TLP packetizer then corrupts its stream
  (why the board top uses 32-bit addresses; with 32 the same traffic is exact)
* ``no_trailer``: FramePad without its trailer buffer -- the stock driver counts a buffer
  only once the next is done, so a one-buffer result frame is never handed over

    python research/board_dma_cosim.py [cases...] -> results/board_dma_cosim.json

SIMULATED (no PCIe link layer, hard IP or DDR3; the root complex answers after 60-100
cycles; the card's memory is a fixed-latency model).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CARD = dict(
    num_tiles=4,
    rails=16,
    codebook_depth=64,
    weight_words=1024,
    x_depth=64,
    datapath="bf16w",
    lanes=4,
    codebook_banks=1,
    route_w=13,
)


def _board(**kw):
    from hardware.fpga.board_sim import BoardSim

    logging.disable(logging.INFO)
    try:
        return BoardSim(CARD, seed=kw.pop("seed", 3), **kw)
    finally:
        logging.disable(logging.NOTSET)


def run_case(
    dispatches=6,
    buffer_count=256,
    buffer_size=8192,
    spacers=4,
    syscall_cycles=0,
    high_rings=False,
    address_width=32,
    frame_trailer=True,
    cycles_per_ms=100_000,
    load_timeout=60.0,
    arm_first=False,
    concurrent_load=0,
    seed=11,
) -> dict:
    """Two layers loaded, then ``dispatches`` dispatches alternating between them."""
    from hardware.fpga.board_sim import SimLitePCIeKernel
    from railnet.runtime.card_dma import CardDmaBridge
    from railnet.runtime.litepcie_card import LitePCIeCardTransport
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    b = _board(address_width=address_width, frame_trailer=frame_trailer)
    k = SimLitePCIeKernel(
        b,
        buffer_count=buffer_count,
        buffer_size=buffer_size,
        syscall_cycles=syscall_cycles,
        high_rings=high_rings,
        cycles_per_ms=cycles_per_ms,
        max_block_cycles=3_000_000,
    )
    out: dict = {
        "buffer_count": buffer_count,
        "buffer_size": buffer_size,
        "spacers": spacers,
        "syscall_cycles": syscall_cycles,
        "address_width": address_width,
        "rings_straddle_4GB": high_rings,
        "frame_trailer": frame_trailer,
        "arm_first": arm_first,
        "concurrent_load_buffers": concurrent_load,
    }
    t0 = time.perf_counter()
    exact, error = [], None
    try:
        tr = LitePCIeCardTransport.open(
            "/dev/litepcie0",
            "/dev/litepcie1",
            b.csr_csv,
            ops=k.ops(),
            buffer_size=buffer_size,
            spacers=spacers,
            load_timeout=load_timeout,
            arm_first=arm_first,
        )
        out["open_cycles"] = b.cycles
        driver = RailNetPCIeDriver(bridge=CardDmaBridge(tr))
        rng = np.random.default_rng(seed)
        layers = [bf16_tensor(rng, 10, 24), bf16_tensor(rng, 6, 16)]
        c0 = b.cycles
        for ct in layers:
            driver.load_resident(ct)
        out["load_cycles_per_layer"] = (b.cycles - c0) / len(layers)
        c0 = b.cycles
        for i in range(dispatches):
            ct = layers[i % 2]
            x = rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-8, 4, ct.in_features)
            if concurrent_load:  # a card-memory load still streaming in during the dispatch
                tr._csr("railnet_loader_base", 1 << 16)
                junk = bytes(concurrent_load * buffer_size - 8)
                tr._send(tr.dma1, "railnet_load_gate_arm", "load", junk, None)
            exact.append(bool(np.array_equal(driver.dispatch_linear(x, ct), golden(ct, x))))
        out["dispatch_cycles"] = (b.cycles - c0) / dispatches
    except Exception as e:  # what breaks, and how
        error = f"{type(e).__name__}: {str(e)[:300]}"
    out.update(
        exact=exact,
        all_exact=bool(exact) and all(exact) and len(exact) == dispatches,
        error=error,
        cycles=b.cycles,
        wall_s=round(time.perf_counter() - t0, 1),
        driver_lost=dict(k.lost),
        tlps=dict(b.stats),
    )
    b.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "cases", nargs="*", default=["rings", "spacers", "latency", "addr64", "no_trailer"]
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "board_dma_cosim.json"))
    args = ap.parse_args()
    report: dict = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "card": CARD,
        "host_clock_mhz": 100,
        "evidence_tier": "SIMULATED (gateware + card RTL in Verilator; TLP-level host)",
    }
    path = Path(args.out)
    if path.exists():  # keep the cases not run now
        old = json.loads(path.read_text())
        report.update({k: v for k, v in old.items() if k not in report})
    for case in args.cases:
        if case == "rings":
            rows = [run_case(dispatches=12)]
        elif case == "spacers":
            rows = [run_case(spacers=n, cycles_per_ms=1000, load_timeout=0.5) for n in (3, 2, 1, 0)]
        elif case == "latency":
            rows = [
                run_case(
                    syscall_cycles=20_000, arm_first=True, cycles_per_ms=1000, load_timeout=0.5
                )
            ] + [run_case(syscall_cycles=n) for n in (1_000, 20_000, 200_000)]
        elif case == "addr64":
            rows = [
                run_case(address_width=64, high_rings=False, concurrent_load=16),
                run_case(address_width=64, high_rings=True),
                run_case(
                    address_width=64,
                    high_rings=True,
                    concurrent_load=16,
                    cycles_per_ms=1000,
                    load_timeout=0.5,
                ),
                run_case(address_width=32, concurrent_load=16),
            ]
        elif case == "no_trailer":
            rows = [run_case(frame_trailer=False, cycles_per_ms=1000, load_timeout=0.5)]
        else:
            raise SystemExit(f"unknown case {case!r}")
        report[case] = rows
        for r in rows:
            keep = ("spacers", "syscall_cycles", "address_width", "rings_straddle_4GB")
            keep += ("frame_trailer", "arm_first", "concurrent_load_buffers", "all_exact")
            keep += ("dispatch_cycles", "error")
            print(case, json.dumps({k: r.get(k) for k in keep}), flush=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("->", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
