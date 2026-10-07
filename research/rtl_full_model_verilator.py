"""A whole Gemma3 1B forward pass with every linear on the exact card's RTL.

Until now the card RTL ran slices of real layers (CLM-59) and a small synthetic model
end to end (CLM-41): Amaranth's simulator is too slow for 182 real linears. With the card
compiled by Verilator (hardware/rtl/verilator_sim.py, cycle-identical to that simulator)
it is not. This loads every linear of the 256-rail compile of Gemma3 1B into the card's
memory -- its weights as the coded stream, one decoder per 4 tiles, and each layer's rails
and codebook -- through the unchanged driver (ExactCardDevice), runs a prompt with every
linear on the 12-tile card as it is placed (256 rails, 3 lanes, 8,192-entry codebooks per
pair of tiles, one rail memory, registered route terms), and compares the logits with

* the card's software model (Bf16wCardEmulator, from the checkpoint's weight bits):
  expected bit-identical, and
* the CPU exact path (backend "rail"): the card rounds each linear's output to float32
  once, so the logits may differ in their last bits; the greedy token should not.

Norms, attention, embedding and the LM head stay on the host, as on a board.

    python research/rtl_full_model_verilator.py [--ids 2,9259] [--tiles 12]
        -> results/rtl_full_model_verilator.json

SIMULATED (the RTL compiled by Verilator; no PCIe link, DMA engine, clock crossing or board).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _bf16(a):
    from railnet.dtypes.bf16 import fp32_array_to_bf16_bits

    return fp32_array_to_bf16_bits(np.asarray(a, dtype=np.float32))


class _BoardBridge:
    """CardDmaBridge over LitePCIeCardTransport over the simulated board and stock driver,
    with the counters this report reads from a VerilatorBridge."""

    def __init__(self, card: dict):
        import logging

        from hardware.fpga.board_sim import BoardSim, SimLitePCIeKernel
        from railnet.runtime.card_dma import CardDmaBridge
        from railnet.runtime.litepcie_card import LitePCIeCardTransport

        logging.disable(logging.INFO)
        try:
            self.board = BoardSim(dict(card, weight_words=1 << 26))
        finally:
            logging.disable(logging.NOTSET)
        self.kernel = SimLitePCIeKernel(self.board, max_block_cycles=200_000_000)
        transport = LitePCIeCardTransport.open(
            "/dev/litepcie0", "/dev/litepcie1", self.board.csr_csv, ops=self.kernel.ops()
        )
        self.dma = CardDmaBridge(transport)
        self.hw_caps = self.dma.hw_caps

    def __getattr__(self, name):  # the driver-facing calls
        dma = self.__dict__.get("dma")
        if dma is None or name.startswith("__"):  # being built (Migen's tracer looks)
            raise AttributeError(name)
        return getattr(dma, name)

    @property
    def cycles(self) -> int:
        return self.board.cycles

    @property
    def core_cycles(self) -> int:
        return self.board.core_cycles

    @property
    def csr_writes(self) -> int:
        return self.board.stats["mmio_writes"]

    @property
    def dram_reads(self) -> int:
        return int(self.board._lib.bs_dram_reads(self.board._sim))

    def stats(self) -> dict:
        b, k = self.board, self.kernel
        return {
            "tlps": dict(b.stats),
            "bytes_h2c": self.dma.bytes_h2c,
            "bytes_c2h": self.dma.bytes_c2h,
            "bytes_card_mem": self.dma.bytes_card_mem,
            "driver_lost": dict(k.lost),
            "rings": {
                f"dma{c}": {key: k.chans[c][key] for key in ("reader_sw", "writer_sw")}
                for c in range(2)
            },
        }

    def close(self) -> None:
        self.board.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--ids", default="2,9259", help="prompt token ids")
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--layers", type=int, default=0, help="only the first N layers (0: all)")
    ap.add_argument(
        "--batch", type=int, default=1, help="tokens per weight pass (the prompt's, in prefill)"
    )
    ap.add_argument("--overlap", action="store_true", help="overlapped passes")
    ap.add_argument(
        "--rmw-reg", action="store_true", help="registered accumulator writes (the placed card)"
    )
    ap.add_argument(
        "--card-top",
        action="store_true",
        help="the board's card top: the core behind the PCIe-side clock crossings, the host "
        "clock at 100 MHz and the core at ~77 (VerilatorBridge card_top)",
    )
    ap.add_argument(
        "--board",
        action="store_true",
        help="the card inside the board top's simulation (hardware/fpga/board_sim.py): every "
        "register access and transfer through LitePCIe's endpoint and DMA engines, the "
        "framing and the loader, from the stock LitePCIe driver's rings (modelled)",
    )
    ap.add_argument("--out", default=str(ROOT / "results" / "rtl_full_model_verilator.json"))
    args = ap.parse_args()
    ids = [int(t) for t in args.ids.split(",")]

    from hardware.rtl.verilator_sim import VerilatorBridge
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.card_device import ExactCardDevice
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel

    def load_model():
        m = RailNetModel.load(args.artifact, source_model=args.model)
        if args.layers:
            m.n_layers = args.layers
        return m

    description = __doc__.split("\n\n")[0]
    cfg = Path(args.model).parent / "config.json"
    if Path(args.artifact).resolve() != (ROOT / "compiled").resolve() and cfg.exists():
        name = json.loads(cfg.read_text(encoding="utf-8")).get("_name_or_path")
        description = description.replace("Gemma3 1B", name or Path(args.model).parent.name)
    report: dict = {
        "description": description,
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": Path(args.artifact).name,
        "model": str(Path(args.model).parent.name),
        "prompt_ids": ids,
    }

    # 1. every linear on the card RTL
    t0 = time.perf_counter()
    card = dict(
        num_tiles=args.tiles,
        rails=256,
        datapath="bf16w",
        lanes=3,
        codebook_depth=8192,
        codebook_banks=1,
        codebook_share=2,
        rail_share=True,
        route_w=13,
        route_code_short=10,
        route_code_groups=args.tiles // 4 if args.tiles % 4 == 0 else 1,
        term_reg=True,
        rmw_reg=args.rmw_reg,
        fp16_rails=True,
        batch=args.batch,
        overlap=args.overlap,
        x_depth=8192,
    )
    if args.board:
        bridge = _BoardBridge(card)
    else:
        bridge = VerilatorBridge(resident_words=1 << 26, card_top=args.card_top, **card)
    t_build = time.perf_counter() - t0
    model = load_model()
    driver = RailNetPCIeDriver(bridge=bridge)
    t1 = time.perf_counter()
    device = ExactCardDevice(driver, model)
    t_load = time.perf_counter() - t1
    words = sum(h["words"] for h in driver._resident.values())
    coded = sum(bool(h["code_short"]) for h in driver._resident.values())
    model.attach_card(device)
    c0, core0, t2 = bridge.cycles, bridge.core_cycles, time.perf_counter()
    logits_card = np.asarray(model.forward(ids, backend="card"), dtype=np.float64)
    t_run = time.perf_counter() - t2
    cycles = bridge.cycles - c0
    report["card"] = {
        "hw_caps": {
            k: bridge.hw_caps[k]
            for k in (
                "num_tiles",
                "rails",
                "lanes",
                "codebook_depth",
                "codebook_share",
                "rail_share",
                "route_code_short",
                "route_code_groups",
                "word_w",
            )
        },
        "term_reg": True,
        "rmw_reg": args.rmw_reg,
        "card_top": args.card_top or args.board,
        "board": args.board,
        "core_cycles": bridge.core_cycles - core0,
        "batch": args.batch,
        "overlap": args.overlap,
        "linears_loaded": len(device.names),
        "linears_coded": coded,
        "card_memory_words": words,
        "linear_calls": device.calls,
        "vectors": device.vectors,
        "card_cycles": cycles,
        "card_cycles_per_token": cycles // len(ids),
        "csr_writes": bridge.csr_writes,
        "dram_reads": bridge.dram_reads,
        "verilator_build_s": round(t_build, 1),
        "load_s": round(t_load, 1),
        "run_s": round(t_run, 1),
        "sim_kcycles_per_s": round(cycles / t_run / 1e3, 1),
    }
    print(json.dumps(report["card"], indent=2), flush=True)
    bridge_stats = bridge.stats() if args.board else None
    bridge.close()
    del device, model, driver, bridge
    gc.collect()

    # 2. the card's software model, from the checkpoint's weight bits
    model = load_model()
    model.attach_card(Bf16wCardEmulator(args.model))
    t3 = time.perf_counter()
    logits_emu = np.asarray(model.forward(ids, backend="card"), dtype=np.float64)
    report["emulator_s"] = round(time.perf_counter() - t3, 1)
    del model
    gc.collect()

    # 3. the CPU exact path
    model = load_model()
    logits_rail = np.asarray(model.forward(ids, backend="rail"), dtype=np.float64)
    del model
    gc.collect()

    same_bf16 = int(np.count_nonzero(_bf16(logits_card) == _bf16(logits_rail)))
    rel = np.abs(logits_card - logits_rail) / np.maximum(np.abs(logits_rail), 1e-30)
    report["comparison"] = {
        "vocab": int(logits_card.size),
        "card_bit_identical_to_emulator": bool(np.array_equal(logits_card, logits_emu)),
        "logits_differing_from_emulator": int(np.count_nonzero(logits_card != logits_emu)),
        "logits_on_cpu_exact_bf16_bits": f"{same_bf16}/{logits_card.size}",
        "max_relative_difference_to_cpu_exact": float(rel.max()),
        "greedy_token_card": int(np.argmax(logits_card)),
        "greedy_token_cpu_exact": int(np.argmax(logits_rail)),
        "greedy_token_same": bool(np.argmax(logits_card) == np.argmax(logits_rail)),
    }
    if args.board:
        report["board"] = bridge_stats
    report["evidence_tier"] = (
        "SIMULATED (the board top compiled by Verilator: LitePCIe's endpoint, DMA engines and "
        "MSI, the LiteX bus, the framing and loader, and the card top, host clock 100 MHz, "
        "core ~77 MHz; TLP-level host and a model of the stock LitePCIe driver; real "
        "checkpoint weights; no PCIe link layer, hard IP or DDR3)"
        if args.board
        else "SIMULATED (the board's card top compiled by Verilator: the core behind the PCIe-side "
        "clock crossings, host clock 100 MHz, core ~77 MHz; real checkpoint weights; no PCIe "
        "link, DMA engine or board)"
        if args.card_top
        else "SIMULATED (the card RTL compiled by Verilator, cycle-identical to the Amaranth "
        "simulation; real checkpoint weights; no PCIe link, DMA engine, clock crossing or board)"
    )
    print(json.dumps(report["comparison"], indent=2), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"-> {args.out}")
    return 0 if report["comparison"]["card_bit_identical_to_emulator"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
