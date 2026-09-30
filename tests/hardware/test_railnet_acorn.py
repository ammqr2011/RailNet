"""The board top for an Artix-7 PCIe board (hardware/fpga/boards/railnet_acorn.py).

Needs LiteX (not a project dependency; skipped without it). Generates the SoC around the
exact card exported for it -- LitePCIe with two DMA channels, LiteDRAM's DDR3, the card on
its own clock -- and has Yosys elaborate the result with the card: every module resolves
and every card port is connected at its width. The card-memory loader, the one piece of
logic of our own there, runs in Migen's simulator against a LiteDRAM native write port.
Nothing here is a bitstream: that needs Vivado.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("litex")
pytest.importorskip("litedram")
pytest.importorskip("litepcie")
pytest.importorskip("litex_boards")


def test_the_card_memory_loader_writes_words_from_the_base_address():
    from litedram.common import LiteDRAMNativePort
    from migen.sim import run_simulation

    from hardware.fpga.boards.railnet_acorn import CardMemoryLoader

    port = LiteDRAMNativePort(mode="write", address_width=24, data_width=64)
    dut = CardMemoryLoader(port, sink_width=128)
    beats = [(0x0000_0002_0000_0001 | (0x0000_0004_0000_0003 << 64)), 0x0000_0006_0000_0005]
    got = []

    def feed():
        yield dut.base.storage.eq(100)
        yield dut.base.re.eq(1)
        yield
        yield dut.base.re.eq(0)
        for b in beats:
            yield dut.sink.valid.eq(1)
            yield dut.sink.data.eq(b)
            yield
            while not (yield dut.sink.ready):
                yield
        yield dut.sink.valid.eq(0)
        for _ in range(40):
            yield

    def dram():
        cmd_addr = []
        for _ in range(60):
            yield port.cmd.ready.eq(1)
            yield port.wdata.ready.eq(1)
            if (yield port.cmd.valid):
                cmd_addr.append((yield port.cmd.addr))
            if (yield port.wdata.valid):
                got.append(((yield port.wdata.data), cmd_addr[len(got)] if cmd_addr else None))
            yield

    run_simulation(dut, [feed(), dram()])
    # each 128-bit DMA beat is two 64-bit card-memory words, low half first, written at
    # 100, 101, ... (the second beat's high half is a zero word)
    assert got == [
        (0x0000_0002_0000_0001, 100),
        (0x0000_0004_0000_0003, 101),
        (0x0000_0006_0000_0005, 102),
        (0, 103),
    ]


def test_the_board_top_generates_and_elaborates_with_the_card(tmp_path):
    from litex.soc.integration.builder import Builder

    from hardware.fpga.boards.railnet_acorn import (
        CARD_BAR0_OFFSET,
        RailNetAcornSoC,
        check_elaboration,
        stride_bits,
    )
    from hardware.rtl.export import export_card_verilog

    card_v = tmp_path / "card" / "railnet_card_top.v"
    params = export_card_verilog(
        out_path=str(card_v),
        num_tiles=4,
        rails=256,
        codebook_depth=256,  # small memories: the port list is what matters here
        x_depth=64,
        datapath="bf16w",
        lanes=3,
        codebook_banks=1,
        route_w=13,
        fp16_rails=True,
        codebook_share=2,
        route_code_short=10,
        rail_share=True,
    )
    soc = RailNetAcornSoC(str(card_v), params)
    Builder(soc, output_dir=str(tmp_path / "soc"), compile_software=False).build(run=False)
    region = soc.bus.regions["railnet"]
    assert region.origin == soc.mem_map["csr"] + CARD_BAR0_OFFSET
    assert soc.constants["RAILNET_CARD_STRIDE_BITS"] == stride_bits(params["WORD_W"]) == 64
    csr = (tmp_path / "soc" / "csr.csv").read_text()
    assert "railnet_loader_base" in csr and "pcie_dma1" in csr
    check = check_elaboration(soc, tmp_path / "soc" / "gateware", card_v)
    assert check["ok"], json.dumps(check, indent=2)
