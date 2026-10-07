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
        write_driver,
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
    # 32-bit DMA addresses: with 64-bit ones and rings on both sides of 4 GB, LitePCIe's TLP
    # packetizer corrupts its stream (hardware/fpga/board_sim.py)
    assert soc.constants["DMA_ADDR_WIDTH"] == 32
    csr = (tmp_path / "soc" / "csr.csv").read_text()
    assert "railnet_loader_base" in csr and "pcie_dma1" in csr
    # a CPU whose BIOS brings the DDR3 up (sdram_init, read leveling), its console on a
    # crossover UART; the CSRs then sit above 0, and the transport finds the card from here
    from railnet.runtime.litepcie_card import read_card_base

    assert soc.cpu_type == "vexriscv" and soc.integrated_rom_size >= 0x8000
    assert "sdram_dfii_control" in csr and "uart_xover_rxtx" in csr
    assert read_card_base(str(tmp_path / "soc" / "csr.csv")) == soc.mem_map["csr"] + 0x10000
    check = check_elaboration(soc, tmp_path / "soc" / "gateware", card_v)
    assert check["ok"], json.dumps(check, indent=2)
    # the card's two clocks are unrelated for Vivado, its synchronizers ASYNC_REG
    xdc = next((tmp_path / "soc" / "gateware").glob("*.xdc")).read_text()
    assert "railnet" in " ".join(ln for ln in xdc.splitlines() if ln.startswith("set_clock_groups"))
    assert "ASYNC_REG TRUE" in xdc and "railnet_card_top/*stage0*" in xdc
    # the kernel driver the transport needs: this SoC's headers, every buffer reported
    kernel = write_driver(soc, tmp_path / "driver")
    config = (kernel / "config.h").read_text()
    assert "#define DMA_BUFFER_PER_IRQ     1\n" in config
    assert "#define DMA_BUFFER_SIZE        8192\n" in config
    assert "PCIE_DMA1" in (kernel / "csr.h").read_text().upper()
    assert (kernel / "main.c").exists() and (kernel / "Makefile").exists()


def _words(data: bytes) -> list:
    import struct

    return list(struct.unpack(f"<{len(data) // 4}I", data))


def _beats(words, n=4):
    """32-bit words as DMA words of ``n`` (the first in the low bits)."""
    return [
        sum(w << (32 * i) for i, w in enumerate(words[k : k + n])) for k in range(0, len(words), n)
    ]


def _run_gate(buf, stream_words, arms, cycles, wide=False):
    """FrameGate (``wide``: WideFrameGate on 128-bit DMA words) fed from a deep FIFO (so the
    stimulus never depends on the gate's ready): ``arms`` is [(cycle, seq)]; returns
    (output words, last flags, 32-bit words left)."""
    from litex.soc.interconnect import stream
    from migen import Module
    from migen.sim import run_simulation

    from hardware.fpga.boards.railnet_acorn import FrameGate, WideFrameGate

    dw = 128 if wide else 32

    class Bench(Module):
        def __init__(self):
            self.submodules.fifo = stream.SyncFIFO([("data", dw)], depth=1024)
            self.submodules.gate = WideFrameGate(dw, buf) if wide else FrameGate(buf_words=buf)
            self.comb += self.fifo.source.connect(self.gate.sink)

    dut = Bench()
    out, lasts, left = [], [], []

    def feed():
        for w in _beats(stream_words) if wide else stream_words:
            yield dut.fifo.sink.valid.eq(1)
            yield dut.fifo.sink.data.eq(w)
            yield
        yield dut.fifo.sink.valid.eq(0)

    def control():
        at = dict(arms)
        for cyc in range(cycles):
            if cyc in at:
                yield dut.gate.arm.storage.eq(at[cyc])
                yield dut.gate.arm.re.eq(1)
            else:
                yield dut.gate.arm.re.eq(0)
            yield dut.gate.source.ready.eq(1)
            if (yield dut.gate.source.valid):
                out.append((yield dut.gate.source.data))
                lasts.append((yield dut.gate.source.last))
            yield
        left.append((yield dut.fifo.level) * dw // 32)

    run_simulation(dut, [feed(), control()])
    return out, lasts, left[0]


@pytest.mark.parametrize("wide", [False, True])
def test_the_frame_gate_passes_the_armed_frame_once(wide):
    """Stale buffers (one headed by an older frame), a spacer, a frame spanning two buffers,
    then a stale copy of the frame's first buffer and the next frame: armed for frame 5,
    the card sees its words once, the last one marked, and the gate then holds the stream
    at the buffer boundary (the DMA engine waits there); armed for frame 6, the stale copy
    is dropped and frame 6 passes."""
    import struct

    from railnet.runtime.litepcie_card import FRAME_MAGIC_IN, frame

    buf = 16  # words per DMA buffer in this test
    p5 = struct.pack("<20I", *range(100, 120))
    p6 = struct.pack("<3I", 7, 8, 9)
    f5 = frame(5, p5, buffer_size=4 * buf, spacers=1)
    old = struct.pack("<II", FRAME_MAGIC_IN | 4, 3) + bytes(4 * buf - 8)  # an older frame
    junk = struct.pack(f"<{buf}I", *range(7000, 7000 + buf))
    words = _words(old + junk + f5 + f5[4 * buf : 8 * buf] + frame(6, p6, 4 * buf, spacers=0))

    out, lasts, left = _run_gate(buf, words, arms=[(10, 5)], cycles=400, wide=wide)
    assert out == list(range(100, 120)) and lasts == [0] * 19 + [1]
    assert left == 2 * buf  # the stale copy and frame 6: held, not taken unarmed

    out, lasts, left = _run_gate(buf, words, arms=[(10, 5), (300, 6)], cycles=600, wide=wide)
    assert out == list(range(100, 120)) + [7, 8, 9]
    assert left == 0


def _pad_words(beat, wide):
    """A pad's output as 32-bit words (a 128-bit DMA word: four, the first in the low bits)."""
    return [(beat >> (32 * i)) & 0xFFFFFFFF for i in range(4)] if wide else [beat]


@pytest.mark.parametrize("wide", [False, True])
def test_the_frame_pad_returns_whole_buffers_the_host_can_unframe(wide):
    import struct

    from litex.soc.interconnect import stream
    from migen import Module
    from migen.sim import run_simulation

    from hardware.fpga.boards.railnet_acorn import FramePad, WideFramePad
    from railnet.runtime.litepcie_card import unframe

    buf = 16
    results = list(range(900, 922))  # header + count + 22 = 24 words -> 2 buffers

    class Bench(Module):
        def __init__(self):
            self.submodules.fifo = stream.SyncFIFO([("data", 32)], depth=64)
            self.submodules.pad = WideFramePad(128, buf) if wide else FramePad(buf_words=buf)
            self.comb += self.fifo.source.connect(self.pad.sink)

    dut = Bench()
    out, level_before_arm = [], []

    def card():
        for r in results:  # the card's results arrive before the host arms: they wait
            yield dut.fifo.sink.valid.eq(1)
            yield dut.fifo.sink.data.eq(r)
            yield
        yield dut.fifo.sink.valid.eq(0)

    def host():
        for cyc in range(200):
            if cyc == 40:
                level_before_arm.append((yield dut.fifo.level))
                yield dut.pad.count.storage.eq(len(results))
                yield dut.pad.arm.storage.eq(9)
                yield dut.pad.arm.re.eq(1)
            else:
                yield dut.pad.arm.re.eq(0)
            yield dut.pad.source.ready.eq(1)
            if (yield dut.pad.source.valid):
                out.extend(_pad_words((yield dut.pad.source.data), wide))
            yield

    run_simulation(dut, [card(), host()])
    assert level_before_arm == [len(results)]  # nothing left the card before the arm
    # whole buffers, then the trailer -- a buffer of zeros, so that the stock driver
    # (which reports a buffer once the next is done) hands the host the frame's last one
    assert len(out) == 3 * buf and out[2 * buf :] == [0] * buf
    data = struct.pack(f"<{len(out)}I", *out)
    assert _words(unframe(data, 9, len(results), buffer_size=4 * buf)) == results


@pytest.mark.parametrize("wide", [False, True])
def test_an_aborted_activation_frame_never_reaches_the_next_dispatch(wide):
    """Frame 5 spans three buffers, but the card stops taking it part way (the dispatch is
    aborted). Armed for frame 6, the gate drops the rest of frame 5 -- it would otherwise
    be handed to the card as the next dispatch's activations -- and passes frame 6."""
    import struct

    from litex.soc.interconnect import stream
    from migen import Module
    from migen.sim import run_simulation

    from hardware.fpga.boards.railnet_acorn import FrameGate, WideFrameGate
    from railnet.runtime.litepcie_card import frame

    buf = 16
    f5 = frame(5, struct.pack("<40I", *range(100, 140)), buffer_size=4 * buf, spacers=0)
    f6 = frame(6, struct.pack("<3I", 7, 8, 9), buffer_size=4 * buf, spacers=1)
    words = _words(f5 + f6)
    dw = 128 if wide else 32

    class Bench(Module):
        def __init__(self):
            self.submodules.fifo = stream.SyncFIFO([("data", dw)], depth=1024)
            self.submodules.gate = WideFrameGate(dw, buf) if wide else FrameGate(buf_words=buf)
            self.comb += self.fifo.source.connect(self.gate.sink)

    dut = Bench()
    out = []

    def feed():
        for w in _beats(words) if wide else words:
            yield dut.fifo.sink.valid.eq(1)
            yield dut.fifo.sink.data.eq(w)
            yield
        yield dut.fifo.sink.valid.eq(0)

    def card():
        for cyc in range(500):
            yield dut.gate.arm.re.eq(cyc in (5, 300))
            yield dut.gate.arm.storage.eq(5 if cyc < 300 else 6)
            # the card takes 9 words of frame 5, then stops (aborted); later, frame 6. A
            # word transfers where the ready the gate sees now (last cycle's write) is high.
            took = (yield dut.gate.source.ready) and (yield dut.gate.source.valid)
            if took:
                out.append((yield dut.gate.source.data))
            yield dut.gate.source.ready.eq(len(out) < 9 or cyc > 300)
            yield

    run_simulation(dut, [feed(), card()])
    assert out == list(range(100, 109)) + [7, 8, 9]


@pytest.mark.parametrize("wide", [False, True])
def test_a_cut_off_result_frame_is_padded_out_before_the_next(wide):
    """Frame 9 is armed for 22 results; the card sends 5 and is aborted. Armed for frame
    10 (3 results), the pad finishes frame 9's buffer with zeros, sends its trailer and
    starts frame 10 at a buffer boundary: the host skips the stale buffers and unframes
    frame 10."""
    import struct

    from litex.soc.interconnect import stream
    from migen import Module
    from migen.sim import run_simulation

    from hardware.fpga.boards.railnet_acorn import FramePad, WideFramePad
    from railnet.runtime.litepcie_card import FRAME_MAGIC_OUT, unframe

    buf = 16

    class Bench(Module):
        def __init__(self):
            self.submodules.fifo = stream.SyncFIFO([("data", 32)], depth=64)
            self.submodules.pad = WideFramePad(128, buf) if wide else FramePad(buf_words=buf)
            self.comb += self.fifo.source.connect(self.pad.sink)

    dut = Bench()
    out = []

    def card():
        for r in range(900, 905):  # 5 of frame 9's 22 results, then the abort
            yield dut.fifo.sink.valid.eq(1)
            yield dut.fifo.sink.data.eq(r)
            yield
        yield dut.fifo.sink.valid.eq(0)
        for _ in range(100):
            yield
        for r in (1, 2, 3):  # the next dispatch's results
            yield dut.fifo.sink.valid.eq(1)
            yield dut.fifo.sink.data.eq(r)
            yield
        yield dut.fifo.sink.valid.eq(0)

    def host():
        for cyc in range(300):
            arm = {10: (9, 22), 60: (10, 3)}.get(cyc)
            if arm:
                yield dut.pad.arm.storage.eq(arm[0])
                yield dut.pad.count.storage.eq(arm[1])
            yield dut.pad.arm.re.eq(arm is not None)
            yield dut.pad.source.ready.eq(1)
            if (yield dut.pad.source.valid):
                out.extend(_pad_words((yield dut.pad.source.data), wide))
            yield

    run_simulation(dut, [card(), host()])
    # frame 9's buffer, padded out, its trailer, then frame 10's buffer and trailer
    assert len(out) == 4 * buf
    assert out[:7] == [FRAME_MAGIC_OUT | 9, 22, 900, 901, 902, 903, 904]
    assert out[7 : 2 * buf] == [0] * (2 * buf - 7)
    assert out[3 * buf :] == [0] * buf
    data = struct.pack(f"<{len(out)}I", *out)
    assert _words(unframe(data[8 * buf :], 10, 3, buffer_size=4 * buf)) == [1, 2, 3]
