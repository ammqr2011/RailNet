"""The RailNet exact card on a PCIe board: SQRL Acorn CLE-215+ (Artix-7 XC7A200T), LiteX.

The card (``railnet_card_top``, exported by ``python -m hardware.rtl.export --exact-card``)
needs a PCIe endpoint, DMA and a DRAM controller around it (docs/CARD_INTERFACE.md section
6). This is that board top, built with LiteX: LitePCIe has a 7-series PCIe PHY (none for
ECP5), LiteDRAM drives the Acorn's DDR3, and litex_boards' ``sqrl_acorn`` target brings the
clocks and pins.

=====================  ===================================================================
BAR0 + 0x00000         the SoC's CSRs (LitePCIe DMA channels, the loader below, ...)
BAR0 + 0x10000         the card's registers (``s_axi``, 12-bit addresses; card_caps.py)
DMA0 reader (H2C)      activations: one frame (FrameGate) of 32-bit words per dispatch
DMA0 writer (C2H)      results: one frame (FramePad) of 32-bit words per dispatch
DMA1 reader (H2C)      card memory load: a frame of card words (``stride`` bytes each),
                       written to DDR3 from word ``railnet_loader_base`` (a CSR) upward
DDR3, read by the card ``w_req`` / ``w_resp``: a LiteDRAM native read port as wide as a
                       card-memory word's stride, in the card's own clock domain
MSI                    the card's ``irq`` next to the DMA interrupts
=====================  ===================================================================

The card's host side runs on ``sys`` (where LitePCIe's DMA streams are), its core on its own
PLL output (``--railnet-clk``, 75 MHz by default); the card crosses between them itself.

GENERATED, NOT BUILT: this writes the SoC's Verilog and Vivado script (``--build`` runs
Vivado, which this repository's environment does not have). No bitstream has been made and
no board has run it; ``tests/hardware/test_railnet_acorn.py`` checks that the gateware is
generated and that every card port is connected at its width.

    python -m hardware.rtl.export --exact-card --tiles 12 --out build/card/railnet_card_top.v
    python -m hardware.fpga.boards.railnet_acorn --card-verilog build/card/railnet_card_top.v

Needs LiteX, which is not a project dependency: ``pip install litex litedram litepcie
litex-boards`` and migen from git at a 2024 commit (``git+https://github.com/m-labs/migen@
6e3a9e1``): PyPI's migen 0.9.2 cannot name clock domains on Python 3.11, and migen's 2025
FIFOs use write-only memory ports that LiteX 2024.12's memory generator does not handle.
(Both install with ``SETUPTOOLS_USE_DISTUTILS=stdlib pip install --no-build-isolation``.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from migen import Array, Cat, ClockDomain, ClockSignal, If, Instance, Mux, ResetSignal, Signal

from litex.gen import LiteXModule
from litex.soc.integration.builder import Builder
from litex.soc.integration.soc import SoCRegion
from litex.soc.interconnect import axi, stream
from litex.soc.interconnect.csr import CSRStatus, CSRStorage
from litex_boards.targets.sqrl_acorn import BaseSoC

CARD_BAR0_OFFSET = 0x10000  # the card's registers: BAR0 maps onto the CSR region and on
CARD_REGION_SIZE = 0x1000  # 12-bit AXI-Lite addresses


def stride_bits(word_w: int) -> int:
    """A card-memory word's footprint (railnet/runtime/card_dma.py stride_bytes, in bits)."""
    size = 4
    while size * 8 < word_w:
        size *= 2
    return size * 8


FRAME_MAGIC_IN = 0x524E0000  # "RN" + a 16-bit sequence number: a host -> card frame
FRAME_MAGIC_OUT = 0x524E8000  # card -> host
DMA_BUFFER_WORDS = 8192 // 4  # the LitePCIe driver's DMA_BUFFER_SIZE, in 32-bit words


class FrameGate(LiteXModule):
    """The one frame the host armed, out of a stream of whole DMA buffers.

    The stock LitePCIe driver moves whole ``DMA_BUFFER_SIZE`` buffers around a ring, and
    the DMA engine reads ahead of what the card has taken, so old buffers come through
    too. A frame is a header word (FRAME_MAGIC_IN | seq), a count N, N data words, and
    padding to the end of a buffer, starting at a buffer boundary
    (railnet/runtime/litepcie_card.py builds them, after a few empty spacer buffers that
    absorb the read-ahead). The gate passes the N words of the frame whose seq the host
    armed (``arm``: [15:0] seq), once, and drops everything else -- padding, spacers,
    stale buffers, a repeated frame. Unarmed at a buffer boundary it takes nothing, so the
    DMA engine waits there instead of running round the ring. Armed again while a frame is
    still passing -- a dispatch the host aborted, whose activations the card stopped
    taking -- the rest of that frame is dropped, never handed to the next dispatch.
    """

    def __init__(self, buf_words: int = DMA_BUFFER_WORDS):
        self.sink = stream.Endpoint([("data", 32)])
        self.source = stream.Endpoint([("data", 32)])
        self.arm = CSRStorage(16, description="sequence number of the next frame to pass")
        self.passed = CSRStatus(32, description="frames passed")
        self.dropped = CSRStatus(32, description="words dropped")

        pos = Signal(max=buf_words)  # word index within the current buffer
        armed = Signal()
        remaining = Signal(32)
        state = Signal(2)  # 0 look for a header, 1 count, 2 pass, 3 drop to the buffer's end
        passed, dropped = Signal(32), Signal(32)
        take = Signal()
        self.comb += [
            take.eq(self.sink.valid & self.sink.ready),
            self.source.data.eq(self.sink.data),
            self.source.valid.eq(self.sink.valid & (state == 2)),
            self.source.last.eq(remaining == 1),
            # pass: as fast as the card takes; look for a header: only when armed; drop: always
            self.sink.ready.eq(Mux(state == 2, self.source.ready, Mux(state == 0, armed, 1))),
            self.passed.status.eq(passed),
            self.dropped.status.eq(dropped),
        ]
        self.sync += [
            If(self.arm.re, armed.eq(1)),
            If(
                take,
                pos.eq(Mux(pos == buf_words - 1, 0, pos + 1)),
                If(
                    state == 0,
                    If(
                        armed & (pos == 0) & (self.sink.data == FRAME_MAGIC_IN | self.arm.storage),
                        state.eq(1),
                        armed.eq(0),  # this frame, once
                    ).Else(state.eq(3), dropped.eq(dropped + 1)),
                )
                .Elif(
                    state == 1,
                    remaining.eq(self.sink.data),
                    If(self.sink.data == 0, state.eq(3)).Else(state.eq(2)),
                )
                .Elif(
                    state == 2,
                    remaining.eq(remaining - 1),
                    If(remaining == 1, state.eq(3), passed.eq(passed + 1)),
                )
                .Else(dropped.eq(dropped + 1)),
                # the end of a buffer: look for a header in the next one
                If((pos == buf_words - 1) & ((state != 2) | (remaining == 1)), state.eq(0)),
            ),
            # armed mid-frame (after an abort): drop the rest of the frame
            If(
                self.arm.re & (state == 2),
                If(take & (pos == buf_words - 1), state.eq(0)).Else(state.eq(3)),
            ),
        ]


class FramePad(LiteXModule):
    """Results as one frame of whole DMA buffers: a header (FRAME_MAGIC_OUT | seq), the
    count M, the M results the host armed for (``arm``: [15:0] seq, [31:16] ignored;
    ``count``: M), and zeros to the end of the buffer -- the stock driver hands the host
    only whole buffers. Until armed, results wait (the card holds them back). Armed again
    before a frame is complete -- an aborted dispatch, whose results will not come -- it
    first pads that frame's buffer out with zeros, so the new frame starts at a buffer
    boundary, where the host looks for it (the host skips the cut-off frame's buffer).

    ``trailer``: after each frame one more buffer of zeros. The stock driver learns that a
    buffer was written from the descriptor table's loop status, which counts a buffer once
    the next one is done (its index restarts at 0 on the first descriptor), so the last
    buffer of a frame would reach the host only with the next frame's
    (hardware/fpga/board_sim.py found every one-buffer result frame waiting there). The host
    reads the trailer as a stale buffer before the next frame."""

    def __init__(self, buf_words: int = DMA_BUFFER_WORDS, trailer: bool = True):
        self.sink = stream.Endpoint([("data", 32)])
        self.source = stream.Endpoint([("data", 32)])
        self.arm = CSRStorage(16, description="sequence number of the next result frame")
        self.count = CSRStorage(32, description="results in the next frame")

        pos = Signal(max=buf_words)
        remaining = Signal(32)
        state = Signal(3)  # 0 idle, 1 header, 2 count, 3 results, 4 pad, 5 trailer
        pending = Signal()  # armed while a frame was cut short: start it after the pad
        sent = Signal()
        end_buf = Signal()  # this cycle sends a buffer's last word
        frame_done = Signal()  # ... and that buffer is the frame's last
        after = 5 if trailer else 0  # where a finished frame goes
        self.comb += [
            sent.eq(self.source.valid & self.source.ready),
            end_buf.eq(sent & (pos == buf_words - 1)),
            frame_done.eq(end_buf & ((state == 4) | ((state == 3) & (remaining == 1)))),
            self.source.valid.eq((state != 0) & ((state != 3) | self.sink.valid)),
            self.sink.ready.eq((state == 3) & self.source.ready),
            If(state == 1, self.source.data.eq(FRAME_MAGIC_OUT | self.arm.storage))
            .Elif(state == 2, self.source.data.eq(self.count.storage))
            .Elif(state == 3, self.source.data.eq(self.sink.data))
            .Else(self.source.data.eq(0)),
            self.source.last.eq(pos == buf_words - 1),
        ]
        self.sync += [
            If(
                sent,
                pos.eq(Mux(pos == buf_words - 1, 0, pos + 1)),
                If(state == 1, state.eq(2))
                .Elif(state == 2, If(remaining == 0, state.eq(4)).Else(state.eq(3)))
                .Elif(
                    state == 3,
                    remaining.eq(remaining - 1),
                    If(remaining == 1, state.eq(4)),
                ),
                If(
                    frame_done,
                    state.eq(after) if trailer else state.eq(Mux(pending, 1, 0)),
                    *([] if trailer else [pending.eq(0)]),
                ),
                If(end_buf & (state == 5), state.eq(Mux(pending, 1, 0)), pending.eq(0)),
            ),
            If(
                self.arm.re,
                remaining.eq(self.count.storage),
                If(state == 0, state.eq(1))
                .Elif(state == 5, If(end_buf, state.eq(1), pending.eq(0)).Else(pending.eq(1)))
                .Elif(
                    frame_done,
                    *([state.eq(5), pending.eq(1)] if trailer else [state.eq(1), pending.eq(0)]),
                )
                .Else(state.eq(4), pending.eq(1)),
            ),
        ]


class WideFrameGate(LiteXModule):
    """FrameGate on the DMA's own words: ``dw`` bits (the first 32-bit word in the low bits)
    in, the frame's 32-bit words out. What it passes and drops is FrameGate's, word for word
    (tests/hardware/test_railnet_acorn.py compares them), but spacers, padding and stale
    buffers go by a DMA word a cycle -- four 32-bit words at 128 bits -- where FrameGate,
    behind a converter, took one: most of a dispatch's time on the board's PCIe path
    (hardware/fpga/board_sim.py) was that."""

    def __init__(self, dw: int = 128, buf_words: int = DMA_BUFFER_WORDS):
        n = dw // 32
        if dw % 32 or buf_words % n:
            raise ValueError("a buffer must be whole DMA words of whole 32-bit words")
        buf_beats = buf_words // n
        self.sink = stream.Endpoint([("data", dw)])
        self.source = stream.Endpoint([("data", 32)])
        self.arm = CSRStorage(16, description="sequence number of the next frame to pass")
        self.passed = CSRStatus(32, description="frames passed")
        self.dropped = CSRStatus(32, description="words dropped")

        pos = Signal(max=max(buf_beats, 2))  # DMA word within the current buffer
        armed = Signal()
        remaining = Signal(32)  # frame words after the ones already handed out
        state = Signal(2)  # 0 look for a header at a buffer's start, 2 pass, 3 drop to its end
        passed, dropped = Signal(32), Signal(32)

        # out: one DMA word's 32-bit words [idx, end), a word a cycle
        cur = Signal(dw)
        idx, end = Signal(max=n + 1), Signal(max=n + 1)
        busy, cur_last = Signal(), Signal()
        out_done = Signal()  # the last of them leaves this cycle
        can_load = Signal()  # out takes a new DMA word this cycle
        self.comb += [
            self.source.valid.eq(busy),
            self.source.data.eq(Array(cur[32 * i : 32 * (i + 1)] for i in range(n))[idx]),
            self.source.last.eq(cur_last & (idx == end - 1)),
            out_done.eq(busy & self.source.ready & (idx == end - 1)),
            can_load.eq(~busy | out_done),
        ]

        # in: the DMA word at the gate
        take = Signal()
        header = Signal()
        first = Signal(max=n + 1)  # its first frame word
        words = Signal(max=n + 1)  # how many of its words are the frame's
        rem_after = Signal(32)
        count = self.sink.data[32:64]
        avail = n - 2
        self.comb += [
            header.eq(
                (state == 0) & armed & (self.sink.data[0:32] == (FRAME_MAGIC_IN | self.arm.storage))
            ),
            If(
                header,
                first.eq(2),
                words.eq(Mux(count < avail, count, avail)),
                rem_after.eq(count - Mux(count < avail, count, avail)),
            ).Else(
                first.eq(0),
                words.eq(Mux(remaining < n, remaining, n)),
                rem_after.eq(remaining - Mux(remaining < n, remaining, n)),
            ),
            # look: only when armed; a frame word: when out can take it; drop: always
            If(state == 0, self.sink.ready.eq(armed & (~header | (words == 0) | can_load)))
            .Elif(state == 2, self.sink.ready.eq(can_load))
            .Else(self.sink.ready.eq(1)),
            take.eq(self.sink.valid & self.sink.ready),
            self.passed.status.eq(passed),
            self.dropped.status.eq(dropped),
        ]
        load = Signal()
        self.comb += load.eq(take & (header | (state == 2)) & (words != 0))
        self.sync += [
            If(out_done, busy.eq(0)).Elif(busy & self.source.ready, idx.eq(idx + 1)),
            If(
                load,
                cur.eq(self.sink.data),
                idx.eq(first),
                end.eq(first + words),
                busy.eq(1),
                cur_last.eq(rem_after == 0),
            ),
            If(self.arm.re, armed.eq(1)),
            If(
                take,
                pos.eq(Mux(pos == buf_beats - 1, 0, pos + 1)),
                If(
                    header | (state == 2),
                    remaining.eq(rem_after),
                    armed.eq(armed & ~header),  # this frame, once
                    If(rem_after == 0, state.eq(3), passed.eq(passed + 1)).Else(state.eq(2)),
                ).Else(state.eq(3), dropped.eq(dropped + n)),
                # the end of a buffer: look for a header in the next one
                If(
                    (pos == buf_beats - 1) & (~(header | (state == 2)) | (rem_after == 0)),
                    state.eq(0),
                ),
            ),
            # armed mid-frame (after an abort): drop the rest of the frame, and what is out
            If(
                self.arm.re & (state == 2),
                busy.eq(0),
                If(take & (pos == buf_beats - 1), state.eq(0)).Else(state.eq(3)),
            ),
        ]


class WideFramePad(LiteXModule):
    """FramePad on the DMA's own words: the card's 32-bit results in, ``dw``-bit DMA words
    out (the first 32-bit word in the low bits). It sends what FramePad sends, word for word
    (header, count, results, zeros to the buffer's end, the trailer buffer; the same abort
    handling), but the padding and the trailer go a DMA word a cycle."""

    def __init__(self, dw: int = 128, buf_words: int = DMA_BUFFER_WORDS, trailer: bool = True):
        n = dw // 32
        if dw % 32 or buf_words % n:
            raise ValueError("a buffer must be whole DMA words of whole 32-bit words")
        buf_beats = buf_words // n
        self.sink = stream.Endpoint([("data", 32)])
        self.source = stream.Endpoint([("data", dw)])
        self.arm = CSRStorage(16, description="sequence number of the next result frame")
        self.count = CSRStorage(32, description="results in the next frame")

        pos = Signal(max=max(buf_beats, 2))
        remaining = Signal(32)  # results still to take from the card
        state = Signal(3)  # 0 idle, 1 frame, 4 pad, 5 trailer
        pending = Signal()  # armed while a frame was cut short: start it after the pad
        hdr = Signal(2)  # header words in the frame so far (header, count)
        acc = [Signal(32) for _ in range(n)]
        fill = Signal(max=n + 1)
        sent = Signal()
        end_buf = Signal()
        word = Signal(32)
        word_ok = Signal()
        put = Signal()
        emit = Signal()  # the collected DMA word is offered
        done = Signal()  # the frame's words are all out
        after = 5 if trailer else 0
        self.comb += [
            word.eq(
                Mux(
                    hdr == 0,
                    FRAME_MAGIC_OUT | self.arm.storage,
                    Mux(hdr == 1, self.count.storage, self.sink.data),
                )
            ),
            word_ok.eq((hdr != 2) | (self.sink.valid & (remaining != 0))),
            emit.eq((state == 1) & (fill != 0) & ((fill == n) | ((hdr == 2) & (remaining == 0)))),
            put.eq((state == 1) & ~emit & (fill != n) & word_ok),
            self.sink.ready.eq(put & (hdr == 2)),
            done.eq((state == 1) & (hdr == 2) & (remaining == 0) & (fill == 0)),
            self.source.valid.eq(emit | (state == 4) | (state == 5)),
            # zeros, but for the words collected when an abort cut the frame: FramePad sent them
            self.source.data.eq(Cat(*acc)),
            self.source.last.eq(pos == buf_beats - 1),
            sent.eq(self.source.valid & self.source.ready),
            end_buf.eq(sent & (pos == buf_beats - 1)),
        ]
        start = [state.eq(1), hdr.eq(0), fill.eq(0), *[a.eq(0) for a in acc]]
        idle_or_next = [If(pending, *start).Else(state.eq(0)), pending.eq(0)]
        self.sync += [
            # collect: the header, the count, then the card's results
            If(
                put,
                *[If(fill == i, acc[i].eq(word)) for i in range(n)],
                fill.eq(fill + 1),
                If(hdr != 2, hdr.eq(hdr + 1)).Else(remaining.eq(remaining - 1)),
            ),
            If(
                sent,
                pos.eq(Mux(pos == buf_beats - 1, 0, pos + 1)),
                fill.eq(0),
                *[a.eq(0) for a in acc],
            ),
            # the frame's words are out: pad its buffer out (the trailer if it just ended)
            If(
                done,
                If(pos == 0, *([state.eq(after)] if trailer else idle_or_next)).Else(state.eq(4)),
            ),
            If(end_buf & (state == 4), *([state.eq(after)] if trailer else idle_or_next)),
            If(end_buf & (state == 5), *idle_or_next),
            If(
                self.arm.re,
                remaining.eq(self.count.storage),
                If(state == 0, *start)
                .Elif(state == 5, If(end_buf, *start, pending.eq(0)).Else(pending.eq(1)))
                .Else(state.eq(4), pending.eq(1)),
            ),
        ]


class CardMemoryLoader(LiteXModule):
    """Host DMA words into card memory: the DMA stream, converted to card-memory words of
    ``port.data_width`` bits, written to DDR3 from word ``base`` upward."""

    def __init__(self, port, sink_width: int):
        from litedram.frontend.dma import LiteDRAMDMAWriter

        self.sink = stream.Endpoint([("data", sink_width)])
        self.base = CSRStorage(32, description="card-memory word address of the next word")
        self.words = CSRStatus(32, description="words written since base was set")

        conv = stream.Converter(sink_width, port.data_width)
        writer = LiteDRAMDMAWriter(port, fifo_depth=16)
        self.submodules += conv, writer
        addr = Signal(32)
        count = Signal(32)
        take = Signal()
        self.comb += [
            self.sink.connect(conv.sink),
            take.eq(conv.source.valid & writer.sink.ready),
            writer.sink.valid.eq(conv.source.valid),
            writer.sink.address.eq(addr),
            writer.sink.data.eq(conv.source.data),
            conv.source.ready.eq(writer.sink.ready),
            self.words.status.eq(count),
        ]
        self.sync += [
            If(self.base.re, addr.eq(self.base.storage), count.eq(0)).Elif(
                take, addr.eq(addr + 1), count.eq(count + 1)
            )
        ]


CARD_PORTS = (
    ("s_axi_awaddr", 12),
    ("s_axi_awvalid", 1),
    ("s_axi_awready", 1),
    ("s_axi_wdata", 32),
    ("s_axi_wstrb", 4),
    ("s_axi_wvalid", 1),
    ("s_axi_wready", 1),
    ("s_axi_bresp", 2),
    ("s_axi_bvalid", 1),
    ("s_axi_bready", 1),
    ("s_axi_araddr", 12),
    ("s_axi_arvalid", 1),
    ("s_axi_arready", 1),
    ("s_axi_rdata", 32),
    ("s_axi_rresp", 2),
    ("s_axi_rvalid", 1),
    ("s_axi_rready", 1),
    ("irq", 1),
    ("s_axis_tdata", 32),
    ("s_axis_tvalid", 1),
    ("s_axis_tready", 1),
    ("s_axis_tlast", 1),
    ("m_axis_tdata", "RESULT_W"),
    ("m_axis_tvalid", 1),
    ("m_axis_tready", 1),
    ("m_axis_tlast", 1),
    ("s_axis_load_tdata", "LOAD_W"),
    ("s_axis_load_tvalid", 1),
    ("s_axis_load_tready", 1),
    ("w_req_addr", 32),
    ("w_req_valid", 1),
    ("w_req_ready", 1),
    ("w_resp_data", "WORD_W"),
    ("w_resp_valid", 1),
)
CARD_OUTPUTS = {
    "s_axi_awready",
    "s_axi_wready",
    "s_axi_bresp",
    "s_axi_bvalid",
    "s_axi_arready",
    "s_axi_rdata",
    "s_axi_rresp",
    "s_axi_rvalid",
    "irq",
    "s_axis_tready",
    "m_axis_tdata",
    "m_axis_tvalid",
    "m_axis_tlast",
    "s_axis_load_tready",
    "w_req_addr",
    "w_req_valid",
}


def add_railnet_card(
    soc, card_verilog: str, card_params: dict, load_port, frame_trailer: bool = True
) -> dict:
    """The card in a LiteX SoC with LitePCIe and two DMA channels (``pcie_dma0``,
    ``pcie_dma1``): its registers on the bus at the CSR base + CARD_BAR0_OFFSET, activations
    and results framed on DMA0, the card-memory load framed on DMA1 into ``load_port`` (a
    LiteDRAM native write port, ``stride`` bits wide). The host side runs on ``sys``, the core
    on ``railnet``. Returns the card's port signals; the caller connects its card-memory read
    port (``w_req`` / ``w_resp``). The board top and its simulation (hardware/fpga/
    board_sim.py) both build the card with this. ``frame_trailer``: FramePad's trailer
    buffer (off only to show what it is for)."""
    card = {
        name: Signal(int(card_params[w]) if isinstance(w, str) else w, name=f"card_{name}")
        for name, w in CARD_PORTS
    }
    soc.specials += Instance(
        "railnet_card_top",
        i_host_clk=ClockSignal("sys"),
        i_host_rst=ResetSignal("sys"),
        i_core_clk=ClockSignal("railnet"),
        i_core_rst=ResetSignal("railnet"),
        **{("o_" if n in CARD_OUTPUTS else "i_") + n: s for n, s in card.items()},
    )
    soc.platform.add_source(card_verilog)

    # The card's registers: an AXI-Lite slave at BAR0 + CARD_BAR0_OFFSET.
    axil = axi.AXILiteInterface(data_width=32, address_width=32)
    soc.bus.add_slave(
        name="railnet",
        slave=axil,
        region=SoCRegion(
            origin=soc.mem_map["csr"] + CARD_BAR0_OFFSET,
            size=CARD_REGION_SIZE,
            cached=False,
        ),
    )
    soc.comb += [
        card["s_axi_awaddr"].eq(axil.aw.addr[:12]),
        card["s_axi_awvalid"].eq(axil.aw.valid),
        axil.aw.ready.eq(card["s_axi_awready"]),
        card["s_axi_wdata"].eq(axil.w.data),
        card["s_axi_wstrb"].eq(axil.w.strb),
        card["s_axi_wvalid"].eq(axil.w.valid),
        axil.w.ready.eq(card["s_axi_wready"]),
        axil.b.resp.eq(card["s_axi_bresp"]),
        axil.b.valid.eq(card["s_axi_bvalid"]),
        card["s_axi_bready"].eq(axil.b.ready),
        card["s_axi_araddr"].eq(axil.ar.addr[:12]),
        card["s_axi_arvalid"].eq(axil.ar.valid),
        axil.ar.ready.eq(card["s_axi_arready"]),
        axil.r.data.eq(card["s_axi_rdata"]),
        axil.r.resp.eq(card["s_axi_rresp"]),
        axil.r.valid.eq(card["s_axi_rvalid"]),
        card["s_axi_rready"].eq(axil.r.ready),
    ]

    # DMA0: activations in, results out: 32-bit words (the first word of a DMA word in
    # its low bits), framed for the stock driver's whole buffers.
    # The DMA's user streams are its ``source`` / ``sink``, after its buffering and loopback
    # (add_pcie builds both): the reader's own ``source`` and the writer's ``sink`` are
    # already driven by that chain (hardware/fpga/board_sim.py found the board top tapping
    # them: two drivers on the reader's ready, one 128-bit word repeated forever).
    # The gates and the pad work on the DMA's own words (WideFrameGate / WideFramePad):
    # spacers, padding and trailers go by a DMA word a cycle, the card's words 32 bits wide.
    dma_w = len(soc.pcie_dma0.source.data)
    soc.railnet_act_gate = WideFrameGate(dma_w)
    soc.railnet_res_pad = WideFramePad(dma_w, trailer=frame_trailer)
    soc.comb += [
        soc.pcie_dma0.source.connect(soc.railnet_act_gate.sink),
        card["s_axis_tdata"].eq(soc.railnet_act_gate.source.data),
        card["s_axis_tvalid"].eq(soc.railnet_act_gate.source.valid),
        card["s_axis_tlast"].eq(soc.railnet_act_gate.source.last),
        soc.railnet_act_gate.source.ready.eq(card["s_axis_tready"]),
        soc.railnet_res_pad.sink.data.eq(card["m_axis_tdata"][:32]),
        soc.railnet_res_pad.sink.valid.eq(card["m_axis_tvalid"]),
        card["m_axis_tready"].eq(soc.railnet_res_pad.sink.ready),
        soc.railnet_res_pad.source.connect(soc.pcie_dma0.sink),
        # programs live in card memory (prog_port="external"): no load stream
        card["s_axis_load_tvalid"].eq(0),
        card["s_axis_load_tdata"].eq(0),
    ]

    # DMA1: the host's card-memory load, framed, into card memory.
    soc.railnet_load_gate = WideFrameGate(dma_w)
    soc.railnet_loader = CardMemoryLoader(load_port, 32)
    soc.comb += [
        soc.pcie_dma1.source.connect(soc.railnet_load_gate.sink),
        soc.railnet_load_gate.source.connect(soc.railnet_loader.sink),
    ]
    word_w = int(card_params["WORD_W"])
    soc.add_constant("RAILNET_CARD_BAR0_OFFSET", CARD_BAR0_OFFSET)
    soc.add_constant("RAILNET_CARD_WORD_W", word_w)
    soc.add_constant("RAILNET_CARD_STRIDE_BITS", stride_bits(word_w))
    return card


class RailNetAcornSoC(BaseSoC):
    """sqrl_acorn's BaseSoC (DDR3, clocks) with PCIe, two DMA channels and the card.

    ``with_cpu`` (the default): a small VexRiscv with LiteX's BIOS in on-chip ROM, which at
    power-up initializes the DDR3 and calibrates its reads (``sdram_init``: the mode
    registers through the DFI injector, then the read leveling A7DDRPHY needs) and tests it;
    its console is a crossover UART the LitePCIe driver exposes as /dev/ttyLXU0. Without a
    CPU nothing brings the DDR3 up -- the card's memory -- and the host would have to do it
    over PCIe. The BIOS is compiled when the bitstream is built (a RISC-V GCC:
    ``litex_setup.py --gcc=riscv``). With a CPU the CSRs sit at 0xF0000000 on the bus; BAR0
    still starts at the CSR base, the driver subtracts it from register addresses, and
    LitePCIeCardTransport takes the card's base from csr.csv."""

    def __init__(
        self,
        card_verilog: str,
        card_params: dict,
        railnet_clk_freq=75e6,
        with_cpu: bool = True,
        **kwargs,
    ):
        from litepcie.phy.s7pciephy import S7PCIEPHY

        if with_cpu:
            kwargs.setdefault("cpu_type", "vexriscv")
            kwargs.setdefault("cpu_variant", "lite")
            kwargs.setdefault("integrated_rom_size", 0x10000)
            kwargs.setdefault("uart_name", "crossover")
        else:
            kwargs.setdefault("cpu_type", None)
            kwargs.setdefault("with_uart", False)
        super().__init__(with_pcie=False, with_led_chaser=False, **kwargs)
        platform = self.platform
        word_w = int(card_params["WORD_W"])
        stride = stride_bits(word_w)

        # The card's core clock.
        self.cd_railnet = ClockDomain()
        self.crg.pll.create_clkout(self.cd_railnet, railnet_clk_freq)

        # PCIe: BAR0 onto the CSR region (and the card's registers after it), two DMAs.
        # 32-bit DMA addresses (the driver's DMA mask; its rings below 4 GB): with 64-bit
        # ones and rings on both sides of 4 GB, LitePCIe's TLP packetizer (2024.12, and its
        # master) sends a 64-bit-address request in the middle of a 32-bit-address write
        # whose last beat it still holds -- it picks the 3- or 4-dword header inserter from
        # the waiting TLP's format, not the one being sent -- and the TLPs are corrupted
        # (hardware/fpga/board_sim.py; tests/hardware/test_board_sim.py).
        card_irq = Signal()
        self.comb += platform.request("pcie_clkreq_n").eq(0)
        self.pcie_phy = S7PCIEPHY(
            platform, platform.request("pcie_x4"), data_width=128, bar0_size=0x20000
        )
        self.add_pcie(phy=self.pcie_phy, ndmas=2, address_width=32, msis={"RAILNET_CARD": card_irq})
        platform.add_period_constraint(self.crg.cd_sys.clk, 1e9 / self.sys_clk_freq)

        # The card, its load into DDR3 (a native write port, stride bits wide).
        load_port = self.sdram.crossbar.get_port(mode="write", data_width=stride)
        card = add_railnet_card(self, card_verilog, card_params, load_port)
        self.comb += card_irq.eq(card["irq"])
        # The card's two clocks are outputs of one PLL, so Vivado would take them for
        # related and time the card's crossings between them at their nearest edges; the
        # card crosses only through its own synchronizers (Gray-coded FIFO pointers, two-flop
        # synchronizers, Amaranth's FFSynchronizer: stage0 / stage1), so the clocks are
        # asynchronous to each other and those flops are kept together (ASYNC_REG).
        platform.add_false_path_constraints(self.crg.cd_sys.clk, self.cd_railnet.clk)
        platform.add_platform_command(
            "set_property ASYNC_REG TRUE [get_cells -quiet -hierarchical -filter "
            "{{NAME =~ railnet_card_top/*stage0* || NAME =~ railnet_card_top/*stage1*}}]"
        )

        # The card's weight/program reads: a native read port, stride bits wide, in the card's
        # clock domain; responses come back in order, as the card requires.
        read_port = self.sdram.crossbar.get_port(
            mode="read", data_width=stride, clock_domain="railnet"
        )
        self.comb += [
            read_port.cmd.valid.eq(card["w_req_valid"]),
            read_port.cmd.we.eq(0),
            read_port.cmd.last.eq(1),
            read_port.cmd.addr.eq(card["w_req_addr"][: len(read_port.cmd.addr)]),
            card["w_req_ready"].eq(read_port.cmd.ready),
            card["w_resp_data"].eq(read_port.rdata.data[:word_w]),
            card["w_resp_valid"].eq(read_port.rdata.valid),
            read_port.rdata.ready.eq(1),  # the card never holds a response off
        ]


def _ip_stub(soc, module: str) -> str:
    """A Verilog black box for a vendor IP the SoC instantiates (its ports, directions and
    widths as the SoC connects them), so that Yosys can check the rest of the design."""
    from migen import Instance

    def specials(mod):  # every special of a module and its submodules
        yield from mod._fragment.specials
        for _name, sub in mod._submodules:
            yield from specials(sub)

    inst = next(s for s in specials(soc) if isinstance(s, Instance) and s.of == module)
    decls = []
    for item in inst.items:
        if isinstance(item, (Instance.Input, Instance.Output, Instance.InOut)):
            kind = {Instance.Input: "input", Instance.Output: "output", Instance.InOut: "inout"}[
                type(item)
            ]
            n = len(item.expr)
            decls.append(f"  {kind} {'[' + str(n - 1) + ':0] ' if n > 1 else ''}{item.name}")
    return f"(* blackbox *)\nmodule {module}(\n" + ",\n".join(decls) + "\n);\nendmodule\n"


def check_elaboration(soc, gateware_dir, card_verilog) -> dict:
    """Yosys-elaborate the generated board top with the card: every module resolves (7-series
    primitives from Yosys' cell library, the PCIe IP as a black box), and every card port is
    connected at its own width (a mismatch is only a Verilog warning, so it counts here)."""
    import contextlib
    import shutil

    from yowasp_yosys import run_yosys

    gw = Path(gateware_dir)
    top = soc.platform.name
    shutil.copy(card_verilog, gw / "railnet_card_top.v")
    (gw / "pcie_s7_stub.v").write_text(_ip_stub(soc, "pcie_s7"), encoding="utf-8")
    others = []  # the platform's other Verilog: the CPU, with one
    for src in soc.platform.sources:
        path = Path(src[0])
        if path.suffix != ".v" or path.name in (f"{top}.v", "railnet_card_top.v"):
            continue
        if path.resolve() != (gw / path.name).resolve():
            shutil.copy(path, gw / path.name)
        others.append(f"read_verilog {path.name}\n")
    (gw / "check_railnet.ys").write_text(
        "read_verilog -lib +/xilinx/cells_sim.v\n"
        "read_verilog -lib +/xilinx/cells_xtra.v\n"
        "read_verilog -lib pcie_s7_stub.v\n"
        "read_verilog railnet_card_top.v\n" + "".join(others) + f"read_verilog {top}.v\n"
        f"hierarchy -check -top {top}\n"
        "select -assert-count 1 t:railnet_card_top\n",
        encoding="utf-8",
    )
    log = gw / "check_railnet.log"
    log.unlink(missing_ok=True)
    with contextlib.chdir(gw):
        try:
            rc = run_yosys(["-q", "-l", log.name, "-s", "check_railnet.ys"])
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    resized = [ln.strip() for ln in text.splitlines() if "Resizing cell port" in ln]
    return {
        "rc": rc,
        "card_width_mismatches": [ln for ln in resized if "railnet_card_top" in ln],
        "other_width_warnings": len(resized),
        "errors": [ln.strip() for ln in text.splitlines() if ln.startswith("ERROR")],
        "ok": rc == 0 and not any("railnet_card_top" in ln for ln in resized),
    }


def write_driver(soc, dst) -> Path:
    """The LitePCIe kernel driver for this SoC, in ``dst``/kernel (``make`` there; the
    headers are the SoC's), configured as LitePCIeCardTransport needs: the completion of
    every DMA buffer reported (``DMA_BUFFER_PER_IRQ 1``; with the default 32 a one-buffer
    result frame would wait for 31 more) and buffers as large as FrameGate's and FramePad's.
    Returns the kernel directory."""
    import re

    from litepcie.software import generate_litepcie_software

    generate_litepcie_software(soc, str(dst))
    kernel = Path(dst) / "kernel"
    config = kernel / "config.h"
    text = config.read_text(encoding="utf-8")
    for name, value in (("DMA_BUFFER_PER_IRQ", 1), ("DMA_BUFFER_SIZE", 4 * DMA_BUFFER_WORDS)):
        text, n = re.subn(rf"(#define {name}\s+)\d+", rf"\g<1>{value}", text)
        if n != 1:
            raise RuntimeError(f"{config}: no single #define {name} to set")
    config.write_text(text, encoding="utf-8")
    return kernel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--card-verilog", required=True, help="railnet_card_top.v (export.py)")
    ap.add_argument(
        "--card-json", default=None, help="its railnet_card_top.json (default: next to it)"
    )
    ap.add_argument("--railnet-clk", type=float, default=75e6)
    ap.add_argument("--output-dir", default="hardware/fpga/build/railnet_acorn")
    ap.add_argument("--build", action="store_true", help="run Vivado (not available here)")
    ap.add_argument(
        "--no-cpu",
        action="store_true",
        help="no CPU and BIOS: nothing then initializes the DDR3 (the host would have to)",
    )
    ap.add_argument(
        "--compile-software",
        action="store_true",
        help="compile the BIOS (needs a RISC-V GCC; implied by --build)",
    )
    args = ap.parse_args()
    card_v = Path(args.card_verilog).resolve()
    params = json.loads(
        Path(args.card_json or card_v.with_suffix(".json")).read_text(encoding="utf-8")
    )
    soc = RailNetAcornSoC(
        str(card_v), params, railnet_clk_freq=args.railnet_clk, with_cpu=not args.no_cpu
    )
    compile_software = not args.no_cpu and (args.build or args.compile_software)
    builder = Builder(soc, output_dir=args.output_dir, compile_software=compile_software)
    builder.build(run=args.build)
    kernel = write_driver(soc, Path(args.output_dir) / "driver")
    check = check_elaboration(soc, Path(args.output_dir) / "gateware", card_v)
    check["driver"] = str(kernel)
    check["csr_csv"] = str(Path(args.output_dir) / "csr.csv")
    print(json.dumps(check, indent=2))
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
