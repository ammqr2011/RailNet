"""The framed LitePCIe transport of the Acorn board top (railnet/runtime/litepcie_card.py).

Frames and ioctl codes against the driver's layout, the transport's protocol against a
fake board, and -- with the card RTL behind a model of the board's frame gate and pad -- a
whole layer through the transport, exact. The gateware gate and pad run on these same
frames in tests/hardware/test_railnet_acorn.py.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from railnet.runtime.litepcie_card import (
    FRAME_MAGIC_IN,
    FRAME_MAGIC_OUT,
    IOCTL_DMA_READER,
    IOCTL_DMA_WRITER,
    IOCTL_REG,
    LitePCIeCardTransport,
    frame,
    frame_buffers,
    unframe,
)

BUF = 64  # small buffers keep the tests fast; the board uses 8192


def test_the_ioctl_codes_are_the_drivers():
    # litepcie/software/kernel/litepcie.h compiled with gcc on x86-64: LITEPCIE_IOCTL_REG,
    # _DMA_WRITER, _DMA_READER
    assert (IOCTL_REG, IOCTL_DMA_WRITER, IOCTL_DMA_READER) == (0xC00C5300, 0xC0185315, 0xC0185316)


def test_a_frame_starts_at_a_buffer_boundary_after_the_spacers():
    payload = struct.pack("<20I", *range(20))  # 80 bytes: the frame spans two buffers
    f = frame(7, payload, buffer_size=BUF, spacers=2)
    assert len(f) % BUF == 0 and f[: 2 * BUF] == bytes(2 * BUF)
    assert struct.unpack_from("<II", f, 2 * BUF) == (FRAME_MAGIC_IN | 7, 20)
    assert f[2 * BUF + 8 : 2 * BUF + 88] == payload
    assert len(f) == 4 * BUF  # spacers + header, count, 80 bytes -> 2 buffers


def test_unframe_finds_the_result_frame_and_checks_it():
    results = struct.pack("<5I", 1, 2, 3, 4, 5)
    stale = struct.pack("<II", FRAME_MAGIC_OUT | 2, 5) + bytes(BUF - 8)
    body = struct.pack("<II", FRAME_MAGIC_OUT | 3, 5) + results
    data = stale + body + bytes(-len(body) % BUF)
    assert unframe(data, 3, 5, BUF) == results
    with pytest.raises(RuntimeError, match="holds 5 words, expected 4"):
        unframe(data, 3, 4, BUF)
    with pytest.raises(RuntimeError, match="no result frame 9"):
        unframe(data, 9, 5, BUF)
    assert frame_buffers(20, BUF) == 1 and frame_buffers(57, BUF) == 2


class _Board:
    """The Acorn board top, modelled: CSRs, FrameGate on DMA0-in and DMA1, FramePad on
    DMA0-out, and a card behind them (the RTL through RtlDmaTransport, or a recorder)."""

    def __init__(self, card, stride):
        self.card, self.stride = card, stride
        self.csr = {
            "railnet_act_gate_arm": 0x1000,
            "railnet_res_pad_arm": 0x1004,
            "railnet_res_pad_count": 0x1008,
            "railnet_load_gate_arm": 0x100C,
            "railnet_loader_base": 0x1010,
            "railnet_loader_words": 0x1014,
        }
        self.regs = {}
        self.log = []
        self.out = b""  # result bytes the board has sent and the host not yet read

    def channel(self, index):
        board = self

        class _Chan:
            def reg(self, addr, value=0, write=False):
                if addr >= 0x10000:  # the card's registers
                    if write:
                        board.card.mmio_write(addr - 0x10000, value)
                        return value
                    return board.card.mmio_read(addr - 0x10000)
                if write:
                    board.regs[addr] = value
                    board.log.append(("csr", addr, value))
                    if addr == board.csr["railnet_loader_base"]:  # the loader's count restarts
                        board.regs[board.csr["railnet_loader_words"]] = 0
                return board.regs.get(addr, 0)

            def write(self, data, timeout=None):
                gate = "railnet_act_gate_arm" if index == 0 else "railnet_load_gate_arm"
                payload = board._gate(data, board.regs.get(board.csr[gate]))
                board.log.append(("dma", index, len(payload)))
                if index == 0:
                    board.card.h2c(0, payload)
                else:
                    base = board.regs[board.csr["railnet_loader_base"]]
                    board.card.card_mem_write(base * board.stride, payload)
                    board.regs[board.csr["railnet_loader_words"]] = len(payload) // board.stride

            def read(self, nbytes, timeout=None):
                if not board.out:  # FramePad: the armed frame, in whole buffers
                    count = board.regs[board.csr["railnet_res_pad_count"]]
                    seq = board.regs[board.csr["railnet_res_pad_arm"]]
                    body = struct.pack("<II", FRAME_MAGIC_OUT | seq, count)
                    body += board.card.c2h(0, 4 * count)
                    board.out = body + bytes(-len(body) % BUF)
                assert nbytes % BUF == 0 and len(board.out) >= nbytes  # whole buffers
                data, board.out = board.out[:nbytes], board.out[nbytes:]
                return data

        return _Chan()

    @staticmethod
    def _gate(data, armed):
        """FrameGate: the words of the frame whose seq is armed, found at a buffer start."""
        for start in range(0, len(data), BUF):
            magic, n = struct.unpack_from("<II", data, start)
            if armed is not None and magic == FRAME_MAGIC_IN | armed:
                return data[start + 8 : start + 8 + 4 * n]
        raise AssertionError("the armed frame is not in the transfer")


def _transport(card, stride):
    board = _Board(card, stride)
    t = LitePCIeCardTransport(
        board.channel(0), board.channel(1), board.csr, buffer_size=BUF, stride=stride
    )
    return board, t


def test_the_transport_arms_before_it_writes_and_reads():
    class _Recorder:
        def __init__(self):
            self.h2c_data, self.mem = [], []

        def mmio_write(self, off, v):
            pass

        def mmio_read(self, off):
            return 0

        def h2c(self, ch, data, timeout=None):
            self.h2c_data.append(data)

        def c2h(self, ch, nbytes, timeout=None):
            return bytes(range(nbytes))

        def card_mem_write(self, addr, data):
            self.mem.append((addr, data))

    card = _Recorder()
    board, t = _transport(card, 8)
    t.h2c(0, struct.pack("<3I", 1, 2, 3))
    t.h2c(0, struct.pack("<3I", 4, 5, 6))
    assert card.h2c_data == [struct.pack("<3I", 1, 2, 3), struct.pack("<3I", 4, 5, 6)]
    assert t.c2h(0, 12) == bytes(range(12))
    t.card_mem_write(16, bytes(24))
    assert card.mem == [(16, bytes(24))]
    csr = [e for e in board.log if e[0] == "csr"]
    # each activation frame: its seq armed first; results: the count, then the seq; the
    # load: the base (in card words), then the seq
    assert csr == [
        ("csr", 0x1000, 1),
        ("csr", 0x1000, 2),
        ("csr", 0x1008, 3),
        ("csr", 0x1004, 1),
        ("csr", 0x1010, 2),
        ("csr", 0x100C, 1),
    ]
    with pytest.raises(ValueError, match="whole 8-byte words"):
        t.card_mem_write(4, bytes(8))


def test_a_layer_through_the_framed_transport_is_exact():
    """The exact card RTL behind the modelled board top, the driver told nothing: it reads
    the card's widths and configuration through the transport's register path."""
    pytest.importorskip("amaranth")
    from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge
    from railnet.runtime.card_dma import CardDmaBridge, stride_bytes
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rtl = RtlSimBridge(
        card_top=True,
        num_tiles=4,
        rails=16,
        datapath="bf16w",
        lanes=3,
        codebook_depth=64,
        codebook_banks=1,
        codebook_share=2,
        rail_share=True,
        route_code_short=3,
        resident_words=2048,
        x_depth=128,
        route_w=8,
        weight_port="external",
        prog_port="external",
    )
    try:
        _board, t = _transport(RtlDmaTransport(rtl), stride_bytes(rtl.hw_caps["word_w"]))
        t._stride = None  # the transport reads it from the card's capability registers
        drv = RailNetPCIeDriver(bridge=CardDmaBridge(t))
        assert t._card_stride() == stride_bytes(rtl.hw_caps["word_w"])
        rng = np.random.default_rng(81)
        ct = bf16_tensor(rng, 10, 96, rails=16, routes=40, max_terms=3)
        ct.route_ids = np.minimum(rng.geometric(0.12, ct.route_ids.shape) - 1, 39)
        drv.load_resident(ct)
        for _ in range(2):
            x = rng.standard_normal(96) * 2.0 ** rng.integers(-6, 3, 96)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x, lanes=3))
    finally:
        rtl.close()


def test_the_transport_skips_the_padded_tail_of_an_aborted_frame():
    """After an abort, the board's FramePad pads the cut-off result frame out to its
    buffer's end before the next frame: the transport reads past that buffer."""

    class _Card:
        def mmio_write(self, off, v):
            pass

        def mmio_read(self, off):
            return 0

        def c2h(self, ch, nbytes, timeout=None):
            return struct.pack("<3I", 7, 8, 9)

    board, t = _transport(_Card(), 8)
    stale = struct.pack("<II", FRAME_MAGIC_OUT | 1, 22) + struct.pack("<5I", *range(5))
    board.out = stale + bytes(-len(stale) % BUF)  # frame 1, cut short and padded
    t._seq["res"] = 1
    assert t.c2h(0, 12) == struct.pack("<3I", 7, 8, 9)
    assert t.stale_buffers == 1


def test_a_dma_read_that_gets_nothing_times_out():
    """A card that sends nothing cannot hang the host: the read waits on the driver's
    counters (not poll(), which the stock driver raises only past two waiting buffers) up
    to its timeout. On Windows the channels are pipes (a simulated card)."""
    import os
    import sys
    import time

    from railnet.runtime.litepcie_card import _DMA_RW, _LinuxOps, _LitePCIeChannel

    if sys.platform == "win32":
        r, w = os.pipe()
        chan = _LitePCIeChannel.__new__(_LitePCIeChannel)
        chan.fd, chan.ops = r, _LinuxOps()
        try:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError, match="read timed out"):
                chan.read(64, timeout=0.2)
            assert 0.15 < time.monotonic() - t0 < 2.0
            os.write(w, bytes(range(64)))
            assert chan.read(64, timeout=1.0) == bytes(range(64))
        finally:
            os.close(r)
            os.close(w)
        return

    class _Driver(_LinuxOps):
        """The stock driver's writer ring: hw_count from its interrupts, sw_count read()."""

        def __init__(self):
            self.hw = self.sw = 0
            self.polls = 0

        def open(self, path, flags=0):
            return 3

        def ioctl(self, fd, code, buf):
            assert code == IOCTL_DMA_WRITER and buf[0] == 1  # left enabled: the counters
            buf[:] = _DMA_RW.pack(1, self.hw, self.sw)

        def poll(self, fd, events, timeout_ms):
            self.polls += 1
            return 0

        def read(self, fd, n):
            assert self.hw - self.sw > 0, "read() would block in the driver"
            self.sw += 1
            return bytes(range(64))

    drv = _Driver()
    chan = _LitePCIeChannel("/dev/litepcie0", ops=drv)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="read timed out"):
        chan.read(64, timeout=0.2)
    assert 0.15 < time.monotonic() - t0 < 2.0
    drv.hw = 1  # one buffer written: the driver hands it over (poll() would still say no)
    assert chan.read(64, timeout=1.0) == bytes(range(64)) and drv.polls == 0
