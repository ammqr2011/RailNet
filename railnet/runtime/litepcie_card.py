"""The card's DmaTransport over the stock LitePCIe driver, for hardware/fpga/boards/railnet_acorn.py.

The LitePCIe kernel driver moves data in whole ``DMA_BUFFER_SIZE`` buffers around a ring
(write() takes whole buffers only; the DMA engine reads ahead of the card, so old buffers
come through too), while the card needs exact transfers. So every transfer is a frame
(``frame``): spacer buffers that absorb the engine's read-ahead, then, at a buffer
boundary, a header word (FRAME_MAGIC_IN | seq), a word count, the words, and zeros to the
end of the buffer. The board's FrameGate passes the frame whose seq the host armed, once;
its FramePad returns results the same way (``unframe``).

    transport = LitePCIeCardTransport.open("/dev/litepcie0", "/dev/litepcie1", "csr.csv")
    driver = RailNetPCIeDriver(bridge=CardDmaBridge(transport))   # widths from the card

Register access is LITEPCIE_IOCTL_REG (BAR0 offsets; the card's registers at
CARD_BAR0_OFFSET), DMA through the channel devices' read() / write().

NOT RUN ON A BOARD. Requirements the board setup must meet: the LitePCIe kernel module
built with ``DMA_BUFFER_PER_IRQ 1`` (software/kernel/config.h; with the default 32 the
driver learns of a completed buffer only every 32 buffers, and a one-buffer result frame
would wait for 31 more); DMA_BUFFER_SIZE equal to the gateware's (8192).
"""

from __future__ import annotations

import os
import select
import struct
import sys
import time
from typing import Any, Dict, Optional

FRAME_MAGIC_IN = 0x524E0000
FRAME_MAGIC_OUT = 0x524E8000
DMA_BUFFER_SIZE = 8192  # bytes: the driver's DMA_BUFFER_SIZE and FrameGate's buf_words * 4
SPACER_BUFFERS = 4  # >= the DMA engine's read-ahead, in buffers
CARD_BAR0_OFFSET = 0x10000  # hardware/fpga/boards/railnet_acorn.py
POLLIN = getattr(select, "POLLIN", 1)  # select has neither on Windows
POLLOUT = getattr(select, "POLLOUT", 4)

if sys.platform == "win32":

    def _win32_pipe_wait(fd: int, deadline: float) -> bool:
        """Wait until the pipe ``fd`` has bytes to read (True) or ``deadline`` (False). A
        handle that is not a pipe, or whose writer has gone, says True: read() decides."""
        import ctypes
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)
        avail = ctypes.c_ulong(0)
        peek = ctypes.windll.kernel32.PeekNamedPipe
        while True:
            if not peek(handle, None, 0, None, ctypes.byref(avail), None) or avail.value:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.002)


def frame(
    seq: int,
    payload: bytes,
    buffer_size: int = DMA_BUFFER_SIZE,
    spacers: int = SPACER_BUFFERS,
) -> bytes:
    """``payload`` (whole 32-bit words) as a frame the board's FrameGate passes once."""
    if len(payload) % 4:
        raise ValueError("a frame carries whole 32-bit words")
    body = struct.pack("<II", FRAME_MAGIC_IN | (seq & 0xFFFF), len(payload) // 4) + payload
    pad = -len(body) % buffer_size
    return bytes(spacers * buffer_size) + body + bytes(pad)


def unframe(data: bytes, seq: int, count: int, buffer_size: int = DMA_BUFFER_SIZE) -> bytes:
    """The ``count`` words of the result frame ``seq`` in whole buffers read from the card."""
    for start in range(0, len(data) - 7, buffer_size):
        magic, n = struct.unpack_from("<II", data, start)
        if magic == FRAME_MAGIC_OUT | (seq & 0xFFFF):
            if n != count:
                raise RuntimeError(f"result frame {seq} holds {n} words, expected {count}")
            body = data[start + 8 : start + 8 + 4 * count]
            if len(body) < 4 * count:
                raise RuntimeError(f"result frame {seq} is cut short")
            return body
    raise RuntimeError(f"no result frame {seq} in {len(data)} bytes")


def frame_buffers(nbytes: int, buffer_size: int = DMA_BUFFER_SIZE) -> int:
    """Whole buffers a result frame of ``nbytes`` of results takes."""
    return -(-(8 + nbytes) // buffer_size)


# linux/ioctl.h: _IOC(dir, type, nr, size)
def _ioc(direction: int, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord("S") << 8) | nr


_REG = struct.Struct("<IIB3x")  # struct litepcie_ioctl_reg {u32 addr; u32 val; u8 is_write}
_DMA_RW = struct.Struct("<B7xqq")  # litepcie_ioctl_dma_{reader,writer} {u8 enable; s64; s64}
IOCTL_REG = _ioc(3, 0, _REG.size)
IOCTL_DMA_WRITER = _ioc(3, 21, _DMA_RW.size)
IOCTL_DMA_READER = _ioc(3, 22, _DMA_RW.size)


class _LinuxOps:
    """The system calls a channel makes (hardware/fpga/board_sim.py serves the same ones
    from a model of the LitePCIe kernel driver)."""

    def open(self, path: str, flags: int = 0) -> int:
        return os.open(path, os.O_RDWR | flags)

    def close(self, fd: int) -> None:
        os.close(fd)

    def ioctl(self, fd: int, code: int, buf: bytearray) -> None:
        import fcntl

        fcntl.ioctl(fd, code, buf)

    def poll(self, fd: int, events: int, timeout_ms: int) -> int:
        poller = select.poll()
        poller.register(fd, events)
        return sum(ev for _fd, ev in poller.poll(timeout_ms))

    def read(self, fd: int, n: int) -> bytes:
        return os.read(fd, n)

    def write(self, fd: int, data) -> int:
        return os.write(fd, data)

    monotonic = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


class _LitePCIeChannel:
    """One DMA channel device of the LitePCIe driver (/dev/litepcieN)."""

    def __init__(self, path: str, ops: Any = None):
        self.ops = ops if ops is not None else _LinuxOps()
        self.fd = self.ops.open(path)

    def reg(self, addr: int, value: int = 0, write: bool = False) -> int:
        buf = bytearray(_REG.pack(addr, value & 0xFFFFFFFF, int(write)))
        self.ops.ioctl(self.fd, IOCTL_REG, buf)
        return _REG.unpack(bytes(buf))[1]

    def enable(self) -> None:
        for code in (IOCTL_DMA_READER, IOCTL_DMA_WRITER):
            self.ops.ioctl(self.fd, code, bytearray(_DMA_RW.pack(1, 0, 0)))

    def _wait(self, event: int, deadline: Optional[float], what: str) -> None:
        """Block until the device is ready for ``event`` (the driver implements poll()),
        or raise TimeoutError at ``deadline``: a card that stopped taking activations or
        sending results must not hang the host in read() or write()."""
        if deadline is None:
            return
        left = deadline - self.ops.monotonic()
        if left <= 0:
            raise TimeoutError(f"LitePCIe DMA {what} timed out")
        if sys.platform == "win32" and isinstance(self.ops, _LinuxOps):
            # Windows has no poll(); its channels are pipes (the tests, a simulated card):
            # a read waits for bytes in the pipe, a write goes ahead
            if event == POLLIN and not _win32_pipe_wait(self.fd, deadline):
                raise TimeoutError(f"LitePCIe DMA {what} timed out")
            return
        if not self.ops.poll(self.fd, event, int(left * 1000) + 1):
            raise TimeoutError(f"LitePCIe DMA {what} timed out")

    def write(self, data: bytes, timeout: Optional[float] = None) -> None:
        deadline = None if timeout is None else self.ops.monotonic() + timeout
        view = memoryview(data)
        while view:
            self._wait(POLLOUT, deadline, "write")
            n = self.ops.write(self.fd, view)
            view = view[n:]

    def counters(self) -> tuple:
        """The driver's (hw_count, sw_count) of this channel's DMA writer (card -> host):
        the DMA writer ioctl with the writer left enabled returns them."""
        buf = bytearray(_DMA_RW.pack(1, 0, 0))
        self.ops.ioctl(self.fd, IOCTL_DMA_WRITER, buf)
        _enable, hw, sw = _DMA_RW.unpack(bytes(buf))
        return hw, sw

    def _wait_readable(self, deadline: Optional[float]) -> None:
        """Block until the driver has a whole buffer to hand over, or raise TimeoutError at
        ``deadline``. Not poll(): the stock driver's says POLLIN only when more than two
        buffers wait (main.c: hw_count - sw_count > 2), so a one- or two-buffer result frame
        would never wake it (hardware/fpga/board_sim.py); the counters say it at once."""
        if deadline is None:
            return
        if sys.platform == "win32" and isinstance(self.ops, _LinuxOps):
            self._wait(POLLIN, deadline, "read")  # a pipe: wait for its bytes
            return
        pause = 2e-5
        while True:
            hw, sw = self.counters()
            if hw - sw > 0:
                return
            left = deadline - self.ops.monotonic()
            if left <= 0:
                raise TimeoutError("LitePCIe DMA read timed out")
            self.ops.sleep(min(pause, left))
            pause = min(2 * pause, 2e-4)

    def read(self, nbytes: int, timeout: Optional[float] = None) -> bytes:
        deadline = None if timeout is None else self.ops.monotonic() + timeout
        out = bytearray()
        while len(out) < nbytes:
            self._wait_readable(deadline)
            out += self.ops.read(self.fd, nbytes - len(out))
        return bytes(out)

    def close(self) -> None:
        self.ops.close(self.fd)


def read_csr_map(csr_csv: str) -> Dict[str, int]:
    """CSR register addresses (BAR0 offsets) from the LiteX build's csr.csv."""
    regs = {}
    with open(csr_csv, encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0] == "csr_register":
                regs[parts[1]] = int(parts[2], 0)
    return regs


def read_card_base(csr_csv: str) -> Optional[int]:
    """The card's registers' bus address (the ``railnet`` memory region in csr.csv): the
    address the driver's register ioctl takes for them -- CARD_BAR0_OFFSET above the CSR
    base, which is 0 on a SoC without a CPU and not on one with."""
    with open(csr_csv, encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[:2] == ["memory_region", "railnet"]:
                return int(parts[2], 0)
    return None


class LitePCIeCardTransport:
    """``DmaTransport`` (railnet/runtime/card_dma.py) for the Acorn board top: framed DMA on
    channel 0 (activations, results) and channel 1 (card-memory load)."""

    CSRS = (
        "railnet_act_gate_arm",
        "railnet_res_pad_arm",
        "railnet_res_pad_count",
        "railnet_load_gate_arm",
        "railnet_loader_base",
        "railnet_loader_words",
    )

    def __init__(
        self,
        dma0: Any,
        dma1: Any,
        csr: Dict[str, int],
        card_offset: int = CARD_BAR0_OFFSET,
        buffer_size: int = DMA_BUFFER_SIZE,
        stride: Optional[int] = None,
        load_timeout: Optional[float] = 60.0,
        spacers: int = SPACER_BUFFERS,
        max_frame_buffers: int = 64,
        arm_first: bool = False,
    ):
        missing = [k for k in self.CSRS if k not in csr]
        if missing:
            raise ValueError(f"csr map lacks {missing}: not the railnet_acorn board top?")
        self.dma0, self.dma1, self.csr = dma0, dma1, dict(csr)
        self.card_offset, self.buffer_size = card_offset, buffer_size
        self._seq = {"act": 0, "res": 0, "load": 0}
        self.stale_buffers = 0  # result buffers skipped: the tails of aborted frames
        self._stride = stride  # card-memory word stride in bytes; from the card if None
        self.load_timeout = load_timeout  # seconds a card-memory load may stall
        self.spacers = int(spacers)  # empty buffers ahead of each host -> card frame
        # a host -> card frame is written whole, then its gate armed (_send); a card-memory
        # load larger than this goes in several frames
        self.max_frame_buffers = int(max_frame_buffers)
        self.arm_first = bool(arm_first)  # the old order, which a slow host breaks

    @classmethod
    def open(
        cls, dma0_path: str, dma1_path: str, csr_csv: str, ops: Any = None, **kw
    ) -> "LitePCIeCardTransport":
        """``ops``: the system calls (a simulated driver's, hardware/fpga/board_sim.py)."""
        dma0, dma1 = _LitePCIeChannel(dma0_path, ops), _LitePCIeChannel(dma1_path, ops)
        dma0.enable()
        dma1.enable()
        base = read_card_base(csr_csv)
        if base is not None:
            kw.setdefault("card_offset", base)
        return cls(dma0, dma1, read_csr_map(csr_csv), **kw)

    def _next(self, key: str) -> int:
        self._seq[key] = (self._seq[key] + 1) & 0xFFFF
        return self._seq[key]

    def _csr(self, name: str, value: int) -> None:
        self.dma0.reg(self.csr[name], value, write=True)

    # DmaTransport ---------------------------------------------------------------------
    def mmio_write(self, offset: int, value: int) -> None:
        self.dma0.reg(self.card_offset + offset, value, write=True)

    def mmio_read(self, offset: int) -> int:
        return int(self.dma0.reg(self.card_offset + offset))

    def _send(self, dma: Any, gate: str, key: str, data: bytes, timeout) -> None:
        """One host -> card frame: written whole, then its gate armed. Unarmed, the gate holds
        the DMA engine at a buffer boundary, where it can have read ahead only its FIFO's
        worth -- fewer buffers than the spacers -- so none of the frame's buffers is read
        before it is written, however long the host takes between the write and the arm.
        Armed first, a host delayed between the two lets the engine run on through buffers
        not written yet (hardware/fpga/board_sim.py: the frame was lost)."""
        seq = self._next(key)
        data = frame(seq, data, self.buffer_size, self.spacers)
        if self.arm_first:
            self._csr(gate, seq)
            dma.write(data, timeout=timeout)
            return
        if len(data) > self.max_frame_buffers * self.buffer_size:
            # the driver takes at most half its ring ahead of the engine, and the engine
            # waits at the unarmed gate: a larger frame would never finish its write
            raise ValueError(
                f"a {len(data) // self.buffer_size}-buffer frame: at most "
                f"{self.max_frame_buffers} fit ahead of the gate"
            )
        dma.write(data, timeout=timeout)
        self._csr(gate, seq)

    def h2c(self, channel: int, data: bytes, timeout: Optional[float] = None) -> None:
        if channel != 0:
            raise ValueError("this board streams only activations on H2C channel 0")
        self._send(self.dma0, "railnet_act_gate_arm", "act", data, timeout)

    def c2h(self, channel: int, nbytes: int, timeout: Optional[float] = None) -> bytes:
        """The result frame's ``nbytes``. Buffers ahead of it -- the padded-out rest of a
        frame an abort cut short (FramePad) -- are skipped (``stale_buffers``)."""
        if channel != 0 or nbytes % 4:
            raise ValueError("results are whole 32-bit words on C2H channel 0")
        seq = self._next("res")
        self._csr("railnet_res_pad_count", nbytes // 4)
        self._csr("railnet_res_pad_arm", seq)
        now = getattr(getattr(self.dma0, "ops", None), "monotonic", time.monotonic)
        deadline = None if timeout is None else now() + timeout
        header = struct.pack("<I", FRAME_MAGIC_OUT | (seq & 0xFFFF))
        while True:
            left = None if deadline is None else max(0.0, deadline - now())
            first = self.dma0.read(self.buffer_size, timeout=left)
            if first[:4] == header:
                break
            self.stale_buffers += 1
        rest = (frame_buffers(nbytes, self.buffer_size) - 1) * self.buffer_size
        left = None if deadline is None else max(0.0, deadline - now())
        data = first + (self.dma0.read(rest, timeout=left) if rest else b"")
        return unframe(data, seq, nbytes // 4, self.buffer_size)

    def card_mem_write(self, byte_addr: int, data: bytes) -> None:
        """The words in card memory before this returns: the next load re-arms the gate,
        which would drop a frame still on its way (behind its spacers), and a dispatch could
        read card memory before it is written (hardware/fpga/board_sim.py saw both), so this
        waits until the loader has written them all (``railnet_loader_words``)."""
        stride = self._stride or self._card_stride()
        if byte_addr % stride or len(data) % stride:
            raise ValueError(f"card memory is written in whole {stride}-byte words")
        now = getattr(getattr(self.dma1, "ops", None), "monotonic", time.monotonic)
        sleep = getattr(getattr(self.dma1, "ops", None), "sleep", time.sleep)
        # frames of at most max_frame_buffers buffers (header and count included)
        room = (self.max_frame_buffers - self.spacers) * self.buffer_size - 8
        chunk = len(data) if self.arm_first else max(stride, room // stride * stride)
        for off in range(0, len(data), chunk):
            part = data[off : off + chunk]
            self._csr("railnet_loader_base", (byte_addr + off) // stride)
            self._send(self.dma1, "railnet_load_gate_arm", "load", part, self.load_timeout)
            words = len(part) // stride
            deadline = None if self.load_timeout is None else now() + self.load_timeout
            while self.dma0.reg(self.csr["railnet_loader_words"]) < words:
                if deadline is not None and now() > deadline:
                    raise TimeoutError(
                        f"card memory load: the loader stopped short of {words} words"
                    )
                sleep(5e-5)

    def _card_stride(self) -> int:
        from railnet.runtime.card_caps import decode_caps
        from railnet.runtime.card_dma import stride_bytes

        caps = decode_caps(self.mmio_read)
        if caps is None:
            raise RuntimeError("the card reports no capability registers: pass stride=")
        self._stride = stride_bytes(int(caps["word_w"]))
        return self._stride


__all__ = [
    "CARD_BAR0_OFFSET",
    "DMA_BUFFER_SIZE",
    "FRAME_MAGIC_IN",
    "FRAME_MAGIC_OUT",
    "LitePCIeCardTransport",
    "frame",
    "frame_buffers",
    "read_card_base",
    "read_csr_map",
    "unframe",
]
