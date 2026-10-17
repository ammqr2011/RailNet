"""The card's host interface at the byte level: what a PCIe DMA engine carries.

``RailNetCardTop`` (hardware/rtl/card.py, wrapped by hardware/fpga/railnet_card_wrapper.v)
has one register window, three DMA streams and a card memory. This module fixes the bytes on
each of them, so a board's DMA engine and the driver agree without either reading the other's
code (docs/CARD_INTERFACE.md):

* **BAR0** -- AXI4-Lite, 32-bit registers (hardware/rtl/axi.py, hardware/rtl/resident.py).
* **H2C channel 0, activations** -- one 32-bit little-endian word per activation. INT8 card:
  the int16 value sign-extended; BF16-weight card: the 32-bit block-fixed value.
* **H2C channel 1, model load** -- only for a card with an on-chip program memory
  (``prog_port="onchip"``): one ``LOAD_W``-bit word per ``load_bytes`` bytes, little endian.
* **C2H channel 0, results** -- one 32-bit little-endian word per output: the int32
  accumulator (INT8) or the float32 bits (BF16-weight).
* **Card memory** -- weights, and with ``prog_port="external"`` every layer's rails and
  codebook, written by host DMA into card DRAM at model load. Card-memory word ``a`` (``WORD_W``
  bits, the unit ``w_req_addr`` counts in) is at byte ``a * word_bytes``, little endian.

Word strides are the next power of two bytes, at least four: 27 or 32 bits -> 4 bytes, 36-64
bits -> 8. ``CardDmaBridge`` is the driver-side bridge built on these formats over any
``DmaTransport`` -- four methods a board bring-up implements for its DMA engine (LitePCIe,
XDMA). ``hardware/rtl/cosim.py:RtlDmaTransport`` implements them against the RTL simulation,
decoding the bytes with the card's own widths, which is how the formats are tested.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol

import numpy as np

from railnet.runtime.card_caps import decode_caps
from railnet.runtime.route_code import word_ints

REG_LOAD_ADDR = 0x44  # hardware/rtl/resident.py
REG_LOAD_TARGET = 0x4C
ACT_BYTES = 4  # one activation per 32-bit beat
RESULT_BYTES = 4


def stride_bytes(bits: int) -> int:
    """Bytes per word of ``bits`` bits in a DMA buffer or card memory: a power of two, >= 4."""
    n = max(4, -(-int(bits) // 8))
    return 1 << (n - 1).bit_length()


def pack_activations(x) -> bytes:
    """Activations as 32-bit little-endian two's complement words, one per beat."""
    v = np.asarray(x, dtype=np.int64)
    if v.size and (v.min() < -(1 << 31) or v.max() >= 1 << 31):
        raise ValueError("an activation does not fit a 32-bit beat")
    return (v & 0xFFFFFFFF).astype("<u4").tobytes()


def unpack_activations(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i4").astype(np.int64)


def pack_words(words, bits: int) -> bytes:
    """``bits``-bit words, little endian, each padded to ``stride_bytes(bits)``."""
    n = stride_bytes(bits)
    out = bytearray()
    for w in words:
        w = int(w)
        if w < 0 or w >> bits:
            raise ValueError(f"word {w:#x} does not fit {bits} bits")
        out += w.to_bytes(n, "little")
    return bytes(out)


def unpack_words(data: bytes, bits: int) -> list:
    n = stride_bytes(bits)
    if len(data) % n:
        raise ValueError(f"{len(data)} bytes is not a whole number of {n}-byte words")
    mask = (1 << bits) - 1
    return [int.from_bytes(data[i : i + n], "little") & mask for i in range(0, len(data), n)]


def pack_results(words) -> bytes:
    return (np.asarray(words, dtype=np.int64) & 0xFFFFFFFF).astype("<u4").tobytes()


def unpack_results(data: bytes) -> np.ndarray:
    """Result words as int32 (INT8 accumulators; a BF16-weight card's float32 bits read the same)."""
    if len(data) % RESULT_BYTES:
        raise ValueError(f"{len(data)} bytes is not a whole number of results")
    return np.frombuffer(data, dtype="<i4").astype(np.int64)


def _timeout(timeout: Optional[float]) -> Dict[str, float]:
    """The transport's own default unless the caller set a limit."""
    return {} if timeout is None else {"timeout": float(timeout)}


class DmaTransport(Protocol):
    """What a board's PCIe endpoint + DMA engine gives the driver."""

    def mmio_write(self, offset: int, value: int) -> None: ...
    def mmio_read(self, offset: int) -> int: ...
    def h2c(self, channel: int, data: bytes, timeout: Optional[float] = None) -> None: ...
    def c2h(self, channel: int, nbytes: int, timeout: Optional[float] = None) -> bytes: ...
    def card_mem_write(self, byte_addr: int, data: bytes) -> None: ...


class CardDmaBridge:
    """The bridge ``RailNetPCIeDriver(bridge=...)`` drives, over a ``DmaTransport``.

    ``hw_caps`` must give ``word_w`` and ``load_w`` besides the driver's usual limits. Left
    out, they are read from the card's capability registers (railnet/runtime/card_caps.py);
    a card without them needs railnet_card_top.json from the Verilog export.
    """

    def __init__(self, transport: DmaTransport, hw_caps: Optional[Dict[str, Any]] = None):
        if hw_caps is None:
            hw_caps = decode_caps(transport.mmio_read)
            if hw_caps is None:
                raise ValueError(
                    "the card has no capability registers: pass hw_caps "
                    "(railnet_card_top.json from the Verilog export)"
                )
        for key in ("word_w", "load_w"):
            if key not in hw_caps:
                raise ValueError(f"hw_caps needs {key!r}: the card's widths fix the byte formats")
        self.transport = transport
        self.hw_caps = dict(hw_caps)
        # a simulated card runs far slower than the hardware: its transport says how long
        # (wall clock) the driver may wait for the card, including for an abort to finish
        patience = getattr(transport, "default_timeout", None)
        if patience is not None:
            self.default_timeout = float(patience)
        self.is_connected = True
        self.link_up = True
        self._load_addr = 0
        self._load_target = 0
        self.bytes_h2c = self.bytes_c2h = self.bytes_card_mem = 0

    def write_csr(self, offset: int, value: int) -> None:
        if offset == REG_LOAD_ADDR:
            self._load_addr = int(value)
        elif offset == REG_LOAD_TARGET:
            self._load_target = int(value) & 1
        self.transport.mmio_write(offset, int(value) & 0xFFFFFFFF)

    def read_csr(self, offset: int) -> int:
        return int(self.transport.mmio_read(offset))

    def stream_activations(self, x, timeout: Optional[float] = None) -> None:
        data = pack_activations(x)
        self.bytes_h2c += len(data)
        self.transport.h2c(0, data, **_timeout(timeout))

    def load_words(self, words, timeout: Optional[float] = None) -> None:
        """Model load at REG_LOAD_ADDR: into card DRAM by host DMA (weights, and programs on a
        card that reads them from DRAM), or on H2C channel 1 into the on-chip program memory."""
        words = word_ints(words)
        if self.hw_caps.get("weight_port") == "external" and self._load_target == 0:
            data = pack_words(words, self.hw_caps["word_w"])
            self.transport.card_mem_write(
                self._load_addr * stride_bytes(self.hw_caps["word_w"]), data
            )
            self.bytes_card_mem += len(data)
            self._load_addr += len(words)
        else:
            data = pack_words(words, self.hw_caps["load_w"])
            self.bytes_h2c += len(data)
            self.transport.h2c(1, data)

    def read_results(
        self, num_outputs: int, scale: float = 1.0, timeout: Optional[float] = None
    ) -> np.ndarray:
        data = self.transport.c2h(0, RESULT_BYTES * int(num_outputs), **_timeout(timeout))
        self.bytes_c2h += len(data)
        return unpack_results(data).astype(np.float64) * scale

    def drain_results(self) -> int:
        """Drop the result words the card sent and nobody read (after an abort), where the
        transport can (``c2h_drain``); returns how many (0 where it cannot)."""
        drain = getattr(self.transport, "c2h_drain", None)
        return int(drain(0)) if drain is not None else 0

    def get_link_status(self) -> Dict[str, Any]:
        return {
            "link_up": True,
            "backend": "card-dma",
            "bytes_h2c": self.bytes_h2c,
            "bytes_c2h": self.bytes_c2h,
            "bytes_card_mem": self.bytes_card_mem,
        }

    def close(self) -> None:
        close = getattr(self.transport, "close", None)
        if close is not None:
            close()


__all__ = [
    "ACT_BYTES",
    "RESULT_BYTES",
    "CardDmaBridge",
    "DmaTransport",
    "pack_activations",
    "pack_results",
    "pack_words",
    "stride_bytes",
    "unpack_activations",
    "unpack_results",
    "unpack_words",
]
