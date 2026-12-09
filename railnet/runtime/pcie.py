"""PCIe / FPGA Hardware Runtime Driver for RailNet Accelerator.

Provides:
- RailNetPCIeDriver: High-performance user-space driver interfacing with
  Xilinx XDMA / QDMA PCIe endpoints over Linux character devices (/dev/xdma*)
  or LitePCIe open-source endpoints (/dev/litepcie*) or a software loopback
  simulation bridge on systems without physical hardware.
- MockPCIeBridge: Cycle-accurate behavioral PCIe bridge implementing the
  hardware CSR and AXI4-Stream DMA contracts of RailNetTop (GATE 2 SIM).
- LitePCIeBridge: PCIe bridge with DMA chunking, link-training probe,
  retry/backoff and mmap BAR0 handling; also a card DmaTransport (see below).
- FtdiUsbBridge: Synchronous USB-to-FIFO bridge with pyserial/pyftdi autodetect
  and packet framing; falls back to mock regs when no FTDI device present.

Two host contracts:
- **The card** (RailNetCardTop, hardware/fpga/railnet_card_wrapper.v): the
  integration target. Its bytes are fixed in railnet/runtime/card_dma.py
  (docs/CARD_INTERFACE.md); drive it with CardDmaBridge over a DmaTransport --
  RtlDmaTransport (the RTL simulation), or LitePCIeBridge for CSR, activations
  and results (no model load: that path depends on the board).
- **Legacy route-table wrapper** (hardware/fpga/railnet_pcie_wrapper.v around
  railnet_dual_clk_top, 16-bit activations, no card memory): what
  LitePCIeBridge.stream_activations (int16), the XDMA path of RailNetPCIeDriver
  and MockPCIeBridge were written for. Kept for the tests that exercise the
  retry, chunking and timeout logic; not for a card.

No board has run either. The device-node layouts assumed here (/dev/litepcie*,
/dev/xdma*) have not been checked against those kernel drivers.
"""

from __future__ import annotations

import os
from pathlib import Path
import struct
import threading
import time
import queue
from types import SimpleNamespace
from typing import Any, Optional, Dict

import numpy as np

from railnet.runtime.card_caps import LEGACY_ACC_W, check_caps, decode_caps
from railnet.runtime.defer_plan import plan_bubbles
from railnet.runtime.route_code import encode_groups_words, encode_stream_words, pack_beats_words

# AXI-Lite Register Offsets (hardware/rtl/axi.py:16)
REG_CTRL = 0x00
REG_STATUS = 0x04
REG_IN_FEATURES = 0x08
REG_OUT_FEATURES = 0x0C
REG_TILE_MASK = 0x10
REG_CYCLE_COUNT = 0x14
REG_PROG_ADDR = 0x18
REG_PROG_DATA = 0x1C
REG_PROG_CTRL = 0x20
REG_PROG_DATA_INC = 0x24  # program at the current address, then advance it
PROG_BROADCAST_BIT = 11  # REG_PROG_ADDR: write every tile at once
# BF16-weight grids (RailNetTop(datapath="bf16w"), hardware/rtl/axi.py): bits
# [32:40) of the next codebook entry, and the layer's smallest rail exponent.
REG_PROG_DATA_HI = 0x28
REG_RAIL_EXP_BASE = 0x2C
BF16W_SHIFT_MAX = 47  # rail exponent range of the exact Stage B (bf16w_tile.SHIFT_MAX)

# Hardware parameters the driver cannot read back: REG_STATUS reports only the
# tile count. These are RailNetTop's defaults (hardware/rtl/top.py); a bridge may
# publish its own (RtlSimBridge.hw_caps) and RailNetPCIeDriver(hw_caps=...) wins.
DEFAULT_HW_CAPS = {
    "rails": 32,
    "codebook_depth": 64,
    "route_depth": 512,
    "max_terms": 3,
    # REG_PROG_DATA_INC + broadcast (hardware/rtl/axi.py). Off by default so
    # the behavioural mock bridges keep their per-entry register model.
    "prog_block": False,
}

# Resident-weight engine registers (hardware/rtl/resident.py ResidentWeightTop).
REG_WEIGHT_BASE = 0x40
REG_LOAD_ADDR = 0x44
REG_X_MODE = 0x48
REG_LOAD_TARGET = 0x4C
REG_PLAYER_BASE = 0x50
REG_PLAYER_GO = 0x54  # n_rails [0:10] | n_codebook [10:24] | rail exponent base [24:32]
PLAYER_RAILS_W, PLAYER_CODEBOOK_W = 10, 14
REG_SEQ_SHAPE = 0x58
REG_SEQ_GO = 0x5C
REG_CODE_LEN = 0x80  # coded stream of decoder group g >= 1: its length, at + 4 (g - 1)
X_MODE_RECORD, X_MODE_REPLAY = 1, 2
# what a card with the abort capability is doing (hardware/rtl/resident.py)
REG_CARD_STATE = 0xA0
REG_CARD_PROGRESS = 0xA4
# a card with a top-k unit (caps "topk"): the next layer returns its k largest results
REG_TOPK = 0xAC
# REG_CTRL bits of a card that loads codebooks under the layer before (caps prog_overlap)
CTRL_AUTO_SWAP = 1 << 5  # the core programs the codebook bank its tiles do not read
CTRL_SWAP = 1 << 6  # the banks swap: the tiles read the one just loaded
TOPK_ID_W = 20
CARD_STATE_BITS = (
    "layer_running",
    "group_pass_running",
    "programming",
    "aborting",
    "fetch_armed",
    "replaying",
    "core_takes_start",
    "weight_word_ready",
)
_ABORTING = 1 << CARD_STATE_BITS.index("aborting")


class CardTimeoutError(TimeoutError):
    """A dispatch the card did not finish. The driver has aborted it (the card is idle,
    its model still loaded); ``state`` is what the card was doing when it was aborted."""

    def __init__(self, message: str, state: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.state = dict(state or {})


# DMA hardening constants
DEFAULT_DMA_CHUNK_BYTES = 4096
DEFAULT_CSR_RETRIES = 3
DEFAULT_DMA_TIMEOUT_S = 1.0
LINK_PROBE_RETRIES = 3


class MockPCIeBridge:
    """Software simulation bridge matching RailNetTop hardware semantics.

    Emulates AXI4-Lite CSR registers, ping-pong double buffering, and AXI4-Stream
    DMA transfers in memory, allowing full model testing and development on any OS
    without physical PCIe hardware. Cycle-accurate for GATE 1/2 simulation.
    """

    def __init__(self, num_tiles: int = 4):
        self.num_tiles = num_tiles
        self.active_bank = 0
        self.bank_ready = 0
        self.auto_swap_en = 0
        self.regs = {
            REG_CTRL: 0,
            REG_STATUS: (num_tiles << 8),  # idle, num_tiles in [15:8]
            REG_IN_FEATURES: 128,
            REG_OUT_FEATURES: num_tiles,
            REG_TILE_MASK: (1 << num_tiles) - 1,
            REG_CYCLE_COUNT: 0,
            REG_PROG_ADDR: 0,
            REG_PROG_DATA: 0,
            REG_PROG_CTRL: 0,
        }
        self.programmed_weights = {0: None, 1: None, "compiled": None}
        self.bram_routes: dict[int, dict[tuple[int, int], int]] = {0: {}, 1: {}}
        self.bram_rails: dict[int, dict[tuple[int, int], int]] = {0: {}, 1: {}}
        self.bram_cb: dict[int, dict[tuple[int, int], int]] = {0: {}, 1: {}}
        self.dma_stats = {"bytes_h2c": 0, "bytes_c2h": 0, "transfers": 0, "errors": 0}
        self._last_activations: Optional[np.ndarray] = None

    def write_csr(self, offset: int, value: int) -> None:
        self.regs[offset] = int(value) & 0xFFFFFFFF
        if offset == REG_CTRL:
            if value & 2:
                # Soft reset command
                self.active_bank = 0
                self.bank_ready = 0
                self.auto_swap_en = 0
                self.regs[REG_STATUS] = self.num_tiles << 8
            else:
                if value & 1:
                    # CTRL[start] asserted
                    self.regs[REG_STATUS] |= 0x1  # busy = 1
                    self.regs[REG_STATUS] &= ~0x2  # done = 0
                if value & 16:
                    # CTRL[arm_next_bank] asserted
                    self.bank_ready = 1
                self.auto_swap_en = bool(value & 32)
                if value & 64:
                    # Manual swap
                    self.active_bank = 1 - self.active_bank
                # Update status bits [3:2]
                self.regs[REG_STATUS] &= ~(0x3 << 2)
                self.regs[REG_STATUS] |= (self.active_bank << 2) | (self.bank_ready << 3)
        elif offset == REG_PROG_CTRL and (value & 1):
            # Execute in-band write strobe into mock BRAMs
            p_addr = self.regs.get(REG_PROG_ADDR, 0)
            p_data = self.regs.get(REG_PROG_DATA, 0)
            tile_idx = p_addr & 0xFF
            mem_type = (p_addr >> 8) & 0x3
            addr = (p_addr >> 16) & 0xFFFF
            target_bank = (1 - self.active_bank) if self.auto_swap_en else self.active_bank
            if mem_type == 0:
                self.bram_routes[target_bank][(tile_idx, addr)] = p_data & 0xFFFF
            elif mem_type == 1:
                self.bram_cb[target_bank][(tile_idx, addr)] = p_data & 0x7FFFFFF
            elif mem_type == 2:
                self.bram_rails[target_bank][(tile_idx, addr)] = p_data & 0xFF

    def read_csr(self, offset: int) -> int:
        return self.regs.get(offset, 0)

    def get_link_status(self) -> Dict[str, Any]:
        """Mock link status for API parity with hardware bridges."""
        return {
            "backend": "mock",
            "is_connected": True,
            "is_dma_capable": False,
            "link_up": True,
            "num_tiles": self.num_tiles,
            "status_reg": self.regs.get(REG_STATUS, 0),
            "active_bank": self.active_bank,
            "bank_ready": self.bank_ready,
        }

    def dma_self_test(self, pattern: int = 0xA5) -> bool:
        """Mock DMA loopback self-test always passes."""
        return True

    def program_tensor(self, compiled: Any, bank: Optional[int] = None) -> None:
        """Cache weight routes and rails for the target layer."""
        if bank is None:
            bank = (1 - self.active_bank) if self.auto_swap_en else self.active_bank
        self.programmed_weights[bank] = compiled
        self.programmed_weights["compiled"] = compiled

    def stream_activations(self, x_vector: np.ndarray) -> None:
        """Buffer activation vector into the mock DMA channel."""
        self._last_activations = np.asarray(x_vector)
        self.regs[REG_IN_FEATURES] = len(self._last_activations)
        self.dma_stats["bytes_h2c"] += self._last_activations.nbytes
        self.dma_stats["transfers"] += 1

    def read_results(self, num_outputs: int, scale: float = 1.0) -> np.ndarray:
        """Gather computation results from the mock DMA channel."""
        if self._last_activations is None:
            return np.zeros(num_outputs, dtype=np.float64)
        self.regs[REG_OUT_FEATURES] = num_outputs
        out = self.dma_transfer(self._last_activations)
        self.dma_stats["bytes_c2h"] += out.nbytes
        return np.asarray(out[:num_outputs], dtype=np.float64) * scale

    def dma_transfer(self, x_vector: np.ndarray) -> np.ndarray:
        """Simulate AXI-Stream in -> RailNet compute -> AXI-Stream out."""
        in_feat = self.regs[REG_IN_FEATURES]
        out_feat = self.regs[REG_OUT_FEATURES]
        # tile_mask is read but intentionally unused in mock compute (kept for parity)
        _tile_mask = self.regs[REG_TILE_MASK]

        compiled = self.programmed_weights.get(self.active_bank)
        if compiled is None:
            compiled = self.programmed_weights.get("compiled")

        if compiled is not None and hasattr(compiled, "out_features"):
            out_feat = int(compiled.out_features)
            self.regs[REG_OUT_FEATURES] = out_feat
        if compiled is not None and hasattr(compiled, "in_features"):
            in_feat = int(compiled.in_features)
            self.regs[REG_IN_FEATURES] = in_feat

        if compiled is None:
            # Fallback direct dot product if no routes loaded
            results = np.zeros(out_feat, dtype=np.int32)
        else:
            from railnet.runtime.linear import rail_linear_fast

            # Execute linear projection
            raw_out = rail_linear_fast(x_vector, compiled)
            results = raw_out[:out_feat]

        # Emulate cycle counter increment (hardware timer)
        simulated_cycles = 16 + in_feat + 32 + out_feat
        self.regs[REG_CYCLE_COUNT] += simulated_cycles

        # Update status: done = 1, busy = 0
        self.regs[REG_STATUS] &= ~0x1
        self.regs[REG_STATUS] |= 0x2

        # Autonomous bank swap if armed
        if self.auto_swap_en and self.bank_ready:
            self.active_bank = 1 - self.active_bank
            self.bank_ready = 0
            self.regs[REG_STATUS] &= ~(0x3 << 2)
            self.regs[REG_STATUS] |= (self.active_bank << 2) | (self.bank_ready << 3)

        return results


class LitePCIeBridge:
    """Hardened hardware bridge for open-source LitePCIe Linux kernel driver.

    Two interfaces over the same device nodes:

    * **Card contract** (``RailNetCardTop``, docs/CARD_INTERFACE.md): the
      ``DmaTransport`` methods -- ``mmio_write``, ``mmio_read``, ``h2c(0, ...)``,
      ``c2h(0, ...)`` -- carry raw bytes, and ``railnet.runtime.card_dma.CardDmaBridge``
      formats them (``CardDmaBridge(LitePCIeBridge(...), hw_caps)``). A second H2C
      channel and writes into card memory, which model load needs, have no device node
      here: ``h2c(1, ...)`` and ``card_mem_write`` raise ``NotImplementedError`` until a
      board's DMA engine is chosen.
    * **Legacy route-table contract** (``railnet_pcie_wrapper.v`` around
      ``RailNetDualClockTop``, 16-bit activations): ``stream_activations`` sends int16
      activations, two per 32-bit beat on the card -- wrong for ``RailNetCardTop`` --
      and ``read_results`` reads int32 results. No model load.

    The device-node layout below (``/dev/litepcie0`` BAR0 mmap, separate DMA
    writer/reader nodes read and written as byte streams) is this repository's
    assumption; it has not been checked against the LitePCIe kernel driver or a
    board.

    Handles:
    - BAR0 CSR via mmap (4096B) on /dev/litepcie0 or /dev/litepcie0_ctrl with
      retry/backoff and lseek fallback when mmap unavailable.
    - DMA H2C/C2H via /dev/litepcie0_dma_writer / _dma_reader or unified fd,
      with chunking (4096B) and timeout handling.
    - Link-training probe (REG_STATUS num_tiles != 0 && != 0xFF) and stats.

    Falls back gracefully when no hardware node present (is_connected=False).
    """

    def __init__(
        self,
        dev_path: str = "/dev/litepcie0",
        ctrl_path: Optional[str] = None,
        dma_writer_path: Optional[str] = None,
        dma_reader_path: Optional[str] = None,
        bar_size: int = 0x1000,
        dma_chunk_bytes: int = DEFAULT_DMA_CHUNK_BYTES,
        verbose: bool = False,
    ):
        self.dev_path = dev_path
        self.ctrl_path = ctrl_path or dev_path
        # Infer DMA paths if not provided: LitePCIe exposes separate DMA char devs
        if dma_writer_path is None:
            # Common naming: /dev/litepcie0_dma0 or /dev/litepcie0_dma_writer
            candidates_w = [
                dev_path + "_dma0",
                dev_path + "_dma_writer",
                dev_path.replace("litepcie0", "litepcie0_dma_writer"),
            ]
            dma_writer_path = next((p for p in candidates_w if os.path.exists(p)), None)
        if dma_reader_path is None:
            candidates_r = [
                dev_path + "_dma0",
                dev_path + "_dma_reader",
                dev_path.replace("litepcie0", "litepcie0_dma_reader"),
            ]
            dma_reader_path = next((p for p in candidates_r if os.path.exists(p)), None)
        self.dma_writer_path = dma_writer_path
        self.dma_reader_path = dma_reader_path
        self.bar_size = bar_size
        self.dma_chunk_bytes = dma_chunk_bytes
        self.verbose = verbose
        self._fd_ctrl: Optional[int] = None
        self._fd_dma_w: Optional[int] = None
        self._fd_dma_r: Optional[int] = None
        self._mmap = None
        self._lock = threading.RLock()
        self.is_connected = False
        self.is_dma_capable = False
        self.link_up = False
        self.dma_stats: Dict[str, Any] = {
            "bytes_h2c": 0,
            "bytes_c2h": 0,
            "transfers": 0,
            "errors": 0,
            "retries": 0,
        }
        self._last_status: int = 0

        # Attempt to open control BAR
        if os.path.exists(self.ctrl_path):
            try:
                self._fd_ctrl = os.open(self.ctrl_path, os.O_RDWR | os.O_SYNC)
                # Try mmap for zero-copy CSR
                try:
                    import mmap as _mmap

                    self._mmap = _mmap.mmap(
                        self._fd_ctrl,
                        self.bar_size,
                        _mmap.MAP_SHARED,
                        _mmap.PROT_READ | _mmap.PROT_WRITE,
                        offset=0,
                    )
                except Exception:
                    self._mmap = None
                self.is_connected = True
                if self.verbose:
                    print(
                        f"[LitePCIe] CTRL opened: {self.ctrl_path} mmap={'yes' if self._mmap else 'fallback lseek'}"
                    )
            except Exception as e:
                if self.verbose:
                    print(f"[LitePCIe] CTRL open failed {self.ctrl_path}: {e}")
                self._fd_ctrl = None
                self._mmap = None
                self.is_connected = False

        # Attempt to open DMA engines if control succeeded
        if self.is_connected:
            if self.dma_writer_path and os.path.exists(self.dma_writer_path):
                try:
                    self._fd_dma_w = os.open(self.dma_writer_path, os.O_WRONLY)
                    self.is_dma_capable = True
                    if self.verbose:
                        print(f"[LitePCIe] DMA writer opened: {self.dma_writer_path}")
                except Exception as e:
                    if self.verbose:
                        print(f"[LitePCIe] DMA writer open failed {self.dma_writer_path}: {e}")
            if self.dma_reader_path and os.path.exists(self.dma_reader_path):
                try:
                    self._fd_dma_r = os.open(self.dma_reader_path, os.O_RDONLY)
                    self.is_dma_capable = True
                    if self.verbose:
                        print(f"[LitePCIe] DMA reader opened: {self.dma_reader_path}")
                except Exception as e:
                    if self.verbose:
                        print(f"[LitePCIe] DMA reader open failed {self.dma_reader_path}: {e}")
            # If no separate DMA nodes, control fd can handle DMA via unified DMA (fallback)
            if not self.is_dma_capable:
                # Unified DMA over control fd is still considered DMA-capable via mmap descriptor
                self.is_dma_capable = False  # strictly requires separate DMA
                if self.verbose:
                    print(
                        "[LitePCIe] No separate DMA nodes - CSR-only mode, DMA via bulk write fallback"
                    )

            # Link probe
            self.link_up = self._probe_link()

    def _probe_link(self) -> bool:
        """Probe link training by reading REG_STATUS and validating num_tiles."""
        if not self.is_connected:
            return False
        for attempt in range(LINK_PROBE_RETRIES):
            try:
                status = self.read_csr(REG_STATUS, retries=1)
                self._last_status = status
                num_tiles = (status >> 8) & 0xFF
                # Valid link: num_tiles 1..16 and not all 1s (bus error 0xFFFFFFFF) and not 0
                if 1 <= num_tiles <= 16:
                    if self.verbose:
                        print(
                            f"[LitePCIe] Link probe OK: STATUS=0x{status:08x} num_tiles={num_tiles}"
                        )
                    return True
                if status == 0xFFFFFFFF or status == 0x00000000:
                    # Bus error or uninitialized - retry
                    time.sleep(0.01 * (2**attempt))
                    continue
                # Accept even if num_tiles==0 but status readable (FPGA booting)
                if self.verbose:
                    print(
                        f"[LitePCIe] Link probe status=0x{status:08x} num_tiles={num_tiles} attempt {attempt}"
                    )
                return True
            except Exception as e:
                if self.verbose:
                    print(f"[LitePCIe] Link probe attempt {attempt} failed: {e}")
                time.sleep(0.01 * (2**attempt))
        return False

    def get_link_status(self) -> Dict[str, Any]:
        return {
            "backend": "litepcie",
            "is_connected": self.is_connected,
            "is_dma_capable": self.is_dma_capable,
            "link_up": self.link_up,
            "status_reg": self._last_status,
            "num_tiles": (self._last_status >> 8) & 0xFF if self._last_status else 0,
            "dma_stats": dict(self.dma_stats),
            "ctrl_path": self.ctrl_path,
            "dma_writer": self.dma_writer_path,
            "dma_reader": self.dma_reader_path,
        }

    def dma_self_test(self, pattern: int = 0xA55A) -> bool:
        """Simple CSR write/readback self-test for link integrity."""
        if not self.is_connected:
            return False
        try:
            # Save original tile mask, write pattern, read back
            orig = self.read_csr(REG_TILE_MASK)
            test_val = pattern & 0xF
            self.write_csr(REG_TILE_MASK, test_val)
            readback = self.read_csr(REG_TILE_MASK) & 0xF
            # Restore
            self.write_csr(REG_TILE_MASK, orig)
            return readback == test_val
        except Exception:
            return False

    def write_csr(self, offset: int, value: int, retries: int = DEFAULT_CSR_RETRIES) -> None:
        if not self.is_connected:
            raise RuntimeError(f"LitePCIe device '{self.ctrl_path}' not open (no hardware)")
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                with self._lock:
                    v = value & 0xFFFFFFFF
                    if self._mmap is not None:
                        self._mmap.seek(offset)
                        self._mmap.write(struct.pack("<I", v))
                        self._mmap.flush()
                    elif self._fd_ctrl is not None:
                        os.lseek(self._fd_ctrl, offset, os.SEEK_SET)
                        os.write(self._fd_ctrl, struct.pack("<I", v))
                    else:
                        raise RuntimeError("No CSR channel available")
                return
            except Exception as e:
                last_exc = e
                self.dma_stats["retries"] += 1
                if attempt < retries - 1:
                    time.sleep(0.001 * (2**attempt))
                else:
                    self.dma_stats["errors"] += 1
                    raise RuntimeError(
                        f"LitePCIe CSR write failed @0x{offset:02x} after {retries} retries: {e}"
                    ) from e
        if last_exc:
            raise last_exc

    def read_csr(self, offset: int, retries: int = DEFAULT_CSR_RETRIES) -> int:
        if not self.is_connected:
            raise RuntimeError(f"LitePCIe device '{self.ctrl_path}' not open (no hardware)")
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                with self._lock:
                    if self._mmap is not None:
                        self._mmap.seek(offset)
                        raw = self._mmap.read(4)
                        if len(raw) < 4:
                            raise RuntimeError(f"mmap read short: {len(raw)}")
                        return struct.unpack("<I", raw)[0]
                    elif self._fd_ctrl is not None:
                        os.lseek(self._fd_ctrl, offset, os.SEEK_SET)
                        raw = os.read(self._fd_ctrl, 4)
                        if len(raw) < 4:
                            raise RuntimeError(f"read short: {len(raw)}")
                        return struct.unpack("<I", raw)[0]
                    else:
                        raise RuntimeError("No CSR channel available")
            except Exception as e:
                last_exc = e
                self.dma_stats["retries"] += 1
                if attempt < retries - 1:
                    time.sleep(0.001 * (2**attempt))
                else:
                    self.dma_stats["errors"] += 1
                    raise RuntimeError(
                        f"LitePCIe CSR read failed @0x{offset:02x} after {retries} retries: {e}"
                    ) from e
        raise RuntimeError(f"LitePCIe CSR read failed @0x{offset:02x}: {last_exc}") from last_exc  # type: ignore

    # ---- card contract: railnet.runtime.card_dma.DmaTransport -----------

    def mmio_write(self, offset: int, value: int) -> None:
        self.write_csr(offset, value)

    def mmio_read(self, offset: int) -> int:
        return self.read_csr(offset)

    def h2c(self, channel: int, data: bytes, timeout: float = DEFAULT_DMA_TIMEOUT_S) -> None:
        if channel != 0:
            raise NotImplementedError(
                f"H2C channel {channel}: this bridge has one DMA writer node; the card's model-load "
                "channel needs the board's DMA engine (docs/CARD_INTERFACE.md)"
            )
        self._dma_write(bytes(data), timeout)

    def c2h(self, channel: int, nbytes: int, timeout: float = DEFAULT_DMA_TIMEOUT_S) -> bytes:
        if channel != 0:
            raise NotImplementedError(f"C2H channel {channel}: this bridge has one DMA reader node")
        return self._dma_read(int(nbytes), timeout)

    def card_mem_write(self, byte_addr: int, data: bytes) -> None:
        raise NotImplementedError(
            "writing card memory (model load) depends on the board's DMA engine and DRAM "
            "controller, which are not chosen; see docs/CARD_INTERFACE.md section 6"
        )

    # ---- legacy route-table contract (railnet_pcie_wrapper.v) --------------

    def stream_activations(self, x: np.ndarray, timeout: float = DEFAULT_DMA_TIMEOUT_S) -> None:
        """Legacy: int16 activations, as railnet_pcie_wrapper.v (ACT_W=16) takes them.
        On RailNetCardTop use CardDmaBridge over this bridge instead."""
        self._dma_write(np.asarray(x, dtype=np.int16).tobytes(), timeout)

    def _dma_write(self, x_bytes: bytes, timeout: float) -> None:
        if not self.is_connected:
            raise RuntimeError(f"LitePCIe device '{self.ctrl_path}' not open")
        with self._lock:
            total = len(x_bytes)
            # Choose DMA channel: prefer dedicated DMA writer, else control fd
            fd = self._fd_dma_w if self._fd_dma_w is not None else self._fd_ctrl
            if fd is None:
                raise RuntimeError("No DMA writer channel available")
            # Chunked write with timeout
            offset = 0
            t0 = time.monotonic()
            while offset < total:
                chunk = x_bytes[offset : offset + self.dma_chunk_bytes]
                try:
                    n = os.write(fd, chunk)
                    if n != len(chunk):
                        self.dma_stats["errors"] += 1
                        raise RuntimeError(f"DMA H2C short write {n} != {len(chunk)}")
                    self.dma_stats["bytes_h2c"] += n
                    offset += n
                except BlockingIOError:
                    if time.monotonic() - t0 > timeout:
                        self.dma_stats["errors"] += 1
                        raise TimeoutError(
                            f"LitePCIe H2C DMA timeout after {timeout}s at offset {offset}"
                        )
                    time.sleep(0.001)
                    continue
                except Exception as e:
                    self.dma_stats["errors"] += 1
                    raise RuntimeError(f"LitePCIe H2C DMA failed: {e}") from e
                if time.monotonic() - t0 > timeout:
                    raise TimeoutError(f"LitePCIe H2C DMA timeout after {timeout}s")
            self.dma_stats["transfers"] += 1

    def read_results(
        self, num_outputs: int, scale: float = 1.0, timeout: float = DEFAULT_DMA_TIMEOUT_S
    ) -> np.ndarray:
        """int32 results, 4 bytes each (the same bytes on both wrappers)."""
        res = np.frombuffer(self._dma_read(num_outputs * 4, timeout), dtype=np.int32).astype(
            np.float64
        )
        return res * scale

    def _dma_read(self, expected_bytes: int, timeout: float) -> bytes:
        if not self.is_connected:
            raise RuntimeError(f"LitePCIe device '{self.ctrl_path}' not open")
        with self._lock:
            fd = self._fd_dma_r if self._fd_dma_r is not None else self._fd_ctrl
            if fd is None:
                raise RuntimeError("No DMA reader channel available")
            # Poll for data with timeout
            buf = bytearray()
            t0 = time.monotonic()
            while len(buf) < expected_bytes:
                try:
                    chunk = os.read(fd, expected_bytes - len(buf))
                    if not chunk:
                        if time.monotonic() - t0 > timeout:
                            self.dma_stats["errors"] += 1
                            raise TimeoutError(
                                f"LitePCIe C2H DMA timeout after {timeout}s ({len(buf)}/{expected_bytes}B)"
                            )
                        time.sleep(0.001)
                        continue
                    buf.extend(chunk)
                    self.dma_stats["bytes_c2h"] += len(chunk)
                except BlockingIOError:
                    if time.monotonic() - t0 > timeout:
                        raise TimeoutError(f"LitePCIe C2H DMA timeout after {timeout}s")
                    time.sleep(0.001)
                    continue
                if time.monotonic() - t0 > timeout:
                    raise TimeoutError(f"LitePCIe C2H DMA timeout after {timeout}s")
            return bytes(buf)

    def get_dma_stats(self) -> Dict[str, Any]:
        return dict(self.dma_stats)

    def close(self) -> None:
        with self._lock:
            if self._mmap is not None:
                try:
                    self._mmap.close()
                except Exception:
                    pass
                self._mmap = None
            for fd_attr in ("_fd_ctrl", "_fd_dma_w", "_fd_dma_r"):
                fd = getattr(self, fd_attr, None)
                if fd is not None:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
                    setattr(self, fd_attr, None)
            self.is_connected = False
            self.link_up = False


class FtdiUsbBridge:
    """Hardened synchronous USB-to-FIFO bridge (FT232H / FT600).

    Attempts real serial connection via pyserial/pyftdi; if unavailable or no
    device present, falls back to mock register map (is_connected=False) so
    simulation and CI remain green. Packet framing matches hardware/rtl/cdc.py
    sync FIFO bridge spec.

    Frame:
      CSR Write: [0x01, addr_hi, addr_lo, <le32 value>]
      CSR Read : [0x02, addr_hi, addr_lo] -> device returns <le32 value>
      DMA H2C  : [0x03, len_hi, len_lo, <payload>]
      DMA C2H  : [0x04, len_hi, len_lo] -> device returns <payload>
    """

    CMD_WRITE_CSR = 0x01
    CMD_READ_CSR = 0x02
    CMD_DMA_H2C = 0x03
    CMD_DMA_C2H = 0x04

    def __init__(
        self,
        port_or_serial: str = "FTDI_SYNC_FIFO",
        baudrate: int = 3000000,
        timeout: float = 1.0,
        verbose: bool = False,
    ):
        self.port_or_serial = port_or_serial
        self.baudrate = baudrate
        self.timeout = timeout
        self.verbose = verbose
        self.regs: Dict[int, int] = {REG_STATUS: 0x400}  # num_tiles=4 in status
        self._lock = threading.RLock()
        self.is_connected = False
        self._ser = None
        self._ftdi = None
        self.dma_stats: Dict[str, Any] = {
            "bytes_h2c": 0,
            "bytes_c2h": 0,
            "transfers": 0,
            "errors": 0,
        }
        # Try pyserial
        try:
            import serial as _serial  # type: ignore

            # port_or_serial may be a device path like /dev/ttyUSB0 or a serial number
            # Try to open if path exists or looks like a port
            candidate_ports = [port_or_serial, "/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/railnet_ftdi"]
            for port in candidate_ports:
                if os.path.exists(port) or port == port_or_serial:
                    try:
                        self._ser = _serial.Serial(
                            port, baudrate=baudrate, timeout=timeout, write_timeout=timeout
                        )
                        self.is_connected = True
                        if self.verbose:
                            print(f"[FTDI] pyserial opened: {port} @ {baudrate}")
                        break
                    except Exception:
                        continue
        except ImportError:
            self._ser = None

        # Try pyftdi FT232H synchronous FIFO as fallback if pyserial not connected
        if not self.is_connected:
            try:
                from pyftdi.ftdi import Ftdi as _Ftdi  # type: ignore

                # Probe FTDI devices with Sync FIFO capability
                try:
                    ftdi = _Ftdi()
                    # List devices - if any FTDI present, open first
                    # We do not auto-open to avoid interfering with simulation; mark as available
                    if self.verbose:
                        print("[FTDI] pyftdi available, but no auto-open without explicit port")
                    # Keep _ftdi for future manual open if needed
                    self._ftdi = ftdi
                except Exception:
                    pass
            except ImportError:
                pass

        # If still not connected, operate in mock mode (is_connected stays False)
        if not self.is_connected and self.verbose:
            print(f"[FTDI] No FTDI device at {port_or_serial} - running in mock register mode")

    def _build_csr_write_packet(self, offset: int, value: int) -> bytes:
        return bytes([self.CMD_WRITE_CSR, (offset >> 8) & 0xFF, offset & 0xFF]) + struct.pack(
            "<I", value & 0xFFFFFFFF
        )

    def _build_csr_read_packet(self, offset: int) -> bytes:
        return bytes([self.CMD_READ_CSR, (offset >> 8) & 0xFF, offset & 0xFF])

    def _build_dma_h2c_packet(self, payload: bytes) -> bytes:
        return bytes([self.CMD_DMA_H2C, (len(payload) >> 8) & 0xFF, len(payload) & 0xFF]) + payload

    def _build_dma_c2h_packet(self, num_bytes: int) -> bytes:
        return bytes([self.CMD_DMA_C2H, (num_bytes >> 8) & 0xFF, num_bytes & 0xFF])

    def write_csr(self, offset: int, value: int) -> None:
        with self._lock:
            self.regs[offset] = int(value) & 0xFFFFFFFF
            if self._ser and self.is_connected:
                try:
                    pkt = self._build_csr_write_packet(offset, value)
                    self._ser.write(pkt)
                    self._ser.flush()
                except Exception as e:
                    self.dma_stats["errors"] += 1
                    if self.verbose:
                        print(f"[FTDI] CSR write failed: {e}")
                    # Fallback to mock regs already updated

    def read_csr(self, offset: int) -> int:
        with self._lock:
            if self._ser and self.is_connected:
                try:
                    pkt = self._build_csr_read_packet(offset)
                    self._ser.write(pkt)
                    self._ser.flush()
                    raw = self._ser.read(4)
                    if len(raw) == 4:
                        return struct.unpack("<I", raw)[0]
                except Exception as e:
                    self.dma_stats["errors"] += 1
                    if self.verbose:
                        print(f"[FTDI] CSR read failed: {e}")
            return self.regs.get(offset, 0)

    def get_link_status(self) -> Dict[str, Any]:
        return {
            "backend": "ftdi",
            "is_connected": self.is_connected,
            "is_dma_capable": self.is_connected,
            "link_up": self.is_connected,
            "port": self.port_or_serial,
            "baudrate": self.baudrate,
            "dma_stats": dict(self.dma_stats),
        }

    def dma_self_test(self, pattern: int = 0x55) -> bool:
        if not self.is_connected:
            return True  # mock always passes
        try:
            self.write_csr(REG_TILE_MASK, pattern & 0xF)
            rb = self.read_csr(REG_TILE_MASK) & 0xF
            return rb == (pattern & 0xF)
        except Exception:
            return False

    def stream_activations(self, x: np.ndarray) -> None:
        with self._lock:
            x_arr = np.asarray(x, dtype=np.int16)
            payload = x_arr.tobytes()
            if self._ser and self.is_connected:
                try:
                    pkt = self._build_dma_h2c_packet(payload)
                    self._ser.write(pkt)
                    self._ser.flush()
                    self.dma_stats["bytes_h2c"] += len(payload)
                    self.dma_stats["transfers"] += 1
                except Exception as e:
                    self.dma_stats["errors"] += 1
                    if self.verbose:
                        print(f"[FTDI] DMA H2C failed: {e}")
            else:
                # Mock mode: just track stats
                self.dma_stats["bytes_h2c"] += len(payload)
                self.dma_stats["transfers"] += 1

    def read_results(self, num_outputs: int, scale: float = 1.0) -> np.ndarray:
        with self._lock:
            expected = num_outputs * 4
            if self._ser and self.is_connected:
                try:
                    pkt = self._build_dma_c2h_packet(expected)
                    self._ser.write(pkt)
                    self._ser.flush()
                    raw = bytearray()
                    t0 = time.monotonic()
                    while len(raw) < expected and (time.monotonic() - t0) < self.timeout:
                        chunk = self._ser.read(expected - len(raw))
                        if chunk:
                            raw.extend(chunk)
                    if len(raw) < expected:
                        self.dma_stats["errors"] += 1
                        return np.zeros(num_outputs, dtype=np.float64)
                    self.dma_stats["bytes_c2h"] += len(raw)
                    res = np.frombuffer(bytes(raw), dtype=np.int32).astype(np.float64)
                    return res * scale
                except Exception as e:
                    self.dma_stats["errors"] += 1
                    if self.verbose:
                        print(f"[FTDI] DMA C2H failed: {e}")
            return np.zeros(num_outputs, dtype=np.float64)

    def close(self) -> None:
        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
            self.is_connected = False


def _pack_entries(values: list, per: int, slot: int) -> list:
    """``values`` packed ``per`` to a word, ``slot`` bits each from the low end; the last
    word padded with zeros."""
    words = []
    for i in range(0, len(values), per):
        w = 0
        for k, v in enumerate(values[i : i + per]):
            w |= (int(v) & ((1 << slot) - 1)) << (k * slot)
        words.append(w)
    return words


_LOOKUP_CHUNK = 1 << 22  # weights looked up at a time (an LM head has 302 M)


def _take(table: np.ndarray, index: np.ndarray) -> np.ndarray:
    """``table[index]`` a chunk at a time: never a full-size copy of ``index`` widened to
    intp, which numpy's fancy indexing makes."""
    flat = np.ascontiguousarray(index).reshape(-1)
    out = np.empty(flat.size, dtype=table.dtype)
    for s in range(0, flat.size, _LOOKUP_CHUNK):
        out[s : s + _LOOKUP_CHUNK] = table[flat[s : s + _LOOKUP_CHUNK]]
    return out.reshape(np.shape(index))


def _codebook_index(
    route_ids: np.ndarray, frequent_first: bool, three=None, short: int = 0
) -> tuple:
    """A layer's distinct routes and each weight's index among them --
    ``np.unique(route_ids, return_inverse=True)`` -- by counting and a table lookup instead
    of a sort, the index in the smallest unsigned type that also holds one entry more (the
    empty entry of a two-lane card's bubbles). ``frequent_first``: the routes in order of
    frequency instead, ties in route order. ``three`` (a bool per route id: a two-term
    codebook's three-term routes, hardware/rtl/bf16w_tile.py RouteDecoderN side): those
    among the first 2^``short`` (0: none) moved to the front, the others to the back, the
    rest between, each part in the order above (RailNetPCIeDriver._side_layout)."""
    flat = np.ascontiguousarray(route_ids).reshape(-1)
    integer = np.issubdtype(flat.dtype, np.integer)
    if not flat.size or not integer or int(flat.min()) < 0 or int(flat.max()) >= 1 << 24:
        used, inverse = np.unique(flat, return_inverse=True)
        counts = np.bincount(inverse.reshape(-1), minlength=used.size)
        top = None
    else:
        top = int(flat.max()) + 1
        counts = np.zeros(top, dtype=np.int64)
        for s in range(0, flat.size, _LOOKUP_CHUNK):
            counts += np.bincount(flat[s : s + _LOOKUP_CHUNK], minlength=top)
        used = np.flatnonzero(counts)
        counts = counts[used]
    order = np.argsort(-counts, kind="stable") if frequent_first else np.arange(used.size)
    if three is not None:
        is3 = np.asarray(three, dtype=bool)[used[order]]
        front = np.arange(order.size) < ((1 << short) if short else 0)
        key = np.where(is3, np.where(front, 0, 2), 1)
        order = order[np.argsort(key, kind="stable")]
    dtype = np.uint16 if used.size < 1 << 16 else np.uint32
    rank = np.empty(used.size, dtype=dtype)
    rank[order] = np.arange(used.size)
    if top is None:
        local = _take(rank, inverse)
    else:
        lut = np.zeros(top, dtype=dtype)
        lut[used] = rank
        local = _take(lut, flat)
    return used[order], local.reshape(np.shape(route_ids))


def _split_length(n: int, split: int) -> int:
    """A K-split part's inputs: whole rows of eight, as the layer sequencer sends them
    (``LayerSeq(k_split)``: part p is inputs [p L, (p + 1) L), 0 past n)."""
    return -(-n // (8 * split)) * 8 if split > 1 else n


class RailNetPCIeDriver:
    """User-space PCIe Driver for RailNet Accelerator Cards (Gate 2 Hardened).

    Auto-discovers and communicates over:
    1. LitePCIe (/dev/litepcie0 or /dev/litepcie) -> Primary open-source flow.
    2. XDMA (/dev/{device_name}_user or /dev/xdma0_user) -> Xilinx flow.
    3. FTDI USB-to-FIFO (/dev/railnet_ftdi or RAILNET_FTDI=1) -> Laptop development fallback.
    4. MockPCIeBridge -> Cycle-accurate software simulation fallback.

    Backends 1-4 speak the legacy route-table wrapper's contract (module docstring).
    For the card (RailNetCardTop) pass ``bridge=CardDmaBridge(transport, hw_caps)``:
    resident weights, the on-card engine and the layer sequencer need its model load.

    Hardening (A-phase):
    - Link-training probe, retry/backoff, DMA chunking, stats, self-test
    - Thread-safe RLock, timeout handling, soft-reset recovery
    """

    def __init__(
        self,
        device_name: str = "railnet0",
        base_addr: int = 0x00000000,
        backend: str = "auto",
        verbose: bool = False,
        max_retries: int = DEFAULT_CSR_RETRIES,
        dma_chunk: int = DEFAULT_DMA_CHUNK_BYTES,
        timeout: float = DEFAULT_DMA_TIMEOUT_S,
        bridge: Any = None,
        hw_caps: Optional[Dict[str, int]] = None,
    ):
        """``bridge`` injects a bridge object (write_csr / read_csr /
        stream_activations / read_results), e.g. hardware.rtl.cosim.RtlSimBridge
        running the RTL; it is then driven through the same hardware code path
        as a LitePCIe card. ``hw_caps`` overrides DEFAULT_HW_CAPS."""
        self.device_name = device_name
        self.base_addr = base_addr
        self.verbose = verbose
        self.max_retries = max_retries
        self.dma_chunk = dma_chunk
        self.timeout = timeout
        self._lock = threading.RLock()

        valid_backends = ("auto", "litepcie", "xdma", "ftdi", "mock")
        if backend not in valid_backends:
            raise ValueError(f"Unknown backend '{backend}'. Must be one of {valid_backends}")

        # Check candidate device paths
        self.litepcie_paths = [
            Path(f"/dev/{device_name}"),
            Path("/dev/litepcie0"),
            Path("/dev/litepcie"),
        ]
        self.litepcie_ctrl_paths = [Path(f"/dev/{device_name}_ctrl"), Path("/dev/litepcie0_ctrl")]
        self.dev_user_path = Path(f"/dev/{device_name}_user")
        self.dev_h2c_path = Path(f"/dev/{device_name}_h2c_0")
        self.dev_c2h_path = Path(f"/dev/{device_name}_c2h_0")
        # XDMA fallback generic
        self.xdma_user_fallback = Path("/dev/xdma0_user")
        self.xdma_h2c_fallback = Path("/dev/xdma0_h2c_0")
        self.xdma_c2h_fallback = Path("/dev/xdma0_c2h_0")
        self.ftdi_path = Path("/dev/railnet_ftdi")

        self.hardware_backend = "mock"
        self.bridge: Any = None
        self._fd_user: Optional[int] = None
        self._fd_h2c: Optional[int] = None
        self._fd_c2h: Optional[int] = None
        self.link_up = False
        self.last_error: Optional[str] = None
        self.dma_stats: Dict[str, Any] = {"ops": 0, "retries": 0, "errors": 0}
        self._hw_caps_override: Dict[str, int] = dict(hw_caps or {})
        self._injected_bridge = False
        # How the last linear was dispatched (passes, codebook placement, ...).
        self.last_dispatch: Dict[str, Any] = {}
        # What the card was doing when the driver last aborted it (abort()).
        self.last_abort: Dict[str, Any] = {}
        # Exact-weight cards: whether REG_RAIL_EXP_BASE holds FP16 (bit 8; resets to BF16).
        self._rail_fp16 = False
        # Background layer prefetch; created on first use.
        self._prefetch_queue: Optional[queue.Queue] = None
        self._prefetch_stop: Optional[threading.Event] = None
        self._prefetch_thread: Optional[threading.Thread] = None

        if bridge is not None:
            # A simulated card runs far slower than wall-clock hardware; let the
            # bridge say how long "done" may take unless the caller chose.
            if timeout == DEFAULT_DMA_TIMEOUT_S:
                self.timeout = float(getattr(bridge, "default_timeout", timeout))
            self.bridge = bridge
            self.hardware_backend = getattr(bridge, "hardware_backend", "external")
            self.link_up = bool(getattr(bridge, "link_up", True))
            self._injected_bridge = True
            self.is_hardware = True
            return

        if backend == "mock":
            self.bridge = MockPCIeBridge()
            self.hardware_backend = "mock"
        elif backend == "ftdi":
            self.bridge = FtdiUsbBridge(verbose=verbose)
            self.hardware_backend = "ftdi"
            self.link_up = self.bridge.is_connected
        elif backend == "litepcie":
            # Attempt explicit LitePCIe connection
            connected = False
            for lp in self.litepcie_paths + self.litepcie_ctrl_paths:
                if lp.exists():
                    try:
                        b = LitePCIeBridge(str(lp), verbose=verbose)
                        if b.is_connected and b.link_up:
                            self.bridge = b
                            self.hardware_backend = "litepcie"
                            self.link_up = True
                            connected = True
                            break
                        elif b.is_connected:
                            # Connected but link not up - still use but mark link down
                            self.bridge = b
                            self.hardware_backend = "litepcie"
                            self.link_up = False
                            connected = True
                            break
                    except Exception as e:
                        self.last_error = str(e)
                        continue
            if not connected:
                raise RuntimeError(
                    "LitePCIe hardware device node not found or cannot be opened (link probe failed)."
                )
        elif backend == "xdma":
            # Legacy: CSR + activation/result streams in the route-table wrapper's
            # format; no model load. Not the card contract (module docstring).
            user_path = (
                self.dev_user_path if self.dev_user_path.exists() else self.xdma_user_fallback
            )
            h2c_path = self.dev_h2c_path if self.dev_h2c_path.exists() else self.xdma_h2c_fallback
            c2h_path = self.dev_c2h_path if self.dev_c2h_path.exists() else self.xdma_c2h_fallback
            if user_path.exists() and h2c_path.exists():
                try:
                    self._fd_user = os.open(str(user_path), os.O_RDWR | os.O_SYNC)
                    self._fd_h2c = os.open(str(h2c_path), os.O_WRONLY)
                    self._fd_c2h = os.open(str(c2h_path), os.O_RDONLY)
                    self.hardware_backend = "xdma"
                    self.link_up = self._xdma_probe_link()
                except Exception as e:
                    raise RuntimeError(f"XDMA device open failed {user_path}: {e}") from e
            else:
                raise RuntimeError(f"XDMA device nodes not found at {user_path} / {h2c_path}")
        else:  # backend == "auto"
            # 1. Check for LitePCIe endpoint (preferred open-source)
            for lp in self.litepcie_paths + self.litepcie_ctrl_paths:
                if lp.exists():
                    try:
                        b = LitePCIeBridge(str(lp), verbose=verbose)
                        if b.is_connected:
                            self.bridge = b
                            self.hardware_backend = "litepcie"
                            self.link_up = b.link_up
                            if verbose:
                                print(
                                    f"[RailNetPCIeDriver] LitePCIe backend selected: {lp} link_up={self.link_up}"
                                )
                            break
                    except Exception as e:
                        self.last_error = str(e)
                        continue
                if self.bridge is not None:
                    break

            # 2. Check for XDMA endpoints if LitePCIe not found
            if self.bridge is None:
                for user_cand, h2c_cand, c2h_cand in [
                    (self.dev_user_path, self.dev_h2c_path, self.dev_c2h_path),
                    (self.xdma_user_fallback, self.xdma_h2c_fallback, self.xdma_c2h_fallback),
                ]:
                    if user_cand.exists() and h2c_cand.exists():
                        try:
                            self._fd_user = os.open(str(user_cand), os.O_RDWR | os.O_SYNC)
                            self._fd_h2c = os.open(str(h2c_cand), os.O_WRONLY)
                            self._fd_c2h = os.open(str(c2h_cand), os.O_RDONLY)
                            self.hardware_backend = "xdma"
                            self.link_up = self._xdma_probe_link()
                            if verbose:
                                print(
                                    f"[RailNetPCIeDriver] XDMA backend selected: {user_cand} link_up={self.link_up}"
                                )
                            break
                        except Exception as e:
                            self.last_error = str(e)
                            # Cleanup partial opens
                            for fd in (self._fd_user, self._fd_h2c, self._fd_c2h):
                                if fd is not None:
                                    try:
                                        os.close(fd)
                                    except Exception:
                                        pass
                            self._fd_user = self._fd_h2c = self._fd_c2h = None
                            continue
                    if self._fd_user is not None:
                        break

            # 3. Check for FTDI USB bridge
            if (
                self.bridge is None
                and self._fd_user is None
                and (self.ftdi_path.exists() or os.environ.get("RAILNET_FTDI") == "1")
            ):
                ftdi = FtdiUsbBridge(verbose=verbose)
                # In auto mode, we accept FTDI even if not physically connected (mock fallback inside)
                # but only select it if is_connected or explicit env flag
                if ftdi.is_connected or os.environ.get("RAILNET_FTDI") == "1":
                    self.bridge = ftdi
                    self.hardware_backend = "ftdi"
                    self.link_up = ftdi.is_connected

            # 4. Fallback to Mock simulation bridge
            if self.bridge is None and self._fd_user is None:
                self.bridge = MockPCIeBridge()
                self.hardware_backend = "mock"
                self.link_up = True  # mock always up
                if verbose:
                    print("[RailNetPCIeDriver] Fallback to MockPCIeBridge (no hardware)")

        self.is_hardware = self.hardware_backend in ("litepcie", "xdma")
        # For FTDI, is_hardware depends on actual connection
        if self.hardware_backend == "ftdi":
            self.is_hardware = (
                self.bridge.is_connected if hasattr(self.bridge, "is_connected") else False
            )

    @property
    def _bridge_dma(self) -> bool:
        """CSR and DMA go through self.bridge (LitePCIe or an injected bridge),
        not XDMA file descriptors."""
        return getattr(self, "_injected_bridge", False) or self.hardware_backend == "litepcie"

    def _xdma_probe_link(self) -> bool:
        """Probe XDMA link by reading REG_STATUS."""
        if self._fd_user is None:
            return False
        try:
            os.lseek(self._fd_user, self.base_addr + REG_STATUS, os.SEEK_SET)
            raw = os.read(self._fd_user, 4)
            if len(raw) < 4:
                return False
            status = struct.unpack("<I", raw)[0]
            num_tiles = (status >> 8) & 0xFF
            return 1 <= num_tiles <= 16
        except Exception as e:
            self.last_error = str(e)
            return False

    def is_link_up(self) -> bool:
        """Check if PCIe link is training and responsive."""
        if self.hardware_backend == "mock":
            return True
        if self._bridge_dma and self.bridge is not None:
            try:
                # Re-probe
                if hasattr(self.bridge, "_probe_link"):
                    self.link_up = self.bridge._probe_link()
                elif hasattr(self.bridge, "get_link_status"):
                    self.link_up = self.bridge.get_link_status().get("link_up", False)
                return self.link_up
            except Exception:
                return False
        if self.hardware_backend == "xdma":
            return self._xdma_probe_link()
        if self.hardware_backend == "ftdi" and self.bridge is not None:
            return bool(getattr(self.bridge, "is_connected", False))
        return False

    def get_link_status(self) -> Dict[str, Any]:
        """Return detailed link status for diagnostics and Gate 2 verification."""
        base = {
            "backend": self.hardware_backend,
            "is_hardware": self.is_hardware,
            "link_up": self.is_link_up(),
            "device_name": self.device_name,
            "base_addr": hex(self.base_addr),
            "dma_stats": dict(self.dma_stats),
            "last_error": self.last_error,
        }
        if self.bridge is not None and hasattr(self.bridge, "get_link_status"):
            try:
                base["bridge_status"] = self.bridge.get_link_status()
            except Exception:
                pass
        if self._fd_user is not None:
            try:
                os.lseek(self._fd_user, self.base_addr + REG_STATUS, os.SEEK_SET)
                raw = os.read(self._fd_user, 4)
                base["xdma_status_reg"] = (
                    hex(struct.unpack("<I", raw)[0]) if len(raw) == 4 else "read_failed"
                )
            except Exception as e:
                base["xdma_status_error"] = str(e)
        return base

    def get_dma_stats(self) -> Dict[str, Any]:
        """Aggregate DMA stats from bridge and driver."""
        stats = dict(self.dma_stats)
        if self.bridge is not None and hasattr(self.bridge, "dma_stats"):
            try:
                b_stats = self.bridge.dma_stats if isinstance(self.bridge.dma_stats, dict) else {}
                stats["bridge"] = dict(b_stats)
            except Exception:
                pass
        if hasattr(self.bridge, "get_dma_stats"):
            try:
                stats["bridge_detailed"] = self.bridge.get_dma_stats()
            except Exception:
                pass
        return stats

    def reset_link(self) -> bool:
        """Attempt soft-reset recovery and re-probe link."""
        try:
            self.soft_reset()
            time.sleep(0.05)
            self.link_up = self.is_link_up()
            return self.link_up
        except Exception as e:
            self.last_error = str(e)
            return False

    def run_self_test(self, pattern: int = 0xA5) -> bool:
        """Run hardware loopback self-test if hardware present; mock always passes."""
        if not self.is_hardware:
            if self.bridge and hasattr(self.bridge, "dma_self_test"):
                return self.bridge.dma_self_test(pattern)
            return True
        # Hardware self-test: CSR write/readback + optional DMA echo
        try:
            if hasattr(self.bridge, "dma_self_test"):
                return self.bridge.dma_self_test(pattern)
            # Generic CSR test
            orig = self.read_csr(REG_TILE_MASK)
            self.write_csr(REG_TILE_MASK, pattern & 0xF)
            rb = self.read_csr(REG_TILE_MASK) & 0xF
            self.write_csr(REG_TILE_MASK, orig)
            return rb == (pattern & 0xF)
        except Exception as e:
            self.last_error = str(e)
            return False

    def write_csr(self, offset: int, value: int) -> None:
        """Write a 32-bit word to AXI-Lite CSR with retry/backoff."""
        with self._lock:
            if self.hardware_backend == "xdma" and self._fd_user is not None:
                last_exc: Optional[Exception] = None
                for attempt in range(self.max_retries):
                    try:
                        os.lseek(self._fd_user, self.base_addr + offset, os.SEEK_SET)
                        os.write(self._fd_user, struct.pack("<I", value & 0xFFFFFFFF))
                        self.dma_stats["ops"] += 1
                        return
                    except Exception as e:
                        last_exc = e
                        self.dma_stats["retries"] += 1
                        if attempt < self.max_retries - 1:
                            time.sleep(0.001 * (2**attempt))
                        else:
                            self.dma_stats["errors"] += 1
                            self.last_error = str(e)
                            raise RuntimeError(f"XDMA CSR write failed @0x{offset:02x}: {e}") from e
                if last_exc:
                    raise RuntimeError(str(last_exc)) from last_exc
            elif self._bridge_dma and self.bridge is not None:
                # Delegate to LitePCIeBridge with its own retry
                self.bridge.write_csr(offset, value)
                self.dma_stats["ops"] += 1
            else:
                # Mock or FTDI bridge
                self.bridge.write_csr(offset, value)

    def read_csr(self, offset: int) -> int:
        """Read a 32-bit word from AXI-Lite CSR with retry/backoff."""
        with self._lock:
            if self.hardware_backend == "xdma" and self._fd_user is not None:
                last_exc: Optional[Exception] = None
                for attempt in range(self.max_retries):
                    try:
                        os.lseek(self._fd_user, self.base_addr + offset, os.SEEK_SET)
                        raw = os.read(self._fd_user, 4)
                        if len(raw) < 4:
                            raise RuntimeError(f"XDMA read short: {len(raw)}B")
                        self.dma_stats["ops"] += 1
                        return struct.unpack("<I", raw)[0]
                    except Exception as e:
                        last_exc = e
                        self.dma_stats["retries"] += 1
                        if attempt < self.max_retries - 1:
                            time.sleep(0.001 * (2**attempt))
                        else:
                            self.dma_stats["errors"] += 1
                            self.last_error = str(e)
                            raise RuntimeError(f"XDMA CSR read failed @0x{offset:02x}: {e}") from e
                raise RuntimeError(str(last_exc)) from last_exc  # type: ignore
            elif self._bridge_dma and self.bridge is not None:
                v = self.bridge.read_csr(offset)
                self.dma_stats["ops"] += 1
                return v
            return self.bridge.read_csr(offset)

    def soft_reset(self) -> None:
        """Issue CSR soft-reset command to unblock hardware FSM."""
        self.write_csr(REG_CTRL, 0x2)

    def card_state(self) -> Dict[str, Any]:
        """What the card's engine is doing (REG_CARD_STATE, REG_CARD_PROGRESS) on a card
        with the abort capability; {} on one without."""
        if not self.card_caps().get("abort"):
            return {}
        st, pr = self.read_csr(REG_CARD_STATE), self.read_csr(REG_CARD_PROGRESS)
        state: Dict[str, Any] = {n: bool(st >> i & 1) for i, n in enumerate(CARD_STATE_BITS)}
        state.update(
            activation_mode=("host", "record", "replay", "?")[st >> 8 & 3],
            coded_stream=bool(st >> 10 & 1),
            # a card-memory read went unanswered for the card's mem_limit cycles
            card_memory_silent=bool(st >> 11 & 1),
            output_group=st >> 16,
            inputs_taken=pr & 0xFFFF,
            output_groups=pr >> 16,
        )
        return state

    def abort(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Abort whatever the card is doing and bring it back to idle, its model and
        programmed layers intact: CTRL bit 1, then (a card with the abort capability) wait
        for the card to finish aborting -- it drains activations still arriving, drops
        results and card-memory responses the aborted layer was owed, and holds register
        writes until then -- and drop the results it had already sent the host. Returns the
        card's state as the abort found it, with ``results_dropped``; {} on a card without
        the abort capability (whose soft reset aborts only the pass in its tiles)."""
        with self._lock:
            state = self.card_state()
            self.soft_reset()
            if not state:
                return {}
            limit = self.timeout if timeout is None else float(timeout)
            t0 = time.monotonic()
            while self.read_csr(REG_CARD_STATE) & _ABORTING:
                if time.monotonic() - t0 > limit:
                    raise TimeoutError(f"the card did not finish aborting within {limit}s")
            drain = getattr(self.bridge, "drain_results", None) if self.bridge else None
            state["results_dropped"] = int(drain()) if drain is not None else 0
            if self.read_csr(REG_CARD_STATE) >> 11 & 1:  # the abort itself gave up waiting
                state["card_memory_silent"] = True
            self.last_abort = state
            return state

    def _stuck(self, exc: BaseException, in_f: int, batch: int) -> CardTimeoutError:
        """A layer dispatch timed out: say where the card stopped, abort it."""
        try:
            state = self.abort()
        except Exception as err:  # the card does not answer at all
            return CardTimeoutError(
                f"the card did not finish the layer ({exc}); abort failed: {err}"
            )
        if not state:
            return CardTimeoutError(f"the card did not finish the layer ({exc}); soft reset issued")
        if state["layer_running"]:
            where = (
                f"stopped in output group {state['output_group'] + 1} of "
                f"{state['output_groups']} with {state['inputs_taken']} of {in_f} inputs taken"
                + (f" (x{batch} tokens)" if batch > 1 else "")
            )
        else:
            where = "no layer running (its results were not all read?)"
        flags = [n for n in CARD_STATE_BITS if state.get(n)] + [
            f"activations: {state['activation_mode']}"
        ]
        if state.get("card_memory_silent"):
            where += "; the card's memory stopped answering (DRAM controller?)"
        return CardTimeoutError(
            f"the card did not finish the layer ({exc}): {where}; "
            f"[{', '.join(flags)}]; aborted, {state['results_dropped']} results dropped -- "
            "the card is idle, its model still loaded",
            state,
        )

    def program_layer(self, compiled: Any) -> None:
        """Flash weight routes, codebook, and rails into hardware BRAMs via CSR in-band interface."""
        if not self.is_hardware:
            self.bridge.program_tensor(compiled)
            return

        caps = self.hw_caps()
        rails = self._hw_rails(compiled, caps)
        self._program_rails(rails, caps)
        rows = range(min(caps["num_tiles"], int(compiled.out_features)))
        self._program_pass(
            compiled, rows, 0, min(int(compiled.in_features), caps["route_depth"]), caps
        )

    # ---- hardware (INT8 W8A16 tile grid) programming and dispatch ----------
    #
    # One tile computes one output row: its route table maps input position ->
    # codebook address, its codebook holds up to 3 signed rail terms per entry,
    # and its rail palette holds int8 rails. A layer with more rows than tiles
    # runs in groups of num_tiles rows; a row longer than the route table runs
    # in chunks accumulated in the tiles' Stage-A memory (REG_CTRL bit 2).

    def card_caps(self) -> Dict[str, Any]:
        """The configuration the card reports in its capability registers (0x60-0x7C,
        railnet/runtime/card_caps.py), read once; {} for a card without them."""
        if getattr(self, "_card_caps", None) is None:
            self._card_caps = self._read_card_caps()
        return self._card_caps

    def _read_card_caps(self) -> Dict[str, Any]:
        xdma = self.hardware_backend == "xdma" and self._fd_user is not None
        if not xdma and not hasattr(self.bridge, "read_csr"):
            return {}
        try:
            caps = decode_caps(self.read_csr)
        except (RuntimeError, OSError, TimeoutError) as exc:  # no CSR channel to read
            self.last_error = f"capability registers: {exc}"
            return {}
        return caps or {}

    def hw_caps(self) -> Dict[str, int]:
        """Hardware limits: DEFAULT_HW_CAPS <- the card's capability registers <-
        bridge.hw_caps <- hw_caps=...; the tile count comes from REG_STATUS unless given.

        A configuration given by the bridge or by hw_caps= may leave a feature off or claim
        less memory than the card has, but a different geometry, or a feature the card does
        not have, would drive it wrongly: that is an error, not a silent wrong result."""
        caps = dict(DEFAULT_HW_CAPS)
        card = self.card_caps()
        caps.update(card)
        given = (
            ("bridge.hw_caps", getattr(self.bridge, "hw_caps", None) or {}),
            ("hw_caps=", getattr(self, "_hw_caps_override", {})),
        )
        for source, claimed in given:
            problems = check_caps(card, claimed) if card else []
            if problems:
                raise ValueError(
                    f"{source} contradicts the card's capability registers: " + "; ".join(problems)
                )
            caps.update(claimed)
        if not caps.get("num_tiles"):
            caps["num_tiles"] = ((self.read_csr(REG_STATUS) >> 8) & 0xFF) or 4
        return caps

    @staticmethod
    def _hw_rails(compiled: Any, caps: Dict[str, int]) -> np.ndarray:
        """The tensor's rails as int8 values, or a clear error. The tile grid is
        an INT8 (W8A16) datapath; programming BF16 rails into it would silently
        truncate them to integers."""
        name = getattr(compiled, "tensor_name", getattr(compiled, "name", "tensor"))
        rails_f = np.asarray(compiled.rails_f64, dtype=np.float64)
        if not np.all(np.isfinite(rails_f)) or not np.array_equal(rails_f, np.round(rails_f)):
            raise ValueError(
                f"{name}: rails are not integers (dtype {getattr(compiled, 'dtype', '?')}); the "
                "RailNet tile grid is an INT8 W8A16 datapath -- run this tensor on the CPU "
                "runtime or compile it with dtype='int8'"
            )
        if rails_f.size and (rails_f.min() < -128 or rails_f.max() > 127):
            raise ValueError(f"{name}: rails outside the int8 range [-128, 127]")
        if rails_f.size > caps["rails"] or rails_f.size > 128:
            raise ValueError(
                f"{name}: {rails_f.size} rails, the hardware rail palette holds {caps['rails']}"
            )
        return rails_f.astype(np.int64)

    def _write_prog(self, tile: int, mem_type: int, addr: int, data: int) -> None:
        self.write_csr(REG_PROG_ADDR, (tile & 0xFF) | (mem_type << 8) | ((addr & 0xFFFF) << 16))
        if data >> 32:
            self.write_csr(REG_PROG_DATA_HI, data >> 32)
        self.write_csr(REG_PROG_DATA, data & 0xFFFFFFFF)
        self.write_csr(REG_PROG_CTRL, 1)

    def _write_prog_block(
        self, tile: Optional[int], mem_type: int, start: int, values, caps: Dict[str, int]
    ) -> None:
        """Entries ``start, start+1, ...`` of one tile's memory, or of every
        tile's when ``tile`` is None. With block programming that is one
        address write plus one REG_PROG_DATA_INC per entry, once for all tiles;
        without it, three writes per entry per tile."""
        if caps.get("prog_block"):
            bcast = (1 << PROG_BROADCAST_BIT) if tile is None else 0
            self.write_csr(
                REG_PROG_ADDR,
                ((tile or 0) & 0xFF) | (mem_type << 8) | bcast | ((start & 0xFFFF) << 16),
            )
            wide = caps.get("datapath", "int8") == "bf16w" and mem_type == 1
            hi = None  # REG_PROG_DATA_HI as last written in this block
            for v in values:
                v = int(v)
                if wide and (v >> 32) != hi:
                    hi = v >> 32
                    self.write_csr(REG_PROG_DATA_HI, hi)
                self.write_csr(REG_PROG_DATA_INC, v & 0xFFFFFFFF)
            return
        for t in range(caps["num_tiles"]) if tile is None else [tile]:
            for i, v in enumerate(values):
                self._write_prog(t, mem_type, start + i, int(v))

    def _program_rails(self, rails: np.ndarray, caps: Dict[str, int]) -> None:
        self._write_prog_block(None, 2, 0, [int(r) & 0xFF for r in rails], caps)

    def _cb_entry(self, compiled: Any, route: int, caps: Dict[str, int]) -> int:
        """Codebook word for this hardware's datapath."""
        if caps.get("datapath", "int8") == "bf16w":
            return self._codebook_entry_bf16w(
                compiled, route, int(caps["lanes"]), int(caps["term_w"])
            )
        return self._codebook_entry(compiled, route, caps["max_terms"])

    @staticmethod
    def _codebook_entry_bf16w(compiled: Any, route: int, lanes: int, term_w: int) -> int:
        """BF16-weight codebook word (hardware/rtl/bf16w_tile.py RouteDecoderN):
        ``lanes`` fields of ``term_w`` bits, rail | negative | active from the low bits."""
        active = np.flatnonzero(np.asarray(compiled.term_active[route]))
        if active.size > lanes:
            raise ValueError(
                f"route {route} has {active.size} active terms; the tiles have {lanes} lanes"
            )
        word = 0
        for slot, t in enumerate(active):
            rail = int(compiled.term_rail[route, t])
            neg = 1 if compiled.term_sign[route, t] < 0 else 0
            word |= (rail | (neg << (term_w - 2)) | (1 << (term_w - 1))) << (term_w * slot)
        return word

    @staticmethod
    def _codebook_entry(compiled: Any, route: int, max_terms: int) -> int:
        """27-bit codebook word (hardware/rtl/int8_tile.py RouteDecoderInt8):
        three 9-bit fields of rail[0:7] | sign[7] | active[8]."""
        active = np.flatnonzero(np.asarray(compiled.term_active[route]))
        if active.size > max_terms:
            raise ValueError(
                f"route {route} has {active.size} active terms; a codebook entry holds {max_terms}"
            )
        word = 0
        for slot, t in enumerate(active):
            rail = int(compiled.term_rail[route, t])
            neg = 1 if compiled.term_sign[route, t] < 0 else 0
            word |= ((rail & 0x7F) | (neg << 7) | (1 << 8)) << (9 * slot)
        return word

    def _program_pass(self, compiled: Any, rows, k0: int, k1: int, caps: Dict[str, int]) -> None:
        """Codebook + route table of each tile for output rows ``rows``, inputs
        [k0, k1). Codebook addresses are local to the tile and the pass, so a
        layer may use any number of routes as long as one row's chunk uses at
        most codebook_depth distinct ones. Every entry is written, empty ones
        too, so nothing from a previous layer survives."""
        self._sorted_codebook_ok(caps)
        route_ids = np.asarray(compiled.route_ids).reshape(int(compiled.out_features), -1)
        for t0, group, used, local in self._codebook_groups(route_ids, rows, k0, k1, caps):
            entries = [self._cb_entry(compiled, int(r), caps) for r in used]
            self._write_prog_block(t0, 1, 0, entries, caps)
            for t, ids in zip(range(t0, t0 + len(group)), local):
                self._write_prog_block(t, 0, 0, [int(c) for c in ids], caps)

    @staticmethod
    def _codebook_groups(route_ids: np.ndarray, rows, k0: int, k1: int, caps: Dict[str, int]):
        """The pass's codebooks: one per tile, or (``codebook_share`` = 2) one per pair of
        tiles, which then read the same codebook memory. Yields (first tile, the group's
        rows, the group's routes in codebook order, each row's codebook addresses)."""
        share = int(caps.get("codebook_share", 1))
        rows = list(rows)
        for t0 in range(0, len(rows), share):
            group = rows[t0 : t0 + share]
            used = np.unique(route_ids[group, k0:k1])
            if used.size > caps["codebook_depth"]:
                raise ValueError(
                    f"rows {group}, inputs {k0}:{k1} use {used.size} distinct routes; the tile "
                    f"codebook holds {caps['codebook_depth']} -- use a smaller route_depth chunk "
                    "or a larger codebook"
                )
            yield t0, group, used, [np.searchsorted(used, route_ids[j, k0:k1]) for j in group]

    @staticmethod
    def _sorted_codebook_ok(caps: Dict[str, Any]) -> None:
        """The route-table and streamed paths write codebooks in route order; a two-term
        codebook (cb_side) needs its three-term routes last, which only load_resident does."""
        if int(caps.get("cb_side") or 0):
            raise NotImplementedError(
                "a card with a two-term codebook (cb_side) runs resident layers (load_resident)"
            )

    @staticmethod
    def _ctrl_word(c_idx: int, n_chunks: int) -> int:
        """REG_CTRL for chunk ``c_idx`` of a linear's pass: start (bit 0); accumulate onto
        the previous chunk (bit 2) after the first; on the last, clear the accumulators as
        Stage B reads them (bit 7), so the next pass needs no flush. Cards that do not
        clear ignore bit 7."""
        return 1 | (4 if c_idx else 0) | (128 if c_idx == n_chunks - 1 else 0)

    @staticmethod
    def _plan_chunks(route_ids: np.ndarray, rows, in_f: int, caps: Dict[str, int]) -> list:
        """Input chunks [k0, k1) for one output group. A chunk is as long as the
        route table allows, but ends early where any row of the group would need
        more distinct routes than the tile codebook holds -- real tensors use a
        different route for almost every weight, so on them the codebook, not
        the route table, sets the chunk length."""
        share = int(caps.get("codebook_share", 1))  # tiles per codebook
        rows = list(rows)
        chunks, k0 = [], 0
        while k0 < in_f:
            seen: list[set[int]] = [set() for _ in range(0, len(rows), share)]
            k1 = k0
            while k1 < in_f and k1 - k0 < caps["route_depth"]:
                new: list[set[int]] = [set() for _ in seen]
                for t, j in enumerate(rows):
                    new[t // share].add(int(route_ids[j, k1]))
                if any(len(sn | nw) > caps["codebook_depth"] for sn, nw in zip(seen, new)):
                    break
                for sn, nw in zip(seen, new):
                    sn |= nw
                k1 += 1
            chunks.append((k0, k1))
            k0 = k1
        return chunks

    def _hw_linear(self, x: np.ndarray, compiled: Any) -> np.ndarray:
        """One activation vector through the tile grid: every row and input."""
        caps = self.hw_caps()
        if caps.get("datapath", "int8") == "bf16w":
            return self._hw_linear_bf16w(x, compiled, caps)
        x_arr = np.asarray(x)
        if not np.array_equal(x_arr, np.round(x_arr)) or np.abs(x_arr).max(initial=0) > 32767:
            raise ValueError(
                "the tile grid takes int16 activations (W8A16); quantize x before dispatch "
                "instead of letting it be truncated"
            )
        x16 = x_arr.astype(np.int16)
        resident = getattr(self, "_resident", {}).get(id(compiled))
        if resident is not None and resident.get("prog") is not None:
            return self._hw_linear_resident(x16, compiled, caps, resident)
        rails = self._hw_rails(compiled, caps)
        self._program_rails(rails, caps)
        if resident is not None:
            return self._hw_linear_resident(x16, compiled, caps, resident)
        if caps.get("weight_stream"):
            return self._hw_linear_streamed(x16, compiled, caps)
        return self._hw_linear_table(x16, compiled, caps) * float(getattr(compiled, "scale", 1.0))

    def _hw_linear_table(self, xq: np.ndarray, compiled: Any, caps: Dict[str, int]) -> np.ndarray:
        """Route-table hardware: per pass, each tile's codebook and route table
        over CSR, then the activations. Returns the raw per-row results."""
        out_f, in_f = int(compiled.out_features), int(compiled.in_features)
        route_ids = np.asarray(compiled.route_ids).reshape(out_f, -1)
        y = np.empty(out_f, dtype=np.float64)
        passes = 0
        for g0 in range(0, out_f, caps["num_tiles"]):
            rows = range(g0, min(g0 + caps["num_tiles"], out_f))
            n = len(rows)
            part = None
            chunks = self._plan_chunks(route_ids, rows, in_f, caps)
            for c_idx, (k0, k1) in enumerate(chunks):
                passes += 1
                self._program_pass(compiled, rows, k0, k1, caps)
                self.write_csr(REG_IN_FEATURES, k1 - k0)
                self.write_csr(REG_OUT_FEATURES, n)
                self.write_csr(REG_TILE_MASK, (1 << n) - 1)
                # The first chunk flushes Stage-A; later ones accumulate into it. The
                # last one clears it as Stage B reads it (a no-op on cards without it).
                self.write_csr(REG_CTRL, self._ctrl_word(c_idx, len(chunks)))
                self.stream_activations(xq[k0:k1])
                # Every pass streams its rows out; only the last holds the full
                # sum -- earlier ones are drained so the C2H queue stays empty.
                part = self.read_results(n, scale=1.0)
            y[g0 : g0 + n] = part
        self.last_dispatch = {"passes": passes, "output_groups": -(-out_f // caps["num_tiles"])}
        return y

    def _hw_linear_streamed(
        self, x16: np.ndarray, compiled: Any, caps: Dict[str, int], apply_scale: bool = True
    ) -> np.ndarray:
        """Weight-stream hardware (RailNetTop(weight_stream=True)): each s_axis
        beat carries the activation and one route id per tile, so nothing per
        weight goes over CSR -- the weights are a DMA stream, as they would be
        from on-card memory. When the tensor's distinct routes fit the tile
        codebook they are programmed once per dispatch and every output group
        is a single pass over all inputs; otherwise each chunk gets its own
        local codebook, as in the route-table path.

        A K-split card (``k_split`` = S > 1, RailNetTop k_split) sums each row in S parts:
        a pass takes num_tiles / S rows, ceil(in / S) beats, beat k carrying input
        p * ceil(in / S) + k for part p (0 past the end) and tile p * rows + r the route id
        of row r at that input -- the tiles of part 0 round each row's whole sum once."""
        self._sorted_codebook_ok(caps)
        out_f, in_f = int(compiled.out_features), int(compiled.in_features)
        if in_f > 0xFFFF:
            raise ValueError(f"{in_f} inputs exceed the 16-bit REG_IN_FEATURES")
        split = int(caps.get("k_split") or 1)
        tiles = caps["num_tiles"] // split  # rows a pass
        route_ids = np.asarray(compiled.route_ids).reshape(out_f, -1)
        used = np.unique(route_ids)
        global_cb = used.size <= caps["codebook_depth"]
        if split > 1 and not global_cb:
            raise ValueError("a K-split card needs the tensor's routes in one codebook")
        if global_cb:
            entries = [self._cb_entry(compiled, int(r), caps) for r in used]
            self._write_prog_block(None, 1, 0, entries, caps)
            local_ids = np.searchsorted(used, route_ids)
        no_route_table = dict(caps, route_depth=0xFFFF)

        y = np.empty(out_f, dtype=np.float64)
        passes = 0
        for g0 in range(0, out_f, tiles):
            rows = range(g0, min(g0 + tiles, out_f))
            n = len(rows)
            chunks = (
                [(0, in_f)]
                if global_cb
                else self._plan_chunks(route_ids, rows, in_f, no_route_table)
            )
            part = None
            for c_idx, (k0, k1) in enumerate(chunks):
                passes += 1
                if global_cb:
                    ids = local_ids[g0 : g0 + n, k0:k1]
                else:
                    ids = np.empty((n, k1 - k0), dtype=np.int64)
                    for t0, group, u, local in self._codebook_groups(route_ids, rows, k0, k1, caps):
                        entries = [self._cb_entry(compiled, int(r), caps) for r in u]
                        self._write_prog_block(t0, 1, 0, entries, caps)
                        ids[t0 : t0 + len(group)] = local
                length = _split_length(k1 - k0, split)  # a part's inputs: the pass's beats
                self.write_csr(REG_IN_FEATURES, length)
                self.write_csr(REG_OUT_FEATURES, n)
                self.write_csr(REG_TILE_MASK, (1 << n) - 1)
                self.write_csr(REG_CTRL, self._ctrl_word(c_idx, len(chunks)))
                xw = int(caps.get("act_w", 16))  # activation fields, then route_w bits a tile
                rw = int(caps.get("route_w", 16))
                beats = []
                for k in range(length):
                    word = 0
                    for p in range(split):
                        i = p * length + k  # part p's input this beat (none past the end)
                        if i >= k1 - k0:
                            continue
                        word |= (int(x16[k0 + i]) & ((1 << xw) - 1)) << (xw * p)
                        for t in range(n):
                            tile = p * tiles + t
                            word |= (int(ids[t, i]) & ((1 << rw) - 1)) << (xw * split + rw * tile)
                    beats.append(word)
                self._stream_words(beats)
                part = self.read_results(n, scale=1.0)
            y[g0 : g0 + n] = part
        self.last_dispatch = {
            "passes": passes,
            "output_groups": -(-out_f // tiles),
            "codebook": "global" if global_cb else "per-chunk",
        }
        return y * (float(getattr(compiled, "scale", 1.0)) if apply_scale else 1.0)

    # ---- BF16-weight hardware (RailNetTop(datapath="bf16w")) ------------------
    #
    # The tiles hold the tensor's own BF16 rails and compute the exact dot
    # product of the weights with block-fixed-point activations, rounded once to
    # float32 (hardware/rtl/bf16w_tile.py). The driver quantizes each activation
    # vector to act_w-bit integers with one power-of-two scale, programs the
    # rails as BF16 bits plus the layer's smallest rail exponent, and turns each
    # float32 result back into the output with two powers of two.

    @staticmethod
    def _hw_rails_bf16w(compiled: Any, caps: Dict[str, int]) -> tuple:
        """(rail bits, smallest rail exponent, format) for the exact-weight tiles, or a
        clear error. The format is the tensor's: BF16, or FP16 on a card whose tiles
        decode FP16 rails (``fp16_rails``); the bits are the rails' own, never rounded."""
        from railnet.runtime.bf16_tile_model import RAIL_FORMATS, f32_to_bf16_bits, rail_exp_base

        name = getattr(compiled, "tensor_name", getattr(compiled, "name", "tensor"))
        fmt = "fp16" if getattr(compiled, "dtype", "bf16") == "fp16" else "bf16"
        if fmt == "fp16" and not caps.get("fp16_rails"):
            raise ValueError(
                f"{name}: FP16 rails, but this card's exact tiles decode BF16 rails only "
                "(build it with fp16_rails=True)"
            )
        rails_f = np.asarray(compiled.rails_f64, dtype=np.float64)
        if fmt == "fp16":
            with np.errstate(over="ignore"):
                bits = rails_f.astype(np.float16).view(np.uint16)
            back = bits.view(np.float16).astype(np.float64)
        else:
            bits = f32_to_bf16_bits(rails_f.astype(np.float32))
            back = ((bits.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        if not np.all(np.isfinite(rails_f)) or not np.array_equal(back, rails_f):
            raise ValueError(
                f"{name}: rails are not {fmt.upper()} values; they would be rounded on the card"
            )
        if rails_f.size > caps["rails"] or rails_f.size > 1 << (int(caps["term_w"]) - 2):
            raise ValueError(f"{name}: {rails_f.size} rails, the tiles hold {caps['rails']}")
        base = rail_exp_base(bits, fmt)
        mant_bits, exp_bits, _ = RAIL_FORMATS[fmt]
        b64 = bits.astype(np.int64)
        live = (b64 & 0x7FFF) != 0  # zero rails add nothing and set no range
        e = np.maximum((b64[live] >> mant_bits) & ((1 << exp_bits) - 1), 1)
        if e.size and int(e.max()) - base > BF16W_SHIFT_MAX:
            raise ValueError(
                f"{name}: rails span {int(e.max()) - base} binades; the exact Stage B covers {BF16W_SHIFT_MAX}"
            )
        return bits, base, fmt

    def _set_rail_format(self, base: int, fmt: str, caps: Dict[str, int], force: bool) -> None:
        """REG_RAIL_EXP_BASE: the layer's exponent base in bits [0:8] and, on cards whose
        tiles take FP16 rails, FP16 in bit 8. ``force=False`` writes only when the
        format changes (a resident layer with an on-card program sends its base with
        PLAYER_GO), so a single-format model adds no writes."""
        fp16 = fmt == "fp16"
        if fp16 and not caps.get("fp16_rails"):
            raise ValueError("this card's exact tiles decode BF16 rails only")
        if force or fp16 != getattr(self, "_rail_fp16", False):
            self.write_csr(REG_RAIL_EXP_BASE, (int(base) & 0xFF) | (int(fp16) << 8))
            self._rail_fp16 = fp16

    @staticmethod
    def _block_fixed(x: np.ndarray, act_w: int) -> tuple:
        """x as act_w-bit integers times one power-of-two scale (round to nearest)."""
        from railnet.runtime.bf16_tile_model import block_fixed

        return block_fixed(x, act_w)

    @staticmethod
    def _card_batch(caps: Dict[str, Any]) -> int:
        """Tokens per weight pass (1 on a card built before batching, which reports 0)."""
        return int(caps.get("batch") or 1)

    def _hw_linear_bf16w(self, x: np.ndarray, compiled: Any, caps: Dict[str, int]) -> np.ndarray:
        from railnet.runtime.bf16_tile_model import rail_scale_exp

        batch = self._card_batch(caps)
        resident = getattr(self, "_resident", {}).get(id(compiled))
        if batch > 1:
            # a batched card takes B tokens per pass (fewer are padded with zeros), each with
            # its own block-fixed scale
            if resident is None:
                raise RuntimeError(
                    "a batched card runs resident layers only: load_resident(compiled) first"
                )
            xs = np.atleast_2d(np.asarray(x, dtype=np.float64))
            if xs.shape[0] > batch:
                raise ValueError(f"{xs.shape[0]} vectors for a card that takes {batch} per pass")
            q = [self._block_fixed(row, int(caps["act_w"])) for row in xs]
            xq = np.zeros((batch, xs.shape[1]), dtype=np.int64)
            xq[: xs.shape[0]] = np.stack([a for a, _ in q])
            x_scale = np.array([sc for _, sc in q], dtype=np.float64)[:, None]
        else:
            xq, x_scale = self._block_fixed(x, int(caps["act_w"]))
        if resident is not None:
            base = int(resident["rail_exp_base"])
            fmt = resident.get("rail_format", "bf16")
            if resident.get("prog") is None:
                self._write_prog_block(None, 2, 0, resident["rails"], caps)
                self._set_rail_format(base, fmt, caps, force=True)
            else:
                self._set_rail_format(base, fmt, caps, force=False)
            raw = self._hw_linear_resident(xq, compiled, caps, resident)
            f32 = (
                (raw.astype(np.int64) & 0xFFFFFFFF)
                .astype(np.uint32)
                .view(np.float32)
                .astype(np.float64)
            )
            y = f32 * 2.0 ** (base - rail_scale_exp(fmt))
            if batch > 1:
                y = y[: x_scale.shape[0]] * x_scale  # the padding tokens' rows dropped
                return y if np.ndim(x) == 2 else y[0]
            return y * x_scale
        if self._two_lane(caps):
            raise RuntimeError(
                "two-lane tiles run resident layers only (the driver places their bubbles "
                "when it loads a layer): load_resident(compiled) first"
            )
        if int(caps.get("resident_words", 0)):
            raise RuntimeError(
                "load_resident(compiled) first: this card fetches weights from its own memory"
            )
        bits, base, fmt = self._hw_rails_bf16w(compiled, caps)
        self._write_prog_block(None, 2, 0, [int(b) for b in bits], caps)
        self._set_rail_format(base, fmt, caps, force=True)
        if caps.get("weight_stream"):
            raw = self._hw_linear_streamed(xq, compiled, caps, apply_scale=False)
        else:
            raw = self._hw_linear_table(xq, compiled, caps)
        if self.read_csr(REG_STATUS) & 0x10:
            raise RuntimeError("the card flagged a rail outside its exponent range (range_error)")
        # Results arrive as 32-bit words holding float32 bits.
        f32 = (
            (raw.astype(np.int64) & 0xFFFFFFFF)
            .astype(np.uint32)
            .view(np.float32)
            .astype(np.float64)
        )
        return (
            f32
            * 2.0 ** (base - rail_scale_exp(fmt))
            * x_scale
            * float(getattr(compiled, "scale", 1.0))
        )

    def load_resident(self, compiled: Any) -> Dict[str, Any]:
        """Put a layer's route ids into card memory, once per model load.

        One word per (output group, input) packs the codebook address of every
        tile's row, so at inference the card fetches weights itself and the
        host sends only activations. Needs hardware with resident weight memory
        (ResidentWeightTop) and a tensor whose routes fit the tile codebook --
        true of every INT8 layer with a 256-entry codebook."""
        caps = self.hw_caps()
        if not int(caps.get("resident_words", 0)):
            raise RuntimeError("this hardware has no resident weight memory")
        if caps.get("abort") and not getattr(self, "_card_idled", False):
            # before a model's first layer: whatever a previous run left on the card (a
            # layer it never finished, results it never read) is aborted and dropped
            self._card_idled = True
            self.abort()
        bf16w = caps.get("datapath", "int8") == "bf16w"
        if bf16w:
            rails, exp_base, rail_format = self._hw_rails_bf16w(compiled, caps)
            self._check_acc_width(compiled, caps)
        else:
            rails = self._hw_rails(compiled, caps)
        out_f = int(compiled.out_features)
        route_ids = np.asarray(compiled.route_ids).reshape(out_f, -1)
        # A coded weight stream gives the codebook's lowest addresses the short codes: the
        # layer's most frequent routes go there (a stable order, so ties keep route order).
        # A two-term codebook (cb_side = S, hardware/rtl/bf16w_tile.py RouteDecoderN side)
        # holds the third terms of its last S entries: the layer's three-term routes go last.
        side = int(caps.get("cb_side") or 0) if bf16w else 0
        short = int(caps.get("route_code_short", 0))
        three = None
        if side:
            three = np.asarray(compiled.term_active, dtype=bool).sum(axis=1) >= 3
        used, local = _codebook_index(route_ids, bool(short), three=three, short=short)
        del route_ids
        entries = [self._cb_entry(compiled, int(r), caps) for r in used]
        in_f = int(compiled.in_features)
        bubbles = None
        if bf16w and self._two_lane(caps):
            # Two-lane tiles (hardware/rtl/bf16w_tile.py, acc_lanes): a route's third term
            # waits in a FIFO for a lane a later weight leaves free. Bubbles -- activation 0,
            # an empty codebook entry -- go where some row's FIFO would overflow and at the
            # end of the pass, the same in every row (railnet/runtime/defer_plan.py).
            n_terms = np.asarray(compiled.term_active, dtype=bool)[used].sum(axis=1)
            bubbles = plan_bubbles(_take(n_terms.astype(np.int8), local), int(caps["defer_depth"]))
        if side:
            entries, local, empty = self._side_layout(
                compiled, used, entries, local, three, short, side, caps, bubbles is not None
            )
        elif bubbles is not None:
            empty = len(entries)  # the empty entry, last
            entries.append(0)
        if bubbles is not None:
            local = np.insert(local, bubbles, empty, axis=1)
            in_f += len(bubbles)
        split = int(caps.get("k_split") or 1)
        out_words = out_f
        if split > 1:
            # K-split: a group's tiles are rows x parts -- tile p * rows + r holds row r's
            # inputs [p L, (p + 1) L) -- so the words are those of a tensor of groups x tiles
            # "rows" of L inputs each (address 0 past the end: its activation is 0)
            if bubbles is not None:
                raise ValueError("two-lane tiles and K-split are not combined")
            tiles, rows = int(caps["num_tiles"]), int(caps["num_tiles"]) // split
            length, groups = _split_length(in_f, split), -(-out_f // rows)
            virt = np.zeros((groups * tiles, length), dtype=np.asarray(local).dtype)
            for g in range(groups):
                for p in range(split):
                    seg = np.asarray(
                        local[g * rows : (g + 1) * rows, p * length : (p + 1) * length]
                    )
                    at = g * tiles + p * rows
                    virt[at : at + seg.shape[0], : seg.shape[1]] = seg
            local, out_words, in_f = virt, groups * tiles, length
        handle = self._load_resident_parts(
            id(compiled),
            out_words,
            in_f,
            local,
            rails,
            entries,
            caps,
            # the last group's tiles past the tensor's end: the empty entry on a two-lane
            # card (address 0 may be a three-term route, and a row of them fills the FIFO)
            pad_id=empty if bubbles is not None else 0,
        )
        handle["bubbles"] = bubbles
        handle["k_split"] = split
        if bf16w:
            handle["rail_exp_base"] = int(exp_base)
            handle["rail_format"] = rail_format
        return handle

    @staticmethod
    def _side_layout(compiled, used, entries, local, three, short, side, caps, empty_entry):
        """A two-term codebook's order (cb_side = S; hardware/rtl/bf16w_tile.py _SideBlocks):
        the layer's three-term routes among its 2^short most frequent first (the coded
        stream's short addresses, so they keep them), then the routes without a third term
        (and a two-lane card's empty entry), then the other three-term routes -- each block
        whole program words, padded with spare entries no weight uses, so the decoders learn
        where the blocks are from the writes and nothing follows the last. Moving a route
        within the short or the long addresses costs the coded stream nothing. Returns the
        entries, the weights' indices into them and the empty entry's index; refuses a layer
        whose three-term blocks need more than S side-table entries."""
        per = int(caps.get("prog_entries") or 1)
        tw = int(caps["term_w"])
        is3 = np.asarray(three, dtype=bool)[used]
        n_start = int(np.argmin(is3)) if not is3.all() else len(used)  # leading three-term
        n_end = int(is3[n_start:].sum())
        n_mid = len(used) - n_start - n_end
        spare3 = sum(1 << (tw * t + tw - 1) for t in range(3))  # three terms, never used
        pad_s, pad_e = -n_start % per, -n_end % per
        mid = [0] if empty_entry else []
        if n_end:  # the end block starts on a word
            mid += [0] * (-(n_start + pad_s + n_mid + len(mid)) % per)
        need = n_start + pad_s + n_end + pad_e
        if need > side:
            name = getattr(compiled, "name", "this layer")
            raise ValueError(
                f"{name} uses {n_start + n_end} routes of three terms ({need} side-table "
                f"entries with padding); this card's codebook side table holds {side} "
                f"(build it with cb_side >= {1 << (need - 1).bit_length()})"
            )
        local = np.asarray(local)
        # every weight's index past an insertion moves up by what was inserted before it
        shift = np.zeros(len(used) + 1, dtype=np.int64)
        shift[n_start:] += pad_s
        shift[n_start + n_mid :] += len(mid)
        if pad_s or mid:
            lut = (np.arange(len(used) + 1) + shift).astype(local.dtype)
            local = lut[local]
        entries = (
            entries[:n_start]
            + [spare3] * pad_s
            + entries[n_start : n_start + n_mid]
            + mid
            + entries[n_start + n_mid :]
            + [spare3] * pad_e
        )
        empty = n_start + pad_s + n_mid  # the first of ``mid``
        return entries, local, empty

    @staticmethod
    def _prog_slot_w(caps: Dict[str, Any]) -> int:
        """Bits a program word gives each entry (ResidentWeightTop.prog_slot_w): a codebook
        entry (27 bits on the INT8 card, term_w x lanes on the BF16-weight one) or a rail."""
        if caps.get("datapath", "int8") == "bf16w":
            return max(27, int(caps["term_w"]) * int(caps["lanes"]), 16)
        return 27

    def _check_acc_width(self, compiled: Any, caps: Dict[str, Any]) -> None:
        """Refuse a layer whose rail sums need wider Stage A accumulators than the card's tiles
        have (acc_w in the capability registers; 48 on a card built before the field): such a
        layer would wrap silently. Counted from the routes (railnet/compiler/acc_width.py)."""
        if not hasattr(compiled, "term_rail"):
            return
        have = int(caps.get("acc_w") or LEGACY_ACC_W)
        merge = self._two_lane(caps)
        cached = getattr(compiled, "_acc_bits_needed", None)
        if cached is None or cached[0] != merge:
            from railnet.compiler.acc_width import acc_bits_from_terms

            shape = (int(compiled.out_features), int(compiled.in_features))
            got = acc_bits_from_terms(
                compiled.route_ids,
                compiled.term_rail,
                compiled.term_active,
                shape,
                rails=int(getattr(compiled, "rail_count", 0)) or None,
                merge_lanes=merge,
            )
            cached = (merge, int(got["acc_bits"]))
            compiled._acc_bits_needed = cached
        if cached[1] > have:
            name = getattr(compiled, "tensor_name", getattr(compiled, "name", "tensor"))
            raise ValueError(
                f"{name}: its rail sums need {cached[1]}-bit Stage A accumulators; this card's "
                f"tiles have {have} (build it with acc_w >= {cached[1]})"
            )

    @staticmethod
    def _two_lane(caps: Dict[str, Any]) -> bool:
        """The card's tiles have fewer accumulator lanes than route terms (acc_lanes)."""
        return bool(caps.get("acc_lanes")) and int(caps["acc_lanes"]) < int(caps["lanes"])

    def _load_resident_parts(
        self,
        key: Any,
        out_f: int,
        in_f: int,
        local: np.ndarray,
        rails: np.ndarray,
        entries: list,
        caps: Dict[str, int],
        pad_id: int = 0,
    ) -> Dict[str, Any]:
        """Load one layer given its codebook-local route index (out_f x in_f),
        integer rails and codebook words; ``key`` names it for dispatch. The last output
        group's tiles past the tensor's end get codebook address ``pad_id``."""
        capacity = int(caps.get("resident_words", 0))
        if len(entries) > caps["codebook_depth"]:
            raise ValueError(
                f"{len(entries)} distinct routes do not fit the {caps['codebook_depth']}-entry "
                "codebook; resident weights need the whole layer's routes in it"
            )
        if in_f > caps.get("x_depth", 0):
            raise ValueError(
                f"{in_f} inputs exceed the {caps.get('x_depth')}-entry activation buffer"
            )
        local = np.asarray(local)
        if not np.issubdtype(local.dtype, np.integer):
            local = local.astype(np.int64)
        local = local.reshape(out_f, in_f)
        tiles = caps["num_tiles"]
        rw = int(caps.get("route_w", 16))  # bits per route id in a weight word
        if len(entries) > 1 << rw:
            raise ValueError(f"{len(entries)} codebook entries need more than {rw}-bit route ids")
        groups = -(-out_f // tiles)
        if not hasattr(self, "_resident"):
            self._resident, self._resident_next = {}, 0
        base = self._resident_next
        code_short = int(caps.get("route_code_short", 0))
        sequencer = bool(caps.get("layer_sequencer")) and self._bridge_dma
        # the stream's beats: group by group, input by input, every tile's codebook address
        # (rows past the tensor's end send address pad_id)
        beats = np.full(
            (groups * in_f, tiles),
            int(pad_id),
            dtype=np.result_type(local.dtype, np.min_scalar_type(int(pad_id))),
        )
        for g in range(groups):
            rows = local[g * tiles : (g + 1) * tiles]
            beats[g * in_f : (g + 1) * in_f, : rows.shape[0]] = rows.T
        if code_short and sequencer and self.bridge is not None:
            # Two-level coded stream (hardware/rtl/route_code.py), which only the layer
            # sequencer runs (dispatch_linear's path on a DMA bridge): each address as
            # 0 + code_short bits (below 2^code_short) or 1 + rw bits, packed across words.
            # The card decodes it in front of the core -- with route_code_groups > 1, one
            # decoder per group of tiles, each on its own stream, stored one after another.
            code_groups = int(caps.get("route_code_groups") or 1)
            if code_groups > 1:
                streams = encode_groups_words(beats, tiles, code_groups, rw, code_short, rw * tiles)
            else:
                streams = [encode_stream_words(beats, tiles, rw, code_short, rw * tiles)]
            code_lens = [len(st) for st in streams]
            words = np.concatenate(streams)  # (words, 32-bit parts), what load_words takes
            del streams
        else:
            # one word per beat: tile t's address at bits [t * rw, (t + 1) * rw)
            code_short = 0
            code_lens = []
            words = pack_beats_words(beats, tiles, rw)
        del beats, local
        if base + len(words) > capacity:
            raise MemoryError(
                f"layer needs {len(words)} weight words, {capacity - base} left of {capacity}"
            )
        next_free = base + len(words)
        if not hasattr(self.bridge, "load_words"):
            raise NotImplementedError(
                "loading weights into card memory needs a bridge with load_words: "
                "railnet.runtime.card_dma.CardDmaBridge over the board's DmaTransport "
                "(docs/CARD_INTERFACE.md), or the RTL co-simulation. The XDMA path and "
                "LitePCIeBridge's legacy methods follow the old route-table wrapper, which "
                "has no card memory."
            )
        self.write_csr(REG_LOAD_ADDR, base)
        self.bridge.load_words(words, timeout=self.timeout)
        handle = {
            "base": base,
            "groups": groups,
            "in_features": in_f,
            "entries": list(entries),
            "rails": [int(r) for r in rails],
            "words": len(words),
            "code_short": code_short,  # 0: one word per (group, input)
            "code_lens": code_lens,  # coded: each decoder group's stream, in words
            "prog": None,
        }
        if caps.get("prog_engine"):
            # The layer's rails, then its codebook, in card program memory: at
            # inference the on-card engine programs the tiles from here.
            rail_mask = 0xFFFF if caps.get("datapath", "int8") == "bf16w" else 0xFF
            rail_entries = [int(r) & rail_mask for r in rails]
            per = int(caps.get("prog_entries") or 1)
            if per > 1:
                # the engine writes ``per`` entries a cycle from one program word: the rails
                # packed ``per`` to a word, then the codebook from the next word on
                # (hardware/rtl/resident.py, prog_entries)
                slot = self._prog_slot_w(caps)
                image = _pack_entries(rail_entries, per, slot) + _pack_entries(
                    [int(e) for e in entries], per, slot
                )
            else:
                image = rail_entries + [int(e) for e in entries]
            if caps.get("prog_port") == "external":
                # Program words in card memory right after the layer's weights, loaded
                # the same way (a host DMA into card DRAM); the engine reads them back
                # through the weight port, so the program store is as large as card
                # memory and every layer of a model stays resident.
                pbase = next_free
                if pbase + len(image) > capacity:
                    raise MemoryError(
                        f"layer program needs {len(image)} words, {capacity - pbase} left of {capacity}"
                    )
                self.write_csr(REG_LOAD_ADDR, pbase)
                self.bridge.load_words(image, timeout=self.timeout)
                next_free = pbase + len(image)
            else:
                if not hasattr(self, "_prog_next"):
                    self._prog_next = 0
                pbase = self._prog_next
                if pbase + len(image) > int(caps.get("prog_words", 0)):
                    raise MemoryError(
                        f"layer program needs {len(image)} words, "
                        f"{int(caps.get('prog_words', 0)) - pbase} left"
                    )
                self.write_csr(REG_LOAD_TARGET, 1)
                self.write_csr(REG_LOAD_ADDR, pbase)
                self.bridge.load_words(image, timeout=self.timeout)
                self.write_csr(REG_LOAD_TARGET, 0)
                self._prog_next = pbase + len(image)
            if len(rails) >= 1 << PLAYER_RAILS_W or len(entries) >= 1 << PLAYER_CODEBOOK_W:
                raise ValueError(
                    f"{len(rails)} rails / {len(entries)} codebook entries: REG_PLAYER_GO holds "
                    f"at most {(1 << PLAYER_RAILS_W) - 1} / {(1 << PLAYER_CODEBOOK_W) - 1}"
                )
            handle["prog"] = {"base": pbase, "rails": len(rails), "codebook": len(entries)}
        self._resident[key] = handle
        self._resident_next = next_free
        return handle

    def _hw_linear_resident(
        self,
        x16: np.ndarray,
        compiled: Any,
        caps: Dict[str, int],
        handle: Dict[str, Any],
        topk: bool = False,
    ) -> np.ndarray:
        """Resident weights: codebook once, then per output group only a few
        CSR writes. The first group streams the activations and records them on
        the card; the rest replay them, so the host sends x once per layer.

        ``topk``: the card's top-k unit takes the layer's results and the card returns
        its 2k words (row id, result) instead (REG_TOPK; layer sequencer only)."""
        bubbles = handle.get("bubbles")
        if bubbles is not None and len(bubbles):
            # the layer's bubbles, as loaded: an activation of 0 at each (load_resident)
            x16 = np.insert(np.asarray(x16), bubbles, 0, axis=-1)
        out_f, in_f = int(compiled.out_features), int(handle["in_features"])
        split = int(handle.get("k_split") or 1)
        tiles = caps["num_tiles"] // split  # a group's rows
        if split > 1:  # an input slot's S beats: part 0's input k, part 1's, ... (0 past the end)
            x_in = np.asarray(x16)
            padded = np.zeros(split * in_f, dtype=x_in.dtype)
            padded[: x_in.shape[-1]] = x_in
            x16 = padded.reshape(split, in_f).T.reshape(-1)
        prog = handle.get("prog")
        if prog is not None:
            for offset, value in self._load_writes(handle, caps, getattr(self, "_next_up", None)):
                self.write_csr(offset, value)
        else:
            self._write_prog_block(None, 1, 0, handle["entries"], caps)
        groups = -(-out_f // tiles)
        scale = np.asarray(getattr(compiled, "scale", 1.0), dtype=np.float64)
        batch = self._card_batch(caps)
        if batch > 1:
            # (B, in_f) -> beats input by input, the B tokens of each input in a row
            if x16.shape != (batch, in_f):
                raise ValueError(f"a batched pass takes ({batch}, {in_f}) activations")
            x16 = np.ascontiguousarray(np.asarray(x16).T).reshape(-1)
        if caps.get("layer_sequencer") and self._bridge_dma and self.bridge is not None:
            # The card runs every output group itself; the host streams the
            # activations once and collects all out_features results. No
            # per-group writes and no status polling.
            for offset, value in self._sequencer_writes(out_f, handle, tiles, topk):
                self.write_csr(offset, value)
            n_words = (2 * int(caps["topk"]) if topk else out_f) * batch
            try:
                self.bridge.stream_activations(x16, timeout=self.timeout)
                y = self.bridge.read_results(n_words, scale=1.0, timeout=self.timeout)
            except TimeoutError as exc:
                raise self._stuck(exc, in_f, batch) from exc
            if topk:
                self.last_dispatch = {"passes": groups, "output_groups": groups, "topk": True}
                return np.asarray(y, dtype=np.float64)
            self.last_dispatch = {
                "passes": groups,
                "output_groups": groups,
                "codebook": "on-card engine" if prog is not None else "global",
                "activations_sent_once": True,
                "sequencer": True,
                "tokens_per_pass": batch,
            }
            y = np.asarray(y, dtype=np.float64)
            if batch > 1:
                y = self._unbatch(y, out_f, tiles, batch)
            return y * scale

        if topk:
            raise RuntimeError("the top-k unit runs with the on-card layer sequencer")
        if handle.get("code_short"):
            raise RuntimeError("a coded weight stream needs the on-card layer sequencer")
        y = np.empty((batch, out_f), dtype=np.float64)
        for g, g0 in enumerate(range(0, out_f, tiles)):
            n = min(tiles, out_f - g0)
            self.write_csr(REG_WEIGHT_BASE, handle["base"] + g * in_f)
            self.write_csr(REG_IN_FEATURES, in_f)
            self.write_csr(REG_OUT_FEATURES, n)
            self.write_csr(REG_TILE_MASK, (1 << n) - 1)
            self.write_csr(REG_X_MODE, X_MODE_RECORD if g == 0 else X_MODE_REPLAY)
            self.write_csr(REG_CTRL, self._ctrl_word(0, 1))  # one chunk: start + clear
            if g == 0:
                self.stream_activations(x16, in_features=in_f)
            # a group's results: token 0's n rows, then token 1's, ...
            y[:, g0 : g0 + n] = self.read_results(n * batch, scale=1.0).reshape(batch, n)
        self.last_dispatch = {
            "passes": -(-out_f // tiles),
            "output_groups": -(-out_f // tiles),
            "codebook": "on-card engine" if prog is not None else "global",
            "activations_sent_once": True,
            "tokens_per_pass": batch,
        }
        return (y if batch > 1 else y[0]) * scale

    def _load_writes(
        self, handle: Dict[str, Any], caps: Dict[str, Any], next_compiled: Any
    ) -> list:
        """A resident layer's programming-engine writes: its own load -- or, given the layer
        that runs next on a card with ``prog_overlap``, the bank swap to this one's
        (loaded under the layer before) and the next one's load into the other bank."""
        if next_compiled is not None:
            if not caps.get("prog_overlap"):
                raise RuntimeError("this card loads codebooks between layers (prog_overlap 0)")
            nxt = getattr(self, "_resident", {}).get(id(next_compiled))
            if nxt is None or nxt.get("prog") is None:
                raise RuntimeError("load_resident(next_compiled) first")
            return [(REG_CTRL, CTRL_AUTO_SWAP | CTRL_SWAP), *self._player_writes(nxt)]
        if caps.get("prog_overlap"):  # auto-swap off: loaded into the bank the tiles read
            return [(REG_CTRL, 0), *self._player_writes(handle)]
        return self._player_writes(handle)

    @staticmethod
    def _player_writes(handle: Dict[str, Any]) -> list:
        """The programming engine's two writes: it copies a resident layer's rails and
        codebook from card memory into every tile and holds off further writes until done."""
        prog = handle["prog"]
        return [
            (REG_PLAYER_BASE, prog["base"]),
            # bits [24:32]: the BF16-weight grid's rail exponent base (ignored by INT8 tiles)
            (
                REG_PLAYER_GO,
                prog["rails"]
                | (prog["codebook"] << PLAYER_RAILS_W)
                | ((int(handle.get("rail_exp_base", 0)) & 0xFF) << 24),
            ),
        ]

    @staticmethod
    def _sequencer_writes(out_f: int, handle: Dict[str, Any], tiles: int, topk: bool) -> list:
        """The on-card layer sequencer's writes for a resident layer: it runs every output
        group itself."""
        groups = -(-out_f // tiles)
        last_n = out_f - (groups - 1) * tiles
        coded = bool(handle.get("code_short"))
        writes = [
            (REG_WEIGHT_BASE, handle["base"]),
            (REG_IN_FEATURES, int(handle["in_features"])),
            (REG_SEQ_SHAPE, (groups & 0xFFFF) | ((last_n & 0xFF) << 16) | (int(coded) << 24)),
        ]
        # a coded stream's length in words, which the card cannot work out itself: the
        # later decoder groups' first, then group 0's with the go
        lens = handle.get("code_lens") or [handle["words"]]
        if coded:
            writes += [(REG_CODE_LEN + 4 * g, n) for g, n in enumerate(lens[1:])]
        if topk:
            writes.append((REG_TOPK, out_f))
        writes.append((REG_SEQ_GO, lens[0] if coded else 1))
        return writes

    def resident_dispatch(
        self, compiled: Any, topk: bool = False, next_compiled: Any = None
    ) -> Dict[str, Any]:
        """What the card's own layer sequencer needs to run a resident layer as
        ``dispatch_linear`` does (hardware/rtl/layer_card.py): the register writes in order
        -- the rail format, the programming engine's two, the sequencer's -- then a stream of
        ``beats`` words (the 32-bit block-fixed activations with an activation of 0 inserted
        at each of ``bubbles``, ``np.insert`` positions) and ``rows`` results back, float32
        times 2^(the activations' exponent + ``exp_offset``). ``topk``: through the card's
        top-k unit, whose 2k words (row id, value) come back instead
        (``dispatch_linear_topk``).

        ``next_compiled`` (a card with ``prog_overlap``): the layer run after this one,
        whose rails and codebook the engine loads into the other bank while this one runs
        -- this layer's were loaded under the one before (or by ``resident_preload``), so
        its writes swap the banks (CTRL, held until that load is done) instead of loading
        them, then start the next one's load. Every layer of a cycle of them (a token's
        layers, the last one's next the first) dispatched so, after ``resident_preload``
        of the first, runs with no codebook load between layers."""
        from railnet.runtime.bf16_tile_model import rail_scale_exp

        caps = self.hw_caps()
        handle = getattr(self, "_resident", {}).get(id(compiled))
        if handle is None:
            raise RuntimeError("load_resident(compiled) first")
        if (
            caps.get("datapath") != "bf16w"
            or handle.get("prog") is None
            or not caps.get("layer_sequencer")
        ):
            raise RuntimeError(
                "the card dispatches a layer itself on the exact card with its programming "
                "engine and layer sequencer"
            )
        # a batched card: the same writes; its dispatcher sends an input's B activations in
        # one beat (the card's wide port), so ``beats`` and ``rows`` are a token's
        base, fmt = int(handle["rail_exp_base"]), handle.get("rail_format", "bf16")
        writes = [(REG_RAIL_EXP_BASE, (base & 0xFF) | (int(fmt == "fp16") << 8))]
        writes += self._load_writes(handle, caps, next_compiled)
        out_f = int(compiled.out_features)
        if topk and not int(caps.get("topk") or 0):
            raise RuntimeError("this card has no top-k unit (caps topk = 0)")
        # K-split: a group is num_tiles / S rows; the sequencer sends an input slot's S parts
        # in one beat (LayerSeq k_split), so ``beats`` is a part's length
        rows_a_group = int(caps["num_tiles"]) // int(handle.get("k_split") or 1)
        writes += self._sequencer_writes(out_f, handle, rows_a_group, topk)
        bubbles = handle.get("bubbles")
        return {
            "writes": writes,
            "bubbles": [] if bubbles is None else [int(b) for b in bubbles],
            "beats": int(handle["in_features"]),
            "rows": 2 * int(caps["topk"]) if topk else out_f,
            "exp_offset": base - rail_scale_exp(fmt),
        }

    def resident_preload(self, compiled: Any) -> list:
        """The register writes that load ``compiled``'s rails and codebook into the bank the
        tiles do not read (a card with ``prog_overlap``): before the first layer of a cycle
        dispatched with ``resident_dispatch(..., next_compiled=)``, and again after an
        abort. The last, a CTRL write, is held until the load is done."""
        if not self.hw_caps().get("prog_overlap"):
            raise RuntimeError("this card loads codebooks between layers (prog_overlap 0)")
        handle = getattr(self, "_resident", {}).get(id(compiled))
        if handle is None or handle.get("prog") is None:
            raise RuntimeError("load_resident(compiled) first")
        return [
            (REG_CTRL, CTRL_AUTO_SWAP),
            *self._player_writes(handle),
            (REG_CTRL, CTRL_AUTO_SWAP),
        ]

    @staticmethod
    def _unbatch(y: np.ndarray, out_f: int, tiles: int, batch: int) -> np.ndarray:
        """A batched layer's results as they come off the card -- per output group, token 0's
        rows, then token 1's, ... -- as (batch, out_f)."""
        out = np.empty((batch, out_f), dtype=np.float64)
        pos = 0
        for g0 in range(0, out_f, tiles):
            n = min(tiles, out_f - g0)
            out[:, g0 : g0 + n] = y[pos : pos + n * batch].reshape(batch, n)
            pos += n * batch
        return out

    # ---- card images (railnet.artifacts.card_image) ----------------------

    def load_card_image(self, image: Any) -> list:
        """Load every linear of a card image (path or CardImage) into card
        memory; returns the layer names, which dispatch_layer takes."""
        from railnet.artifacts.card_image import CardImage

        if not isinstance(image, CardImage):
            image = CardImage(str(image))
        caps = self.hw_caps()
        if not int(caps.get("resident_words", 0)):
            raise RuntimeError("card images need hardware with resident weight memory")
        if not hasattr(self, "_card_layers"):
            self._card_layers = {}
        for name in image.names:
            layer = image.layer(name)
            if layer.rails.size > caps["rails"]:
                raise ValueError(
                    f"{name}: {layer.rails.size} rails, the palette holds {caps['rails']}"
                )
            self._load_resident_parts(
                name,
                layer.out_features,
                layer.in_features,
                layer.index,
                layer.rails,
                [int(w) for w in layer.codebook],
                caps,
            )
            self._card_layers[name] = layer
        return image.names

    def dispatch_layer(self, name: str, x: np.ndarray, dequantize: bool = True) -> np.ndarray:
        """One activation vector (or a batch) through a loaded card-image layer.

        ``dequantize=False`` returns the card's int32 results as integers, before the
        per-row weight scale (railnet.runtime.card_device applies the scales itself)."""
        layer = self._card_layers[name]
        handle = self._resident[name]
        caps = self.hw_caps()
        x_arr = np.asarray(x)
        if x_arr.ndim == 2:
            return np.stack([self.dispatch_layer(name, r, dequantize) for r in x_arr])
        if not np.array_equal(x_arr, np.round(x_arr)) or np.abs(x_arr).max(initial=0) > 32767:
            raise ValueError("the tile grid takes int16 activations (W8A16); quantize x first")
        if handle.get("prog") is None:
            self._program_rails(np.asarray(handle["rails"]), caps)
        if dequantize:
            return self._hw_linear_resident(x_arr.astype(np.int16), layer, caps, handle)
        unscaled = SimpleNamespace(
            out_features=layer.out_features, in_features=layer.in_features, scale=1.0
        )
        y = self._hw_linear_resident(x_arr.astype(np.int16), unscaled, caps, handle)
        return y.astype(np.int64)

    def _stream_words(self, words: list) -> None:
        """Full-width weight-stream beats to the H2C stream."""
        if not (self._bridge_dma and hasattr(self.bridge, "stream_words")):
            raise NotImplementedError(
                "weight-stream beats are only implemented for bridges with stream_words "
                "(the RTL co-simulation); a LitePCIe/XDMA card needs a DMA beat-width converter"
            )
        self.bridge.stream_words(words, timeout=self.timeout)

    def stream_activations(self, x: np.ndarray, in_features: Optional[int] = None) -> None:
        """Stream input activation vector into accelerator via AXI4-Stream DMA (H2C).
        ``in_features``: the inputs per pass when it is not len(x) (a batched card takes
        B beats per input)."""
        self.write_csr(REG_IN_FEATURES, len(x) if in_features is None else int(in_features))
        if not self.is_hardware:
            self.bridge.stream_activations(x)
            return

        # Hardware path: handle backend-specific DMA
        if self._bridge_dma and self.bridge is not None:
            # LitePCIeBridge handles chunking internally
            try:
                self.bridge.stream_activations(x, timeout=self.timeout)
            except Exception as e:
                self.last_error = str(e)
                self.dma_stats["errors"] += 1
                raise
            return

        # XDMA path (legacy route-table wrapper): chunked bulk write via h2c char dev
        x_int16 = np.asarray(x, dtype=np.int16)
        x_dma = x_int16.astype(np.uint32).tobytes()
        # Chunk into dma_chunk to avoid PCIe TLP overflow (max 4KB)
        if self._fd_h2c is None:
            raise RuntimeError("XDMA H2C channel not open")
        with self._lock:
            total = len(x_dma)
            offset = 0
            t0 = time.monotonic()
            while offset < total:
                chunk = x_dma[offset : offset + self.dma_chunk]
                try:
                    n = os.write(self._fd_h2c, chunk)
                    if n != len(chunk):
                        self.dma_stats["errors"] += 1
                        raise RuntimeError(f"XDMA H2C short write {n} != {len(chunk)}")
                    offset += n
                except Exception as e:
                    self.dma_stats["errors"] += 1
                    self.last_error = str(e)
                    raise RuntimeError(f"XDMA H2C DMA failed: {e}") from e
                if time.monotonic() - t0 > self.timeout:
                    self.dma_stats["errors"] += 1
                    raise TimeoutError(f"XDMA H2C DMA timeout after {self.timeout}s")
            self.dma_stats["ops"] += 1

    def read_results(self, num_outputs: int, scale: float = 1.0) -> np.ndarray:
        """Collect output activation vector from accelerator via AXI4-Stream DMA (C2H)."""
        self.write_csr(REG_OUT_FEATURES, num_outputs)
        if not self.is_hardware:
            return self.bridge.read_results(num_outputs, scale=scale)

        if self._bridge_dma and self.bridge is not None:
            # LitePCIe path handles polling internally, but we still wait for done
            t0 = time.monotonic()
            while True:
                status = self.read_csr(REG_STATUS)
                if status & 0x2:  # done
                    break
                if time.monotonic() - t0 > self.timeout:
                    self.soft_reset()
                    raise TimeoutError(
                        f"RailNet PCIe hardware execution timed out (>{self.timeout}s) - soft-reset issued"
                    )
                time.sleep(0.001)
            try:
                return self.bridge.read_results(num_outputs, scale=scale, timeout=self.timeout)
            except Exception as e:
                self.last_error = str(e)
                self.dma_stats["errors"] += 1
                raise

        # XDMA hardware path with done polling
        t0 = time.monotonic()
        while True:
            status = self.read_csr(REG_STATUS)
            if status & 0x2:  # done
                break
            if time.monotonic() - t0 > self.timeout:
                self.soft_reset()
                self.dma_stats["errors"] += 1
                raise TimeoutError(
                    f"RailNet PCIe hardware execution timed out (>{self.timeout}s) - soft-reset issued"
                )
            time.sleep(0.001)

        if self._fd_c2h is None:
            raise RuntimeError("XDMA C2H channel not open")
        with self._lock:
            expected = num_outputs * 4
            buf = bytearray()
            t0 = time.monotonic()
            while len(buf) < expected:
                try:
                    chunk = os.read(self._fd_c2h, expected - len(buf))
                    if not chunk:
                        if time.monotonic() - t0 > self.timeout:
                            self.dma_stats["errors"] += 1
                            raise TimeoutError(f"XDMA C2H DMA timeout after {self.timeout}s")
                        time.sleep(0.001)
                        continue
                    buf.extend(chunk)
                except Exception as e:
                    self.dma_stats["errors"] += 1
                    self.last_error = str(e)
                    raise RuntimeError(f"XDMA C2H DMA failed: {e}") from e
                if time.monotonic() - t0 > self.timeout:
                    raise TimeoutError(f"XDMA C2H DMA timeout after {self.timeout}s")
            self.dma_stats["ops"] += 1
            results = np.frombuffer(bytes(buf), dtype=np.int32).astype(np.float64)
            return results * scale

    def dispatch_linear_topk(self, x: np.ndarray, compiled: Any) -> tuple | list:
        """A resident BF16-weight layer whose results stay on the card: its top-k unit
        returns the k largest (caps ``topk``) -- ``(ids, values)``, largest first, the
        values exactly ``dispatch_linear``'s (railnet/runtime/card_lm_head.py: the LM head
        on the card). One activation vector; on a batched card (caps ``batch`` = B) a
        (B, in) array, and a list of B such pairs back (a unit a token)."""
        from railnet.runtime.bf16_tile_model import rail_scale_exp

        caps = self.hw_caps()
        if not int(caps.get("topk") or 0):
            raise RuntimeError("this card has no top-k unit (caps topk = 0)")
        if caps.get("datapath") != "bf16w":
            raise RuntimeError("the top-k unit takes the exact card's float32 results (bf16w)")
        resident = getattr(self, "_resident", {}).get(id(compiled))
        if resident is None or resident.get("prog") is None:
            raise RuntimeError("load_resident(compiled) first, with the on-card engine")
        batch = self._card_batch(caps)
        xs = np.asarray(x, dtype=np.float64)
        if batch > 1:
            if xs.shape != (batch, xs.shape[-1]):
                raise ValueError(f"a batched card's top-k takes ({batch}, in) activations")
            q = [self._block_fixed(row, int(caps["act_w"])) for row in xs]
            xq = np.stack([a for a, _ in q])
            scales = [sc for _, sc in q]
        else:
            xq, sc = self._block_fixed(xs.reshape(-1), int(caps["act_w"]))
            scales = [sc]
        base = int(resident["rail_exp_base"])
        fmt = resident.get("rail_format", "bf16")
        self._set_rail_format(base, fmt, caps, force=False)
        raw = self._hw_linear_resident(xq, compiled, caps, resident, topk=True)
        words = (raw.astype(np.int64) & 0xFFFFFFFF).astype(np.uint32)
        k2 = 2 * int(caps["topk"])
        out = []
        for t, x_scale in enumerate(scales):  # token by token
            w = words[t * k2 : (t + 1) * k2]
            id_words, val_words = w[0::2], w[1::2]
            filled = (id_words >> 31).astype(bool)
            ids = (id_words & ((1 << TOPK_ID_W) - 1)).astype(np.int64)[filled]
            vals = val_words.view(np.float32).astype(np.float64)[filled]
            out.append((ids, vals * 2.0 ** (base - rail_scale_exp(fmt)) * x_scale))
        return out if batch > 1 else out[0]

    def dispatch_linear(
        self, x: np.ndarray, compiled: Any, next_compiled: Any = None
    ) -> np.ndarray:
        """Execute linear projection on the hardware accelerator.

        Supports both 1D (in_features,) and 2D (batch, in_features) activations.

        Args:
            x: Input activation tensor.
            compiled: CompiledTensor instance.
            next_compiled: a card with ``prog_overlap``, both resident: the layer
                dispatched next, whose codebook loads while this one runs
                (``resident_dispatch``; ``resident_preload`` the first of a cycle).

        Returns:
            Output tensor matching input batch shape.
        """
        if next_compiled is not None:
            if np.ndim(x) != 1:
                raise ValueError("a codebook loads under one vector's dispatch at a time")
            self._next_up = next_compiled
            try:
                return self.dispatch_linear(x, compiled)
            finally:
                self._next_up = None
        x_arr = np.asarray(x)
        if x_arr.ndim == 2:
            out = np.empty((x_arr.shape[0], compiled.out_features), dtype=np.float64)
            batch = self._card_batch(self.hw_caps()) if self.is_hardware else 1
            if batch > 1:
                # a batched card: B vectors per weight pass
                for r0 in range(0, x_arr.shape[0], batch):
                    out[r0 : r0 + batch] = self._hw_linear(x_arr[r0 : r0 + batch], compiled)
                return out
            for r in range(x_arr.shape[0]):
                out[r] = self._dispatch_single_vector(x_arr[r], compiled)
            return out
        return self._dispatch_single_vector(x_arr, compiled)

    def _dispatch_single_vector(self, x: np.ndarray, compiled: Any) -> np.ndarray:
        if not self.is_hardware:
            if not self.bridge.auto_swap_en:
                self.bridge.program_tensor(compiled)
            elif self.bridge.programmed_weights.get(self.bridge.active_bank) is None:
                self.bridge.program_tensor(compiled, bank=self.bridge.active_bank)
            return self.bridge.dma_transfer(x)

        return self._hw_linear(x, compiled)

    def get_cycle_count(self) -> int:
        return self.read_csr(REG_CYCLE_COUNT)

    def enable_double_buffering(self) -> None:
        """Enable ping-pong double-buffering and autonomous hardware bank swapping."""
        ctrl = self.read_csr(REG_CTRL)
        self.write_csr(REG_CTRL, ctrl | 32)  # bit 5 = auto_swap_en

    def prefetch_layer(self, compiled: Any) -> None:
        """Preload the next layer into the inactive background bank and arm the swap."""
        with self._lock:
            if not self.is_hardware:
                target_bank = 1 - self.bridge.active_bank if self.bridge.auto_swap_en else 0
                self.bridge.program_tensor(compiled, bank=target_bank)
                ctrl = self.read_csr(REG_CTRL)
                self.write_csr(REG_CTRL, ctrl | 16)  # bit 4 = arm_next_bank
            else:
                self.program_layer(compiled)
                ctrl = self.read_csr(REG_CTRL)
                self.write_csr(REG_CTRL, ctrl | 16)

    def start_prefetch_worker(self) -> None:
        """Launch background worker thread for asynchronous layer prefetching."""
        if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
            return
        self._prefetch_queue = queue.Queue()
        self._prefetch_stop = threading.Event()
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_worker_loop,
            args=(self._prefetch_queue, self._prefetch_stop),
            daemon=True,
            name="RailNetPrefetchWorker",
        )
        self._prefetch_thread.start()

    def queue_prefetch(self, compiled: Any) -> None:
        """Enqueue next layer tensor for background preloading."""
        if self._prefetch_queue is None:
            self.start_prefetch_worker()
        assert self._prefetch_queue is not None
        self._prefetch_queue.put(compiled)

    def _prefetch_worker_loop(self, jobs: queue.Queue, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                compiled = jobs.get(timeout=0.05)
                self.prefetch_layer(compiled)
                jobs.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self.last_error = str(e)
                self.dma_stats["errors"] += 1
                continue

    def stop_prefetch_worker(self) -> None:
        """Terminate the background prefetch thread."""
        if self._prefetch_stop is not None:
            self._prefetch_stop.set()
        if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=1.0)

    def close(self):
        self.stop_prefetch_worker()
        # Close LitePCIe bridge if present
        if self.bridge is not None and hasattr(self.bridge, "close"):
            try:
                self.bridge.close()
            except Exception:
                pass
        if self.is_hardware:
            with self._lock:
                for fd_attr in ("_fd_user", "_fd_h2c", "_fd_c2h"):
                    fd = getattr(self, fd_attr, None)
                    if fd is not None:
                        try:
                            os.close(fd)
                        except Exception:
                            pass
                        setattr(self, fd_attr, None)
