"""The Acorn board top's PCIe path in simulation, with the stock LitePCIe driver's DMA rings.

``RailNetAcornSoC`` (hardware/fpga/boards/railnet_acorn.py) puts the exact card behind
LitePCIe: BAR0 register access through the SoC bus, two DMA channels whose streams are
framed for the stock kernel driver's whole buffers (FrameGate / FramePad), and a loader
that writes card memory. ``RailNetBoardSim`` is that SoC with the parts that need a board
replaced -- the PCIe hard IP by a TLP-level port, the DDR3 by the card-memory model of
hardware/rtl/verilator_sim.py -- and everything else the same gateware: LitePCIe's
endpoint, its BAR0 master, the DMA engines with their descriptor tables, the MSI block, the
LiteX bus and CSR banks, the framing, the loader and the card itself
(``add_railnet_card``). It is compiled with Verilator, card included.

On the host side (``BoardSimHost``): host memory and a root complex at the TLP level (the
endpoint's reads answered with completions, split and reordered as a root complex may;
from LitePCIe's own test model, hardware/fpga/litepcie_model.py), and a model of the stock
LitePCIe kernel driver (software/kernel/main.c): its DMA rings of ``DMA_BUFFER_COUNT``
buffers, the descriptor tables it programs, loop mode, its interrupt handler and its
read() / write() with their counters, underflow and overflow. ``LitePCIeCardTransport``
(railnet/runtime/litepcie_card.py) runs over it unchanged, and the driver over that.

SIMULATED: no PCIe link layer, hard IP or DDR3; register writes are posted TLPs, reads
round trips; the root complex answers at once unless given a latency.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

BUILD = Path(__file__).resolve().parent / "build" / "board_sim"
TOP = "railnet_board_sim"
ROOT_ID = 0x100
ENDPOINT_ID = 0x400


def _gateware(
    card_verilog: str,
    card_params: dict,
    data_width: int = 128,
    address_width: int = 32,
    frame_trailer: bool = True,
):
    """The simulation SoC (LiteX), elaborated: ``(soc, ios)``."""
    from litedram.common import LiteDRAMNativePort
    from litepcie.common import get_bar_mask, msi_layout, phy_layout
    from litex.build.generic_platform import GenericPlatform
    from litex.gen import LiteXModule
    from litex.soc.integration.soc_core import SoCMini
    from litex.soc.interconnect import stream
    from migen import ClockDomain, Signal

    from hardware.fpga.boards.railnet_acorn import add_railnet_card, stride_bits

    class SimPCIePHY(LiteXModule):
        """The PCIe PHY's interface to LitePCIe's endpoint, as ports: TLP beats in
        (``source``) and out (``sink``), and the MSI requests."""

        endianness = "big"  # as S7PCIEPHY

        def __init__(self, data_width, bar0_size=0x20000):
            self.data_width = data_width
            self.id = Signal(16, reset=ENDPOINT_ID)
            self.bar0_size = bar0_size
            self.bar0_mask = get_bar_mask(bar0_size)
            self.max_request_size = Signal(16, reset=512)
            self.max_payload_size = Signal(16, reset=128)  # S7PCIEPHY's are negotiated
            self.source = stream.Endpoint(phy_layout(data_width))
            self.sink = stream.Endpoint(phy_layout(data_width))
            self.msi = stream.Endpoint(msi_layout())
            self.cd_pcie = ClockDomain()  # add_pcie names it in a timing constraint

    class SimCRG(LiteXModule):
        def __init__(self):
            self.cd_sys = ClockDomain()
            self.cd_railnet = ClockDomain()

    class SimPlatform(GenericPlatform):
        def add_false_path_constraint(self, a, b):  # no timing here
            pass

    class RailNetBoardSim(SoCMini):
        mem_map = {"csr": 0x00000000}

        def __init__(self):
            platform = SimPlatform("sim", [])
            SoCMini.__init__(self, platform, clk_freq=100e6, ident="", ident_version=False)
            self.crg = SimCRG()
            self.pcie_phy = SimPCIePHY(data_width)
            card_irq = Signal()
            self.add_pcie(
                phy=self.pcie_phy,
                ndmas=2,
                address_width=address_width,
                msis={"RAILNET_CARD": card_irq},
            )
            stride = stride_bits(int(card_params["WORD_W"]))
            self.load_port = LiteDRAMNativePort("write", address_width=32, data_width=stride)
            self.card = add_railnet_card(
                self, card_verilog, card_params, self.load_port, frame_trailer
            )
            self.comb += card_irq.eq(self.card["irq"])

    soc = RailNetBoardSim()
    phy, lp, card = soc.pcie_phy, soc.load_port, soc.card
    named = {}

    def port(name, sig, out):
        p = Signal(len(sig), name=name)
        soc.comb += sig.eq(p) if not out else p.eq(sig)
        named[name] = (p, out)

    # TLPs host -> endpoint (rx) and endpoint -> host (tx); MSI requests
    for f in ("valid", "last", "dat", "be"):
        port(f"rx_{f}", getattr(phy.source, f), False)
    port("rx_ready", phy.source.ready, True)
    for f in ("valid", "last", "dat", "be"):
        port(f"tx_{f}", getattr(phy.sink, f), True)
    port("tx_ready", phy.sink.ready, False)
    port("msi_valid", phy.msi.valid, True)
    port("msi_ready", phy.msi.ready, False)
    # card memory: the card's reads (core clock) and the loader's writes (sys clock)
    for name in ("w_req_addr", "w_req_valid", "w_resp_data", "w_resp_valid", "w_req_ready"):
        port(name, card[name], name in ("w_req_addr", "w_req_valid"))
    for f, out in (("valid", True), ("ready", False), ("addr", True), ("we", True)):
        port(f"ld_cmd_{f}", getattr(lp.cmd, f), out)
    for f, out in (("valid", True), ("ready", False), ("data", True)):
        port(f"ld_wdata_{f}", getattr(lp.wdata, f), out)
    ios = {p for p, _out in named.values()}
    ios |= {soc.crg.cd_sys.clk, soc.crg.cd_sys.rst, soc.crg.cd_railnet.clk}
    ios |= {soc.crg.cd_railnet.rst}
    return soc, ios


_HARNESS = r"""
#include "V__TOP__.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>

template <typename T> static inline void setw(T& p, const uint32_t* w, int n) {
    if constexpr (sizeof(T) <= 4) p = (T)w[0];
    else p = (T)((uint64_t)w[0] | ((uint64_t)(n > 1 ? w[1] : 0) << 32));
}
template <std::size_t N> static inline void setw(VlWide<N>& p, const uint32_t* w, int n) {
    for (std::size_t i = 0; i < N; i++) p[i] = (int)i < n ? w[i] : 0;
}
template <typename T> static inline void getw(const T& p, uint32_t* w, int n) {
    uint64_t v = (uint64_t)p;
    w[0] = (uint32_t)v;
    if (n > 1) w[1] = (uint32_t)(v >> 32);
    for (int i = 2; i < n; i++) w[i] = 0;
}
template <std::size_t N> static inline void getw(const VlWide<N>& p, uint32_t* w, int n) {
    for (int i = 0; i < n; i++) w[i] = i < (int)N ? p[i] : 0;
}

static const int DW = __DW__;       // 32-bit words per TLP beat
static const int WW = __WW__;       // 32-bit words per card-memory word
static const int SW = __SW__;       // 32-bit words per loader word (the stride)
static const uint64_t SYS_P = __SYS_P__, CORE_P = __CORE_P__;

struct Beat { uint32_t dat[DW]; uint32_t be; int last; };
struct Sim {
    VerilatedContext* ctx;
    V__TOP__* t;
    uint64_t cycles = 0, core_cycles = 0, t_sys = 0, t_core = 0;
    std::vector<uint32_t> dram;
    std::deque<std::pair<uint64_t, uint64_t>> q;  // card reads: (due core cycle, address)
    int latency = 12;
    std::deque<std::pair<uint64_t, Beat>> rx;     // host -> endpoint beats, due host cycle
    std::vector<uint32_t> tx;                     // the TLP being received, in dwords
    std::vector<uint32_t> txbe, txbe_last;        // its beats' byte enables | last << 16
    std::deque<uint64_t> ld_addr;
    uint64_t dram_reads = 0, dram_writes = 0, msis = 0;
    int trace = 0;
    uint32_t zero[WW] = {0};
};

static const uint32_t* dram_word(Sim* s, uint64_t a) {
    if ((a + 1) * WW > s->dram.size()) return s->zero;
    return &s->dram[a * WW];
}

// one rising edge of whichever clocks are due (sys and core edges at the same time together)
static int edge(Sim* s) {
    V__TOP__* t = s->t;
    bool core_now = s->t_core <= s->t_sys, sys_now = s->t_sys <= s->t_core;
    bool popped = false;
    int event = 0;
    if (core_now) {  // the card's memory port, on the core clock (verilator_sim.py)
        t->w_req_ready = 1;
        t->eval();
        if (t->w_req_valid) {
            s->q.push_back({s->core_cycles + s->latency, (uint64_t)t->w_req_addr});
            s->dram_reads++;
        }
        if (!s->q.empty() && s->q.front().first <= s->core_cycles) {
            t->w_resp_valid = 1;
            setw(t->w_resp_data, dram_word(s, s->q.front().second), WW);
            popped = true;
        } else {
            t->w_resp_valid = 0;
        }
    }
    if (sys_now) {
        // host -> endpoint: the next beat when it is due
        bool have = !s->rx.empty() && s->rx.front().first <= s->cycles;
        t->rx_valid = have;
        if (have) {
            const Beat& b = s->rx.front().second;
            setw(t->rx_dat, b.dat, DW);
            t->rx_be = b.be;
            t->rx_last = b.last;
        }
        t->tx_ready = 1;
        t->msi_ready = 1;
        t->ld_cmd_ready = 1;
        t->ld_wdata_ready = 1;
        t->eval();
        if (have && t->rx_ready) s->rx.pop_front();
        if (t->tx_valid) {  // endpoint -> host: whole dwords by their byte enables
            uint32_t w[DW];
            getw(t->tx_dat, w, DW);
            for (int i = 0; i < DW; i++)
                if (((t->tx_be >> (4 * i)) & 0xF) == 0xF) s->tx.push_back(w[i]);
            s->txbe.push_back((uint32_t)t->tx_be | ((uint32_t)t->tx_last << 16));
            if (s->trace) {
                fprintf(stderr, "tx %llu be=%04x last=%d", (unsigned long long)s->cycles,
                        (unsigned)t->tx_be, (int)t->tx_last);
                for (int i = DW - 1; i >= 0; i--) fprintf(stderr, " %08x", w[i]);
                fprintf(stderr, "\n");
            }
            if (t->tx_last) event |= 1;
        }
        if (t->msi_valid) { s->msis++; event |= 2; }
        if (t->ld_cmd_valid) s->ld_addr.push_back((uint64_t)t->ld_cmd_addr);
        if (t->ld_wdata_valid && !s->ld_addr.empty()) {
            uint64_t a = s->ld_addr.front();
            s->ld_addr.pop_front();
            uint32_t w[SW];
            getw(t->ld_wdata_data, w, SW);
            if ((a + 1) * WW > s->dram.size()) s->dram.resize((a + 1) * WW, 0);
            std::memcpy(&s->dram[a * WW], w, WW * sizeof(uint32_t));
            s->dram_writes++;
        }
    }
    if (core_now) t->railnet_clk = 1;
    if (sys_now) t->sys_clk = 1;
    t->eval();
    t->railnet_clk = 0;
    t->sys_clk = 0;
    t->eval();
    if (core_now) {
        if (popped) s->q.pop_front();
        s->core_cycles++;
        s->t_core += CORE_P;
    }
    if (sys_now) {
        s->cycles++;
        s->t_sys += SYS_P;
        event |= 4;
    }
    return event;
}

extern "C" {

void* bs_new(int latency) {
    Sim* s = new Sim();
    s->ctx = new VerilatedContext();
    s->t = new V__TOP__(s->ctx);
    s->latency = latency;
    s->t->sys_rst = 1;
    s->t->railnet_rst = 1;
    for (int i = 0; i < 16; i++) edge(s);
    s->t->sys_rst = 0;
    s->t->railnet_rst = 0;
    s->cycles = 0;
    s->core_cycles = 0;
    s->tx.clear();
    return s;
}

void bs_free(void* p) {
    Sim* s = (Sim*)p;
    s->t->final();
    delete s->t;
    delete s->ctx;
    delete s;
}

uint64_t bs_cycles(void* p) { return ((Sim*)p)->cycles; }
void bs_trace(void* p, int on) { ((Sim*)p)->trace = on; }
uint64_t bs_core_cycles(void* p) { return ((Sim*)p)->core_cycles; }
uint64_t bs_dram_reads(void* p) { return ((Sim*)p)->dram_reads; }
uint64_t bs_dram_writes(void* p) { return ((Sim*)p)->dram_writes; }

// A TLP to the endpoint (dwords, in the order the PHY model packs them), due after delay.
void bs_send(void* p, const uint32_t* dw, uint64_t n, uint64_t delay) {
    Sim* s = (Sim*)p;
    uint64_t due = s->cycles + delay;
    if (!s->rx.empty() && s->rx.back().first > due) due = s->rx.back().first;
    for (uint64_t k = 0; k < n; k += DW) {
        Beat b;
        b.be = 0;
        for (int i = 0; i < DW; i++) {
            b.dat[i] = k + i < n ? dw[k + i] : 0;
            if (k + i < n) b.be |= 0xFu << (4 * i);
        }
        b.last = k + DW >= n;
        s->rx.push_back({due, b});
    }
}

// Run up to max_cycles sys cycles; stop after a cycle that completed a TLP from the endpoint
// (returned in out, its length in *n; 1) or carried an MSI (2). 0: the cycles ran out.
int bs_run(void* p, uint64_t max_cycles, uint32_t* out, uint64_t cap, uint64_t* n) {
    Sim* s = (Sim*)p;
    *n = 0;
    for (uint64_t k = 0; k < max_cycles;) {
        int ev = edge(s);
        if (ev & 4) k++;
        int r = 0;
        if (ev & 1) {
            uint64_t m = s->tx.size() < cap ? s->tx.size() : cap;
            std::memcpy(out, s->tx.data(), m * sizeof(uint32_t));
            *n = m;
            s->tx.clear();
            s->txbe_last.swap(s->txbe);
            s->txbe.clear();
            r |= 1;
        }
        if (ev & 2) r |= 2;
        if (r) return r;
    }
    return 0;
}

uint64_t bs_txbe(void* p, uint32_t* out, uint64_t cap) {  // the last TLP's beats (debug)
    Sim* s = (Sim*)p;
    uint64_t m = s->txbe_last.size() < cap ? s->txbe_last.size() : cap;
    std::memcpy(out, s->txbe_last.data(), m * sizeof(uint32_t));
    return m;
}

void bs_dram_write(void* p, uint64_t addr, const uint32_t* w, uint64_t n) {
    Sim* s = (Sim*)p;
    if ((addr + n) * WW > s->dram.size()) s->dram.resize((addr + n) * WW, 0);
    std::memcpy(&s->dram[addr * WW], w, n * WW * sizeof(uint32_t));
}

void bs_dram_read(void* p, uint64_t addr, uint32_t* w, uint64_t n) {
    Sim* s = (Sim*)p;
    for (uint64_t i = 0; i < n * WW; i++) {
        uint64_t j = addr * WW + i;
        w[i] = j < s->dram.size() ? s->dram[j] : 0;
    }
}

}
"""


def build(
    card_kwargs: dict,
    data_width: int = 128,
    clocks=(10, 13),
    address_width: int = 32,
    frame_trailer: bool = True,
    jobs: int | None = None,
):
    """Export the card, build the simulation SoC around it and compile both with Verilator;
    returns ``(library, csr.csv path, card params)``. Cached by a hash of the sources."""
    import contextlib

    from litex.soc.integration.export import get_csr_csv

    from hardware.rtl.export import export_card_verilog

    if shutil.which("verilator") is None:
        raise RuntimeError("verilator is not installed")
    tmp = BUILD / "export"
    tmp.mkdir(parents=True, exist_ok=True)
    card_v = tmp / "railnet_card_top.v"
    params = export_card_verilog(out_path=str(card_v), **card_kwargs)
    soc, ios = _gateware(str(card_v), params, data_width, address_width, frame_trailer)
    from litex.gen.fhdl.verilog import convert

    with contextlib.redirect_stdout(open(os.devnull, "w")):
        soc.finalize()
        verilog = str(convert(soc, ios=ios, name=TOP, platform=soc.platform))
    csr = get_csr_csv(soc.csr_regions, soc.constants, soc.mem_regions)
    ww = -(-int(params["WORD_W"]) // 32)
    sw = len(soc.load_port.wdata.data) // 32
    harness = (
        _HARNESS.replace("__TOP__", TOP)
        .replace("__DW__", str(data_width // 32))
        .replace("__WW__", str(ww))
        .replace("__SW__", str(max(sw, ww)))
        .replace("__SYS_P__", str(int(clocks[0])))
        .replace("__CORE_P__", str(int(clocks[1])))
    )
    card_src = card_v.read_text(encoding="utf-8")
    # LiteX stamps its Verilog with the time it was written: not part of the key
    stable = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", "", verilog)
    key = hashlib.sha1((stable + card_src + harness).encode()).hexdigest()[:16]
    out = BUILD / key
    lib = out / "librailnet_board_sim.so"
    if not lib.exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / "top.v").write_text(verilog, encoding="utf-8")
        (out / "card.v").write_text(card_src, encoding="utf-8")
        (out / "harness.cpp").write_text(harness, encoding="utf-8")
        jobs = jobs or max(1, (os.cpu_count() or 2) // 2)
        subprocess.run(
            ["verilator", "--cc", "top.v", "card.v", "--top-module", TOP, "--prefix", f"V{TOP}"]
            + ["-O3", "--x-assign", "0", "--x-initial", "0", "--noassert", "-Wno-fatal"]
            + ["-Wno-lint", "-Wno-style", "--build", "-j", str(jobs)]
            + ["-CFLAGS", "-fPIC -O2 -std=c++17"],
            cwd=out,
            check=True,
            capture_output=True,
        )
        root = subprocess.run(
            ["verilator", "--getenv", "VERILATOR_ROOT"], capture_output=True, text=True, check=True
        ).stdout.strip()
        inc, obj = Path(root) / "include", out / "obj_dir"
        subprocess.run(
            ["g++", "-shared", "-fPIC", "-O2", "-std=c++17", f"-I{obj}", f"-I{inc}"]
            + [f"-I{inc / 'vltstd'}", "harness.cpp", str(obj / f"V{TOP}__ALL.a")]
            + [str(obj / "libverilated.a"), "-lpthread", "-latomic", "-o", lib.name],
            cwd=out,
            check=True,
            capture_output=True,
        )
    (out / "csr.csv").write_text(csr, encoding="utf-8")
    (out / "card.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return lib, out / "csr.csv", params


# ---- the host: memory, root complex, the stock kernel driver --------------------------------


class HostMemory:
    """The host's DMA memory: byte regions at bus addresses (the CPU's little-endian view)."""

    def __init__(self):
        self.regions: list[tuple[int, np.ndarray]] = []

    def alloc(self, base: int, nbytes: int) -> np.ndarray:
        buf = np.zeros(nbytes, dtype=np.uint8)
        self.regions.append((base, buf))
        return buf

    def _at(self, addr: int, nbytes: int) -> tuple[np.ndarray, int]:
        for base, buf in self.regions:
            if base <= addr and addr + nbytes <= base + len(buf):
                return buf, addr - base
        raise RuntimeError(f"DMA to unmapped host memory {addr:#x} (+{nbytes})")

    def read(self, addr: int, nbytes: int) -> bytes:
        buf, off = self._at(addr, nbytes)
        return buf[off : off + nbytes].tobytes()

    def write(self, addr: int, data: bytes) -> None:
        buf, off = self._at(addr, len(data))
        buf[off : off + len(data)] = np.frombuffer(data, dtype=np.uint8)


def _dws(data: bytes) -> list[int]:
    """Payload bytes as TLP dwords: byte 0 in the dword's top bits (PCIe's byte order, as the
    7-series PHY presents it; LitePCIe's endpoint is built for it: endianness "big")."""
    return list(np.frombuffer(data, dtype=">u4").astype(np.int64))


def _bytes(dws) -> bytes:
    return np.asarray(dws, dtype=np.int64).astype(">u4").tobytes()


class BoardSim:
    """The simulated board (``build``) and the host's root complex: memory reads answered
    with completions after ``cpl_latency`` (+ up to ``cpl_jitter``) cycles, split in 64, 128
    or 256-byte pieces and reordered across requests as a root complex may; memory writes
    into ``mem``; register access as TLPs to BAR0; MSIs to ``irq_handler``."""

    def __init__(
        self,
        card_kwargs: dict,
        dram_latency: int = 12,
        cpl_latency: int = 60,
        cpl_jitter: int = 40,
        seed: int = 0,
        clocks=(10, 13),
        data_width: int = 128,
        address_width: int = 32,
        frame_trailer: bool = True,
    ):
        import random

        from hardware.fpga.litepcie_model import Chipset

        lib, csr_csv, self.params = build(
            card_kwargs,
            data_width=data_width,
            clocks=clocks,
            address_width=address_width,
            frame_trailer=frame_trailer,
        )
        self.address_width = address_width
        self.csr_csv = str(csr_csv)
        L = self._lib = ctypes.CDLL(str(lib))
        u32p, u64 = ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64
        L.bs_new.restype = ctypes.c_void_p
        L.bs_new.argtypes = [ctypes.c_int]
        L.bs_free.argtypes = [ctypes.c_void_p]
        for name in ("bs_cycles", "bs_core_cycles", "bs_dram_reads", "bs_dram_writes"):
            getattr(L, name).restype = u64
            getattr(L, name).argtypes = [ctypes.c_void_p]
        L.bs_send.argtypes = [ctypes.c_void_p, u32p, u64, u64]
        L.bs_run.restype = ctypes.c_int
        L.bs_run.argtypes = [ctypes.c_void_p, u64, u32p, u64, ctypes.POINTER(u64)]
        L.bs_dram_write.argtypes = [ctypes.c_void_p, u64, u32p, u64]
        L.bs_dram_read.argtypes = [ctypes.c_void_p, u64, u32p, u64]
        self._sim = L.bs_new(int(dram_latency))
        self._out = np.zeros(4096, dtype=np.uint32)
        self._n = u64(0)
        self.mem = HostMemory()
        self.rng = random.Random(seed)
        self.chipset = Chipset(None, ROOT_ID, rng=self.rng)
        self.cpl_latency, self.cpl_jitter = int(cpl_latency), int(cpl_jitter)
        self._pending: list = []  # heap of (due cycle, order, completion dwords)
        self._order = 0
        self._tag = 0
        self._reads: dict[int, Optional[int]] = {}
        self.irq_handler = None
        self._in_irq = False
        self._msis = 0
        self.stats = {"dma_reads": 0, "dma_writes": 0, "mmio_writes": 0, "mmio_reads": 0}
        self.stats.update(msis=0)

    @property
    def cycles(self) -> int:
        return int(self._lib.bs_cycles(self._sim))

    @property
    def core_cycles(self) -> int:
        return int(self._lib.bs_core_cycles(self._sim))

    def close(self) -> None:
        if getattr(self, "_sim", None):
            self._lib.bs_free(self._sim)
            self._sim = None

    def _send(self, dwords) -> None:
        a = np.asarray(dwords, dtype=np.uint32)
        self._lib.bs_send(self._sim, a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(a), 0)

    def _on_tlp(self, dwords) -> None:
        import heapq

        from hardware.fpga.litepcie_model import CPLD, RD32, RD64, WR32, WR64, parse_dwords

        msg = parse_dwords(dwords)
        if isinstance(msg, (RD32, RD64)):  # the endpoint reads host memory
            self.stats["dma_reads"] += 1
            nbytes = msg.length * 4
            data = _dws(self.mem.read(msg.address, nbytes))
            self.chipset.cmp(msg.requester_id, data, byte_count=nbytes, tag=msg.tag)
            due = self.cycles + self.cpl_latency + self.rng.randint(0, self.cpl_jitter)
            pieces, self.chipset.cmp_queue = self.chipset.cmp_queue, []
            for _tag, cpl in pieces:
                heapq.heappush(self._pending, (due, self._order, cpl))
                self._order += 1
        elif isinstance(msg, (WR32, WR64)):  # the endpoint writes host memory
            self.stats["dma_writes"] += 1
            self.mem.write(msg.address, _bytes(msg.data))
        elif isinstance(msg, CPLD) and msg.tag in self._reads:  # a register read's answer
            self._reads[msg.tag] = int(msg.data[0])
        else:
            raise RuntimeError(f"unexpected TLP from the endpoint: {type(msg).__name__}")

    def run(self, max_cycles: int, until=None) -> bool:
        """Run up to ``max_cycles`` cycles, answering the endpoint; True once ``until()``."""
        import heapq

        end = self.cycles + int(max_cycles)
        while True:
            if until is not None and until():
                return True
            now = self.cycles
            if now >= end:
                return False
            while self._pending and self._pending[0][0] <= now:
                self._send(heapq.heappop(self._pending)[2])
            budget = end - now
            if self._pending:
                budget = max(1, min(budget, self._pending[0][0] - now))
            r = self._lib.bs_run(
                self._sim,
                budget,
                self._out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(self._out),
                ctypes.byref(self._n),
            )
            if r & 1:
                self._on_tlp([int(v) for v in self._out[: self._n.value]])
            if r & 2:
                self._msis += 1
                self.stats["msis"] += 1
            while self._msis and not self._in_irq and self.irq_handler is not None:
                self._msis -= 1
                self._in_irq = True
                try:
                    self.irq_handler()
                finally:
                    self._in_irq = False

    # BAR0 register access: posted writes, reads waiting for their completion
    def mmio_write(self, addr: int, value: int) -> None:
        from hardware.fpga.litepcie_model import WR32

        wr = WR32()
        wr.fmt, wr.type, wr.length, wr.first_be = 0b10, 0, 1, 0xF
        wr.address, wr.requester_id = int(addr), ROOT_ID
        self._send(wr.encode_dwords(_dws(int(value & 0xFFFFFFFF).to_bytes(4, "little"))))
        self.stats["mmio_writes"] += 1

    def mmio_read(self, addr: int, max_cycles: int = 100_000) -> int:
        from hardware.fpga.litepcie_model import RD32

        tag = self._tag = (self._tag + 1) % 32
        rd = RD32()
        rd.fmt, rd.type, rd.length, rd.first_be = 0b00, 0, 1, 0xF
        rd.address, rd.requester_id, rd.tag = int(addr), ROOT_ID, tag
        self._reads[tag] = None
        self._send(rd.encode_dwords())
        self.stats["mmio_reads"] += 1
        if not self.run(max_cycles, until=lambda: self._reads[tag] is not None):
            raise TimeoutError(f"register read at BAR0 {addr:#x}: no completion")
        dw = self._reads.pop(tag)
        return int.from_bytes(_bytes([dw]), "little")


class SimLitePCIeKernel:
    """The stock LitePCIe kernel driver (software/kernel/main.c) over a ``BoardSim``: per DMA
    channel a reader ring (host -> card) and a writer ring (card -> host) of
    ``buffer_count`` buffers of ``buffer_size`` bytes in host memory, their descriptor tables
    programmed in loop mode as litepcie_dma_{reader,writer}_start does (an interrupt every
    ``buffers_per_irq`` buffers), the interrupt handler's counter updates from the tables'
    loop status, and read() / write() / poll() / ioctl() with main.c's conditions -- the
    ring-overflow and underflow losses and poll()'s ``hw - sw > 2`` for POLLIN included.

    ``ops()`` gives the system calls railnet/runtime/litepcie_card.py makes, so its
    ``_LitePCIeChannel`` runs unchanged over this model. Time: a blocking call runs the
    simulation; ``cycles_per_ms`` sets how long a poll() timeout waits in cycles;
    ``syscall_cycles`` runs before each read() and write() (a slow host)."""

    O_NONBLOCK = os.O_NONBLOCK

    def __init__(
        self,
        board: BoardSim,
        buffer_count: int = 256,
        buffer_size: int = 8192,
        buffers_per_irq: int = 1,
        channels: int = 2,
        cycles_per_ms: int = 20_000,
        syscall_cycles: int = 0,
        max_block_cycles: int = 50_000_000,
        high_rings: bool = False,
    ):
        """``high_rings``: the odd channels' rings above 4 GB (a 64-bit DMA mask lets the
        kernel place coherent buffers anywhere); otherwise all below."""
        from railnet.runtime.litepcie_card import read_csr_map

        self.b = board
        self.count, self.size, self.per_irq = buffer_count, buffer_size, buffers_per_irq
        self.cycles_per_ms = int(cycles_per_ms)
        self.syscall_cycles = int(syscall_cycles)
        self.max_block_cycles = int(max_block_cycles)
        self.csr = read_csr_map(board.csr_csv)
        self.consts = _csr_constants(board.csr_csv)
        self.chans = []
        for c in range(channels):
            ch = {"index": c, "reader": [], "writer": []}
            for kind, region in (("reader", 0), ("writer", 1)):
                base = 0x1_0000_0000 if high_rings and c % 2 else 0x4000_0000
                base += region * 0x1000_0000
                base += c * 0x0100_0000
                ring = board.mem.alloc(base, buffer_count * buffer_size)
                ch[kind] = [base + i * buffer_size for i in range(buffer_count)]
                ch[kind + "_ring"] = ring
                ch[kind + "_hw"] = ch[kind + "_hw_last"] = ch[kind + "_sw"] = 0
                ch[kind + "_enable"] = 0
                ch[kind + "_irq"] = int(self.consts[f"pcie_dma{c}_{kind}_interrupt"])
            self.chans.append(ch)
        self.fds: dict[int, tuple[int, int]] = {}  # fd -> (channel, flags)
        self._next_fd = 100
        self.lost = {"underflows": 0, "overflows": 0}
        board.irq_handler = self.interrupt

    # register access as litepcie_readl / litepcie_writel (CSR_BASE 0: BAR0 offsets)
    def writel(self, addr: int, value: int) -> None:
        self.b.mmio_write(addr, value)

    def readl(self, addr: int) -> int:
        return self.b.mmio_read(addr)

    def _r(self, c: int, kind: str, reg: str) -> int:
        return self.csr[f"pcie_dma{c}_{kind}_{reg}"]

    def _dma_start(self, c: int, kind: str) -> None:
        """litepcie_dma_reader_start / litepcie_dma_writer_start."""
        ch = self.chans[c]
        self.writel(self._r(c, kind, "enable"), 0)
        self.writel(self._r(c, kind, "table_reset"), 1)
        self.writel(self._r(c, kind, "table_loop_prog_n"), 0)
        for i, addr in enumerate(ch[kind]):
            irq_disable = 0 if i % self.per_irq == 0 else 1 << 24
            self.writel(self._r(c, kind, "table_value"), (1 << 25) | irq_disable | self.size)
            self.writel(self._r(c, kind, "table_value") + 4, addr & 0xFFFFFFFF)
            self.writel(self._r(c, kind, "table_we"), addr >> 32)
        self.writel(self._r(c, kind, "table_loop_prog_n"), 1)
        ch[kind + "_hw"] = ch[kind + "_hw_last"] = ch[kind + "_sw"] = 0
        self.writel(self._r(c, kind, "enable"), 1)

    def _enable_interrupt(self, n: int) -> None:
        addr = self.csr["pcie_msi_enable"]
        self.writel(addr, self.readl(addr) | (1 << n))

    def interrupt(self) -> None:
        """litepcie_interrupt: the counters from the tables' loop status, then clear."""
        vector = self.readl(self.csr["pcie_msi_vector"]) & self.readl(self.csr["pcie_msi_enable"])
        clear = 0
        for ch in self.chans:
            for kind in ("reader", "writer"):
                if vector & (1 << ch[kind + "_irq"]):
                    status = self.readl(self._r(ch["index"], kind, "table_loop_status"))
                    hw = ch[kind + "_hw"] & ((~(self.count - 1) << 16) & 0xFFFFFFFFFFFF0000)
                    hw |= (status >> 16) * self.count + (status & 0xFFFF)
                    if ch[kind + "_hw_last"] > hw:
                        hw += 1 << ((self.count.bit_length() - 1) + 16)
                    ch[kind + "_hw"] = ch[kind + "_hw_last"] = hw
                    clear |= 1 << ch[kind + "_irq"]
        self.writel(self.csr["pcie_msi_clear"], clear)

    def _block(self, cond, what: str) -> None:
        if not self.b.run(self.max_block_cycles, until=cond):
            raise TimeoutError(f"simulated {what} blocked for {self.max_block_cycles} cycles")

    def _syscall(self) -> None:
        if self.syscall_cycles:
            self.b.run(self.syscall_cycles)

    # ---- the system calls -------------------------------------------------------------
    def open(self, path: str, flags: int = 0) -> int:
        c = int(str(path).rstrip("/").split("litepcie")[-1])
        fd = self._next_fd
        self._next_fd += 1
        self.fds[fd] = (c, flags)
        return fd

    def close(self, fd: int) -> None:
        self.fds.pop(fd, None)

    def ioctl(self, fd: int, code: int, buf: bytearray) -> None:
        import struct

        from railnet.runtime import litepcie_card as lc

        ch = self.chans[self.fds[fd][0]]
        if code == lc.IOCTL_REG:
            addr, val, is_write = struct.unpack_from("<IIB", buf)
            if is_write:
                self.writel(addr, val)
            else:
                struct.pack_into("<I", buf, 4, self.readl(addr))
        elif code in (lc.IOCTL_DMA_READER, lc.IOCTL_DMA_WRITER):
            kind = "reader" if code == lc.IOCTL_DMA_READER else "writer"
            enable = buf[0]
            if enable != ch[kind + "_enable"]:
                if not enable:
                    raise NotImplementedError("stopping a DMA is not modelled")
                self._dma_start(ch["index"], kind)
                self._enable_interrupt(ch[kind + "_irq"])
            ch[kind + "_enable"] = enable
            struct.pack_into("<qq", buf, 8, ch[kind + "_hw"], ch[kind + "_sw"])
        else:
            raise NotImplementedError(f"ioctl {code:#x}")

    def poll(self, fd: int, events: int, timeout_ms: int) -> int:
        """litepcie_poll's mask, waiting up to ``timeout_ms`` (simulated) for it."""
        import select

        ch = self.chans[self.fds[fd][0]]
        pollin, pollout = getattr(select, "POLLIN", 1), getattr(select, "POLLOUT", 4)

        def mask() -> int:
            m = 0
            if ch["writer_hw"] - ch["writer_sw"] > 2:
                m |= pollin
            if ch["reader_sw"] - ch["reader_hw"] < self.count // 2:
                m |= pollout
            return m & events

        self.b.run(max(1, int(timeout_ms) * self.cycles_per_ms), until=lambda: mask() != 0)
        return mask()

    def write(self, fd: int, data) -> int:
        """litepcie_write: whole buffers into the reader ring at sw_count."""
        c, flags = self.fds[fd]
        ch = self.chans[c]
        self._syscall()
        if flags & self.O_NONBLOCK:
            if ch["reader_hw"] == ch["reader_sw"]:
                raise BlockingIOError("EAGAIN")
        else:
            self._block(lambda: ch["reader_sw"] - ch["reader_hw"] < self.count // 2, "write")
        data = bytes(data)
        done = 0
        while len(data) - done >= self.size:
            if ch["reader_sw"] - ch["reader_hw"] >= self.count // 2:
                break
            if ch["reader_sw"] - ch["reader_hw"] < 0:
                self.lost["underflows"] += 1  # "Writing too late": this buffer is lost
            else:
                i = ch["reader_sw"] % self.count
                ring = ch["reader_ring"]
                ring[i * self.size : (i + 1) * self.size] = np.frombuffer(
                    data[done : done + self.size], dtype=np.uint8
                )
            done += self.size
            ch["reader_sw"] += 1
        return done

    def read(self, fd: int, n: int) -> bytes:
        """litepcie_read: whole buffers from the writer ring at sw_count."""
        c, flags = self.fds[fd]
        ch = self.chans[c]
        self._syscall()
        if flags & self.O_NONBLOCK:
            if ch["writer_hw"] == ch["writer_sw"]:
                raise BlockingIOError("EAGAIN")
        else:
            self._block(lambda: ch["writer_hw"] - ch["writer_sw"] > 0, "read")
        out = bytearray()
        left = int(n)
        while left >= self.size:
            if ch["writer_hw"] - ch["writer_sw"] <= 0:
                break
            if ch["writer_hw"] - ch["writer_sw"] > self.count // 2:
                self.lost["overflows"] += 1  # "Reading too late": the user buffer is not filled
                out += bytes(self.size)
            else:
                i = ch["writer_sw"] % self.count
                out += ch["writer_ring"][i * self.size : (i + 1) * self.size].tobytes()
            left -= self.size
            ch["writer_sw"] += 1
        return bytes(out)

    def ops(self):
        """The system calls ``_LitePCIeChannel`` makes, served by this model."""
        return _SimOps(self)


class _SimOps:
    def __init__(self, kernel: SimLitePCIeKernel):
        self.k = kernel

    def open(self, path, flags=0):
        return self.k.open(path, flags)

    def close(self, fd):
        self.k.close(fd)

    def ioctl(self, fd, code, buf):
        self.k.ioctl(fd, code, buf)

    def poll(self, fd, events, timeout_ms):
        return self.k.poll(fd, events, timeout_ms)

    def read(self, fd, n):
        return self.k.read(fd, n)

    def write(self, fd, data):
        return self.k.write(fd, data)

    def monotonic(self) -> float:
        """Simulated time, in seconds at ``cycles_per_ms``."""
        return self.k.b.cycles / (1000.0 * self.k.cycles_per_ms)

    def sleep(self, seconds: float) -> None:
        self.k.b.run(max(1, int(seconds * 1000 * self.k.cycles_per_ms)))


def _csr_constants(csr_csv: str) -> dict:
    out = {}
    for line in Path(csr_csv).read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0] == "constant":
            out[parts[1]] = parts[2]
    return out


__all__ = ["BoardSim", "HostMemory", "SimLitePCIeKernel", "build"]
