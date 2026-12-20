"""The resident card RTL compiled with Verilator, behind the driver's bridge API.

``RtlSimBridge`` (hardware/rtl/cosim.py) runs the card in Amaranth's Python simulator: a
few thousand to a hundred thousand cycles per second, too slow for more than a slice of a
real model. ``VerilatorBridge`` runs the same RTL -- ``ResidentWeightTop`` exported to
Verilog (RTLIL, then Yosys ``write_verilog``) -- compiled to C++ by Verilator, with the
bench in C++ too: the card-memory ("DRAM") model and the AXI-Lite / AXI-Stream handshakes
are the ones ``RtlSimBridge`` performs, cycle for cycle (tests/hardware/
test_verilator_bridge.py checks that both give the same results in the same number of
cycles). The driver drives it unchanged through the same calls: ``write_csr``,
``read_csr``, ``stream_activations``, ``read_results``, ``load_words``.

Card memory is an external port (``weight_port="external"``, ``prog_port="external"``):
weights and each layer's rails and codebook are written into the C++ card memory by the
host, as a DMA into DRAM would, and read by the card through its port with a fixed latency.

Needs ``verilator`` (5.x) and a C++ compiler; the compiled library is cached under
hardware/rtl/build/verilator/ by a hash of the Verilog. Evidence tier: SIMULATED (the RTL,
compiled by Verilator; no PCIe link, DMA engine, clock crossing or board).
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import re
import traceback
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

BUILD = Path(__file__).resolve().parent / "build" / "verilator"
TOP = "railnet_resident"
TOP_CARD = "railnet_card"  # RailNetCardTop: the board's card, two clocks

_HARNESS = r"""
#include "V__TOP__.h"
#include "verilated.h"
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <vector>

static inline void setw(CData& p, const uint32_t* w) { p = (CData)w[0]; }
static inline void setw(SData& p, const uint32_t* w) { p = (SData)w[0]; }
static inline void setw(IData& p, const uint32_t* w) { p = w[0]; }
static inline void setw(QData& p, const uint32_t* w) { p = (QData)w[0] | ((QData)w[1] << 32); }
template <std::size_t N> static inline void setw(VlWide<N>& p, const uint32_t* w) {
    for (std::size_t i = 0; i < N; i++) p[i] = w[i];
}

static const int WW = __WW__;   // 32-bit words per card-memory word
static const int LW = __LW__;   // 32-bit words per load-stream word
// the card writes its memory too (LayerCardTop with kv_memory: the KV cache, a 512-bit unit
// of a word at a time, w_req_we / w_req_mask / w_req_data)
#define MEM_WRITES __MEM_WRITES__

struct Sim {
    VerilatedContext* ctx;
    V__TOP__* t;
    uint64_t cycles = 0;
    // card memory in pages of PAGE addresses (WW words each), allocated as written: a
    // gigabyte-sized model never sits in memory twice while a single array grows
    std::vector<std::unique_ptr<uint32_t[]>> dram;
    std::deque<std::pair<uint64_t, uint64_t>> q;  // (cycle the response is due, address)
    int latency = 12, interval = 1;
    int64_t last_accept = -1000000000;
    std::deque<uint32_t> out;
    uint64_t dram_reads = 0, dram_writes = 0, beats_in = 0, beats_out = 0;
    uint64_t core_cycles = 0, t_host = 0, t_core = 0;  // the card top's two clocks
    uint32_t zero[WW > LW ? WW : LW] = {0};
};

static const uint64_t PAGE = 1 << 20;  // card-memory addresses per page

static const uint32_t* dram_word(Sim* s, uint64_t addr) {
    uint64_t page = addr / PAGE;
    if (page >= s->dram.size() || !s->dram[page]) return s->zero;
    return &s->dram[page][(addr % PAGE) * WW];
}

#if MEM_WRITES
// A write of the card's: the 512-bit units its mask names, done when taken (in order with
// the reads: a read after it returns it)
static void dram_store(Sim* s) {
    V__TOP__* t = s->t;
    uint64_t addr = (uint64_t)t->w_req_addr, page = addr / PAGE;
    if (page >= s->dram.size()) s->dram.resize(page + 1);
    if (!s->dram[page]) s->dram[page].reset(new uint32_t[PAGE * WW]());
    uint32_t* word = &s->dram[page][(addr % PAGE) * WW];
    uint32_t mask = (uint32_t)t->w_req_mask;
    for (int j = 0; j * 16 < WW; j++)
        if (mask >> j & 1)
            for (int i = 0; i < 16; i++) word[16 * j + i] = t->w_req_data[16 * j + i];
    s->dram_writes++;
}
#endif

// The card-memory port for the coming edge of its clock (RtlSimBridge._dram_edge): true if
// a response transfers at it. ``now`` counts that clock's cycles.
static bool dram_before_edge(Sim* s, int64_t now) {
    V__TOP__* t = s->t;
    bool ready = now - s->last_accept >= s->interval;
    t->w_req_ready = ready;
    t->eval();
#if MEM_WRITES
    if (ready && t->w_req_valid && t->w_req_we) {
        dram_store(s);
        s->last_accept = now;
    } else
#endif
    if (ready && t->w_req_valid) {
        s->q.push_back({(uint64_t)(now + s->latency), (uint64_t)t->w_req_addr});
        s->last_accept = now;
        s->dram_reads++;
    }
    bool popped = false;
    if (!s->q.empty() && (int64_t)s->q.front().first <= now) {
        t->w_resp_valid = 1;
        setw(t->w_resp_data, dram_word(s, s->q.front().second));
        popped = true;
    } else {
        t->w_resp_valid = 0;
    }
    t->eval();
    return popped;
}

static void sample_results(Sim* s) {
    V__TOP__* t = s->t;
    t->eval();
    if (t->m_axis_tvalid) {
        s->out.push_back((uint32_t)t->m_axis_tdata);
        s->beats_out++;
    }
}

#if __TWO_CLOCKS__
// The card top: the host (PCIe-side) clock and the core clock, rising edges every HOST_P and
// CORE_P time units (edges at the same time are taken together). One tick is one host
// cycle: every core edge up to and including the next host edge. The card memory answers
// on the core clock, in core cycles.
static const uint64_t HOST_P = __HOST_P__, CORE_P = __CORE_P__;
static void tick(Sim* s) {
    V__TOP__* t = s->t;
    for (;;) {
        bool core_now = s->t_core <= s->t_host;
        bool host_now = s->t_host <= s->t_core;
        bool popped = false;
        if (host_now) sample_results(s);
        if (core_now) popped = dram_before_edge(s, (int64_t)s->core_cycles);
        if (core_now) t->core_clk = 1;
        if (host_now) t->host_clk = 1;
        t->eval();
        t->core_clk = 0;
        t->host_clk = 0;
        t->eval();
        if (core_now) {
            if (popped) s->q.pop_front();
            s->core_cycles++;
            s->t_core += CORE_P;
        }
        if (host_now) {
            s->cycles++;
            s->t_host += HOST_P;
            return;
        }
    }
}
#else
// One clock: sample m_axis, drive the card-memory port for the coming edge, then the edge
// (RtlSimBridge._tick and _dram_edge).
static void tick(Sim* s) {
    V__TOP__* t = s->t;
    sample_results(s);
    bool popped = dram_before_edge(s, (int64_t)s->cycles);
    t->clk = 1;
    t->eval();
    t->clk = 0;
    t->eval();
    if (popped) s->q.pop_front();
    s->cycles++;
}
#endif

extern "C" {

void* sim_new(int latency, int interval) {
    Sim* s = new Sim();
    s->ctx = new VerilatedContext();
    s->t = new V__TOP__(s->ctx);
    s->latency = latency;
    s->interval = interval < 1 ? 1 : interval;
#if __TWO_CLOCKS__
    s->t->host_clk = 0;
    s->t->host_rst = 0;
    s->t->core_clk = 0;
    s->t->core_rst = 0;
    s->t->s_axis_load_tvalid = 0;
    s->t_host = HOST_P;
    s->t_core = CORE_P;
#else
    s->t->clk = 0;
    s->t->rst = 0;
#endif
    s->t->m_axis_tready = 1;
    s->t->eval();
    return s;
}

uint64_t sim_core_cycles(void* p) { return ((Sim*)p)->core_cycles; }

void sim_free(void* p) {
    Sim* s = (Sim*)p;
    s->t->final();
    delete s->t;
    delete s->ctx;
    delete s;
}

uint64_t sim_cycles(void* p) { return ((Sim*)p)->cycles; }
uint64_t sim_dram_reads(void* p) { return ((Sim*)p)->dram_reads; }
uint64_t sim_dram_writes(void* p) { return ((Sim*)p)->dram_writes; }
uint64_t sim_beats_in(void* p) { return ((Sim*)p)->beats_in; }

// Card memory, written by the host (a DMA into DRAM): n words of WW 32-bit words each.
void sim_dram_write(void* p, uint64_t addr, const uint32_t* w, uint64_t n) {
    Sim* s = (Sim*)p;
    while (n) {
        uint64_t page = addr / PAGE, at = addr % PAGE;
        uint64_t k = PAGE - at < n ? PAGE - at : n;
        if (page >= s->dram.size()) s->dram.resize(page + 1);
        if (!s->dram[page]) s->dram[page].reset(new uint32_t[PAGE * WW]());
        std::memcpy(&s->dram[page][at * WW], w, k * WW * sizeof(uint32_t));
        addr += k;
        w += k * WW;
        n -= k;
    }
}

static int wait_for(Sim* s, uint64_t max_wait, bool (*cond)(Sim*)) {
    for (uint64_t i = 0; i < max_wait; i++) {
        s->t->eval();
        if (cond(s)) return 0;
        tick(s);
    }
    return -1;
}
static bool aw_w_ready(Sim* s) { return s->t->s_axi_awready && s->t->s_axi_wready; }
static bool b_valid(Sim* s) { return s->t->s_axi_bvalid; }
static bool ar_ready(Sim* s) { return s->t->s_axi_arready; }
static bool r_valid(Sim* s) { return s->t->s_axi_rvalid; }

int sim_axi_write(void* p, uint32_t addr, uint32_t data, uint64_t max_wait) {
    Sim* s = (Sim*)p;
    V__TOP__* t = s->t;
    t->s_axi_awaddr = addr;
    t->s_axi_awvalid = 1;
    t->s_axi_wdata = data;
    t->s_axi_wstrb = 0xF;
    t->s_axi_wvalid = 1;
    t->s_axi_bready = 1;
    if (wait_for(s, max_wait, aw_w_ready)) return -1;
    tick(s);
    t->s_axi_awvalid = 0;
    t->s_axi_wvalid = 0;
    if (wait_for(s, max_wait, b_valid)) return -2;
    tick(s);
    t->s_axi_bready = 0;
    return 0;
}

int sim_axi_read(void* p, uint32_t addr, uint32_t* out, uint64_t max_wait) {
    Sim* s = (Sim*)p;
    V__TOP__* t = s->t;
    t->s_axi_araddr = addr;
    t->s_axi_arvalid = 1;
    t->s_axi_rready = 1;
    if (wait_for(s, max_wait, ar_ready)) return -1;
    tick(s);
    t->s_axi_arvalid = 0;
    if (wait_for(s, max_wait, r_valid)) return -2;
    *out = t->s_axi_rdata;
    tick(s);
    t->s_axi_rready = 0;
    return 0;
}

// Activation beats on s_axis (tlast on the last unless last == 0: a stream cut off), each
// transferring at the first edge where tready is high.
int sim_stream(void* p, const uint32_t* beats, uint64_t n, uint64_t max_wait, int last) {
    Sim* s = (Sim*)p;
    V__TOP__* t = s->t;
    for (uint64_t i = 0; i < n; i++) {
        t->s_axis_tdata = beats[i];
        t->s_axis_tvalid = 1;
        t->s_axis_tlast = last && i == n - 1;
        uint64_t k = 0;
        for (; k < max_wait; k++) {
            t->eval();
            bool ready = t->s_axis_tready;
            tick(s);
            if (ready) break;
        }
        if (k == max_wait) {  // a stalled stream is given up: stop offering the beat
            t->s_axis_tvalid = 0;
            t->s_axis_tlast = 0;
            return -1 - (int)i;
        }
        s->beats_in++;
    }
    t->s_axis_tvalid = 0;
    t->s_axis_tlast = 0;
    return 0;
}

// cycles clocks, then drop every result received and not read (after an abort)
uint64_t sim_drain(void* p, uint64_t cycles) {
    Sim* s = (Sim*)p;
    for (uint64_t k = 0; k < cycles; k++) tick(s);
    uint64_t n = s->out.size();
    s->out.clear();
    return n;
}

uint64_t sim_beats_out(void* p) { return ((Sim*)p)->beats_out; }

#if __SEQ__
// The layer card (hardware/rtl/layer_card.py: LayerCardTop): the sequencer's memories, one
// entry a cycle -- port 0 the vector memory (seq_host_*), 1 the norms' scales (seq_w_*), 2
// the program (seq_p_*), 3 the linears' exponent offsets (seq_l_*), 4-6 the dispatcher's
// tables (t_*, t_sel = port - 4); each entry's data is nw 32-bit words.
int sim_seq_write(void* p, int port, const uint64_t* addrs, const uint32_t* data, int nw,
                  uint64_t n) {
    Sim* s = (Sim*)p;
    V__TOP__* t = s->t;
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t* w = data + i * nw;
        switch (port) {
        case 0: t->seq_host_we = 1; t->seq_host_addr = addrs[i]; setw(t->seq_host_wdata, w); break;
        case 1: t->seq_w_we = 1; t->seq_w_addr = addrs[i]; setw(t->seq_w_data, w); break;
        case 2: t->seq_p_we = 1; t->seq_p_addr = addrs[i]; setw(t->seq_p_data, w); break;
        case 3: t->seq_l_we = 1; t->seq_l_addr = addrs[i]; setw(t->seq_l_data, w); break;
        default:
            t->t_we = 1; t->t_sel = port - 4; t->t_addr = addrs[i]; setw(t->t_data, w); break;
        }
        tick(s);
    }
    t->seq_host_we = 0; t->seq_w_we = 0; t->seq_p_we = 0; t->seq_l_we = 0; t->t_we = 0;
    t->eval();
    return 0;
}

// vector-memory words (RtlSimBridge._seq_read: the address, an edge, the word)
void sim_seq_read(void* p, const uint64_t* addrs, uint64_t* out, uint64_t n) {
    Sim* s = (Sim*)p;
    V__TOP__* t = s->t;
    for (uint64_t i = 0; i < n; i++) {
        t->seq_host_addr = addrs[i];
        tick(s);
        t->eval();
        out[i] = (uint64_t)t->seq_host_rdata;
    }
}

// the run's cycles, of them those in its linears, and the instruction it is on
void sim_seq_perf(void* p, uint64_t* out) {
    Sim* s = (Sim*)p;
    s->t->eval();
    out[0] = (uint64_t)s->t->seq_perf_run;
    out[1] = (uint64_t)s->t->seq_perf_lin;
    out[2] = (uint64_t)s->t->seq_perf_pc;
}

// the program for position pos started (sim_seq_wait runs it); pos: 32-bit words, low first
// (a batched sequencer's: sequence s's position at bits [16 s, 16 s + 16))
void sim_seq_go(void* p, const uint32_t* pos) {
    Sim* s = (Sim*)p;
    setw(s->t->seq_pos, pos);
    s->t->seq_start = 1;
    tick(s);
    s->t->seq_start = 0;
}

// up to max_wait cycles of the running program: the cycles to its END if it got there,
// else 0 (call again to go on)
uint64_t sim_seq_wait(void* p, uint64_t max_wait) {
    Sim* s = (Sim*)p;
    for (uint64_t n = 1; n <= max_wait; n++) {
        s->t->eval();
        if (s->t->seq_done) {
            tick(s);
            return n;
        }
        tick(s);
    }
    return 0;
}

// the program for position pos: the cycles to its END (RtlSimBridge._seq_run), or 0
uint64_t sim_seq_run(void* p, const uint32_t* pos, uint64_t max_wait) {
    Sim* s = (Sim*)p;
    V__TOP__* t = s->t;
    setw(t->seq_pos, pos);
    t->seq_start = 1;
    tick(s);
    t->seq_start = 0;
    for (uint64_t n = 1; n < max_wait; n++) {
        t->eval();
        if (t->seq_done) {
            tick(s);
            return n;
        }
        tick(s);
    }
    return 0;
}
#endif

// n results from m_axis (tready always high).
int sim_results(void* p, uint32_t* out, uint64_t n, uint64_t max_wait) {
    Sim* s = (Sim*)p;
    for (uint64_t k = 0; s->out.size() < n; k++) {
        if (k == max_wait) return -1;
        tick(s);
    }
    for (uint64_t i = 0; i < n; i++) {
        out[i] = s->out.front();
        s->out.pop_front();
    }
    return 0;
}

}
"""


_RTLIL_CELL = re.compile(r"^(\s*cell )(\S+)( .*)$", re.M)
_RTLIL_END = re.compile(r"^end\n", re.M)


def dedupe_rtlil(il: str) -> str:
    """``il`` with its identical modules merged: Amaranth writes a module per instance -- the
    layer sequencer's eight GELUs, each of thirty-odd float64 units, are hundreds of modules
    the same line for line -- and Yosys works through every one (half an hour for the layer
    card). A module whose attributes and body are another's, character for character, is
    dropped and its instances made the other's; repeated, so that parents whose children
    are now the same merge too. The design is the same: an instance of either is the same
    logic."""
    parts = re.split(r"(?m)^(module \S+\n)", il)
    mods = []  # [attributes before it, name, body to its "end"]
    attrs = parts[0]
    for k in range(1, len(parts), 2):
        rest = parts[k + 1]
        end = _RTLIL_END.search(rest).end()  # type: ignore[union-attr]
        mods.append([attrs, parts[k].split()[1], rest[:end]])
        attrs = rest[end:]
    tail = attrs
    while True:
        seen: dict[bytes, str] = {}
        alias: dict[str, str] = {}
        for a, name, body in mods:
            key = hashlib.sha1((a + body).encode()).digest()
            if key in seen and "attribute \\top 1" not in a:
                alias[name] = seen[key]
            else:
                seen.setdefault(key, name)
        if not alias:
            break
        mods = [mod for mod in mods if mod[1] not in alias]
        for mod in mods:
            mod[2] = _RTLIL_CELL.sub(lambda g: g[1] + alias.get(g[2], g[2]) + g[3], mod[2])
    return "".join(f"{a}module {name}\n{body}" for a, name, body in mods) + tail


# Yosys's passes between the RTLIL and write_verilog
_EXPORT_PASSES = "proc\nopt\n"

_RTLIL_PORT = re.compile(
    r"^\s*wire .*?\b(input|output|inout) \d+(?:\s+(?:signed|upto))*\s+\\(\S+)\s*$", re.M
)


def _layer_arrays(dut) -> list:
    """The LayerSeqArrays reachable from ``dut`` through its elaboratables' attributes."""
    from amaranth.hdl import Elaboratable

    from hardware.rtl.layer_seq_array import LayerSeqArray

    seen, stack, found = set(), [dut], []
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, LayerSeqArray):
            found.append(obj)
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif isinstance(obj, Elaboratable):
            stack.extend(
                v for v in vars(obj).values() if isinstance(v, (Elaboratable, list, tuple))
            )
    return found


def _in_child(make, path: Path) -> str:
    """``make()`` (a string) in a forked child, written to ``path`` and read back: its peak
    memory leaves with the child. Without fork, in this process."""
    if not hasattr(os, "fork"):
        return make()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            path.write_text(make(), encoding="utf-8", newline="\n")
            code = 0
        except BaseException:
            traceback.print_exc()  # os._exit below would swallow it
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    if status != 0 or not path.exists():
        raise RuntimeError(f"an export child failed (status {status})")
    text = path.read_text(encoding="utf-8")
    path.unlink()
    return text


def _unit_instance(module: str, ports: list[tuple[str, str]], unit):
    """An elaborate() for ``unit`` that is an instance of ``module`` (the unit converted on
    its own): every port of the module bound to the unit's own signal of that name, its
    clock and reset ports to the domains'."""
    from amaranth.hdl import ClockSignal, Instance, Module, ResetSignal

    flat = {
        "__".join(str(p) for p in path): value
        for path, _member, value in unit.signature.flatten(unit)
    }
    missing = sorted(set(flat) - {name for _d, name in ports})
    if missing:  # every port of the unit must reach the instance, or it hangs unconnected
        raise ValueError(f"{module}: the unit's ports {missing[:5]} are not the module's")

    def elaborate(platform):
        kw = {}
        for direction, name in ports:
            if name in flat:
                sig = flat[name]
            elif name in ("clk", "rst"):
                sig = (ClockSignal if name == "clk" else ResetSignal)("sync")
            elif name.endswith(("_clk", "_rst")):
                sig = (ClockSignal if name.endswith("_clk") else ResetSignal)(name[:-4])
            else:
                raise ValueError(f"{module}: no signal for its port {name}")
            kw[("i_" if direction == "input" else "o_") + name] = sig
        m = Module()
        m.submodules.unit = Instance(module, **kw)
        return m

    return elaborate


def _rtlil(dut, top: str, ports) -> str:
    """The design's RTLIL, identical modules merged. A LayerSeqArray's layer units are all
    the same: one is converted on its own (in a child) and every unit becomes an instance of
    it, so the export holds one unit's netlist in memory, not ``units`` of them (two
    Qwen2.5-0.5B units passed the session's 14 GB). The logic is the same."""
    from amaranth.back import rtlil

    arrays = _layer_arrays(dut) if os.environ.get("RAILNET_SHARED_UNITS", "1") != "0" else []
    if not arrays:
        return dedupe_rtlil(rtlil.convert(dut, name=top, ports=ports))
    shared, patched = [], []
    try:
        for k, arr in enumerate(arrays):
            name = f"{top}_layer_unit{k}"
            il_unit = _in_child(
                lambda arr=arr, name=name: dedupe_rtlil(rtlil.convert(arr.seqs[0], name=name)),
                BUILD / "export" / f"unit_{os.getpid()}_{k}.il",
            )
            head = re.search(rf"(?ms)^module \\{re.escape(name)}\n.*?^end\n", il_unit)
            if head is None:
                raise RuntimeError(f"no module {name} in the unit's RTLIL")
            ports_u = [(d, n) for d, n in _RTLIL_PORT.findall(head.group(0))]
            shared.append(il_unit.replace("attribute \\top 1\n", ""))
            for sq in arr.seqs:
                sq.elaborate = _unit_instance(name, ports_u, sq)
                patched.append(sq)
        return "".join(shared) + dedupe_rtlil(rtlil.convert(dut, name=top, ports=ports))
    finally:
        for sq in patched:
            del sq.elaborate


def _verilog(dut, top: str = TOP) -> str:
    """The component as Verilog: RTLIL from Amaranth, ``write_verilog`` from yowasp-yosys."""
    from yowasp_yosys import run_yosys

    tmp = BUILD / "export"
    tmp.mkdir(parents=True, exist_ok=True)
    ports = None
    if top == TOP_CARD:  # the card top's two clock domains are its own: make them ports
        from amaranth import ClockSignal, ResetSignal

        ports = [ClockSignal(d) for d in ("host", "core")] + [
            ResetSignal(d) for d in ("host", "core")
        ]
        ports += [value for _path, _member, value in dut.signature.flatten(dut)]
    il = _rtlil(dut, top, ports)
    script = (
        f"read_rtlil top.il\nhierarchy -top {top}\n{_EXPORT_PASSES}write_verilog -noattr top.v\n"
    )
    # yowasp-yosys (WebAssembly) takes minutes on the Gemma3 card with its layer unit: the
    # same RTLIL's Verilog is kept by its hash
    cached = BUILD / "verilog" / (hashlib.sha1((il + script).encode()).hexdigest()[:16] + ".v")
    if cached.exists():
        return cached.read_text(encoding="utf-8")
    (tmp / "top.il").write_text(il, encoding="utf-8", newline="\n")
    (tmp / "top.ys").write_text(script, encoding="utf-8", newline="\n")
    (tmp / "top.v").unlink(missing_ok=True)
    with contextlib.chdir(tmp):  # yowasp-yosys sees only the working directory
        run_yosys(["-q", "-s", "top.ys"])
    verilog = (tmp / "top.v").read_text(encoding="utf-8")
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(verilog, encoding="utf-8", newline="\n")
    return verilog


def _verilog_isolated(dut, top: str = TOP) -> str:
    """``_verilog`` in a forked child: the netlist, its RTLIL and Yosys's memory -- ~10 GB on
    the Qwen2.5-0.5B card with its layer unit -- leave with the child, so the C++ compile
    after it does not run beside them (the session's 14 GB were exceeded). Without fork,
    in this process."""
    if not hasattr(os, "fork"):
        return _verilog(dut, top)
    out = BUILD / "export" / f"isolated_{os.getpid()}.v"
    out.parent.mkdir(parents=True, exist_ok=True)
    pid = os.fork()
    if pid == 0:  # the child: export, write, leave without the parent's cleanup
        code = 1
        try:
            out.write_text(_verilog(dut, top), encoding="utf-8", newline="\n")
            code = 0
        except BaseException:
            traceback.print_exc()  # os._exit below would swallow it
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    if status != 0 or not out.exists():
        raise RuntimeError(f"the Verilog export failed in its child (status {status})")
    verilog = out.read_text(encoding="utf-8")
    out.unlink()
    return verilog


def build_library(
    dut,
    jobs: int | None = None,
    clocks: tuple[int, int] | None = None,
    seq: bool = False,
    threads: int | None = None,
) -> Path:
    """Compile ``dut`` (a ResidentWeightTop with external ports, or with ``clocks`` -- the
    host and core clocks' periods -- a RailNetCardTop) and the C++ bench into a shared
    library; cached by a hash of the Verilog, the bench and the build's options.
    ``threads``: a model evaluated by that many threads (Verilator ``--threads``; default
    ``RAILNET_VERILATOR_THREADS`` or 1). One is the fastest for the layer card with its units on
    the gated clock -- its cycles are too light for the threads' synchronization (the Gemma3
    card: 63.5 / 47.2 / 25.8 kcycles/s on 1 / 2 / 4); heavier cycles gain (on the enable 4.6 ->
    7.1 on two)."""
    if shutil.which("verilator") is None:
        raise RuntimeError("verilator is not installed")
    top = TOP if clocks is None else TOP_CARD
    verilog = _verilog_isolated(dut, top)
    ww = -(-dut.word_w // 32)
    lw = -(-dut.load_w // 32)
    host_p, core_p = clocks or (1, 1)
    harness = (
        _HARNESS.replace("__TOP__", top)
        .replace("__WW__", str(ww))
        .replace("__LW__", str(lw))
        .replace("__TWO_CLOCKS__", "1" if clocks else "0")
        .replace("__HOST_P__", str(int(host_p)))
        .replace("__CORE_P__", str(int(core_p)))
        .replace("__SEQ__", "1" if seq else "0")
        .replace("__MEM_WRITES__", "1" if "w_req_we" in dut.signature.members else "0")
    )
    threads = int(threads or os.environ.get("RAILNET_VERILATOR_THREADS") or 1)
    flags = ["--threads", str(threads)] if threads > 1 else []
    key = hashlib.sha1((verilog + harness + " ".join(flags)).encode()).hexdigest()[:16]
    out = BUILD / key
    lib = out / "librailnet_sim.so"
    if lib.exists():
        return lib
    out.mkdir(parents=True, exist_ok=True)
    (out / "top.v").write_text(verilog, encoding="utf-8")
    (out / "harness.cpp").write_text(harness, encoding="utf-8")
    jobs = jobs or max(1, (os.cpu_count() or 2) // 2)
    subprocess.run(
        [
            "verilator",
            "--cc",
            "top.v",
            "--top-module",
            top,
            "--prefix",
            f"V{top}",
            "-O3",
            "--x-assign",
            "0",
            "--x-initial",
            "0",
            "--noassert",
            *flags,
            "-Wno-fatal",
            "-Wno-lint",
            "-Wno-style",
            "--build",
            "-j",
            str(jobs),
            "-CFLAGS",
            "-fPIC -O2",
        ],
        cwd=out,
        check=True,
        capture_output=True,
    )
    include = (
        Path(
            subprocess.run(
                ["verilator", "--getenv", "VERILATOR_ROOT"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        / "include"
    )
    obj = out / "obj_dir"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            "-O2",
            "-std=c++17",
            f"-I{obj}",
            f"-I{include}",
            f"-I{include / 'vltstd'}",
            "harness.cpp",
            str(obj / f"V{top}__ALL.a"),
            str(obj / "libverilated.a"),
            "-lpthread",
            "-latomic",
            "-o",
            lib.name,
        ],
        cwd=out,
        check=True,
        capture_output=True,
    )
    # the library is all a later run loads: Verilator's C++ and objects (~0.4 GB a layer card)
    # would fill the disk build by build
    shutil.rmtree(obj, ignore_errors=True)
    return lib


class VerilatorBridge:
    """``RtlSimBridge``'s driver-facing API over the Verilator-compiled resident card."""

    hardware_backend = "verilator"
    default_timeout = 36000.0

    def __init__(
        self,
        dram_latency: int = 12,
        dram_interval: int = 1,
        max_wait_cycles: int = 200_000_000,
        card_top: bool = False,
        clocks: tuple[int, int] = (10, 13),
        layer_seq: dict | None = None,
        layer_tables: dict | None = None,
        threads: int | None = None,
        kv_memory: dict | None = None,
        **card_kwargs: Any,
    ):
        """``card_top``: the board's card (``RailNetCardTop``: the core behind the PCIe-side
        clock crossings) with the host clock and the core clock rising every ``clocks``
        time units (100 and ~77 MHz by default, as RtlSimBridge's card top); ``cycles``
        counts host cycles, ``core_cycles`` the core's, and the card memory answers in core
        cycles."""
        from hardware.rtl.resident import ResidentWeightTop

        resident_words = card_kwargs.pop("resident_words", None)
        if resident_words is not None:
            card_kwargs["weight_words"] = resident_words
        if layer_seq is not None:  # the layer card: LayerSeq(**layer_seq) dispatching its linears
            from hardware.rtl.layer_card import LayerCardTop

            # its units on a gated clock unless asked otherwise: the same cycles as their
            # enable, and Verilator skips their logic while they are off -- the linears, most
            # of a token (the Gemma3 card 15 times the cycles a second, CLM-94)
            layer_seq = {"unit_clock": "gated", **layer_seq}
            if card_top:
                raise ValueError("the layer card is built on the resident top, one clock")
            # kv_memory: the KV cache in card memory, on the weights' port (CardMemory)
            self.dut = LayerCardTop(
                layer_seq | ({"kv_port": True} if kv_memory else {}),
                **(layer_tables or {}),
                kv_memory=kv_memory,
                weight_port="external",
                prog_port="external",
                **card_kwargs,
            )
        elif card_top:
            from hardware.rtl.card import RailNetCardTop

            self.dut = RailNetCardTop(weight_port="external", prog_port="external", **card_kwargs)
        else:
            self.dut = ResidentWeightTop(
                weight_port="external", prog_port="external", **card_kwargs
            )
        self.card_top = bool(card_top)
        self.hw_caps = self.dut.hw_caps()
        self.layer_seq = layer_seq
        self._lib = ctypes.CDLL(
            str(
                build_library(
                    self.dut,
                    clocks=tuple(clocks) if card_top else None,
                    seq=layer_seq is not None,
                    threads=threads,
                )
            )
        )
        L = self._lib
        L.sim_new.restype = ctypes.c_void_p
        L.sim_new.argtypes = [ctypes.c_int, ctypes.c_int]
        L.sim_free.argtypes = [ctypes.c_void_p]
        for name in ("sim_cycles", "sim_dram_reads", "sim_dram_writes", "sim_beats_in",
                     "sim_beats_out", "sim_core_cycles"):  # fmt: skip
            getattr(L, name).restype = ctypes.c_uint64
            getattr(L, name).argtypes = [ctypes.c_void_p]
        u32p = ctypes.POINTER(ctypes.c_uint32)
        L.sim_dram_write.argtypes = [ctypes.c_void_p, ctypes.c_uint64, u32p, ctypes.c_uint64]
        L.sim_axi_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
        ]
        L.sim_axi_read.argtypes = [ctypes.c_void_p, ctypes.c_uint32, u32p, ctypes.c_uint64]
        L.sim_stream.argtypes = [
            ctypes.c_void_p,
            u32p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        L.sim_results.argtypes = [ctypes.c_void_p, u32p, ctypes.c_uint64, ctypes.c_uint64]
        L.sim_drain.restype = ctypes.c_uint64
        L.sim_drain.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        if layer_seq is not None:
            u64p = ctypes.POINTER(ctypes.c_uint64)
            L.sim_seq_write.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                u64p,
                u32p,
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            L.sim_seq_read.argtypes = [ctypes.c_void_p, u64p, u64p, ctypes.c_uint64]
            L.sim_seq_perf.argtypes = [ctypes.c_void_p, u64p]
            L.sim_seq_run.restype = ctypes.c_uint64
            L.sim_seq_run.argtypes = [ctypes.c_void_p, u32p, ctypes.c_uint64]
            L.sim_seq_go.argtypes = [ctypes.c_void_p, u32p]
            L.sim_seq_wait.restype = ctypes.c_uint64
            L.sim_seq_wait.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self._sim = L.sim_new(int(dram_latency), int(dram_interval))
        self._ww = -(-self.dut.word_w // 32)
        self.max_wait_cycles = int(max_wait_cycles)
        self.is_connected = True
        self.link_up = True
        self.external = True
        self.csr_writes = 0
        self.csr_reads = 0
        self.words_loaded = 0
        self._load_addr = 0
        self._load_target = 0

    # counters, as RtlSimBridge's attributes
    @property
    def cycles(self) -> int:
        return int(self._lib.sim_cycles(self._sim))

    @property
    def core_cycles(self) -> int:
        """The core clock's cycles (the card top; ``cycles`` otherwise)."""
        return int(self._lib.sim_core_cycles(self._sim)) if self.card_top else self.cycles

    @property
    def dram_reads(self) -> int:
        return int(self._lib.sim_dram_reads(self._sim))

    @property
    def dram_writes(self) -> int:
        """The card's own writes to its memory (the KV cache in card memory)."""
        return int(self._lib.sim_dram_writes(self._sim))

    @property
    def beats_in(self) -> int:
        return int(self._lib.sim_beats_in(self._sim))

    @property
    def beats_out(self) -> int:
        return int(self._lib.sim_beats_out(self._sim))

    # ---- the layer sequencer (layer_seq=...): RtlSimBridge's calls ---------
    _SEQ_PORTS = {"host": 0, "w": 1, "p": 2, "l": 3, "t0": 4, "t1": 5, "t2": 6}

    def seq_write(self, port: str, entries) -> None:
        """``(addr, value)`` entries into one of the sequencer's memories or the dispatcher's
        tables (RtlSimBridge.seq_write)."""
        from hardware.rtl.layer_card import TAB_W
        from hardware.rtl.layer_seq import INSTR_W

        code = self._SEQ_PORTS[port]
        width = {0: 64, 1: 64, 2: INSTR_W, 3: 16}.get(code, TAB_W)
        nw = -(-width // 32)
        pairs = [(int(a), int(v)) for a, v in entries]
        if not pairs:
            return
        addrs = np.array([a for a, _ in pairs], dtype=np.uint64)
        mask = (1 << width) - 1
        raw = b"".join((v & mask).to_bytes(4 * nw, "little") for _, v in pairs)
        data = np.frombuffer(raw, dtype="<u4").copy()
        u64p = ctypes.POINTER(ctypes.c_uint64)
        self._lib.sim_seq_write(
            self._sim, code, addrs.ctypes.data_as(u64p), self._u32(data), nw, len(pairs)
        )

    def seq_read(self, addrs) -> list:
        """vmem words."""
        a = np.array([int(x) for x in addrs], dtype=np.uint64)
        out = np.zeros(len(a), dtype=np.uint64)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        self._lib.sim_seq_read(self._sim, a.ctypes.data_as(u64p), out.ctypes.data_as(u64p), len(a))
        return [int(v) for v in out]

    def seq_perf(self) -> dict:
        """The last run's cycles (``run``), of them those in its linears (``lin``), and the
        instruction it is on (``pc``) -- during a run too."""
        out = np.zeros(3, dtype=np.uint64)
        self._lib.sim_seq_perf(self._sim, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
        return {"run": int(out[0]), "lin": int(out[1]), "pc": int(out[2])}

    def seq_run(
        self, pos: int, max_cycles: int = 2_000_000_000, progress=None, every: int = 10_000_000
    ) -> int:
        """Run the program for position ``pos`` (a batched sequencer: each sequence's, a list);
        the cycles to its END. ``progress``: called with ``seq_perf()`` every ``every`` cycles
        of the run (a long one shows where it is, and a hang shows at once)."""
        if not isinstance(pos, int):
            pos = sum(int(q) << (16 * s) for s, q in enumerate(pos))
        words = np.array([(pos >> (32 * i)) & 0xFFFFFFFF for i in range(8)], dtype=np.uint32)
        if progress is None:
            n = int(self._lib.sim_seq_run(self._sim, self._u32(words), int(max_cycles)))
        else:
            self._lib.sim_seq_go(self._sim, self._u32(words))
            n, ran = 0, 0  # the cycles counted as sim_seq_run counts them
            while not n and ran < max_cycles - 1:
                k = min(int(every), int(max_cycles) - 1 - ran)
                done = int(self._lib.sim_seq_wait(self._sim, k))
                n = ran + done if done else 0
                ran += k
                if not n:
                    progress(self.seq_perf())
        if not n:
            raise TimeoutError(f"the layer sequencer did not finish within {max_cycles} cycles")
        return n

    @staticmethod
    def _u32(a: np.ndarray):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

    # ---- driver-facing bridge API -------------------------------------
    def write_csr(self, offset: int, value: int) -> None:
        self.csr_writes += 1
        if offset == 0x44:  # REG_LOAD_ADDR (hardware/rtl/resident.py)
            self._load_addr = int(value)
        elif offset == 0x4C:  # REG_LOAD_TARGET
            self._load_target = int(value) & 1
        rc = self._lib.sim_axi_write(
            self._sim, offset, int(value) & 0xFFFFFFFF, self.max_wait_cycles
        )
        if rc:
            raise TimeoutError(f"AXI-Lite write to {offset:#x} did not complete ({rc})")

    def read_csr(self, offset: int) -> int:
        self.csr_reads += 1
        out = np.zeros(1, dtype=np.uint32)
        rc = self._lib.sim_axi_read(self._sim, offset, self._u32(out), self.max_wait_cycles)
        if rc:
            raise TimeoutError(f"AXI-Lite read of {offset:#x} did not complete ({rc})")
        return int(out[0])

    def stream_activations(
        self, x: np.ndarray, timeout: float | None = None, last: bool = True
    ) -> None:
        """``last=False``: no tlast on the final beat (a stream cut off part way)."""
        mask = (1 << self.dut.act_w) - 1
        beats = np.array([int(v) & mask for v in np.asarray(x).astype(np.int64)], dtype=np.uint32)
        rc = self._lib.sim_stream(
            self._sim, self._u32(beats), len(beats), self.max_wait_cycles, int(last)
        )
        if rc:
            raise TimeoutError(f"s_axis stalled at beat {-rc - 1}/{len(beats)}")

    def load_words(self, words, timeout: float | None = None) -> None:
        """Words into card memory at REG_LOAD_ADDR (a host DMA into card DRAM)."""
        if self._load_target:
            raise RuntimeError("this card keeps its programs in card memory (prog_port external)")
        n = len(words)
        if isinstance(words, np.ndarray) and words.ndim == 2:
            # the driver's (words, 32-bit parts) array, least significant part first
            if words.shape[1] > self._ww and np.any(words[:, self._ww :]):
                raise ValueError(f"words wider than the card memory's {32 * self._ww} bits")
            packed = np.zeros((n, self._ww), dtype=np.uint32)
            k = min(self._ww, words.shape[1])
            packed[:, :k] = words[:, :k]
        else:
            packed = np.zeros((n, self._ww), dtype=np.uint32)
            nbytes = 4 * self._ww
            raw = b"".join(int(w).to_bytes(nbytes, "little") for w in words)
            packed[:] = np.frombuffer(raw, dtype="<u4").reshape(n, self._ww)
        self._lib.sim_dram_write(self._sim, self._load_addr, self._u32(packed), n)
        self._load_addr += n
        self.words_loaded += n

    def read_results(
        self, num_outputs: int, scale: float = 1.0, timeout: float | None = None
    ) -> np.ndarray:
        out = np.zeros(int(num_outputs), dtype=np.uint32)
        rc = self._lib.sim_results(self._sim, self._u32(out), len(out), self.max_wait_cycles)
        if rc:
            raise TimeoutError(f"the card did not produce {num_outputs} results")
        return out.view(np.int32).astype(np.float64) * scale

    def drain_results(self, cycles: int = 64) -> int:
        """Run ``cycles`` cycles and drop every result received and not read (the host's
        side of an abort); returns how many."""
        return int(self._lib.sim_drain(self._sim, int(cycles)))

    def get_link_status(self) -> dict[str, Any]:
        return {"link_up": True, "backend": "verilator", "cycles": self.cycles}

    def close(self) -> None:
        if getattr(self, "_sim", None):
            self._lib.sim_free(self._sim)
            self._sim = None


__all__ = ["VerilatorBridge", "build_library"]
