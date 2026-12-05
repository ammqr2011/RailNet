"""What one card-memory port costs the attention: AttnHead's cache behind CardMemory, shared
with a weight fetch, in Verilator, every output the host's bits.

On-chip (``AttnHead`` with its own memories) the unit reads a key beat and a value beat
every cycle from its banks. On the card both come through the one port the weight fetch
uses too (hardware/rtl/card_mem.py): this runs Gemma3 1B's head (four query heads on one
key-value head, 256 wide, eight lanes) over a cache written through the port, at a memory
word of a whole beat (4,096 bits, eight 512-bit units) and of one unit, with no weight
traffic and with a weight fetch asking every cycle, a memory answering 20 cycles later --
and a local layer's cache in a ring at a context of several rings. The cycles a key against
the on-chip unit's (results/attn_long_context.json) are what sharing costs.

    python research/card_mem_cycles.py [--units 8 1] [--kv-fifo 16 64]
        -> results/card_mem_cycles.json

SIMULATED (AttnHead + CardMemory RTL, Verilator; a Python memory model on the port).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
OUT = ROOT / "results" / "card_mem_cycles.json"
_ATTN_PORTS = ("q_we", "q_head", "q_chunk", "q_data", "scale", "n", "lo", "slot", "start",
               "ready", "q_ready", "busy", "y", "y_group", "y_valid", "done")  # fmt: skip


def attn_on_card_memory(d, n_max, heads, lanes, word_units, windows, kv_fifo=16,
                        kv_first=False):  # fmt: skip
    """A component: AttnHead(kv_port) on CardMemory, the unit's query and run ports and the
    memory's port, weight port and KV write port outside."""
    from amaranth import Module
    from amaranth.lib import wiring
    from amaranth.lib.wiring import In, Out

    from hardware.rtl.card_mem import UNIT, CardMemory
    from hardware.rtl.layer_unit import AttnHead

    class AttnOnCardMemory(wiring.Component):
        def __init__(self):
            self.attn = AttnHead(d, n_max, slots=len(windows), heads=heads, lanes=lanes,
                                 kv_port=True, kv_fifo=kv_fifo)  # fmt: skip
            self.cm = CardMemory(self.attn, weight_w=64, word_w=UNIT * word_units,
                                 kv_base=1 << 20, windows=windows, kv_first=kv_first)  # fmt: skip
            members = {}
            for name in _ATTN_PORTS:
                mem = self.attn.signature.members[name]
                members[name] = (In if mem.flow == wiring.In else Out)(mem.shape)
            for name, mem in self.cm.signature.members.items():
                if name.startswith(("m_", "w_", "kv_wr")):
                    members[name] = (In if mem.flow == wiring.In else Out)(mem.shape)
            super().__init__(members)

        def elaborate(self, platform):
            m = Module()
            m.submodules.attn, m.submodules.cm = self.attn, self.cm
            for name, mem in self.signature.members.items():
                inner = self.attn if name in _ATTN_PORTS else self.cm
                if mem.flow == wiring.In:
                    m.d.comb += getattr(inner, name).eq(getattr(self, name))
                else:
                    m.d.comb += getattr(self, name).eq(getattr(inner, name))
            for name, mem in self.cm.signature.members.items():
                if name.startswith(("k_req", "k_rsp", "v_req", "v_rsp")):
                    if mem.flow == wiring.In:  # the attention's request into the memory
                        m.d.comb += getattr(self.cm, name).eq(getattr(self.attn, name))
                    else:
                        m.d.comb += getattr(self.attn, name).eq(getattr(self.cm, name))
            return m

    return AttnOnCardMemory()


class Bench:
    """The Verilated component and the memory on its port: a request taken every cycle,
    done then in order, a read's answer ``latency`` cycles later; a weight fetch that asks
    for a word every cycle while ``weights_on``."""

    def __init__(self, vc, word_w, latency, rng):
        self.vc, self.word_w, self.latency, self.rng = vc, word_w, latency, rng
        self.mem: dict[int, int] = {}
        self.due: list = []
        self.cycle = 0
        self.weights_on = False
        self.weight_reads = 0
        self.outs: list = []

    def step(self):
        vc = self.vc
        vc.set("m_req_ready", 1)
        now = bool(self.due) and self.due[0][0] <= self.cycle
        vc.set("m_rsp_valid", int(now))
        if now:
            vc.set("m_rsp_data", self.due.pop(0)[1])
        vc.set("w_req_valid", int(self.weights_on))
        vc.set("w_req_addr", self.cycle & 0xFFFF)
        if vc.get("m_req_valid"):
            addr = vc.get("m_req_addr")
            if vc.get("m_req_we"):
                word, data, mask = self.mem.get(addr, 0), vc.get("m_req_data"), vc.get("m_req_mask")
                for j in range(self.word_w // 512):
                    if mask >> j & 1:
                        um = ((1 << 512) - 1) << (512 * j)
                        word = word & ~um | data & um
                self.mem[addr] = word
            else:
                self.due.append((self.cycle + self.latency, self.mem.get(addr, 0)))
        if self.weights_on and vc.get("w_req_ready"):
            self.weight_reads += 1
        if vc.get("y_valid"):
            self.outs.append(vc.get("y"))
        vc.tick()
        self.cycle += 1


def _word(vals):
    return sum(
        int(b) << (64 * j) for j, b in enumerate(np.asarray(vals, np.float64).view(np.uint64))
    )


def write_cache(b, slot, k, v, first=0):
    """Keys and values ``first`` on, through the KV write port, a chunk a cycle."""
    vc = b.vc
    for t in range(first, len(k)):
        for c in range(k.shape[1] // 8):
            for value, mat in ((0, k), (1, v)):
                vc.set("kv_wr_valid", 1)
                vc.set("kv_wr_value", value)
                vc.set("kv_wr_slot", slot)
                vc.set("kv_wr_key", t)
                vc.set("kv_wr_chunk", c)
                vc.set("kv_wr_data", _word(mat[t, c * 8 : (c + 1) * 8]))
                while not vc.get("kv_wr_ready"):
                    b.step()
                b.step()
    vc.set("kv_wr_valid", 0)


def attend(b, q, n, lo, slot, q_scale, chunks):
    """One run: the queries in, the start, the cycles from the start to the last output."""
    vc = b.vc
    for h in range(len(q)):
        for c in range(chunks):
            vc.set("q_we", 1)
            vc.set("q_head", h)
            vc.set("q_chunk", c)
            vc.set("q_data", _word(q[h, c * 8 : (c + 1) * 8]))
            b.step()
    vc.set("q_we", 0)
    vc.set("n", n)
    vc.set("lo", lo)
    vc.set("slot", slot)
    vc.set("scale", int(np.float64(q_scale).view(np.uint64)))
    while not vc.get("ready"):
        b.step()
    b.outs = []
    vc.set("start", 1)
    c0 = b.cycle
    b.step()
    vc.set("start", 0)
    while len(b.outs) < chunks:
        b.step()
    cycles = b.cycle - c0
    while vc.get("busy"):
        b.step()
    mask = 2**64 - 1
    got = [np.array([(w >> (512 * h + 64 * j)) & mask for w in b.outs for j in range(8)],
                    dtype=np.uint64) for h in range(len(q))]  # fmt: skip
    return got, cycles


def main() -> int:
    from attn_overlap_cycles import host_attend

    from hardware.rtl.verilator_unit import VerilatedComponent

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--units", type=int, nargs="+", default=[8, 1], help="512-bit units a word")
    ap.add_argument("--keys", type=int, default=512)
    ap.add_argument("--window", type=int, default=64, help="the ring slot's window")
    ap.add_argument("--latency", type=int, default=20)
    ap.add_argument("--kv-first", action="store_true",
                    help="the attention's reads before the weight fetch's (CardMemory kv_first)")  # fmt: skip
    ap.add_argument("--kv-fifo", type=int, nargs="+", default=[16],
                    help="the attention's beats asked for ahead of use (AttnHead kv_fifo)")  # fmt: skip
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    d, heads, lanes, n = 256, 4, 8, args.keys
    q_scale = float(d**-0.5)
    rng = np.random.default_rng(args.seed)
    k = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-3, 3, (n, 1))
    v = rng.standard_normal((n, d)) * 2.0 ** rng.integers(-6, 6, (n, d))
    q = rng.standard_normal((heads, d)) * 3.0
    want = host_attend(q, k, v, 0, q_scale).view(np.uint64)
    lo_w = n - args.window
    want_w = host_attend(q, k, v, lo_w, q_scale).view(np.uint64)
    on_chip = json.loads((ROOT / "results" / "attn_long_context.json").read_text())
    ref = next(r for r in on_chip["runs"] if r["keys"] == n and r["window_from"] == 0)
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "SIMULATED (AttnHead + CardMemory RTL, Verilator; a Python memory "
        "model answering in order after the latency, ready every cycle)",
        "shape": {"head_dim": d, "heads": heads, "kv_heads": 1, "lanes": lanes},
        "keys": n,
        "latency": args.latency,
        "on_chip_cycles": ref["cycles"],
        "rows": [],
    }
    for units, kv_fifo in ((u, f) for u in args.units for f in args.kv_fifo):
        t0 = time.perf_counter()
        dut = attn_on_card_memory(d, n + 8, heads, lanes, units, [None, args.window], kv_fifo,
                                  args.kv_first)  # fmt: skip
        vc = VerilatedComponent(dut, top=f"attn_card_mem_u{units}_f{kv_fifo}"
                                + ("_kvfirst" if args.kv_first else ""))  # fmt: skip
        build_s = time.perf_counter() - t0
        try:
            b = Bench(vc, 512 * units, args.latency, rng)
            write_cache(b, 0, k, v)  # the global slot: every key
            write_cache(b, 1, k, v)  # the local slot: its ring, written past its length
            ring = dut.cm.rings[1]
            for weights_on in (False, True):
                b.weights_on = weights_on
                w0 = b.weight_reads
                got, cyc = attend(b, q, n, 0, 0, q_scale, d // 8)
                gw, cyc_w = attend(b, q, n, lo_w, 1, q_scale, d // 8)
                exact = all(np.array_equal(got[h], want[h]) for h in range(heads))
                exact_w = all(np.array_equal(gw[h], want_w[h]) for h in range(heads))
                row = {
                    "word_bits": 512 * units,
                    "words_a_beat": lanes // units,
                    "kv_fifo": kv_fifo,
                    "kv_first": args.kv_first,
                    "weight_fetch_every_cycle": weights_on,
                    "global_cycles": cyc,
                    "global_vs_on_chip": round(cyc / ref["cycles"], 3),
                    "global_hosts_bits": bool(exact),
                    "windowed_keys": args.window,
                    "ring_keys": ring,
                    "windowed_cycles": cyc_w,
                    "windowed_hosts_bits": bool(exact_w),
                    "weight_words_read": b.weight_reads - w0,
                    "build_s": round(build_s, 1),
                }
                report["rows"].append(row)
                print(json.dumps(row), flush=True)
                b.weights_on = False
        finally:
            vc.close()
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    ok = all(r["global_hosts_bits"] and r["windowed_hosts_bits"] for r in report["rows"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
