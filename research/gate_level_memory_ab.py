"""Gate-level A/B with the accumulators: what Stage A's rail memory adds to a weight's cost.

CLM-112 compared the arithmetic only. RailNet's Stage A also reads and writes a 48-bit rail
accumulator for every route term, and Stage B reads (and clears) every rail once a row,
while a dense MAC keeps its one accumulator in a register. This counts that storage, with
the same method and the same real data. Each lane's rail accumulators are built as a
standard-cell register file:

  read     a ``rails``-to-1 multiplexer of 48-bit words (``word_select``), synthesized by
           Yosys to static CMOS gates (``abc -g cmos3``) and simulated gate by gate on the
           real address and data stream: every term's read in Stage A, and Stage B's walk
           over the rails (each read clears the word)
  decode   the write address to a one-hot word enable, synthesized and simulated the same way
  flip-flops  a written word's 48 flip-flops (one clock-gated word a write): CLK units of
           switched capacitance each for the clock, D units for each bit that changes
           (stated constants, varied x0.5 / x2 below)

The dense MACs keep a register of their accumulator's width (32 bits BF16, 101 bits exact),
clocked every operation, with the same constants. Their weight fetch (16 bits a weight)
and RailNet's (its coded route stream) are still not counted; RailNet's is the smaller.

Data: Gemma 3 1B layer 0's q_proj (K = 1,152) and down_proj (K = 6,912), real BF16 weights,
real routes at 256 and at 128 rails, real activations. Per-op arithmetic energies come from
CLM-112 (`results/gate_level_energy_ab.json`).

Evidence: gate counts MEASURED; read / decode switching SIMULATED on real streams; the
flip-flop constants and the energy per weight MODELLED. An SRAM macro reads more cheaply
than a multiplexer tree of this size, so the register file is the costly choice for
RailNet here.

    python3.13 research/gate_level_memory_ab.py --out results/gate_level_memory_ab.json
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amaranth import Const, Module, Mux, Signal  # noqa: E402
from amaranth.lib import wiring  # noqa: E402
from amaranth.lib.wiring import In, Out  # noqa: E402

import gate_level_energy_ab as gl  # noqa: E402

ACC_W, LANES = gl.ACC_W, gl.LANES
CLK, D = (
    16.0,
    12.0,
)  # flip-flop: clock load a clocked cycle (both edges), internal load a data toggle


class RailRead(wiring.Component):
    """A register file's read port. ``style="onehot"`` (default): the address decoded to word
    lines, each word ANDed with its line and the words ORed together -- a read switches two
    word lines and the bits that differ from the last word read. ``style="mux"``: a binary
    multiplexer tree (``word_select``, what Yosys builds by itself), where every address bit
    drives a whole level of the tree."""

    def __init__(self, words: int, width: int = ACC_W, style: str = "onehot"):
        self.words, self.width, self.style = words, width, style
        super().__init__(
            {"mem": In(words * width), "addr": In((words - 1).bit_length()), "out": Out(width)}
        )

    def elaborate(self, platform):
        m = Module()
        if self.style == "mux":
            m.d.comb += self.out.eq(self.mem.word_select(self.addr, self.width))
            return m
        line = Signal(self.words)
        m.d.comb += line.eq(Const(1, self.words) << self.addr)
        terms = [Mux(line[w], self.mem.word_select(w, self.width), 0) for w in range(self.words)]
        while len(terms) > 1:  # a balanced OR tree
            terms = [
                terms[i] | terms[i + 1] if i + 1 < len(terms) else terms[i]
                for i in range(0, len(terms), 2)
            ]
        m.d.comb += self.out.eq(terms[0])
        return m


class RailWriteDecode(wiring.Component):
    def __init__(self, words: int):
        self.words = words
        super().__init__({"addr": In((words - 1).bit_length()), "we": In(1), "en": Out(words)})

    def elaborate(self, platform):
        m = Module()
        m.d.comb += self.en.eq(Mux(self.we, Const(1, self.words) << self.addr, 0))
        return m


class GroupEnable(wiring.Component):
    """Bit-group clock gating's enables: a word's ``group``-bit groups whose bits a write
    changes (OR of old XOR new over the group) -- only those groups' flip-flops are clocked."""

    def __init__(self, width: int, group: int):
        self.width, self.group = width, group
        self.n = -(-width // group)
        super().__init__({"old": In(width), "new": In(width), "en": Out(self.n)})

    def elaborate(self, platform):
        m = Module()
        x = Signal(self.width)
        m.d.comb += x.eq(self.old ^ self.new)
        for g in range(self.n):
            m.d.comb += self.en[g].eq(
                x[g * self.group : min(self.width, (g + 1) * self.group)].any()
            )
        return m


def group_stats(olds, news, width: int, group: int) -> tuple[int, int, int]:
    """Over writes (old -> new, ``width``-bit words): the groups that change, their bits,
    and the groups there are."""
    n = -(-width // group)
    mask = (1 << width) - 1
    changed = bits = 0
    for o, w in zip(olds, news):
        x = (int(o) ^ int(w)) & mask
        for g in range(n):
            if (x >> (g * group)) & ((1 << group) - 1):
                changed += 1
                bits += min(group, width - g * group)
    return changed, bits, n * len(olds)


def mem_bits(states: np.ndarray, width: int = ACC_W) -> np.ndarray:
    """(n, words) words (int64, any sign) -> (n, words * width) bool, word w at [w * width, ...)."""
    u = (states.astype(np.int64) & ((1 << width) - 1)).astype("<u8")
    b = np.unpackbits(
        u.view(np.uint8).reshape(states.shape[0], states.shape[1], 8), axis=2, bitorder="little"
    )
    return b[:, :, :width].reshape(states.shape[0], -1).astype(bool)


def popcount48(a: np.ndarray, b: np.ndarray, width: int = ACC_W) -> int:
    x = (a.astype(np.int64) ^ b.astype(np.int64)) & ((1 << width) - 1)
    return int(np.unpackbits(x.astype("<u8").view(np.uint8)).sum())


class Lane:
    """One lane's register file: its ops recorded, then simulated in chunks."""

    def __init__(self, words: int, width: int = ACC_W):
        self.words, self.width = words, width
        self.state = np.zeros(words, dtype=np.int64)
        self.addr: list[int] = []
        self.before: list[np.ndarray] = []
        self.flip = 0  # data bits that change, every write
        self.writes = 0
        self.wold: list[int] = []  # every write's old and new word
        self.wnew: list[int] = []

    def access(self, addr: int, new: int | None):
        """A read of ``addr`` (state as it is), then a write of ``new`` (None: no write)."""
        self.addr.append(addr)
        self.before.append(self.state.copy())
        if new is not None:
            old = self.state[addr]
            self.flip += popcount48(np.array([old]), np.array([new]), self.width)
            self.state[addr] = new
            self.writes += 1
            self.wold.append(int(old))
            self.wnew.append(int(new))


def simulate_lane(lane: Lane, read_sim, dec_sim, chunk: int = 1024) -> tuple[float, float, int]:
    """Switched capacitance of the lane's reads and write decodes over its recorded ops."""
    n = len(lane.addr)
    if n == 0:
        return 0.0, 0.0, 0
    aw = (lane.words - 1).bit_length()
    e_read = e_dec = 0.0
    prev_r = prev_d = None
    for s in range(0, n, chunk):
        st = np.stack(lane.before[s : s + chunk])
        ad = np.array(lane.addr[s : s + chunk])
        _, sw, prev_r = read_sim.run(
            {"mem": mem_bits(st, lane.width), "addr": gl.to_bits(ad.tolist(), aw)}, prev_r
        )
        e_read += sw
        _, sw, prev_d = dec_sim.run(
            {"addr": gl.to_bits(ad.tolist(), aw), "we": np.ones((len(ad), 1), bool)}, prev_d
        )
        e_dec += sw
    return e_read, e_dec, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model_data_gemma3_1b")
    ap.add_argument("--tensor", action="append", default=[])
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--rails", default="256,128")
    ap.add_argument(
        "--hot",
        type=int,
        default=0,
        help="a lane's N busiest rails in a separate N-word register file (0: none)",
    )
    ap.add_argument("--energy", default="results/gate_level_energy_ab.json")
    ap.add_argument(
        "--prompt",
        default="The quick brown fox jumps over the lazy dog, and then it runs back home",
    )
    ap.add_argument(
        "--liberty",
        default=None,
        help="a cell library (sky130_fd_sc_hd): read ports and decoders mapped to it and their energy "
        "from OpenSTA, flip-flop energies from its dfxtp_1 / dlclkp_1 (research/sky130_power.py); "
        "--energy then names a --liberty run of gate_level_energy_ab.py",
    )
    ap.add_argument("--period-ns", type=float, default=10.0)
    ap.add_argument(
        "--storage",
        choices=("flop", "latch"),
        default="flop",
        help="--liberty: the register files' cells: dfxtp_1 flip-flops, or dlxtp_1 latches (a "
        "latch-based standard-cell memory; the dense registers stay flip-flops)",
    )
    ap.add_argument(
        "--clock-groups",
        default="",
        help="--liberty: also price bit-group clock gating at these group widths (e.g. 8,11,16): a "
        "write clocks only the groups it changes, each through its own gate; the dense registers too",
    )
    ap.add_argument("--wire-load", default="Small")
    ap.add_argument("--out", default="results/gate_level_memory_ab.json")
    a = ap.parse_args()
    tensors = a.tensor or [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]
    rail_counts = [int(x) for x in a.rails.split(",")]

    from railnet.compiler.compiler import RailNetCompiler
    from railnet.safetensors_reader import read_tensor_bits

    t0 = time.perf_counter()
    arith = {
        r["tensor"]: r.get("switched_cap_per_op") or r["pj_per_op"]
        for r in json.load(open(a.energy))["rows"]
    }
    work = Path(tempfile.mkdtemp(prefix="gate_mem_"))
    sims, trans, verilog = {}, {}, {}
    sp = ff = None
    clk_u, d_u, gate_u = CLK, D, 0.0
    dense_clk = dense_d = None
    if a.liberty:
        import sky130_power as sp

        ff = sp.ff_energies(Path(a.liberty), a.period_ns)
        clk_u, d_u, gate_u = ff["clock_pj"], ff["data_pj"], ff["gate_pj"]
        print("flip-flop", ff, flush=True)
        # the dense MACs' accumulator registers stay flip-flops (written every operation)
        dense_clk, dense_d = clk_u, d_u
        if a.storage == "latch":
            lt = sp.ff_energies(Path(a.liberty), a.period_ns, storage="latch")
            clk_u, d_u, gate_u = lt["clock_pj"], lt["data_pj"], lt["gate_pj"]
            ff = {**ff, "latch": lt}
            print("latch", lt, flush=True)
    for R in rail_counts + ([a.hot] if a.hot else []):
        for kind, comp in (("read", RailRead(R)), ("dec", RailWriteDecode(R))):
            if sp:
                syn = sp.synthesize(comp, f"{kind}{R}", work, Path(a.liberty))
                sims[(kind, R)] = sp.LibSim(syn["netlist"], Path(a.liberty))
                verilog[(kind, R)] = syn["verilog"]
                trans[f"{kind}_{R}"] = {"cells": syn["cells"], "area_um2": syn["area_um2"]}
                print(f"{kind} {R}: {syn['cells']} cells, {syn['area_um2']} um2", flush=True)
                continue
            syn = gl.synthesize(f"{kind}{R}", work, comp)
            sims[(kind, R)] = gl.GateSim(syn["netlist"])
            trans[f"{kind}_{R}"] = syn["transistors"]
            print(f"{kind} {R}: {syn['transistors']} transistors", flush=True)

    groups = [int(g) for g in a.clock_groups.split(",") if g]
    if groups and not a.liberty:
        raise SystemExit("--clock-groups needs --liberty (clock-gate energies from the library)")
    gsims: dict = {}

    def enable_energy(width: int, group: int, olds, news) -> float:
        """The group enables' energy over these writes (pJ, OpenSTA), mapped once a shape."""
        if not olds:
            return 0.0
        key = (width, group)
        if key not in gsims:
            syn_g = sp.synthesize(
                GroupEnable(width, group), f"gen{width}_{group}", work, Path(a.liberty)
            )
            gsims[key] = (sp.LibSim(syn_g["netlist"], Path(a.liberty)), syn_g["verilog"])
        sim_g, v_g = gsims[key]
        sim_g.reset()
        mask = (1 << width) - 1
        for s0 in range(0, len(olds), 4096):
            o = [int(v) & mask for v in olds[s0 : s0 + 4096]]
            w = [int(v) & mask for v in news[s0 : s0 + 4096]]
            sim_g.run({"old": gl.to_bits(o, width), "new": gl.to_bits(w, width)}, None)
        pw = sp.sta_power(sim_g, v_g, Path(a.liberty), a.period_ns, a.wire_load)
        return pw["pj_per_op"]["dynamic"] * len(olds)

    acts = gl.capture_activations(a.model_dir, a.prompt, a.tokens)
    model_file = os.path.join(a.model_dir, "model.safetensors")
    rng = np.random.default_rng(0)
    results = []
    for tname in tensors:
        key = "q_proj" if "q_proj" in tname else "down_proj"
        raw, shape, fmt = read_tensor_bits(tname, model_file=model_file)
        out_f, k = int(shape[0]), int(shape[1])
        wbits = np.asarray(raw, dtype=np.uint16).reshape(out_f, k)
        rows = sorted(rng.choice(out_f, size=a.rows, replace=False).tolist())
        X = acts[key]
        xi_all = [gl.block_fixed(X[t].astype(np.float32)) for t in range(X.shape[0])]
        weights = len(rows) * X.shape[0] * k
        e_arith = arith[tname]

        # the dense MACs' accumulator registers: bits that change each op, from the real sums
        flip_exact = flip_bf16 = 0
        dense_ow = {
            "dense_bf16": ([], []),
            "dense_exact": ([], []),
        }  # every op's register old / new
        for xi, tok in zip(xi_all, range(X.shape[0])):
            xb = gl.bf16_value(gl.bf16_bits(X[tok].astype(np.float32)))
            for i in rows:
                w = wbits[i]
                prod = xb * gl.bf16_value(w)
                acc_f = np.float32(0)
                acc_i = 0
                wmask = (1 << gl.DENSE_W) - 1
                for j in range(k):
                    nf = np.float32(acc_f + prod[j])
                    ob = int(np.array([acc_f], np.float32).view(np.uint32)[0])
                    nb = int(np.array([nf], np.float32).view(np.uint32)[0])
                    flip_bf16 += bin(ob ^ nb).count("1")
                    if groups:
                        dense_ow["dense_bf16"][0].append(ob)
                        dense_ow["dense_bf16"][1].append(nb)
                    acc_f = nf
                    wj = int(w[j])
                    e = (wj >> 7) & 0xFF
                    sig = (wj & 0x7F) | (0x80 if e else 0)
                    sig = -sig if wj >> 15 else sig
                    # the shift base: the tensor's smallest nonzero weight exponent (as CLM-112)
                    ni = acc_i + gl.wrap(
                        (int(xi[j]) * sig) << ((max(e, 1) - w_base_of(wbits)) & 63),
                        gl.ACT_W + 9 + gl.SHIFT_MAX,
                    )
                    flip_exact += bin((acc_i & wmask) ^ (ni & wmask)).count("1")
                    if groups:
                        dense_ow["dense_exact"][0].append(acc_i & wmask)
                        dense_ow["dense_exact"][1].append(ni & wmask)
                    acc_i = ni
        dense_reg = {
            "dense_bf16": (flip_bf16 / weights, 32),
            "dense_exact": (flip_exact / weights, gl.DENSE_W),
        }
        dense_groups, dense_en = {}, {}
        for name, (_f, width) in dense_reg.items():
            for g in groups:
                dense_groups[(name, g)] = group_stats(*dense_ow[name], width, g)
                dense_en[(name, g)] = enable_energy(width, g, *dense_ow[name])

        per_rails = {}
        for R in rail_counts:
            comp = RailNetCompiler(model="generic", default_dtype=fmt)
            ct = comp.compile_tensor(
                raw, dtype=fmt, rails=R, max_terms=3, name=tname, shape=(out_f, k)
            )
            routes = ct.routes
            rail_vals = gl.bf16_value(np.asarray(ct.rails_bits, dtype=np.uint16)).astype(np.float64)
            sign = route_sign_convention(routes, rail_vals)
            # --hot N: each lane's N busiest rails (over the whole tensor: a compile-time choice; the
            # compiler numbers them 0..N-1, so "hot" is one compare) live in an N-word register file
            N = a.hot
            hot_map: list[dict] = [{} for _ in range(LANES)]
            if N:
                ids, counts = np.unique(wbits, return_counts=True)
                use = np.zeros((LANES, R), dtype=np.int64)
                for u, c in zip(ids, counts):
                    for t_i, (r, _s) in enumerate(routes[int(u)]):
                        use[t_i, r] += c
                for t_i in range(LANES):
                    hot_map[t_i] = {int(r): h for h, r in enumerate(np.argsort(-use[t_i])[:N])}
            lanes_a = [Lane(R) for _ in range(LANES)]
            lanes_b = [Lane(R) for _ in range(LANES)]
            hot_a = [Lane(N) for _ in range(LANES)] if N else []
            hot_b = [Lane(N) for _ in range(LANES)] if N else []
            terms = hot_terms = 0
            for xi in xi_all:
                for i in rows:
                    for ln in lanes_a + hot_a:
                        ln.state[:] = 0
                    for j in range(k):
                        for t_i, (r, s) in enumerate(routes[int(wbits[i, j])]):
                            h = hot_map[t_i].get(r)
                            ln, addr = (hot_a[t_i], h) if h is not None else (lanes_a[t_i], r)
                            old = int(ln.state[addr])
                            ln.access(addr, old - int(xi[j]) if sign(s) < 0 else old + int(xi[j]))
                            terms += 1
                            hot_terms += h is not None
                    # Stage B: every rail read once from each lane, and cleared
                    for t_i, (la, lb) in enumerate(zip(lanes_a, lanes_b)):
                        lb.state[:] = la.state
                        for r in range(R):
                            if r not in hot_map[t_i]:
                                lb.access(r, 0)
                    for ha, hb in zip(hot_a, hot_b):
                        hb.state[:] = ha.state
                        for r in range(N):
                            hb.access(r, 0)
            res = {"terms_per_weight": round(terms / weights, 4)}
            if N:
                res["hot_rails"] = N
                res["hot_share_of_terms"] = round(hot_terms / terms, 4)
            tot = {}
            for stage, lanes in (
                ("a", [(ln, R) for ln in lanes_a] + [(ln, N) for ln in hot_a]),
                ("b", [(ln, R) for ln in lanes_b] + [(ln, N) for ln in hot_b]),
            ):
                er = ed = 0.0
                n = flips = writes = 0
                for ln, words in lanes:
                    r_, d_, c_ = simulate_lane(ln, sims[("read", words)], sims[("dec", words)])
                    er, ed, n = er + r_, ed + d_, n + c_
                    flips, writes = flips + ln.flip, writes + ln.writes
                if sp:  # the stage's reads and decodes, every lane's, priced by OpenSTA
                    er = ed = 0.0
                    for (kind, words), s_ in sims.items():
                        if s_.vectors:
                            pw = sp.sta_power(
                                s_,
                                verilog[(kind, words)],
                                Path(a.liberty),
                                a.period_ns,
                                a.wire_load,
                            )
                            e = pw["pj_per_op"]["dynamic"] * s_.vectors
                            er, ed = (er + e, ed) if kind == "read" else (er, ed + e)
                            s_.reset()
                tot[stage] = {
                    "reads": n,
                    "read": er,
                    "decode": ed,
                    "flips": flips,
                    "writes": writes,
                }
                if groups:
                    olds = [v for ln, _w in lanes for v in ln.wold]
                    news = [v for ln, _w in lanes for v in ln.wnew]
                    tot[stage]["groups"] = {
                        g: (*group_stats(olds, news, ACC_W, g), enable_energy(ACC_W, g, olds, news))
                        for g in groups
                    }
            dg = 4 if sp else 1  # pJ or switched-capacitance units
            res["stage_a"] = {
                "read_per_term": round(tot["a"]["read"] / tot["a"]["reads"], dg),
                "decode_per_term": round(tot["a"]["decode"] / tot["a"]["reads"], dg),
                "bits_flipped_per_term": round(tot["a"]["flips"] / tot["a"]["writes"], 2),
            }
            res["stage_b"] = {
                "read_per_rail": round(tot["b"]["read"] / tot["b"]["reads"], dg),
                "bits_cleared_per_rail": round(tot["b"]["flips"] / tot["b"]["writes"], 2),
            }

            def per_weight(clk, d, gate):
                # a write clocks its word's ACC_W flip-flops through one clock gate (gate: 0 in the
                # switched-capacitance proxy, a dlclkp_1's enabled cycle with --liberty)
                mem = (
                    tot["a"]["read"]
                    + tot["a"]["decode"]
                    + tot["b"]["read"]
                    + tot["b"]["decode"]
                    + (tot["a"]["flips"] + tot["b"]["flips"]) * d
                    + (tot["a"]["writes"] + tot["b"]["writes"]) * (ACC_W * clk + gate)
                ) / weights
                arith_a = terms / weights * e_arith["rail_a"]
                arith_b = (R / k) * e_arith[
                    "rail_b"
                ]  # CLM-112's Stage B op (per-op energy at R rails taken as at 256)
                return mem, arith_a + arith_b

            sens = {}
            for label, clk, d in (
                ("nominal", clk_u, d_u),
                ("ff_x0.5", clk_u / 2, d_u / 2),
                ("ff_x2", clk_u * 2, d_u * 2),
            ):
                mem, ar = per_weight(clk, d, gate_u * clk / clk_u)
                dense = {}
                dc, dd = (dense_clk * clk / clk_u, dense_d * d / d_u) if dense_clk else (clk, d)
                for name, (flip, width) in dense_reg.items():
                    dense[name] = e_arith[name] + flip * dd + width * dc
                sens[label] = {
                    "railnet_arith": round(ar, dg + 1),
                    "railnet_memory": round(mem, dg + 1),
                    "railnet_total": round(ar + mem, dg + 1),
                    "dense_exact_total": round(dense["dense_exact"], dg + 1),
                    "dense_bf16_total": round(dense["dense_bf16"], dg + 1),
                    "vs_dense_exact": round((ar + mem) / dense["dense_exact"], 3),
                    "vs_dense_bf16": round((ar + mem) / dense["dense_bf16"], 3),
                    "memory_share_of_railnet": round(mem / (ar + mem), 3),
                }
            res["per_weight"] = sens
            if groups:
                cg = {}
                for g in groups:
                    mem = (
                        tot["a"]["read"]
                        + tot["a"]["decode"]
                        + tot["b"]["read"]
                        + tot["b"]["decode"]
                        + (tot["a"]["flips"] + tot["b"]["flips"]) * d_u
                    )
                    for st_ in ("a", "b"):
                        changed, bits, ngr, en_e = tot[st_]["groups"][g]
                        mem += (
                            tot[st_]["writes"] * gate_u
                            + changed * gate_u
                            + (ngr - changed) * ff["gate_off_pj"]
                            + bits * clk_u
                            + en_e
                        )
                    mem /= weights
                    ar = terms / weights * e_arith["rail_a"] + (R / k) * e_arith["rail_b"]
                    dense = {}
                    for name, (flip, width) in dense_reg.items():
                        changed, bits, ngr = dense_groups[(name, g)]
                        ops_ = len(dense_ow[name][0])
                        dcl, ddl = (
                            dense_clk or clk_u,
                            dense_d or d_u,
                        )  # the dense registers: flip-flops
                        dense[name] = (
                            e_arith[name]
                            + flip * ddl
                            + (
                                changed * gate_u
                                + (ngr - changed) * ff["gate_off_pj"]
                                + bits * dcl
                                + dense_en[(name, g)]
                            )
                            / ops_
                        )
                    cg[str(g)] = {
                        "railnet_memory": round(mem, 5),
                        "railnet_total": round(ar + mem, 5),
                        "dense_exact_total": round(dense["dense_exact"], 5),
                        "dense_bf16_total": round(dense["dense_bf16"], 5),
                        "vs_dense_exact": round((ar + mem) / dense["dense_exact"], 3),
                        "vs_dense_bf16": round((ar + mem) / dense["dense_bf16"], 3),
                        "stage_a_groups_changed_per_write": round(
                            tot["a"]["groups"][g][0] / tot["a"]["writes"], 3
                        ),
                    }
                res["clock_groups"] = cg
                print(json.dumps({"tensor": tname, "rails": R, "clock_groups": cg}), flush=True)
            per_rails[str(R)] = res
            print(json.dumps({"tensor": tname, "rails": R, "nominal": sens["nominal"]}), flush=True)
        results.append(
            {
                "tensor": tname,
                "K": k,
                "rows": rows,
                "tokens": int(X.shape[0]),
                "weights": weights,
                "dense_register_bits_flipped_per_op": {
                    n: round(v[0], 2) for n, v in dense_reg.items()
                },
                "by_rails": per_rails,
            }
        )

    out = {
        "description": "Gate-level A/B including the accumulators: RailNet's per-lane rail register files (read "
        "multiplexer and write decoder synthesized and simulated on real streams, flip-flops as stated "
        "constants) against the dense MACs' accumulator registers, on Gemma 3 1B layer-0 real data.",
        "evidence_tier": (
            "cells MEASURED (sky130_fd_sc_hd); read / decode switching SIMULATED (zero-delay, real "
            "streams) and priced by OpenSTA with the library; flip-flop and clock-gate energies from "
            "the library by OpenSTA; energy per weight SIMULATED with stated structure (a write clocks "
            "one word through one clock gate; no clock tree)"
            if sp
            else "gate counts MEASURED; read / decode switching SIMULATED (zero-delay, real streams); "
            "flip-flop clock and data costs and energy per weight MODELLED"
        ),
        "flip_flop_constants": (
            {
                "clock_pj": clk_u,
                "data_pj": d_u,
                "gate_pj": gate_u,
                "source": ff,
                "note": "pJ, sky130 tt by OpenSTA; varied x0.5 and x2",
            }
            if sp
            else {
                "clock_per_clocked_cycle": CLK,
                "data_per_toggle": D,
                "note": "units of the CLM-112 switched-capacitance proxy; varied x0.5 and x2",
            }
        ),
        **(
            {
                "sky130": {
                    "liberty": Path(a.liberty).name,
                    "period_ns": a.period_ns,
                    "wire_load": a.wire_load,
                    "unit": "pJ",
                }
            }
            if sp
            else {}
        ),
        "transistors": trans,
        "rows": results,
        "not_counted": "weight / route fetch (dense 16 bits a weight; RailNet its coded routes), the clock tree, "
        "glitches, Stage A forwarding and pipeline registers",
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("->", a.out)
    return 0


_W_BASE: dict = {}


def w_base_of(wbits: np.ndarray) -> int:
    """The tensor's smallest nonzero weight exponent (the dense exact MAC's shift base)."""
    key = id(wbits)
    if key not in _W_BASE:
        e = ((wbits >> 7) & 0xFF).astype(int)
        nz = (wbits & 0x7FFF) != 0
        _W_BASE[key] = int(np.min(np.where(e == 0, 1, e)[nz]))
    return _W_BASE[key]


def route_sign_convention(routes: dict, rail_vals: np.ndarray):
    items = list(routes.items())[:2000]
    for fn in (
        lambda s: -1 if s < 0 else 1,
        lambda s: -1 if s == 1 else 1,
        lambda s: -1 if s == 0 else 1,
    ):
        if all(
            sum(fn(s) * rail_vals[r] for r, s in terms)
            == float(gl.bf16_value(np.array([b], np.uint16))[0])
            for b, terms in items
        ):
            return fn
    raise RuntimeError("no sign convention rebuilds the routes")


if __name__ == "__main__":
    raise SystemExit(main())
