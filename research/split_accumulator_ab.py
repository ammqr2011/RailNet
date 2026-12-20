"""Split Stage A accumulators: the low bits every term, the high bits only on a carry.

sky130 put RailNet's rail accumulators at two thirds of its energy a weight (CLM-121): a
term reads a 44-bit word, adds, and clocks 44 flip-flops back. An activation is 32 bits,
so a term's add changes the low 32 bits of the rail's sum and the high 12 only when the
low part carries or borrows -- about one term in eight on real data. Clock gating every
group of bits by whether it changed bought nothing (the enables cost what they saved).
This splits the accumulator instead:

  low   a LOW-bit register file per lane, read, added and written every term; the add
        (LowAdd) gives the carry or borrow out of the low bits
  high  an (ACC_W - LOW)-bit register file, read, stepped by +-1 (HighStep) and written
        only on a carry or borrow -- the adder's own carry is the enable, nothing to compare

{high, low} is the same two's-complement number as the one wide accumulator, bit for bit,
so Stage B and the result do not change (Stage B reads both). Both designs are recorded
on the same real stream (Gemma 3 1B layer 0, real weights, routes, activations; each
tensor at the rail count the energy policy gives it, a 32-word hot file) and priced the
same way: sky130 cells, the liberty's functions, OpenSTA (research/sky130_power.py), the
library's flip-flop and clock-gate energies.

    RAILNET_ACC_W=44 python3.13 research/split_accumulator_ab.py --liberty <tt.lib> \\
        --out results/sky130_split_accumulator.json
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

from amaranth import Module, Mux, Signal, signed, unsigned  # noqa: E402
from amaranth.lib import wiring  # noqa: E402
from amaranth.lib.wiring import In, Out  # noqa: E402

import gate_level_energy_ab as gl  # noqa: E402
import gate_level_memory_ab as gm  # noqa: E402
import sky130_power as sp  # noqa: E402

ACC_W, LANES, ACT_W = gl.ACC_W, gl.LANES, gl.ACT_W


def low_add(low: int):
    class LowAdd(wiring.Component):
        """l (unsigned, ``low`` bits) +/- x: the new low bits and the carry (up) or borrow (down)."""

        x: In(signed(ACT_W))
        neg: In(1)
        l: In(unsigned(low))  # noqa: E741
        out: Out(unsigned(low))
        up: Out(1)
        down: Out(1)

        def elaborate(self, platform):
            m = Module()
            s = Signal(signed(low + 2))
            m.d.comb += [
                s.eq(self.l + Mux(self.neg, -self.x, self.x)),
                self.out.eq(s[:low]),
                self.up.eq(~s[low + 1] & s[low]),
                self.down.eq(s[low + 1]),
            ]
            return m

    return LowAdd()


def high_step(high: int):
    class HighStep(wiring.Component):
        """The high bits stepped by the low part's carry (+1) or borrow (-1)."""

        h: In(signed(high))
        up: In(1)
        down: In(1)
        out: Out(signed(high))

        def elaborate(self, platform):
            m = Module()
            m.d.comb += self.out.eq(self.h + self.up - self.down)
            return m

    return HighStep()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--liberty", required=True)
    ap.add_argument("--model-dir", default="model_data_gemma3_1b")
    ap.add_argument(
        "--plan",
        default="model.layers.0.self_attn.q_proj.weight=128,model.layers.0.mlp.down_proj.weight=256",
        help="tensor=rails, the energy policy's choice for each",
    )
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--hot", type=int, default=32)
    ap.add_argument(
        "--low", type=int, default=32, help="the low part's bits (an activation's width)"
    )
    ap.add_argument(
        "--energy", default="results/sky130_energy_ab_acc44.json", help="Stage B's energy an op"
    )
    ap.add_argument(
        "--dense",
        default="results/sky130_memory_hot32_acc44.json",
        help="the dense MACs' totals with their registers (the same rows)",
    )
    ap.add_argument(
        "--storage",
        choices=("flop", "latch"),
        default="flop",
        help="the register files' cells (both designs): dfxtp_1 flip-flops or dlxtp_1 latches",
    )
    ap.add_argument("--period-ns", type=float, default=10.0)
    ap.add_argument("--wire-load", default="Small")
    ap.add_argument(
        "--prompt",
        default="The quick brown fox jumps over the lazy dog, and then it runs back home",
    )
    ap.add_argument("--out", default="results/sky130_split_accumulator.json")
    a = ap.parse_args()
    lib = Path(a.liberty)
    LOW, HIGH = a.low, ACC_W - a.low  # noqa: N806
    plan = [(t.split("=")[0], int(t.split("=")[1])) for t in a.plan.split(",")]
    from railnet.compiler.compiler import RailNetCompiler
    from railnet.safetensors_reader import read_tensor_bits

    t0 = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="split_acc_"))
    ff = sp.ff_energies(lib, a.period_ns, storage=a.storage)
    clk, dat, gate = ff["clock_pj"], ff["data_pj"], ff["gate_pj"]
    e_b = {r["tensor"]: r["pj_per_op"]["rail_b"] for r in json.load(open(a.energy))["rows"]}
    dense = {r["tensor"]: r for r in json.load(open(a.dense))["rows"]}

    syn, sims = {}, {}

    def sim_for(name, comp):
        if name not in sims:
            syn[name] = sp.synthesize(comp, name, work, lib)
            sims[name] = sp.LibSim(syn[name]["netlist"], lib)
            print(f"{name}: {syn[name]['cells']} cells, {syn[name]['area_um2']} um2", flush=True)
        return sims[name]

    def priced(name) -> float:
        """The energy (pJ) of everything ``name``'s simulator has run since its last pricing."""
        s_ = sims[name]
        if not s_.vectors:
            return 0.0
        p = sp.sta_power(s_, syn[name]["verilog"], lib, a.period_ns, a.wire_load)
        e = p["pj_per_op"]["dynamic"] * s_.vectors
        s_.reset()
        return e

    def mem_energy(lanes) -> dict:
        """Reads and decodes (OpenSTA), data toggles and clocked writes of these lanes."""
        out = {"read": 0.0, "decode": 0.0, "flips": 0, "writes": 0, "reads": 0, "clock": 0.0}
        for ln in lanes:
            if not ln.addr:
                continue
            rn, dn = f"read{ln.words}_{ln.width}", f"dec{ln.words}"
            gm.simulate_lane(
                ln,
                sim_for(rn, gm.RailRead(ln.words, ln.width)),
                sim_for(dn, gm.RailWriteDecode(ln.words)),
            )
            out["read"] += priced(rn)
            out["decode"] += priced(dn)
            out["flips"] += ln.flip
            out["writes"] += ln.writes
            out["reads"] += len(ln.addr)
            out["clock"] += ln.writes * (ln.width * clk + gate)
        out["data"] = out["flips"] * dat
        out["total"] = out["read"] + out["decode"] + out["data"] + out["clock"]
        return out

    acts = gl.capture_activations(a.model_dir, a.prompt, a.tokens)
    model_file = os.path.join(a.model_dir, "model.safetensors")
    rng = np.random.default_rng(0)  # the memory A/B's rows: the same draws in the same order
    rows_out = []
    for tname, R in plan:
        key = "q_proj" if "q_proj" in tname else "down_proj"
        raw, shape, fmt = read_tensor_bits(tname, model_file=model_file)
        out_f, k = int(shape[0]), int(shape[1])
        wbits = np.asarray(raw, dtype=np.uint16).reshape(out_f, k)
        rows = sorted(rng.choice(out_f, size=a.rows, replace=False).tolist())
        X = acts[key]
        xi_all = [gl.block_fixed(X[t].astype(np.float32)) for t in range(X.shape[0])]
        weights = len(rows) * X.shape[0] * k
        ct = RailNetCompiler(model="generic", default_dtype=fmt).compile_tensor(
            raw, dtype=fmt, rails=R, max_terms=3, name=tname, shape=(out_f, k)
        )
        routes = ct.routes
        rail_vals = gl.bf16_value(np.asarray(ct.rails_bits, dtype=np.uint16)).astype(np.float64)
        sign = gm.route_sign_convention(routes, rail_vals)
        N = a.hot  # noqa: N806
        ids, counts = np.unique(wbits, return_counts=True)
        use = np.zeros((LANES, R), dtype=np.int64)
        for u, c in zip(ids, counts):
            for t_i, (r, _s) in enumerate(routes[int(u)]):
                use[t_i, r] += c
        hot_map = [
            {int(r): h for h, r in enumerate(np.argsort(-use[t_i])[:N])} for t_i in range(LANES)
        ]

        def files(width):
            return (
                [gm.Lane(R, width) for _ in range(LANES)],
                [gm.Lane(N, width) for _ in range(LANES)],
            )

        full_a, full_ha = files(ACC_W)
        full_b, full_hb = files(ACC_W)
        lo_a, lo_ha = files(LOW)
        lo_b, lo_hb = files(LOW)
        hi_a, hi_ha = files(HIGH)
        hi_b, hi_hb = files(HIGH)
        G = [np.zeros(R, dtype=object) for _ in range(LANES)]  # noqa: N806 - the true sums
        Gh = [np.zeros(N, dtype=object) for _ in range(LANES)]  # noqa: N806
        add_s = {"x": [], "neg": [], "acc": []}
        low_s = {"x": [], "neg": [], "l": []}
        low_g: list = []
        high_s = {"h": [], "up": [], "down": []}
        high_g: list = []
        terms = events = 0
        maskl = (1 << LOW) - 1
        for xi in xi_all:
            for i in rows:
                for lanes_ in (full_a, full_ha, lo_a, lo_ha, hi_a, hi_ha):
                    for ln in lanes_:
                        ln.state[:] = 0
                for t_i in range(LANES):
                    G[t_i][:] = 0
                    Gh[t_i][:] = 0
                for j in range(k):
                    x = int(xi[j])
                    for t_i, (r, s) in enumerate(routes[int(wbits[i, j])]):
                        neg = sign(s) < 0
                        h = hot_map[t_i].get(r)
                        sums, addr = (Gh[t_i], h) if h is not None else (G[t_i], r)
                        fl, ll, hl = (
                            (full_ha, lo_ha, hi_ha) if h is not None else (full_a, lo_a, hi_a)
                        )
                        old = int(sums[addr])
                        new = old - x if neg else old + x
                        sums[addr] = new
                        fl[t_i].access(addr, gl.wrap(new, ACC_W))
                        add_s["x"].append(x)
                        add_s["neg"].append(int(neg))
                        add_s["acc"].append(gl.wrap(old, ACC_W))
                        lo_old, lo_new = old & maskl, new & maskl
                        ll[t_i].access(addr, lo_new)
                        low_s["x"].append(x)
                        low_s["neg"].append(int(neg))
                        low_s["l"].append(lo_old)
                        s_ = lo_old + (-x if neg else x)
                        up, down = int(s_ >= 1 << LOW), int(s_ < 0)
                        low_g.append((lo_new, up, down))
                        terms += 1
                        if up or down:  # the high part: read, stepped, written
                            events += 1
                            hi_old, hi_new = old >> LOW, new >> LOW
                            assert hi_new == hi_old + up - down
                            hl[t_i].access(addr, gl.wrap(hi_new, HIGH))
                            high_s["h"].append(gl.wrap(hi_old, HIGH))
                            high_s["up"].append(up)
                            high_s["down"].append(down)
                            high_g.append(gl.wrap(hi_new, HIGH))
                # Stage B: every rail read once and cleared, from every file
                for t_i in range(LANES):
                    for src, dst, words, sums in (
                        (full_a, full_b, R, G),
                        (full_ha, full_hb, N, Gh),
                        (lo_a, lo_b, R, G),
                        (lo_ha, lo_hb, N, Gh),
                        (hi_a, hi_b, R, G),
                        (hi_ha, hi_hb, N, Gh),
                    ):
                        dst[t_i].state[:] = src[t_i].state
                        hot_rows = words == N
                        for r in range(words):
                            if hot_rows or r not in hot_map[t_i]:
                                dst[t_i].access(r, 0)

        # arithmetic
        def run(name, comp, stream, widths, check):
            sim = sim_for(name, comp)
            bits = {p: gl.to_bits(v, widths[p]) for p, v in stream.items()}
            _, n_, bad = gl.simulate(sim, bits, check)
            return priced(name), n_, bad

        def chk_add(s0, outs):
            got = gl.from_bits(outs["out"], True)
            ref = [
                gl.wrap(
                    add_s["acc"][s0 + q]
                    + (-add_s["x"][s0 + q] if add_s["neg"][s0 + q] else add_s["x"][s0 + q]),
                    ACC_W,
                )
                for q in range(len(got))
            ]
            return sum(g != r for g, r in zip(got, ref))

        def chk_low(s0, outs):
            got = gl.from_bits(outs["out"], False)
            ups, downs = outs["up"][:, 0], outs["down"][:, 0]
            return sum(
                (g, int(u), int(d)) != low_g[s0 + q]
                for q, (g, u, d) in enumerate(zip(got, ups, downs))
            )

        def chk_high(s0, outs):
            got = gl.from_bits(outs["out"], True)
            return sum(g != high_g[s0 + q] for q, g in enumerate(got))

        e_add, n_add, bad_add = run(
            "rail_a", gl.RailStageA(), add_s, {"x": ACT_W, "neg": 1, "acc": ACC_W}, chk_add
        )
        e_low, n_low, bad_low = run(
            f"low_add{LOW}", low_add(LOW), low_s, {"x": ACT_W, "neg": 1, "l": LOW}, chk_low
        )
        e_high, n_high, bad_high = (
            run(
                f"high_step{HIGH}",
                high_step(HIGH),
                high_s,
                {"h": HIGH, "up": 1, "down": 1},
                chk_high,
            )
            if high_g
            else (0.0, 0, 0)
        )
        stage_b = (R / k) * e_b[tname]
        mem_full = {
            st: mem_energy(fa + fh)
            for st, fa, fh in (("a", full_a, full_ha), ("b", full_b, full_hb))
        }
        mem_split = {
            st: {"low": mem_energy(la + lh), "high": mem_energy(ha + hh)}
            for st, la, lh, ha, hh in (
                ("a", lo_a, lo_ha, hi_a, hi_ha),
                ("b", lo_b, lo_hb, hi_b, hi_hb),
            )
        }
        full_w = (e_add + sum(m["total"] for m in mem_full.values())) / weights + stage_b
        split_w = (
            e_low + e_high + sum(m[p]["total"] for m in mem_split.values() for p in ("low", "high"))
        ) / weights + stage_b
        d_ = (
            dense.get(tname, {})
            .get("by_rails", {})
            .get(str(R), {})
            .get("per_weight", {})
            .get("nominal", {})
        )
        row = {
            "tensor": tname,
            "rails": R,
            "K": k,
            "rows": rows,
            "weights": weights,
            "terms_per_weight": round(terms / weights, 4),
            "carry_events_per_term": round(events / terms, 4),
            "netlist_mismatches": {"rail_a": bad_add, "low_add": bad_low, "high_step": bad_high},
            "pj_per_op": {
                "full_add": round(e_add / n_add, 4),
                "low_add": round(e_low / n_low, 4),
                "high_step": round(e_high / n_high, 4) if n_high else None,
                "stage_b_rail": e_b[tname],
            },
            "stage_a_per_term": {
                "full": {
                    k_: round(v / terms, 4)
                    for k_, v in mem_full["a"].items()
                    if isinstance(v, float)
                },
                "split_low": {
                    k_: round(v / terms, 4)
                    for k_, v in mem_split["a"]["low"].items()
                    if isinstance(v, float)
                },
                "split_high": {
                    k_: round(v / terms, 4)
                    for k_, v in mem_split["a"]["high"].items()
                    if isinstance(v, float)
                },
            },
            "per_weight_pj": {
                "full": round(full_w, 4),
                "split": round(split_w, 4),
                "split_vs_full": round(split_w / full_w, 4),
            },
        }
        if d_:
            row["dense_pj_per_weight"] = {
                "exact": d_["dense_exact_total"],
                "bf16": d_["dense_bf16_total"],
            }
            row["full_check_vs_memory_ab"] = d_[
                "railnet_total"
            ]  # the memory A/B's number for the same design
            row["vs_dense"] = {
                "full_exact": round(full_w / d_["dense_exact_total"], 3),
                "full_bf16": round(full_w / d_["dense_bf16_total"], 3),
                "split_exact": round(split_w / d_["dense_exact_total"], 3),
                "split_bf16": round(split_w / d_["dense_bf16_total"], 3),
            }
        rows_out.append(row)
        print(
            json.dumps(
                {
                    k_: row[k_]
                    for k_ in (
                        "tensor",
                        "rails",
                        "carry_events_per_term",
                        "netlist_mismatches",
                        "per_weight_pj",
                        "vs_dense",
                    )
                    if k_ in row
                }
            ),
            flush=True,
        )
    out = {
        "description": "Split Stage A accumulators (low bits every term, high bits only on a carry or borrow) "
        "against one wide accumulator, on the same real Gemma 3 1B streams, in sky130 cells.",
        "evidence_tier": "SIMULATED (zero-delay switching on real operands, liberty cell functions) and priced by "
        "OpenSTA with sky130_fd_sc_hd tt; flip-flop and clock-gate energies from the library; "
        "pre-layout, no glitches, no clock tree",
        "acc_bits": ACC_W,
        "low_bits": LOW,
        "high_bits": HIGH,
        "hot_rails": a.hot,
        "storage": a.storage,
        "flip_flop": ff,
        "cells": {k_: {"cells": v["cells"], "area_um2": v["area_um2"]} for k_, v in syn.items()},
        "rows": rows_out,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
