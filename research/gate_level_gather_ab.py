"""Gate-level A/B of a rail-grouped Stage A: no rail accumulators, activations gathered.

CLM-114 found that Stage A's rail accumulators cost more than its adders: every route term
reads and writes a 48-bit word of a 256-word register file. Integer addition is exact in
any order, so a row's terms can instead be taken grouped by rail. Each rail's sum then
builds in one register and goes straight to Stage B's multiply-add for that rail: no rail
accumulators at all. The price is twofold:

  activations  terms come in rail order, so each one reads its activation x_j from the
               row's activation buffer (K words of 32 bits) at a random address. This read
               port is synthesized (one-hot AND-OR, as CLM-114's) and simulated gate by gate
               on the real address stream.
  route stream each term must name its input j. Within a rail's group the j are sorted,
               so a stream can carry the gaps; its size is measured as the order-0 entropy
               of the real gaps, plus a sign a term and a rail id with a count per group,
               against the current coded stream.

Per term the gathered form pays the activation read, the adder (CLM-112's Stage A op) and
its one 48-bit register (clocked every term, flip-flops as CLM-114's constants). Per rail
group it pays one Stage B op. Against it: CLM-114's streaming form, with its adder, its
rail register file and Stage B's read-and-clear walk.

Data: Gemma 3 1B layer 0 q_proj (K = 1,152) and down_proj (K = 6,912), real weights, routes
and activations. Evidence: gate counts MEASURED; switching SIMULATED (zero-delay, real
streams); flip-flop constants, energy a weight MODELLED; stream bits MEASURED (entropy of the
real gaps: a bound an entropy coder approaches).

    python3.13 research/gate_level_gather_ab.py --out results/gate_level_gather_ab.json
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

import gate_level_energy_ab as gl  # noqa: E402
import gate_level_memory_ab as gm  # noqa: E402

ACT_W, ACC_W = gl.ACT_W, gl.ACC_W
CLK, D = gm.CLK, gm.D


def entropy_bits(values: np.ndarray) -> float:
    _, c = np.unique(values, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model_data_gemma3_1b")
    ap.add_argument("--tensor", action="append", default=[])
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--rails", default="256,128")
    ap.add_argument("--energy", default="results/gate_level_energy_ab.json")
    ap.add_argument("--memory", default="results/gate_level_memory_ab.json")
    ap.add_argument("--stream-rows", type=int, default=64, help="rows for the route-stream entropy")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--bank-words", type=int, default=1152, help="activation buffer bank size")
    ap.add_argument(
        "--prompt",
        default="The quick brown fox jumps over the lazy dog, and then it runs back home",
    )
    ap.add_argument("--out", default="results/gate_level_gather_ab.json")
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
    stream_ref = {r["tensor"]: r for r in json.load(open(a.memory))["rows"]}
    acts = gl.capture_activations(a.model_dir, a.prompt, a.tokens)
    model_file = os.path.join(a.model_dir, "model.safetensors")
    work = Path(tempfile.mkdtemp(prefix="gate_gather_"))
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
        e_ar = arith[tname]

        # the activation buffer in banks of at most --bank-words words: a read runs its own bank's
        # port, the others hold their addresses (a flat 6,912-word one-hot port is not what one builds)
        bank = min(k, a.bank_words)
        n_banks = -(-k // bank)
        syn = gl.synthesize(f"act{bank}", work, gm.RailRead(bank, ACT_W))
        sim = gl.GateSim(syn["netlist"])
        aw = (bank - 1).bit_length()
        print(
            f"activation read port, {bank} words a bank, {n_banks} banks: "
            f"{syn['transistors']} transistors a bank",
            flush=True,
        )

        per_rails = {}
        for R in rail_counts:
            comp = RailNetCompiler(model="generic", default_dtype=fmt)
            ct = comp.compile_tensor(
                raw, dtype=fmt, rails=R, max_terms=3, name=tname, shape=(out_f, k)
            )
            routes = ct.routes
            rail_vals = gl.bf16_value(np.asarray(ct.rails_bits, dtype=np.uint16)).astype(np.float64)
            sign = gm.route_sign_convention(routes, rail_vals)

            def grouped(row_w):
                """The row's terms as (rail, j, negative), grouped by rail, j rising in a group."""
                t = [(r, j, sign(s) < 0) for j in range(k) for (r, s) in routes[int(row_w[j])]]
                t.sort()
                return t

            # route stream: entropy of the gaps within a rail's group, over --stream-rows rows
            gaps, groups, terms_n, biggest = [], 0, 0, 1
            for i in rng.choice(out_f, size=min(a.stream_rows, out_f), replace=False):
                t = grouped(wbits[i])
                terms_n += len(t)
                last_r, last_j, size = None, 0, 0
                for r, j, _ in t:
                    if r != last_r:
                        groups += 1
                        gaps.append(j)  # the first j of a group, from 0
                        last_r, size = r, 0
                    else:
                        gaps.append(j - last_j)
                    size += 1
                    biggest = max(biggest, size)
                    last_j = j
            n_rows = min(a.stream_rows, out_f)
            h_gap = entropy_bits(np.array(gaps))
            count_bits = biggest.bit_length()  # a group's term count
            bits_per_weight = (
                terms_n * (h_gap + 1) + groups * ((R - 1).bit_length() + count_bits)
            ) / (n_rows * k)
            stream = {
                "gap_entropy_bits": round(h_gap, 3),
                "groups_per_row": round(groups / n_rows, 1),
                "terms_per_row": round(terms_n / n_rows, 1),
                "bits_per_weight": round(bits_per_weight, 2),
                "note": "order-0 entropy of the gaps + a sign a term + rail id and count a group",
            }

            # gate-level: the activation reads in rail order, the register's changing bits
            flips, n_terms, n_groups = 0, 0, 0
            e_read = 0.0
            for tok, xi in enumerate(xi_all):
                u = (np.asarray(xi, dtype=np.int64) & ((1 << ACT_W) - 1)).astype("<u4")
                buf_bits = np.unpackbits(u.view(np.uint8), bitorder="little").astype(bool)[None, :]
                tok_addr = []
                for i in rows:
                    t = grouped(wbits[i])
                    acc, last_r = 0, None
                    for r, j, neg in t:
                        v = -int(xi[j]) if neg else int(xi[j])
                        new = v if r != last_r else acc + v
                        if r != last_r:
                            n_groups += 1
                            last_r = r
                        flips += bin((acc ^ new) & ((1 << ACC_W) - 1)).count("1")
                        acc = new
                        tok_addr.append(j)
                        n_terms += 1
                padded = np.zeros((1, n_banks * bank * ACT_W), bool)
                padded[:, : k * ACT_W] = buf_bits
                ta = np.asarray(tok_addr)
                for b in range(n_banks):
                    ad_b = (ta[(ta // bank) == b] - b * bank).tolist()
                    slab = padded[:, b * bank * ACT_W : (b + 1) * bank * ACT_W]
                    prev = None
                    for s0 in range(0, len(ad_b), a.chunk):
                        ad = ad_b[s0 : s0 + a.chunk]
                        mem = np.broadcast_to(slab, (len(ad), bank * ACT_W))
                        _, sw, prev = sim.run({"mem": mem, "addr": gl.to_bits(ad, aw)}, prev)
                        e_read += sw

            act_read = e_read / n_terms
            reg = (flips * D + n_terms * ACC_W * CLK) / n_terms
            gather_pw = (
                n_terms * (e_ar["rail_a"] + act_read + reg) + n_groups * e_ar["rail_b"]
            ) / weights
            ref = stream_ref[tname]["by_rails"].get(str(R))
            row = {
                "terms_per_weight": round(n_terms / weights, 4),
                "groups_per_row": round(n_groups / (len(rows) * X.shape[0]), 1),
                "per_term": {
                    "adder": round(e_ar["rail_a"], 1),
                    "activation_read": round(act_read, 1),
                    "register": round(reg, 1),
                },
                "stage_b_per_weight": round(n_groups * e_ar["rail_b"] / weights, 1),
                "gathered_per_weight": round(gather_pw, 1),
                "route_stream": stream,
            }
            if ref:
                n = ref["per_weight"]["nominal"]
                row.update(
                    {
                        "streaming_per_weight": n["railnet_total"],
                        "gathered_vs_streaming": round(gather_pw / n["railnet_total"], 3),
                        "gathered_vs_dense_exact": round(gather_pw / n["dense_exact_total"], 3),
                        "gathered_vs_dense_bf16": round(gather_pw / n["dense_bf16_total"], 3),
                    }
                )
            per_rails[str(R)] = row
            print(
                json.dumps(
                    {
                        "tensor": tname,
                        "rails": R,
                        **{k_: row[k_] for k_ in row if k_ != "route_stream"},
                        "stream_bits_per_weight": stream["bits_per_weight"],
                    }
                ),
                flush=True,
            )
        results.append(
            {
                "tensor": tname,
                "K": k,
                "rows": rows,
                "tokens": int(X.shape[0]),
                "weights": weights,
                "activation_buffer": {
                    "bank_words": bank,
                    "banks": n_banks,
                    "read_port_transistors_a_bank": syn["transistors"],
                },
                "by_rails": per_rails,
            }
        )

    out = {
        "description": "Rail-grouped Stage A (terms in rail order, each rail summed in one register and sent to "
        "Stage B; no rail accumulators) against the streaming Stage A of CLM-114, gate level on Gemma "
        "3 1B layer-0 real data; with the route stream such an order needs.",
        "evidence_tier": "gate counts MEASURED; activation-read switching SIMULATED (zero-delay, real streams); "
        "flip-flop constants and energy per weight MODELLED; route-stream bits MEASURED as entropy",
        "flip_flop_constants": {"clock_per_clocked_cycle": CLK, "data_per_toggle": D},
        "current_coded_stream_bits_per_weight": 11.39,
        "rows": results,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
