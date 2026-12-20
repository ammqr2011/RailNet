"""Energy a decoded token, memory included: dense BF16, dense exact and RailNet.

CLM-112 to CLM-116 measured, at the gate level, what one weight's arithmetic and
accumulators cost on the chip: RailNet ends up between a dense MAC of the same exactness
and an inexact BF16 MAC. What the chip-level numbers leave out is the memory each weight
comes from, which in decoding (a token a pass, the weights read once a pass) is usually the
largest cost. RailNet reads fewer bits a weight (its coded route stream, 11.39 bits for
Gemma 3 1B, against BF16's 16). It also reads a codebook entry a weight: the weight's terms,
3 x 10 bits, from an on-chip table of the tensor's distinct values.

This puts the pieces together for whole models, per decoded token:

    E = (weight bits x E_bit(memory) + codebook bits x E_bit(table)) / B  +  compute
          [read once a pass, shared by the B tokens of a batch]              [per token]

  compute   the gate-level energies a weight (switched capacitance), turned into pJ with
            one anchor: the BF16 MAC netlist's 7,300 units = 2.0 pJ, the 45 nm cost of a
            16-bit float multiply plus a 32-bit float add (Horowitz, ISSCC 2014). RailNet
            uses the best measured form (CLM-116: 128 rails + a 32-word hot file on rows
            shorter than 3,000 inputs, 256 rails + the hot file on longer rows), its
            accumulators included; the dense MACs include their accumulator registers.
  memory    pJ a bit read, from the literature (45 nm where it applies), each as a range:
            weights resident in large on-chip SRAM 0.5-1.6 (Horowitz: 1 MB, 100 pJ / 64 bits),
            in HBM 3.0-7.0 (O'Connor et al., MICRO 2017: HBM2 ~3.9), in DDR 20-40
            (Horowitz: DRAM 1.3-2.6 nJ / 64 bits); RailNet's codebook in a small SRAM
            0.16-0.31 (Horowitz: 8 KB 10 pJ, 32 KB 20 pJ / 64 bits).

Everything here is MODELLED: the gate-level per-weight energies are SIMULATED (CLM-114/116),
the anchor and the memory costs are literature values, and the ranges carry that.

    python3.13 research/energy_per_token.py --out results/energy_per_token.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import mul_reduction_by_model as mr  # noqa: E402

ANCHOR_UNITS, ANCHOR_PJ = 7300.0, 2.0  # BF16 MAC netlist units = 45 nm FP16 mul + FP32 add
MEMORY = {  # pJ a bit read: (low, high)
    "on_chip_sram": (0.5, 1.6),
    "hbm": (3.0, 7.0),
    "ddr": (20.0, 40.0),
}
CODEBOOK_PJ_BIT = (0.16, 0.31)
CODEBOOK_BITS = 30  # three terms of 10 bits (term_width at 256 rails)
# "two": an entry holds two terms (20 bits); the few three-term routes read their third term
# from a side table (10 bits more) -- 0.3-3.4 % of weights
# (results/model_campaign.json). The RTL's layout (hardware/rtl/bf16w_tile.py RouteDecoderN
# side, CLM-120): no flag bit -- a route id at or above the layer's base reads the table.
# The driver keeps three-term routes within the coded stream's short or long addresses (a
# block at the codebook's start and one at its end), so the stream costs nothing more
# (results/codebook_two_term.json: 0.000 bits a weight on all 2,533 tensors; moving them all
# last would cost 0.002-0.42).
TWO_TERM_STREAM_BITS = 0.0
THREE_TERM_SHARE = {"Gemma 3 1B": 0.01102, "Mistral 7B": 0.03391, "Llama 3.1 70B": 0.03391}
SHORT_K = 3000


def per_weight_units(hot32: dict, base: dict) -> dict:
    """Gate-level energies a weight (units) by row class, from the measured tensors."""
    rows = {r["tensor"]: r for r in hot32["rows"]}
    brows = {r["tensor"]: r for r in base["rows"]}
    q, d = "model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight"
    return {
        "railnet_short": rows[q]["by_rails"]["128"]["per_weight"]["nominal"]["railnet_total"],
        "railnet_long": rows[d]["by_rails"]["256"]["per_weight"]["nominal"]["railnet_total"],
        "dense_exact": (
            brows[q]["by_rails"]["256"]["per_weight"]["nominal"]["dense_exact_total"]
            + brows[d]["by_rails"]["256"]["per_weight"]["nominal"]["dense_exact_total"]
        )
        / 2,
        "dense_bf16": (
            brows[q]["by_rails"]["256"]["per_weight"]["nominal"]["dense_bf16_total"]
            + brows[d]["by_rails"]["256"]["per_weight"]["nominal"]["dense_bf16_total"]
        )
        / 2,
    }


def model_split(h, inter, heads, kv, hd, layers):
    """Linear weights in rows shorter / not shorter than SHORT_K inputs."""
    rows = [
        (heads * hd, h),
        (kv * hd, h),
        (kv * hd, h),
        (h, heads * hd),
        (inter, h),
        (inter, h),
        (h, inter),
    ]
    short = sum(o * k for o, k in rows if k < SHORT_K) * layers
    long_ = sum(o * k for o, k in rows if k >= SHORT_K) * layers
    return short, long_


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hot", default="results/gate_level_memory_hot32.json")
    ap.add_argument("--base", default="results/gate_level_memory_ab.json")
    ap.add_argument("--railnet-bits", type=float, default=11.39)
    ap.add_argument("--batches", default="1,8,64")
    ap.add_argument("--models", default="Gemma 3 1B,Mistral 7B,Llama 3.1 70B")
    ap.add_argument(
        "--layout",
        choices=("three", "two"),
        default="three",
        help="codebook entries: three terms (30 bits), or two with a side table for third terms",
    )
    ap.add_argument("--out", default="results/energy_per_token.json")
    a = ap.parse_args()
    units = per_weight_units(json.load(open(a.hot)), json.load(open(a.base)))
    pj = {k: v * ANCHOR_PJ / ANCHOR_UNITS for k, v in units.items()}
    batches = [int(x) for x in a.batches.split(",")]
    out_models = {}
    for name in a.models.split(","):
        short, long_ = model_split(*mr.SHAPES[name])
        w = short + long_
        rn_compute = (short * pj["railnet_short"] + long_ * pj["railnet_long"]) / w
        cb_bits = (
            CODEBOOK_BITS if a.layout == "three" else 20 + 10 * THREE_TERM_SHARE.get(name, 0.034)
        )
        rn_bits = a.railnet_bits + (TWO_TERM_STREAM_BITS if a.layout == "two" else 0.0)
        rows = {}
        for mem, (lo, hi) in MEMORY.items():
            for B in batches:
                res = {}
                for bound, e_bit, e_cb in (
                    ("low", lo, CODEBOOK_PJ_BIT[0]),
                    ("high", hi, CODEBOOK_PJ_BIT[1]),
                ):
                    dense_bf16 = 16 * e_bit / B + pj["dense_bf16"]
                    dense_exact = 16 * e_bit / B + pj["dense_exact"]
                    railnet = (rn_bits * e_bit + cb_bits * e_cb) / B + rn_compute
                    res[bound] = {
                        "pj_per_weight": {
                            "dense_bf16": round(dense_bf16, 2),
                            "dense_exact": round(dense_exact, 2),
                            "railnet": round(railnet, 2),
                        },
                        "mj_per_token": {
                            "dense_bf16": round(dense_bf16 * w / 1e9, 3),
                            "railnet": round(railnet * w / 1e9, 3),
                        },
                        "railnet_vs_dense_bf16": round(railnet / dense_bf16, 3),
                        "railnet_vs_dense_exact": round(railnet / dense_exact, 3),
                    }
                rows[f"{mem}_B{B}"] = res
        out_models[name] = {
            "linear_weights": w,
            "short_row_share": round(short / w, 3),
            "codebook_bits_per_weight": round(cb_bits, 2),
            "railnet_compute_pj_per_weight": round(rn_compute, 3),
            "scenarios": rows,
        }
        print(
            name,
            {
                k: (v["low"]["railnet_vs_dense_bf16"], v["high"]["railnet_vs_dense_bf16"])
                for k, v in rows.items()
            },
            flush=True,
        )
    out = {
        "description": "Energy a decoded token with the weight memory and RailNet's codebook lookups: dense BF16, "
        "dense exact and RailNet, per linear weight and per token, by where the weights live and the "
        "batch sharing a pass.",
        "evidence_tier": "MODELLED: gate-level per-weight energies SIMULATED (CLM-114, CLM-116) and turned into pJ "
        "with one literature anchor; memory and codebook costs literature ranges",
        "anchor": {
            "bf16_mac_units": ANCHOR_UNITS,
            "pj": ANCHOR_PJ,
            "source": "Horowitz, Computing's energy problem, ISSCC 2014 (45 nm: FP16 mul 1.1 pJ + FP32 add "
            "0.9 pJ)",
        },
        "compute_pj_per_weight": {k: round(v, 3) for k, v in pj.items()},
        "memory_pj_per_bit": MEMORY,
        "memory_sources": {
            "on_chip_sram": "Horowitz 2014 (1 MB SRAM, 100 pJ / 64-bit read)",
            "hbm": "O'Connor et al., Fine-grained DRAM, MICRO 2017 (HBM2 ~3.9 pJ/bit)",
            "ddr": "Horowitz 2014 (DRAM 1.3-2.6 nJ / 64-bit access)",
        },
        "codebook": {
            "layout": a.layout,
            "bits_per_weight_three_term_layout": CODEBOOK_BITS,
            "pj_per_bit": CODEBOOK_PJ_BIT,
            "source": "Horowitz 2014 (8 KB SRAM 10 pJ, 32 KB 20 pJ / 64-bit read)",
        },
        "railnet_weight_bits": a.railnet_bits,
        "compute_source": {"hot": a.hot, "base": a.base},
        "models": out_models,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
