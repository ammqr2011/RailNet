"""Which floating-point datapath would a BF16 RailNet card need? Measured on Gemma3 1B.

The CPU runtime is exact because it runs in float64 in one fixed order (railnet/kernel.py).
A card receives BF16 activations and has fixed-width adders, so this script feeds the REAL
inputs of real layers (captured from a rail forward pass) through bit-accurate numpy models
of candidate card datapaths, and counts how many outputs round to different BF16 bits than
the exact CPU path:

  ref         float64 rail path, float64 activations        (what the runtime computes)
  bf16_in     float64 rail path, activations rounded to BF16, nearest even (input rounding only)
  dense_bf16  x_bf16 @ W in float32 (BLAS)                   (a conventional BF16 accelerator)
  tile_lanes  one float32 Stage-A accumulator per term position (the RTL BF16 tile,
              hardware/rtl/bf16_tile.py, widened to max_terms lanes), float32 Stage B
  tile_1lane  one float32 Stage-A accumulator, element-major order, float32 Stage B
  exactA_32B  exact Stage A (fixed point), float32 Stage B
  fp32_in     float64 rail path, activations rounded to float32 (a card fed float32)
  fp32_exactA exact Stage A on float32 activations, float32 Stage B
  fixN_32B    activations as N-bit block fixed point (one power-of-two scale per vector, the
              INT8 tile's integer Stage A widened), exact integer Stage A, float32 Stage B
              with the RTL multiplier -- exact BF16 weights, no float adder per input
  fixN_exactB the same activations with an exact Stage B (hardware/rtl/bf16w_tile.py's
              default: exact integer sum, one rounding). Computed with the float64 rail path
              as a proxy -- within ~1e-15 relative of the exact sum, so it lands on the same
              BF16 bits except with vanishing probability

Every numpy float32 operation is one IEEE round-to-nearest-even operation, which is what the
RTL float32 adder and multiplier implement (hardware/rtl/test_fp32.py). It also measures the
exponent spread of the BF16 activations, which sets the width a fixed-point (exact) Stage-A
accumulator needs.

    python research/bf16_datapath_study.py --layers 0,13,25 --json-out results/bf16_datapath_study.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits
from railnet.kernel import _stage_a_chunks
from railnet.runtime.bf16_tile_model import f32_to_bf16_bits, mul_f32
from railnet.runtime.linear import rail_linear_batch
from railnet.safetensors_reader import read_tensor_raw

ROOT = Path(__file__).resolve().parent.parent
ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round activations to BF16, nearest even (what a host or card converter does), as float64.

    Not railnet.dtypes' fp32_array_to_bf16_bits: that one truncates, which is fine for
    comparing two results but would roughly double the input error being studied here."""
    bits = f32_to_bf16_bits(np.asarray(x, dtype=np.float32))
    return bf16_array_to_float32(bits).astype(np.float64).reshape(np.shape(x))


def bf16_bits(y: np.ndarray) -> np.ndarray:
    """Output comparison key: the same (truncating) BF16 bits verify_forward compares."""
    return fp32_array_to_bf16_bits(np.asarray(y, dtype=np.float32))


def route_values(c) -> np.ndarray:
    """Each codebook entry's value in float64, first term initialising (as the compiler checks it)."""
    vals = np.zeros(c.term_rail.shape[0])
    for g in range(c.term_rail.shape[0]):
        acc = None
        for t in range(c.max_terms):
            if c.term_active[g, t]:
                v = float(c.term_sign[g, t]) * c.rails_f64[c.term_rail[g, t]]
                acc = v if acc is None else acc + v
        vals[g] = 0.0 if acc is None else acc
    return vals


def tile_model(x: np.ndarray, c, lanes: bool) -> np.ndarray:
    """float32 Stage A (per term-position lane, or one accumulator) + float32 Stage B, one row x."""
    R, out_f = c.rail_count, c.out_features
    n_lanes = c.max_terms if lanes else 1
    x32 = x.astype(np.float32)
    rails32 = c.rails_f64.astype(np.float32)
    y = np.empty(out_f, dtype=np.float32)
    for j0, j1, ii, idx, ss in _stage_a_chunks(c):
        g = c.route_ids.reshape(-1)[j0 * c.in_features : j1 * c.in_features]
        act = c.term_active[g]
        pos = np.broadcast_to(np.arange(c.max_terms), act.shape)[act]
        vals = (ss.astype(np.float32) * x32[ii]).astype(np.float32)  # exact: sign times a BF16
        G = np.zeros((n_lanes, (j1 - j0) * R), dtype=np.float32)
        for t in range(n_lanes):
            sel = pos == t if lanes else slice(None)
            np.add.at(G[t], idx[sel], vals[sel])  # sequential, float32, element-major
        gsum = G[0]
        for t in range(1, n_lanes):
            gsum = (gsum + G[t]).astype(np.float32)  # ((G0 + G1) + G2) + G3, as the RTL adds
        gm = gsum.reshape(j1 - j0, R)
        acc = np.zeros(j1 - j0, dtype=np.float32)
        for r in range(R):
            acc = (acc + (gm[:, r] * rails32[r]).astype(np.float32)).astype(np.float32)
        y[j0:j1] = acc
    return y.astype(np.float64)


def exact_a_fp32_b(x: np.ndarray, c) -> np.ndarray:
    """Exact Stage A, then Stage B in float32 (G rounded to float32 once, as a fixed-point
    accumulator feeding a float32 multiplier would be)."""
    R = c.rail_count
    G = np.zeros(c.out_features * R, dtype=np.float64)
    for j0, j1, ii, idx, ss in _stage_a_chunks(c):
        G[j0 * R : j1 * R] = np.bincount(idx, weights=ss * x[ii], minlength=(j1 - j0) * R)
    gm = G.astype(np.float32).reshape(c.out_features, R)
    rails32 = c.rails_f64.astype(np.float32)
    acc = np.zeros(c.out_features, dtype=np.float32)
    for r in range(R):
        acc = (acc + (gm[:, r] * rails32[r]).astype(np.float32)).astype(np.float32)
    return acc.astype(np.float64)


def to_block_fixed(x: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    """One vector as signed ``bits``-bit integers times a power-of-two scale (round to nearest)."""
    m = float(np.max(np.abs(x)))
    if m == 0.0:
        return np.zeros_like(x), 1.0
    scale = 2.0 ** (math.floor(math.log2(m)) + 1 - (bits - 1))
    q = np.clip(np.rint(x / scale), -(2 ** (bits - 1)) + 1, 2 ** (bits - 1) - 1)
    return q, scale


def fixed_a_fp32_b(x: np.ndarray, c, bits: int) -> np.ndarray:
    """Integer Stage A on block-fixed activations, float32 Stage B (RTL multiplier), then the scale."""
    q, scale = to_block_fixed(x, bits)
    R = c.rail_count
    G = np.zeros(c.out_features * R, dtype=np.float64)
    for j0, j1, ii, idx, ss in _stage_a_chunks(c):
        G[j0 * R : j1 * R] = np.bincount(
            idx, weights=ss * q[ii], minlength=(j1 - j0) * R
        )  # exact integers
    gm = G.astype(np.float32).reshape(c.out_features, R)
    rails32 = c.rails_f64.astype(np.float32)
    acc = np.zeros(c.out_features, dtype=np.float32)
    for r in range(R):
        acc = (acc + mul_f32(gm[:, r], rails32[r])).astype(np.float32)
    return acc.astype(np.float64) * scale


def to_fp32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def exponent_spread(xb: np.ndarray) -> int:
    """Binades between the largest and smallest non-zero |x| of one BF16 vector."""
    nz = np.abs(xb[xb != 0])
    if nz.size == 0:
        return 0
    e = np.frexp(nz)[1]
    return int(e.max() - e.min())


def capture(model, ids, layers):
    """Run a rail forward pass and keep the input of every linear in ``layers``."""
    seen: dict = {}
    original = model._rail_backend

    def wrapped(b):
        lin = original(b)

        def rec(short, x):
            if b in layers:
                seen[(b, short)] = np.array(x, dtype=np.float64, copy=True)
            return lin(short, x)

        return rec

    model._rail_backend = wrapped
    try:
        model.forward(ids, backend="rail")
    finally:
        del model._rail_backend
    return seen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rnmodel", default=str(ROOT / "compiled.rnmodel"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--layers", default="0,13,25")
    ap.add_argument("--roles", default=",".join(ROLES))
    ap.add_argument(
        "--tile-tokens",
        type=int,
        default=2,
        help="tokens per tensor for the slow float32 tile models (np.add.at)",
    )
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    from railnet.runtime.transformer import RailNetModel

    layers = [int(s) for s in args.layers.split(",")]
    roles = args.roles.split(",")
    m = RailNetModel.load(args.rnmodel, source_model=args.model)
    m.lean = True
    ids = list(m.get_tokenizer().encode(args.prompt).ids)
    t0 = time.perf_counter()
    acts = capture(m, ids, set(layers))
    print(
        f"captured {len(acts)} linear inputs over {len(ids)} tokens in {time.perf_counter() - t0:.0f}s"
    )

    designs = (
        "bf16_in",
        "dense_bf16",
        "exactA_32B",
        "tile_lanes",
        "tile_1lane",
        "fp32_in",
        "fp32_exactA",
        "fix16_32B",
        "fix24_32B",
        "fix32_32B",
        "fix24_exactB",
        "fix32_exactB",
    )
    bf16_designs = ("dense_bf16", "exactA_32B", "tile_lanes", "tile_1lane")
    totals = {d: [0, 0] for d in designs}  # [mismatching outputs, outputs]
    arith = {d: [0, 0] for d in bf16_designs}  # vs bf16_in: the datapath's own rounding only
    rows, spreads, spreads32, four_term, route_exact = [], [], [], [0, 0], [0, 0]
    for b in layers:
        for role in roles:
            key = (b, role)
            if key not in acts:
                continue
            c = m._linears[b][role]
            x = acts[key]
            xb = to_bf16(x)
            spreads.extend(exponent_spread(v) for v in xb)
            n_terms = c.term_active[c.route_ids.reshape(-1)].sum(axis=1)
            four_term[0] += int(np.count_nonzero(n_terms > 3))
            four_term[1] += int(n_terms.size)

            ref = bf16_bits(rail_linear_batch(x, c, backend="auto", precision="fp64"))
            base = rail_linear_batch(xb, c, backend="auto", precision="fp64")
            raw, shape = read_tensor_raw(
                f"model.layers.{b}.{'self_attn' if role in ROLES[:4] else 'mlp'}.{role}.weight",
                model_file=args.model,
            )
            w32 = bf16_array_to_float32(raw).reshape(shape).astype(np.float32)
            route_exact[0] += int(
                np.count_nonzero(
                    route_values(c)[c.route_ids.reshape(-1)] != w32.reshape(-1).astype(np.float64)
                )
            )
            route_exact[1] += int(w32.size)
            outs = {
                "bf16_in": base,
                "dense_bf16": (xb.astype(np.float32) @ w32.T).astype(np.float64),
                "exactA_32B": np.stack([exact_a_fp32_b(v, c) for v in xb]),
            }
            nt = min(args.tile_tokens, xb.shape[0])
            tile_rows = list(range(xb.shape[0] - nt, xb.shape[0]))  # the last tokens
            if nt:
                outs["tile_lanes"] = np.stack([tile_model(xb[t], c, lanes=True) for t in tile_rows])
                outs["tile_1lane"] = np.stack(
                    [tile_model(xb[t], c, lanes=False) for t in tile_rows]
                )
            xf = to_fp32(x)
            spreads32.extend(exponent_spread(v) for v in xf)
            outs["fp32_in"] = rail_linear_batch(xf, c, backend="auto", precision="fp64")
            outs["fp32_exactA"] = np.stack([exact_a_fp32_b(v, c) for v in xf])
            for nb in (16, 24, 32):
                outs[f"fix{nb}_32B"] = np.stack([fixed_a_fp32_b(v, c, nb) for v in x])
            for nb in (24, 32):
                deq = np.stack([np.multiply(*to_block_fixed(v, nb)) for v in x])
                outs[f"fix{nb}_exactB"] = rail_linear_batch(
                    deq, c, backend="auto", precision="fp64"
                )

            base_bits = bf16_bits(base)
            row = {"layer": b, "role": role, "shape": list(c.shape), "tokens": int(xb.shape[0])}
            for d in designs:
                if d not in outs:
                    continue
                y = outs[d]
                sel = tile_rows if d.startswith("tile") else slice(None)
                mm = int(np.count_nonzero(bf16_bits(y) != ref[sel]))
                totals[d][0] += mm
                totals[d][1] += int(y.size)
                row[f"{d}_vs_ref"] = mm
                if d in arith:
                    am = int(np.count_nonzero(bf16_bits(y) != base_bits[sel]))
                    arith[d][0] += am
                    arith[d][1] += int(y.size)
                    row[f"{d}_vs_bf16_in"] = am
            row["outputs_full"] = int(ref.size)
            row["outputs_tile"] = int(len(tile_rows) * c.out_features)
            rows.append(row)
            print(
                f"L{b:>2} {role:<9} "
                + " ".join(f"{d}={row[f'{d}_vs_ref']}" for d in designs if d in outs),
                flush=True,
            )

    def rate(p):
        return p[0] / p[1] if p[1] else 0.0

    sp = np.array(spreads)
    sp32 = np.array(spreads32)
    in_max = max(c.in_features for b in layers for c in m._linears[b].values())
    summary = {
        "prompt": args.prompt,
        "tokens": len(ids),
        "layers": layers,
        "bf16_mismatch_rate_vs_exact_cpu": {d: rate(p) for d, p in totals.items()},
        "bf16_mismatch_counts_vs_exact_cpu": totals,
        "datapath_only_mismatch_rate_vs_bf16_inputs": {d: rate(p) for d, p in arith.items()},
        "datapath_only_mismatch_counts": arith,
        "weights_whose_route_value_differs_from_the_checkpoint_weight": {
            "count": route_exact[0],
            "of": route_exact[1],
            "note": "exact float64 comparison of the rail sum with the BF16 weight -- not after rounding",
        },
        "weights_needing_4_terms": {
            "count": four_term[0],
            "of": four_term[1],
            "fraction": four_term[0] / max(1, four_term[1]),
        },
        "activation_exponent_spread_binades": {
            "median": float(np.median(sp)),
            "p99": float(np.percentile(sp, 99)),
            "max": int(sp.max()),
        },
        "exact_stage_a_bits_for_max_spread": int(sp.max()) + 8 + math.ceil(math.log2(in_max)) + 1,
        "fp32_activation_exponent_spread_binades": {
            "median": float(np.median(sp32)),
            "p99": float(np.percentile(sp32, 99)),
            "max": int(sp32.max()),
        },
        "exact_stage_a_bits_for_max_spread_fp32_inputs": int(sp32.max())
        + 24
        + math.ceil(math.log2(in_max))
        + 1,
        "tensors": rows,
        "note": "tile_* rows use the last --tile-tokens tokens of each tensor (np.add.at is slow); "
        "all numpy float32 ops are single IEEE RNE operations.",
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "tensors"}, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
