"""Per-linear CPU cost: RailNet rail kernel vs an in-memory dense BLAS matmul.

The fair CPU baseline for a linear layer is a dense matmul with the weight
already decoded and resident in RAM -- what any CPU inference engine does. The
runtime's ``backend="dense"`` path is NOT that: it is a verification reference
that re-decodes the BF16 weight to float64 on every call, so timing against it
flatters the rail kernel. This benchmark measures both kernels on the real
Gemma3 1B layer-0 tensors (every layer has the same seven shapes):

* dense fp32 / fp64: ``x @ W.T`` with ``W`` pre-decoded (numpy -> BLAS)
* rail cpp fp64: the exact C++ kernel the runtime uses (``auto`` at fp64 --
  bit-identical to the numpy reference): the rail-major v3 kernels, from the
  tensor's plan (built once, outside the timed calls; its size and build time
  are reported)
* rail cpp fp64 v2 / v1: the earlier exact kernels, same order and same bits,
  timed in the same run so the speed-ups are not comparisons across machine states
* rail cpp fp32: the fast, non-exact C++ kernel

for one token (decode) and for a batch of prompt tokens (prefill), and
projects the per-token cost of all 26 x 7 linears. The LM head is the same
chunked tied-embedding product on both paths, so it is timed separately and
not part of the comparison.

Run: python benchmarks/benchmark_linear_vs_blas.py [--artifact compiled]
Writes results/linear_vs_blas_benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _median_ms(fn, reps: int, warm: int = 2) -> float:
    for _ in range(warm):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--prefill", type=int, default=16, help="prompt tokens for the batch case")
    ap.add_argument("--out", default=str(ROOT / "results" / "linear_vs_blas_benchmark.json"))
    ap.add_argument("--note", default="", help="e.g. other work running on the machine")
    args = ap.parse_args()

    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.runtime.linear import cpp_rail_linear, is_cpp_exact, rail_linear_batch
    from railnet.runtime.transformer import RailNetModel, _weight_name
    from railnet.safetensors_reader import read_tensor_raw

    if not is_cpp_exact():
        raise SystemExit("the exact C++ kernel is not available; build it first")

    import ctypes

    from railnet.runtime.linear import _load_cpp_module, _routes_for_v2, _routes_int32, v3_plan

    dll = _load_cpp_module()
    has_v2 = hasattr(dll, "railnet_linear_fp64_v2")
    kernel = "v3" if hasattr(dll, "railnet_linear_fp64_v3") else "v2" if has_v2 else "v1"
    if not has_v2:
        raise SystemExit("this benchmark times v2 beside the runtime kernel; rebuild the library")
    model = RailNetModel.load(args.artifact, backend="cpp", precision="fp64")
    comp = model._linears[args.layer]
    rng = np.random.default_rng(0)
    P = ctypes.c_void_p

    def rail_v1(c, x, n_tokens=0):
        """The v1 exact kernels, called directly (the runtime prefers v2)."""
        routes = _routes_int32(c)
        tr = np.ascontiguousarray(c.term_rail.reshape(-1), dtype=np.int32)
        ts = np.ascontiguousarray(c.term_sign.reshape(-1), dtype=np.int8)
        rails = np.ascontiguousarray(c.rails_f64)
        head = [
            x.ctypes.data_as(P),
            routes.ctypes.data_as(P),
            tr.ctypes.data_as(P),
            ts.ctypes.data_as(P),
            rails.ctypes.data_as(P),
        ]
        tail = [c.out_features, c.in_features, c.rail_count, c.max_terms, 0]
        if n_tokens:
            y = np.empty((n_tokens, c.out_features))
            st = dll.railnet_linear_fp64_batch(*head, y.ctypes.data_as(P), n_tokens, *tail)
        else:
            y = np.empty(c.out_features)
            st = dll.railnet_linear_fp64(*head, y.ctypes.data_as(P), *tail)
        if st != 0:
            raise SystemExit(f"v1 kernel returned {st}")
        return y

    def rail_v2(c, x, n_tokens=0):
        """The v2 exact kernels, called directly (the runtime prefers v3)."""
        routes, route_bytes = _routes_for_v2(c)
        tr = np.ascontiguousarray(c.term_rail.reshape(-1), dtype=np.int32)
        ts = np.ascontiguousarray(c.term_sign.reshape(-1), dtype=np.int8)
        rails = np.ascontiguousarray(c.rails_f64)
        head = [
            x.ctypes.data_as(P),
            routes.ctypes.data_as(P),
            route_bytes,
            tr.ctypes.data_as(P),
            ts.ctypes.data_as(P),
            tr.size // int(c.max_terms),
            rails.ctypes.data_as(P),
        ]
        tail = [c.out_features, c.in_features, c.rail_count, c.max_terms, 0]
        if n_tokens:
            y = np.empty((n_tokens, c.out_features))
            st = dll.railnet_linear_fp64_batch_v2(*head, y.ctypes.data_as(P), n_tokens, *tail)
        else:
            y = np.empty(c.out_features)
            st = dll.railnet_linear_fp64_v2(*head, y.ctypes.data_as(P), *tail)
        if st != 0:
            raise SystemExit(f"v2 kernel returned {st}")
        return y

    rows = []
    for role in ROLES:
        c = comp[role]
        raw, shape = read_tensor_raw(_weight_name(args.layer, role), model_file=model.source_model)
        w32 = bf16_array_to_float32(raw).reshape(shape)
        w64 = w32.astype(np.float64)
        x64 = rng.standard_normal(c.in_features)
        x32 = x64.astype(np.float32)
        xb64 = rng.standard_normal((args.prefill, c.in_features))
        xb32 = xb64.astype(np.float32)

        # The v3 plan is built once per tensor at first use: time it, then keep it.
        t0 = time.perf_counter()
        plan = v3_plan(c) if kernel == "v3" else None
        plan_ms = (time.perf_counter() - t0) * 1000.0
        plan_bytes = int(plan[0].nbytes + plan[1].nbytes) if plan is not None else 0

        # Sanity: the exact rail kernel and the dense product are the same linear.
        y_rail = cpp_rail_linear(x64, c, precision="fp64")
        y_dense = w64 @ x64
        rel = float(np.max(np.abs(y_rail - y_dense)) / (np.max(np.abs(y_dense)) or 1.0))
        if rel > 1e-9:
            raise SystemExit(f"{role}: rail and dense disagree (max rel err {rel:.3g})")
        # ... and every kernel being timed is bit-identical to v1, one token and a batch
        v1_bits = rail_v1(c, x64).view(np.uint64)
        for name, y in (("runtime", y_rail), ("v2", rail_v2(c, x64))):
            if not np.array_equal(y.view(np.uint64), v1_bits):
                raise SystemExit(f"{role}: the {name} fp64 kernel differs from v1")
        yb_v1 = rail_v1(c, xb64, args.prefill).view(np.uint64)
        yb_rt = rail_linear_batch(xb64, c, backend="cpp", precision="fp64")
        for name, y in (("runtime", yb_rt), ("v2", rail_v2(c, xb64, args.prefill))):
            if not np.array_equal(y.view(np.uint64), yb_v1):
                raise SystemExit(f"{role}: the batched {name} fp64 kernel differs from v1")

        def rail_batch(xb, prec):
            # What the runtime does for a prompt: the batched exact kernel at
            # fp64, one call per token at fp32 (no batched fp32 kernel).
            if prec == "fp64":
                return rail_linear_batch(xb, c, backend="cpp", precision="fp64")
            return [cpp_rail_linear(xr, c, precision=prec) for xr in xb]

        r = {
            "role": role,
            "shape": [int(c.out_features), int(c.in_features)],
            "weights": int(c.out_features * c.in_features),
            "rails": int(c.rail_count),
            "max_terms": int(c.max_terms),
            "route_id_dtype": str(c.route_ids.dtype),
            "v3_plan_bytes_per_weight": round(plan_bytes / (c.out_features * c.in_features), 2),
            "v3_plan_build_ms": round(plan_ms, 1),
            "decode_ms": {
                "dense_blas_fp32": _median_ms(lambda w=w32, x=x32: w @ x, args.reps),
                "dense_blas_fp64": _median_ms(lambda w=w64, x=x64: w @ x, args.reps),
                "rail_cpp_fp32": _median_ms(
                    lambda x=x32, cc=c: cpp_rail_linear(x, cc, "fp32"), args.reps
                ),
                "rail_cpp_fp64_exact": _median_ms(
                    lambda x=x64, cc=c: cpp_rail_linear(x, cc, "fp64"), args.reps
                ),
                "rail_cpp_fp64_exact_v2": _median_ms(lambda cc=c, x=x64: rail_v2(cc, x), args.reps),
                "rail_cpp_fp64_exact_v1": _median_ms(lambda cc=c, x=x64: rail_v1(cc, x), args.reps),
            },
            "prefill_ms": {
                "dense_blas_fp32": _median_ms(lambda xb=xb32, w=w32: xb @ w.T, args.reps),
                "dense_blas_fp64": _median_ms(lambda xb=xb64, w=w64: xb @ w.T, args.reps),
                "rail_cpp_fp32": _median_ms(
                    lambda xb=xb32: rail_batch(xb, "fp32"), max(3, args.reps // 2)
                ),
                "rail_cpp_fp64_exact": _median_ms(
                    lambda xb=xb64: rail_batch(xb, "fp64"), max(3, args.reps // 2)
                ),
                "rail_cpp_fp64_exact_v2": _median_ms(
                    lambda cc=c, xb=xb64: rail_v2(cc, xb, args.prefill), max(3, args.reps // 2)
                ),
                "rail_cpp_fp64_exact_v1": _median_ms(
                    lambda cc=c, xb=xb64: rail_v1(cc, xb, args.prefill), max(3, args.reps // 2)
                ),
            },
        }
        rows.append(r)
        d = r["decode_ms"]
        print(
            f"{role:10s} {str(tuple(r['shape'])):14s} decode ms: "
            f"blas32 {d['dense_blas_fp32']:7.2f}  blas64 {d['dense_blas_fp64']:7.2f}  "
            f"rail32 {d['rail_cpp_fp32']:8.2f}  rail64 {d['rail_cpp_fp64_exact']:8.2f}  "
            f"v2 {d['rail_cpp_fp64_exact_v2']:8.2f}  v1 {d['rail_cpp_fp64_exact_v1']:8.2f}",
            flush=True,
        )
        del w32, w64

    # LM head: identical on both paths (chunked tied embedding), timed once.
    h = rng.standard_normal((1, rows[0]["shape"][1]))  # q_proj input width = hidden size
    lm_head_ms = _median_ms(lambda: model.logits(h), 3, warm=1)

    n_layers = model.n_layers
    totals = {}
    for phase in ("decode_ms", "prefill_ms"):
        totals[phase] = {
            k: round(n_layers * sum(r[phase][k] for r in rows), 1) for k in rows[0][phase]
        }
    dec = totals["decode_ms"]
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": os.path.relpath(args.artifact, ROOT),
        "layer": args.layer,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "note": args.note,
        },
        "method": (
            f"median of {args.reps} timed calls after 2 warm-up calls per kernel; dense "
            "weights pre-decoded to fp32/fp64 and resident in RAM; rail kernel is the C++ "
            f"library (exact fp64 order version 1), {kernel} kernels, route ids "
            f"{rows[0]['route_id_dtype'] if rows else '?'}; every timed fp64 kernel is checked "
            f"bit-identical to v1 first, one token and batched; the v3 plan is built once per "
            f"tensor before timing (v3_plan_build_ms); prefill = {args.prefill} tokens through "
            "the batched exact kernel at fp64 (as the runtime does) and one call per token at fp32"
        ),
        "fp64_kernel": kernel,
        "v3_plan_bytes_per_weight": round(
            sum(r["v3_plan_bytes_per_weight"] * r["weights"] for r in rows)
            / max(1, sum(r["weights"] for r in rows)),
            2,
        ),
        "per_linear": rows,
        "projected_linears_per_token_ms": {
            "decode": dec,
            f"prefill_{args.prefill}_tokens": totals["prefill_ms"],
            "note": f"{n_layers} layers x sum of the 7 linears above (all layers share these shapes)",
        },
        "lm_head_ms_shared": round(lm_head_ms, 1),
        "ratios": {
            "rail_fp64_exact_vs_blas_fp64_decode": round(
                dec["rail_cpp_fp64_exact"] / dec["dense_blas_fp64"], 1
            ),
            "rail_fp32_vs_blas_fp32_decode": round(
                dec["rail_cpp_fp32"] / dec["dense_blas_fp32"], 1
            ),
            "rail_fp64_exact_speedup_vs_v1_decode": round(
                dec["rail_cpp_fp64_exact_v1"] / dec["rail_cpp_fp64_exact"], 2
            ),
            "rail_fp64_exact_speedup_vs_v2_decode": round(
                dec["rail_cpp_fp64_exact_v2"] / dec["rail_cpp_fp64_exact"], 2
            ),
            f"rail_fp64_exact_speedup_vs_v2_prefill_{args.prefill}": round(
                totals["prefill_ms"]["rail_cpp_fp64_exact_v2"]
                / totals["prefill_ms"]["rail_cpp_fp64_exact"],
                2,
            ),
            f"rail_fp64_exact_speedup_vs_v1_prefill_{args.prefill}": round(
                totals["prefill_ms"]["rail_cpp_fp64_exact_v1"]
                / totals["prefill_ms"]["rail_cpp_fp64_exact"],
                2,
            ),
            f"rail_fp64_exact_vs_blas_fp64_prefill_{args.prefill}": round(
                totals["prefill_ms"]["rail_cpp_fp64_exact"]
                / totals["prefill_ms"]["dense_blas_fp64"],
                1,
            ),
        },
        "interpretation": (
            "Ratios > 1 mean the rail kernel is that many times SLOWER than an in-memory "
            "dense BLAS matmul on this CPU. The CPU runtime is the exactness reference and "
            "software emulator of the rail datapath; any hardware speed or energy advantage "
            "comes from replacing per-weight multipliers with rail selection + adders in "
            "silicon and is modeled, not measured on a CPU."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["projected_linears_per_token_ms"], indent=2))
    print("ratios:", report["ratios"], " lm_head (shared):", report["lm_head_ms_shared"], "ms")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
