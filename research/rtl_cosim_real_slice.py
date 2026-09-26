"""Real Gemma3 1B weights -> INT8 rail compiler -> PCIe driver -> RailNetTop RTL.

End to end on real data, in simulation: a slice of layer 0's gate_proj (the
first ROWS x COLS BF16 weights) is quantized to int8 and compiled to integer
rails and routes (railnet.compiler.int8, exact=True); a real token embedding
("Hello") is quantized to int16; RailNetPCIeDriver programs the tile grid over
AXI-Lite and streams the activations over AXI-Stream to RailNetTop running in
the Amaranth simulator (hardware.rtl.cosim.RtlSimBridge).

Two different comparisons, kept apart:
* exact: the RTL's integer result vs int8_weights @ int16_activations in
  Python integers -- must match bit for bit;
* approximate: the dequantized result vs the original BF16 product in float64
  -- quantization error of W8A16, informational (this is not the lossless BF16
  path; the tile grid is INT8).

Run: python research/rtl_cosim_real_slice.py [--rows 8 --cols 128]
Writes results/rtl_cosim_real_slice.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--cols", type=int, default=128)
    ap.add_argument("--token", type=int, default=9259, help="token id whose embedding is the input")
    ap.add_argument(
        "--weight-stream",
        action="store_true",
        help="RailNetTop(weight_stream=True): route ids streamed with activations",
    )
    ap.add_argument(
        "--resident",
        action="store_true",
        help="ResidentWeightTop: route ids in card memory, activations sent once",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    suffix = "_resident" if args.resident else "_stream" if args.weight_stream else ""
    args.out = args.out or str(ROOT / "results" / f"rtl_cosim_real_slice{suffix}.json")

    from hardware.rtl.cosim import RtlSimBridge
    from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.embedding import MmapRowLookup
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.safetensors_reader import read_tensor_raw

    name = "model.layers.0.mlp.gate_proj.weight"
    raw, shape = read_tensor_raw(name, model_file=args.model)
    w_full = bf16_array_to_float32(raw).reshape(shape)
    w = w_full[: args.rows, : args.cols].astype(np.float64)

    int8_w, w_scale = quantize_to_int8(w)
    t0 = time.perf_counter()
    rt = compile_int8_tensor(
        raw=int8_w, rails=32, max_terms=3, name=name, scale=w_scale, shape=w.shape, exact=True
    )
    compile_s = time.perf_counter() - t0
    ct = int8_compiled_tensor(rt)

    emb = MmapRowLookup(model_file=args.model)
    x = emb.rows_f64([args.token])[0][: args.cols]
    x_scale = float(np.max(np.abs(x))) / 4096.0
    x16 = np.round(x / x_scale).astype(np.int64)

    # Weight streaming: a 256-entry codebook holds every int8 route (one per value).
    wide_cb = args.weight_stream or args.resident
    bridge = RtlSimBridge(
        num_tiles=4,
        rails=32,
        codebook_depth=256 if wide_cb else 64,
        route_depth=64,
        weight_stream=args.weight_stream,
        resident_words=4096 if args.resident else 0,
        x_depth=max(64, args.cols),
    )
    driver = RailNetPCIeDriver(bridge=bridge)
    load_words = 0
    if args.resident:  # once per model load, not per inference
        load_words = driver.load_resident(ct)["words"]
    load_cycles, load_csr = bridge.cycles, bridge.csr_writes
    t0 = time.perf_counter()
    y_hw_int = driver.dispatch_linear(x16, ct) / w_scale  # undo the driver's scale: integers
    sim_s = time.perf_counter() - t0
    cycles = bridge.cycles - load_cycles
    csr_writes = bridge.csr_writes - load_csr
    host_beats = bridge.beats_in
    bridge.close()

    y_int = int8_w.astype(np.int64) @ x16  # exact reference in integers
    exact = bool(
        np.array_equal(np.rint(y_hw_int).astype(np.int64), y_int)
        and np.allclose(y_hw_int, np.rint(y_hw_int), rtol=0, atol=1e-6)
    )
    y_deq = y_hw_int * w_scale * x_scale
    y_bf16 = w @ x
    rel = float(np.linalg.norm(y_deq - y_bf16) / np.linalg.norm(y_bf16))

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "tensor": name,
        "slice": {"rows": args.rows, "cols": args.cols},
        "input": f"embedding row of token {args.token}, first {args.cols} dims",
        "int8_compile": {
            "rails": int(rt.rail_count),
            "max_rail": int(np.max(np.abs(rt.rails_bits))),
            "distinct_values": len(rt.routes),
            "seconds": round(compile_s, 3),
        },
        "hardware_config": bridge.hw_caps,
        "passes": driver.last_dispatch,
        "simulated_cycles": cycles,
        "csr_writes": csr_writes,
        "csr_writes_per_weight": csr_writes / (args.rows * args.cols),
        "host_activation_beats": host_beats,
        "mode": "resident"
        if args.resident
        else "weight_stream"
        if args.weight_stream
        else "route_table",
        "model_load": {"weight_words": load_words, "cycles": load_cycles}
        if args.resident
        else None,
        "simulation_wall_s": round(sim_s, 1),
        "exact_integer_match": exact,
        "rtl_int32_outputs": [int(v) for v in np.rint(y_hw_int)],
        "reference_int_outputs": [int(v) for v in y_int],
        "w8a16_relative_error_vs_bf16": rel,
        "evidence_tier": "SIMULATED (RTL simulation; no PCIe link, DMA engine or board)",
        "notes": (
            "Exactness is of the INT8 W8A16 datapath against its own integer reference. The BF16 "
            "comparison measures quantization error only; RailNet's lossless claim is for the "
            "BF16 CPU path, which this tile grid does not implement."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "exact_integer_match",
                    "passes",
                    "simulated_cycles",
                    "csr_writes",
                    "csr_writes_per_weight",
                    "host_activation_beats",
                    "mode",
                    "simulation_wall_s",
                    "w8a16_relative_error_vs_bf16",
                    "int8_compile",
                )
            },
            indent=2,
        )
    )
    print(f"-> {out}")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
