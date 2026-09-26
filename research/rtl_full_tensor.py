"""A whole real Gemma3 1B projection, int8-compiled, run exactly on the RTL.

Layer 0 q_proj (1024 x 1152 = 1,179,648 weights) goes through the complete
card flow in cycle-accurate RTL simulation: quantize to int8, compile to
integer rails and routes (railnet.compiler.int8, exact=True), load the route
ids and the layer program into the ResidentWeightTop card memories
(RailNetPCIeDriver.load_resident), then one inference -- the on-card engine
programs the tiles, the layer sequencer runs all 256 output groups, the host
streams the token embedding once and collects 1,024 results. The RTL's int32
outputs must equal int8_weights @ int16_activations exactly, and the measured
cycles are compared with the throughput model's per-pass formula.

Evidence tier: SIMULATED (RTL). The card memories are on-chip stand-ins, and
this is the INT8 W8A16 path, not RailNet's lossless BF16 path.

Run: python research/rtl_full_tensor.py [--tensor model.layers.0.self_attn.q_proj.weight]
Writes results/rtl_full_tensor.json.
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
    ap.add_argument("--tensor", default="model.layers.0.self_attn.q_proj.weight")
    ap.add_argument("--token", type=int, default=9259)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "rtl_full_tensor.json"))
    args = ap.parse_args()

    from hardware.rtl.cosim import RtlSimBridge
    from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.embedding import MmapRowLookup
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.safetensors_reader import read_tensor_raw

    raw, shape = read_tensor_raw(args.tensor, model_file=args.model)
    w = bf16_array_to_float32(raw).reshape(shape).astype(np.float64)
    out_f, in_f = w.shape
    int8_w, w_scale = quantize_to_int8(w)
    t0 = time.perf_counter()
    rt = compile_int8_tensor(
        raw=int8_w,
        rails=32,
        max_terms=3,
        name=args.tensor,
        scale=w_scale,
        shape=w.shape,
        exact=True,
    )
    ct = int8_compiled_tensor(rt)
    compile_s = time.perf_counter() - t0

    emb = MmapRowLookup(model_file=args.model)
    x = emb.rows_f64([args.token])[0][:in_f]
    x_scale = float(np.max(np.abs(x))) / 4096.0
    x16 = np.round(x / x_scale).astype(np.int64)

    groups = -(-out_f // args.tiles)
    card = RtlSimBridge(
        num_tiles=args.tiles,
        rails=32,
        codebook_depth=256,
        resident_words=groups * in_f,
        x_depth=in_f,
        prog_words=512,
        max_wait_cycles=50_000_000,
    )
    driver = RailNetPCIeDriver(bridge=card)
    try:
        t0 = time.perf_counter()
        handle = driver.load_resident(ct)
        load_s, load_cycles = time.perf_counter() - t0, card.cycles
        w0, r0, c0 = card.csr_writes, card.csr_reads, card.cycles
        t0 = time.perf_counter()
        y = driver.dispatch_linear(x16, ct) / w_scale
        run_s = time.perf_counter() - t0
        cycles = card.cycles - c0
        writes, reads = card.csr_writes - w0, card.csr_reads - r0
    finally:
        card.close()

    y_int = int8_w.astype(np.int64) @ x16
    exact = bool(np.array_equal(np.rint(y).astype(np.int64), y_int))
    passes = json.loads((ROOT / "results" / "pass_cycles.json").read_text(encoding="utf-8"))
    fixed = passes["fit"]["replayed_pass_cycles"]["fixed_cycles"]
    per_input = passes["fit"]["replayed_pass_cycles"]["cycles_per_input"]
    predicted = groups * (per_input * in_f + fixed)
    rel = float(np.linalg.norm(y * w_scale * x_scale - w @ x) / np.linalg.norm(w @ x))

    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "tensor": args.tensor,
        "shape": [out_f, in_f],
        "weights": out_f * in_f,
        "input": f"embedding row of token {args.token}, quantized to int16",
        "int8_compile": {
            "rails": int(rt.rail_count),
            "max_rail": int(np.max(np.abs(rt.rails_bits))),
            "distinct_values": len(rt.routes),
            "seconds": round(compile_s, 2),
        },
        "card": {"tiles": args.tiles, "codebook_depth": 256, "resident_words": groups * in_f},
        "model_load": {
            "weight_words": handle["words"],
            "program_words": handle["prog"]["rails"] + handle["prog"]["codebook"],
            "simulated_cycles": load_cycles,
            "wall_s": round(load_s, 1),
        },
        "inference": {
            "exact_integer_match": exact,
            "output_groups": groups,
            "csr_writes": writes,
            "csr_reads": reads,
            "host_activation_beats": in_f,
            "simulated_cycles": cycles,
            "model_predicted_pass_cycles": predicted,
            "cycles_over_prediction": round(cycles / predicted, 4),
            "wall_s": round(run_s, 1),
        },
        "w8a16_relative_error_vs_bf16": rel,
        "evidence_tier": "SIMULATED (cycle-accurate RTL; on-chip memories stand in for card DRAM)",
        "notes": (
            "simulated_cycles covers the whole inference as the host sees it: engine programming, "
            "all sequenced passes and result streaming; the prediction counts passes only."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps({"exact": exact, **report["inference"], "load": report["model_load"]}, indent=2)
    )
    print(f"-> {out}")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
