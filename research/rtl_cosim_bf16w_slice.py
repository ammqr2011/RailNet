"""Real Gemma3 1B weights through the BF16-weight card: PCIe driver -> RTL (simulation) -> driver.

The same slice and input as research/rtl_cosim_real_slice.py (the INT8 card): the first
8 rows x 128 inputs of layer-0 gate_proj and the embedding of one token. Here the tiles
hold the tensor's own BF16 rails and routes from the lossless compile (compiled/), and
the driver sends the activations as 32-bit block fixed point. The card's outputs are
compared with the golden model (bit for bit) and with the float64 product of the
checkpoint's BF16 weights -- the INT8 card lands 1.9% (relative L2) from that product
on this slice.

    python research/rtl_cosim_bf16w_slice.py [--weight-stream | --resident [--overlap]]
        [--rows 8] [--cols 128] [--artifact compiled]

--resident runs the card as deployed: ResidentWeightTop, the slice's weights in card
memory, its rails and whole route set loaded by the on-card engine, every output group
run by the layer sequencer (--overlap: each group's Stage B under the next one's inputs).
The tiles get as many lanes as the slice's longest route has terms.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--cols", type=int, default=128)
    ap.add_argument("--token", type=int, default=9259, help="token id whose embedding is the input")
    ap.add_argument("--weight-stream", action="store_true")
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--overlap", action="store_true")
    ap.add_argument("--codebook-share", type=int, default=1, choices=(1, 2))
    ap.add_argument(
        "--route-code-short", type=int, default=0, help="--resident: coded weight stream"
    )
    ap.add_argument(
        "--rail-share", action="store_true", help="--resident: one rail memory for every tile"
    )
    ap.add_argument("--tiles", type=int, default=4, help="--resident: the card's tile count")
    ap.add_argument(
        "--term-reg", action="store_true", help="--resident: registered route terms in the tiles"
    )
    ap.add_argument(
        "--rmw-reg",
        action="store_true",
        help="--resident: each lane writes its accumulator a cycle after computing it",
    )
    ap.add_argument(
        "--verilator",
        action="store_true",
        help="--resident: the card compiled by Verilator (programs in card memory) instead of "
        "Amaranth's simulator",
    )
    ap.add_argument(
        "--route-code-groups",
        type=int,
        default=1,
        help="--resident, coded stream: one decoder per this many groups of tiles",
    )
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    mode = "resident" if args.resident else "weight_stream" if args.weight_stream else "route_table"
    args.out = args.out or str(
        ROOT
        / "results"
        / (
            "rtl_cosim_bf16w_slice"
            + {"route_table": "", "weight_stream": "_stream", "resident": "_resident"}[mode]
            + ("_overlap" if args.overlap else "")
            + ("_cbshare" if args.codebook_share == 2 else "")
            + (f"_code{args.route_code_short}" if args.route_code_short else "")
            + (f"_cg{args.route_code_groups}" if args.route_code_groups > 1 else "")
            + ("_railshare" if args.rail_share else "")
            + ("_treg" if args.term_reg else "")
            + ("_rmwreg" if args.rmw_reg else "")
            + (f"_t{args.tiles}" if args.tiles != 4 else "")
            + (f"_rows{args.rows}" if args.rows != 16 and args.resident else "")
            + ("_verilator" if args.verilator else "")
            + ".json"
        )
    )

    from hardware.rtl.cosim import RtlSimBridge
    from railnet.artifacts.route_packing import load_tensor_route_ids
    from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits
    from railnet.embedding import MmapRowLookup
    from railnet.kernel import CompiledTensor, rail_linear
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.safetensors_reader import read_tensor_raw
    from tests.hardware.test_bf16w_card_cosim import golden

    base = Path(args.artifact) / "layers" / "layer_00"
    data = json.loads((base / "gate_proj.json").read_text(encoding="utf-8"))
    ids = load_tensor_route_ids(Path(args.artifact), "model.layers.0.mlp.gate_proj.weight")
    ids = ids[: args.rows, : args.cols]
    keys = sorted(int(k) for k in np.unique(ids))
    remap = {k: i for i, k in enumerate(keys)}
    terms = [data["routes"][str(k)] for k in keys]
    lanes = max(3, max(len(t) for t in terms))  # the tiles' lanes: route terms per weight
    ct = CompiledTensor.from_parts(
        name="model.layers.0.mlp.gate_proj.weight[slice]",
        dtype="bf16",
        rail_count=data["rail_count"],
        max_terms=lanes,
        rails=np.asarray(data["rails"], dtype=np.uint16),
        route_keys=np.arange(len(keys)),
        route_len=np.array([len(t) for t in terms]),
        route_rail=np.array([r for t in terms for r, _ in t], dtype=np.uint8),
        route_neg=np.array([s < 0 for t in terms for _, s in t]),
        route_ids=np.vectorize(remap.get)(ids),
        shape=(args.rows, args.cols),
    )

    raw, shape = read_tensor_raw("model.layers.0.mlp.gate_proj.weight", model_file=args.model)
    w = bf16_array_to_float32(raw).reshape(shape)[: args.rows, : args.cols].astype(np.float64)
    rails = bf16_array_to_float32(np.asarray(data["rails"], dtype=np.uint16)).astype(np.float64)
    rec = np.array(
        [[sum(s * rails[r] for r, s in data["routes"][str(int(k))]) for k in row] for row in ids]
    )
    if not np.array_equal(rec, w):
        raise SystemExit("the slice's route ids do not reproduce the checkpoint weights")
    x = MmapRowLookup(model_file=args.model).rows_f64([args.token])[0][: args.cols]

    rails_n = int(data["rail_count"])
    if args.resident and args.verilator:
        from hardware.rtl.verilator_sim import VerilatorBridge

        cb_depth = 1 << max(1, (len(keys) - 1).bit_length())
        groups = -(-args.rows // args.tiles)
        bridge = VerilatorBridge(
            num_tiles=args.tiles,
            rails=rails_n,
            codebook_depth=cb_depth,
            # weights, then the layer's rails and codebook, in card memory
            resident_words=groups * args.cols + rails_n + len(keys) + 64,
            x_depth=args.cols,
            datapath="bf16w",
            lanes=lanes,
            codebook_banks=1,
            route_w=max(1, (cb_depth - 1).bit_length()),
            overlap=args.overlap,
            codebook_share=args.codebook_share,
            route_code_short=args.route_code_short,
            rail_share=args.rail_share,
            route_code_groups=args.route_code_groups,
            term_reg=args.term_reg,
            rmw_reg=args.rmw_reg,
        )
    elif args.resident:
        cb_depth = 1 << max(1, (len(keys) - 1).bit_length())  # the slice's whole route set
        groups = -(-args.rows // args.tiles)
        bridge = RtlSimBridge(
            num_tiles=args.tiles,
            rails=rails_n,
            codebook_depth=cb_depth,
            resident_words=groups * args.cols,
            x_depth=args.cols,
            prog_words=rails_n + len(keys),
            datapath="bf16w",
            lanes=lanes,
            codebook_banks=1,
            route_w=max(1, (cb_depth - 1).bit_length()),
            overlap=args.overlap,
            codebook_share=args.codebook_share,
            route_code_short=args.route_code_short,
            rail_share=args.rail_share,
            route_code_groups=args.route_code_groups,
            term_reg=args.term_reg,
            rmw_reg=args.rmw_reg,
            max_wait_cycles=5_000_000,
        )
    else:
        bridge = RtlSimBridge(
            num_tiles=4,
            rails=rails_n,
            codebook_depth=128,
            route_depth=128,
            weight_stream=args.weight_stream,
            datapath="bf16w",
            lanes=lanes,
            overlap=args.overlap,
        )
    t0 = time.perf_counter()
    try:
        driver = RailNetPCIeDriver(bridge=bridge)
        handle = driver.load_resident(ct) if args.resident else None
        c0 = bridge.cycles
        y = driver.dispatch_linear(x, ct)
        dispatch_cycles = bridge.cycles - c0
        cycles, csr_writes, beats, caps = (
            bridge.cycles,
            bridge.csr_writes,
            bridge.beats_in,
            bridge.hw_caps,
        )
        passes = dict(driver.last_dispatch)
    finally:
        bridge.close()
    sim_s = time.perf_counter() - t0

    y_gold = golden(ct, x, lanes=lanes)
    ref = w @ x  # float64 product of the checkpoint's BF16 weights
    ref_rail = rail_linear(x, ct)  # the CPU runtime's exact path
    rel_l2 = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    bf16_same = int(
        np.count_nonzero(
            fp32_array_to_bf16_bits(y.astype(np.float32))
            == fp32_array_to_bf16_bits(ref_rail.astype(np.float32))
        )
    )
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "tensor": "model.layers.0.mlp.gate_proj.weight",
        "slice": {"rows": args.rows, "cols": args.cols},
        "input": f"embedding row of token {args.token}, first {args.cols} dims",
        "artifact": str(Path(args.artifact).relative_to(ROOT))
        if Path(args.artifact).is_relative_to(ROOT)
        else args.artifact,
        "rails": rails_n,
        "lanes": lanes,
        "routes_in_slice": len(keys),
        "four_term_routes_in_slice": int(sum(len(t) == 4 for t in terms)),
        "hardware_config": caps,
        "mode": mode,
        "overlap": args.overlap,
        "passes": passes,
        "simulated_cycles": cycles,
        "dispatch_cycles": dispatch_cycles,
        "card_memory_words": None if handle is None else handle["words"],
        "card_memory_words_uncoded": None
        if handle is None
        else -(-args.rows // args.tiles) * args.cols,
        "code_stream_words": None if handle is None else handle.get("code_lens"),
        "card_memory_word_bits": caps.get("word_w"),
        "csr_writes": csr_writes,
        "host_beats": beats,
        "simulation_wall_s": round(sim_s, 1),
        "bit_exact_vs_golden_model": bool(np.array_equal(y, y_gold)),
        "relative_l2_error_vs_bf16_weight_product": rel_l2,
        "max_relative_error_vs_cpu_exact": float(np.max(np.abs(y - ref_rail) / np.abs(ref_rail))),
        "outputs_on_same_bf16_bits_as_cpu_exact": f"{bf16_same}/{args.rows}",
        "card_outputs": [float(v) for v in y],
        "simulator": "verilator" if args.verilator else "amaranth",
        "evidence_tier": "SIMULATED (RTL simulation; no PCIe link, DMA engine or board)",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("card_outputs", "hardware_config")},
            indent=2,
        )
    )
    return 0 if report["bit_exact_vs_golden_model"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
