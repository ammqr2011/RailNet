"""Batched passes on the exact card: B tokens per weight pass, measured on its RTL.

A pass of the resident exact card streams one weight word per input and adds each input's
activation into the tiles' accumulators; Stage B then walks the rails. With batch=B
(hardware/rtl/resident.py, bf16w_tile.py) every weight word read from card memory serves
B tokens: each beat carries B activations, each rail word of a lane holds B accumulators,
and Stage B walks the rails once per token. A prompt's tokens (prefill) or B independent
sequences then cost the card one weight stream per B tokens instead of one per token.

This runs every linear of one Gemma3 1B layer, on the real inputs of an N-token prompt, on
the 12-tile exact card compiled by Verilator for each B (with and without overlapped passes)
and reports, per configuration,

* the card cycles for the layer and per token, and the speed-up over B = 1;
* the card-memory words read per token (the DRAM traffic a pass costs);
* that every output equals the card's software model (Bf16wCardEmulator) bit for bit.

    python research/card_batched_passes.py [--batches 1,2,4] [--layer 0] [--ids ...]
        -> results/card_batched_passes.json

SIMULATED (the card RTL compiled by Verilator, cycle-identical to the Amaranth simulation;
no PCIe link, DMA engine, clock crossing or board). Cycles, not seconds: what a cycle costs
depends on the clock the configuration places and routes at.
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

# the placed 12-tile exact card (results/fpga_railnet_card12_..._cg3_railshare_treg_...)
CARD = dict(
    num_tiles=12,
    rails=256,
    datapath="bf16w",
    lanes=3,
    codebook_depth=8192,
    codebook_banks=1,
    codebook_share=2,
    rail_share=True,
    route_w=13,
    route_code_short=10,
    route_code_groups=3,
    term_reg=True,
    fp16_rails=True,
    resident_words=1 << 24,
    x_depth=8192,
)
# a prompt of eight tokens: BOS and seven ordinary words
DEFAULT_IDS = "2,9259,1437,236764,563,496,4285,236761"


class _Recorder:
    """A card for RailNetModel.attach_card that answers from the software model and keeps
    every linear's input and output."""

    def __init__(self, emulator):
        self.emulator = emulator
        self.seen: dict = {}

    def linear(self, name, x):
        y = self.emulator.linear(name, x)
        self.seen[name] = (np.atleast_2d(np.asarray(x, dtype=np.float64)).copy(), np.asarray(y))
        return y


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--ids", default=DEFAULT_IDS, help="prompt token ids")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--batches", default="1,2,4")
    ap.add_argument("--overlap", default="0,1", help="overlapped passes: 0, 1 or both")
    ap.add_argument("--out", default=str(ROOT / "results" / "card_batched_passes.json"))
    args = ap.parse_args()
    ids = [int(t) for t in args.ids.split(",")]
    batches = [int(b) for b in args.batches.split(",")]
    overlaps = [bool(int(o)) for o in args.overlap.split(",")]

    from hardware.rtl.verilator_sim import VerilatorBridge
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
    from railnet.runtime.pcie import RailNetPCIeDriver
    from railnet.runtime.transformer import RailNetModel, _weight_name

    # the layer's real inputs: run the prompt through layers 0..layer on the software model
    model = RailNetModel.load(args.artifact, source_model=args.model)
    model.n_layers = args.layer + 1
    rec = _Recorder(Bf16wCardEmulator(args.model))
    model.attach_card(rec)
    model.forward(ids, backend="card")
    roles = list(model._linears[args.layer])
    work = []
    for role in roles:
        name = _weight_name(args.layer, role)
        x, y = rec.seen[name]
        work.append((role, model._linears[args.layer][role], x, y))

    report: dict = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "artifact": Path(args.artifact).name,
        "layer": args.layer,
        "prompt_ids": ids,
        "tokens": len(ids),
        "card": {k: v for k, v in CARD.items() if k not in ("resident_words", "x_depth")},
        "linears": {
            role: {"out_features": int(ct.out_features), "in_features": int(ct.in_features)}
            for role, ct, _, _ in work
        },
        "runs": [],
    }
    base: dict = {}
    for overlap in overlaps:
        for batch in batches:
            t0 = time.perf_counter()
            bridge = VerilatorBridge(batch=batch, overlap=overlap, **CARD)
            t_build = time.perf_counter() - t0
            drv = RailNetPCIeDriver(bridge=bridge)
            for _, ct, _, _ in work:
                drv.load_resident(ct)
            per_role, identical = {}, True
            c_all, r_all, t1 = bridge.cycles, bridge.dram_reads, time.perf_counter()
            for role, ct, x, y_ref in work:
                c0, r0 = bridge.cycles, bridge.dram_reads
                y = drv.dispatch_linear(x, ct)
                same = bool(np.array_equal(np.asarray(y), y_ref))
                identical &= same
                per_role[role] = {
                    "cycles": bridge.cycles - c0,
                    "card_words_read": bridge.dram_reads - r0,
                    "bit_identical_to_emulator": same,
                }
            cycles = bridge.cycles - c_all
            reads = bridge.dram_reads - r_all
            run = {
                "batch": batch,
                "overlap": overlap,
                "weight_passes_per_linear": -(-len(ids) // batch),
                "layer_cycles": cycles,
                "layer_cycles_per_token": round(cycles / len(ids)),
                "card_words_read_per_token": round(reads / len(ids)),
                "bit_identical_to_emulator": identical,
                "per_linear": per_role,
                "verilator_build_s": round(t_build, 1),
                "run_s": round(time.perf_counter() - t1, 1),
            }
            bridge.close()
            if batch == 1:
                base[overlap] = cycles
            if overlap in base:
                run["speedup_vs_batch1"] = round(base[overlap] / cycles, 3)
            if False in base:
                run["speedup_vs_batch1_unoverlapped"] = round(base[False] / cycles, 3)
            report["runs"].append(run)
            print(
                json.dumps({k: v for k, v in run.items() if k != "per_linear"}),
                flush=True,
            )
    report["all_bit_identical"] = all(r["bit_identical_to_emulator"] for r in report["runs"])
    report["evidence_tier"] = (
        "SIMULATED (the card RTL compiled by Verilator, cycle-identical to the Amaranth "
        "simulation; real checkpoint weights and prompt activations; no PCIe link, DMA "
        "engine, clock crossing or board)"
    )
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"-> {args.out}")
    return 0 if report["all_bit_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
