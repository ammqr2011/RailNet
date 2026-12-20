"""What the 4,096-tile projection rests on, and how far it moves when its assumptions do.

The paper's headline projection -- Gemma 3 1B at 1,787 tokens/s on 4,096 exact tiles at
1 GHz, one sequence, the layer math on the card's sequencer as built (8 attention lanes),
eight result words a cycle -- comes from research/main_design.py (MODELLED). This script
takes that model's own functions and inputs and reports, for that design point:

1. the anchor: the 12-tile card as simulated (Verilator, whole decode steps, Gemma 3 1B
   and Qwen2.5-0.5B) at its routed clocks, and the same model evaluated for that card's
   configuration (no Stage A/B overlap) against the simulated cycles;
2. what the projection needs: the weight and KV bytes a token reads, the bandwidth that
   keeps 4,096 tiles busy, and the on-die storage when the weights are resident;
3. delivery: weights streamed at a bandwidth below what the tiles need (100 % down to
   10 % of it) and from named memories (80 % of published peaks), and dense BF16 weights
   (16 bits) through the same memory and the same tile array;
4. context: 256 to 32,768 cached keys (attention 8 and 16 lanes), resident and streamed;
5. clock: 50 MHz (sky130, measured) to 1 GHz (assumed);
6. tile count: 12 to 8,192 tiles -- the result gather, the activation broadcast tree's
   latency and the per-tile storage as the array grows.

Everything at 4,096 tiles is MODELLED; the anchor's cycles are SIMULATED.

    python research/projection_sensitivity.py -> results/projection_sensitivity.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import main_design as md  # noqa: E402

TILES = 4096
CLOCK_HZ = md.ASSUMED["asic_clock_GHz"] * 1e9
USABLE = md.ASSUMED["usable_memory_bandwidth"]
HBM3 = md.ASSUMED["memories_GBps"]["HBM3 one stack (6.4 Gb/s)"]
# routed / signed-off clocks of the 12-tile card and the sky130 tile (paper Table VI)
CLOCKS_12 = {
    "ECP5-85F, nextpnr (routed)": 62.89e6,
    "XC7A200T, nextpnr-xilinx (routed)": 63.08e6,
    "XC7A200T, open flow bitstream": 54.69e6,
    "sky130 tile, 9 corners (signed off)": 50.0e6,
}


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def main() -> int:
    design = load("main_design.json")
    linears = design["linears"]
    lm_head = design["measured_inputs"]["lm_head"]
    hosts = load("host_step_cost.json")["per_context"]
    host_row = min(hosts, key=lambda r: abs(r["context"] - 256))
    bits = float(load("route_id_entropy.json")["summary"]["card_code_bits"])
    weights = sum(r["out"] * r["in"] for r in linears) + lm_head["out"] * lm_head["in"]

    def run(opts, tiles=TILES, batch=1, resident=True, bw=HBM3 * USABLE, clock=CLOCK_HZ,
            context=256, bits_w=bits):  # fmt: skip
        row = dict(host_row, context=context)
        return md.evaluate(linears, lm_head, row, bits_w, clock, bw, opts, tiles, batch, resident)

    point = md.options(md.MAIN_STEP, layer_unit_as_built=md.AS_BUILT_LANES)
    head = run(point)
    out: dict = {
        "description": "The 4,096-tile projection's inputs and its sensitivity to memory, context, clock and tile count.",
        "computed": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MODELLED (research/main_design.py's model, fitted to RTL cycles) / SIMULATED (the 12-tile anchor's cycles)",
        "design_point": {
            "options": head["options"],
            "tiles": TILES,
            "clock_GHz": CLOCK_HZ / 1e9,
            "context": 256,
            "single_stream_tok_s": head["single_stream_tok_s"],
            "card_cycles_per_token": head["card_cycles_per_pass"],
            "card_cycle_parts": head["card_cycle_parts"],
            "bound": head["bound"],
        },
    }
    print("design point", head["single_stream_tok_s"], head["card_cycle_parts"], flush=True)

    # 1. the anchor: the 12-tile card as simulated
    sims = {
        "gemma3_1b": load("rtl_token_on_card_verilator_wide.json"),
        "qwen2_5_0_5b": load("rtl_token_on_card_verilator_qwen_kv_side4096.json"),
    }
    fit = load("card_batched_cycles.json")["fits"]["batch=1, overlap=False"]
    per_group_extra = fit["per_group_beyond_inputs"]  # Stage B after each group's inputs
    per_layer = fit["per_layer_at_small_in"]
    anchor = {}
    for name, sim in sims.items():
        steps = sim["steps"]
        cyc = steps[0]["card_cycles"]
        anchor[name] = {
            "positions": [s["pos"] for s in steps],
            "card_cycles_per_step": [s["card_cycles"] for s in steps],
            "linear_cycles_per_step": [s.get("linear_cycles") for s in steps],
            "layer_math_cycles_per_step": [s.get("layer_math_cycles") for s in steps],
            "tok_s_at": {k: round(f / cyc, 3) for k, f in CLOCKS_12.items()},
            "ms_per_token_at": {k: round(cyc / f * 1e3, 1) for k, f in CLOCKS_12.items()},
        }
    # the model for the simulated card's configuration: 12 tiles, 3 lanes, no overlap of a
    # group's Stage B with the next group's inputs, every linear its own dispatch, LM head on
    # the card, the layer math at the sequencer's simulated cycles
    g_lin = sum(math.ceil(r["out"] / 12) * (r["in"] + per_group_extra) + per_layer for r in linears)
    g_head = math.ceil(lm_head["out"] / 12) * (lm_head["in"] + per_group_extra) + per_layer
    sim_g = sims["gemma3_1b"]["steps"][0]
    model_12 = g_lin + g_head + sim_g["layer_math_cycles"]
    anchor["gemma3_1b"]["model_same_configuration_cycles"] = int(model_12)
    anchor["gemma3_1b"]["model_over_simulated"] = round(model_12 / sim_g["card_cycles"], 4)
    anchor["gemma3_1b"]["ideal_weight_cycles"] = math.ceil(weights / 12)
    anchor["gemma3_1b"]["tile_utilization"] = round(weights / 12 / sim_g["card_cycles"], 4)
    # the main design's options on 12 tiles (overlap, fused dispatches, ...)
    twelve = run(point, tiles=12)
    anchor["gemma3_1b"]["main_design_options_on_12_tiles"] = {
        "cycles": twelve["card_cycles_per_pass"],
        "tok_s_at_62_89_MHz": round(62.89e6 / twelve["card_cycles_per_pass"], 3),
        "tok_s_at_1_GHz": round(1e9 / twelve["card_cycles_per_pass"], 2),
    }
    out["anchor_12_tiles"] = anchor
    print("anchor", json.dumps(anchor["gemma3_1b"])[:600], flush=True)

    # 2. what the design point reads and stores
    pass_s = head["card_cycles_per_pass"] / CLOCK_HZ
    weight_bytes = weights * bits / 8
    kv = {c: md.kv_cache_bytes(c) for c in (256, 1024, 4096, 8192, 32768)}
    tile_bits = md.tile_storage_bits(3, 1, False, 2, 2)
    needs = {
        "weights": weights,
        "coded_bits_per_weight": bits,
        "weight_GB_per_token": round(weight_bytes / 1e9, 4),
        "dense_bf16_GB_per_token": round(weights * 2 / 1e9, 4),
        "pass_us": round(pass_s * 1e6, 2),
        "weight_GBps_to_keep_tiles_busy": round(weight_bytes / pass_s / 1e9, 1),
        "kv_MB_per_token_by_context": {c: round(b / 1e6, 2) for c, b in kv.items()},
        "kv_GBps_at_design_rate_by_context": {
            c: round(b * head["single_stream_tok_s"] / 1e9, 2) for c, b in kv.items()
        },
        "hbm3_stacks_at_80pct_to_stream_weights": round(
            weight_bytes / pass_s / 1e9 / (HBM3 * USABLE), 2
        ),
        "resident_weight_Gbit": round(weights * bits / 1e9, 2),
        "resident_weight_kbit_per_tile": round(weights * bits / TILES / 1e3, 1),
        "tile_codebook_kbit": round(tile_bits["codebook_bits"] / 1e3, 1),
        "tile_accumulator_kbit": round(tile_bits["accumulator_bits"] / 1e3, 1),
        "activation_buffer_kbit_per_tile": round(8192 * 32 / 1e3, 1),
        "sram_mm2_for_resident_weights_by_node": {
            node: round(weights * bits / 1e6 / dens)
            for node, dens in md.ASSUMED["sram_Mbit_per_mm2"].items()
        },
    }
    out["design_point_needs"] = needs
    print("needs", json.dumps(needs)[:700], flush=True)

    # 3. delivery below what the tiles need, named memories, dense weights through the same
    need_GBps = weight_bytes / pass_s / 1e9 + kv[256] * head["single_stream_tok_s"] / 1e9
    delivery = []
    for frac in (1.0, 0.75, 0.5, 0.25, 0.1):
        r = run(point, resident=False, bw=need_GBps * frac)
        delivery.append({"delivered_fraction_of_need": frac, "GBps": round(need_GBps * frac, 1),
                         "single_stream_tok_s": r["single_stream_tok_s"], "bound": r["bound"]})  # fmt: skip
    memories = []
    for mname, peak in md.ASSUMED["memories_GBps"].items():
        rr = run(point, resident=False, bw=peak * USABLE)
        dd = run(point, resident=False, bw=peak * USABLE, bits_w=16.0)
        memories.append({"memory": mname, "usable_GBps": round(peak * USABLE, 1),
                         "railnet_tok_s": rr["single_stream_tok_s"], "railnet_bound": rr["bound"],
                         "dense_bf16_same_tiles_tok_s": dd["single_stream_tok_s"],
                         "railnet_over_dense": round(rr["single_stream_tok_s"] /
                                                     dd["single_stream_tok_s"], 3)})  # fmt: skip
    out["delivery"] = {"need_GBps_weights_and_kv_at_256": round(need_GBps, 1), "rows": delivery,
                       "memories": memories,
                       "resident_dense_bf16_same_tiles_tok_s": run(point, bits_w=16.0)[
                           "single_stream_tok_s"]}  # fmt: skip
    print("delivery", [(d["delivered_fraction_of_need"], d["single_stream_tok_s"]) for d in delivery],
          [(m["memory"][:10], m["railnet_tok_s"], m["dense_bf16_same_tiles_tok_s"]) for m in memories],
          flush=True)  # fmt: skip

    # 4. context
    ctx_rows = []
    for c in (256, 1024, 4096, 8192, 32768):
        for lanes in (8, 16):
            o = md.options(md.MAIN_STEP, layer_unit_as_built=lanes)
            r = run(o, context=c)
            s = run(o, context=c, resident=False)
            ctx_rows.append({"context": c, "attention_lanes": lanes,
                             "layer_unit_cycles": r["card_cycle_parts"]["layer_unit"],
                             "card_cycles_per_token": r["card_cycles_per_pass"],
                             "resident_tok_s": r["single_stream_tok_s"],
                             "one_hbm3_stack_tok_s": s["single_stream_tok_s"],
                             "one_hbm3_bound": s["bound"]})  # fmt: skip
    out["context"] = ctx_rows
    print("context", [(r["context"], r["attention_lanes"], r["resident_tok_s"], r["one_hbm3_stack_tok_s"])
                      for r in ctx_rows], flush=True)  # fmt: skip

    # 5. clock
    out["clock"] = [
        {"clock_MHz": f / 1e6, "resident_tok_s": run(point, clock=f)["single_stream_tok_s"],
         "one_hbm3_stack_tok_s": run(point, clock=f, resident=False)["single_stream_tok_s"]}
        for f in (50e6, 100e6, 250e6, 500e6, 1e9)
    ]  # fmt: skip
    print("clock", out["clock"], flush=True)

    # 6. tile count: result gather, broadcast latency, storage
    tiles_rows = []
    no_gather = dict(point, result_words=1 << 30)
    dispatches = md.token_cycles(linears, lm_head, TILES, point)["dispatches"]
    for n in (12, 256, 1024, 4096, 8192):
        r = run(point, tiles=n)
        g = run(no_gather, tiles=n)
        one = run(dict(point, result_words=1), tiles=n)
        tree = math.ceil(math.log(n, 4))  # registered fan-out-4 broadcast levels
        tiles_rows.append({
            "tiles": n,
            "card_cycles_per_token": r["card_cycles_per_pass"],
            "result_gather_cycles": r["card_cycles_per_pass"] - g["card_cycles_per_pass"],
            "broadcast_tree_levels": tree,
            "broadcast_latency_cycles_per_token": tree * dispatches,
            "resident_tok_s": r["single_stream_tok_s"],
            "one_result_word_cycles_per_token": one["card_cycles_per_pass"],
            "one_result_word_tok_s": one["single_stream_tok_s"],
            "resident_weight_kbit_per_tile": round(weights * bits / n / 1e3, 1),
        })  # fmt: skip
    out["tile_count"] = {"dispatches_per_token": dispatches, "rows": tiles_rows}
    print("tiles", [(r["tiles"], r["result_gather_cycles"], r["broadcast_latency_cycles_per_token"],
                     r["resident_tok_s"], r["one_result_word_tok_s"]) for r in tiles_rows], flush=True)  # fmt: skip

    path = ROOT / "results" / "projection_sensitivity.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("->", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
