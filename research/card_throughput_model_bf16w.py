"""What would the exact-weight (BF16-weight) card do per token? A model on measured inputs.

The companion of research/card_throughput_model.py (the INT8 card), for
ResidentWeightTop(datapath="bf16w"): weights resident in card memory, the on-card engine
loading each layer's rails and whole route set, the layer sequencer running every output
group from six register writes. Inputs:

* measured -- cycles per pass from the RTL's counter (results/pass_cycles_bf16w.json:
  in_features + 216 at 96 rails), Fmax and block RAM / LUTs of the 4-tile grid with
  whole-layer codebooks (results/fpga_grid4_bf16w_cb8192_1bank_harness_pnr.json), and each
  linear's real rail and distinct-route counts from the compiled Gemma3 1B;
* assumed -- tile counts, card memory bandwidth (as in the INT8 model), 13 bits of route id
  per weight fetched (ResidentWeightTop(route_w=13) addresses the 8,192-entry codebook),
  0.5 us per register write, and the 4-tile clock for larger grids.

"RTL as built" overlaps weight streaming with compute, as the resident top's prefetch FIFO
does (results/dram_latency_sweep.json); the serialized sum is a conservative bound.

The INT8 model's numbers for the same tile counts are shown alongside. Nothing here has
run on a board: MODELLED.

    python research/card_throughput_model_bf16w.py   -> results/card_throughput_model_bf16w.json
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MMIO_WRITE_US = 0.5
WRITES_PER_LINEAR = 6
ROUTE_ID_BYTES = 13 / 8  # route_w=13: an 8,192-entry codebook address
ECP5_85F = {"lut4": 83640, "ebr": 208}
SCENARIOS = {
    # name: (tiles or None for "as many as fit an ECP5-85F", GB/s)
    "ECP5-85F dev board, max tiles that fit": (None, 1.1),
    "Mid-range PCIe FPGA card, 64 tiles": (64, 9.0),
    "Large PCIe FPGA card, 256 tiles": (256, 17.9),
}


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def main() -> int:
    manifest = json.loads((ROOT / "compiled" / "manifest.json").read_text(encoding="utf-8"))[
        "tensors"
    ]
    layers = []
    for e in manifest.values():
        art = json.loads((ROOT / "compiled" / e["artifact"]).read_text(encoding="utf-8"))
        layers.append((e["shape"][0], e["shape"][1], int(art["rail_count"]), len(art["routes"])))
    weights = sum(o * i for o, i, _r, _c in layers)

    fit = load("pass_cycles_bf16w.json")["fit"]
    pnr = load("fpga_grid4_bf16w_cb8192_1bank_harness_pnr.json")
    if pnr.get("status") != "PNR_COMPLETED":
        raise SystemExit("the whole-layer-codebook grid did not place and route")
    fmax = float(pnr["achieved_fmax_mhz"])
    res = pnr["resources"]
    per_tile = {
        "lut4": res["lut4"] / 4,
        "ebr": res["ebr_bram18k"] / 4,
    }  # the whole grid over 4: conservative
    fit_ecp5 = int(
        min(ECP5_85F["lut4"] * 0.85 / per_tile["lut4"], ECP5_85F["ebr"] / per_tile["ebr"])
    )
    int8 = load("card_throughput_model.json")["scenarios"]

    rows = {}
    for name, (tiles, bw) in SCENARIOS.items():
        n = tiles or fit_ecp5
        f_hz = fmax * 1e6
        cycles = sum(
            math.ceil(o / n) * (fit["cycles_per_input"] * i + fit["fixed_cycles"])
            for o, i, _r, _c in layers
        )
        compute_s = cycles / f_hz
        memory_s = weights * ROUTE_ID_BYTES / (bw * 1e9)
        engine_s = (
            sum(r + c + 2 for _o, _i, r, c in layers) / f_hz
        )  # one entry per cycle, per linear
        host_s = len(layers) * WRITES_PER_LINEAR * MMIO_WRITE_US * 1e-6
        today = compute_s + memory_s + engine_s + host_s
        target = max(compute_s + engine_s, memory_s, host_s)
        as_built = max(compute_s + engine_s, memory_s) + host_s
        int8_row = next(
            (v for k, v in int8.items() if v["tiles"] == n or (tiles is None and "max tiles" in k)),
            None,
        )
        rows[name] = {
            "tiles": n,
            "weight_memory_GBps": bw,
            "clock_MHz": fmax,
            "compute_ms": round(compute_s * 1e3, 1),
            "weight_memory_ms": round(memory_s * 1e3, 1),
            "codebook_engine_ms": round(engine_s * 1e3, 2),
            "host_writes_ms": round(host_s * 1e3, 3),
            "today_serialized_tok_s": round(1 / today, 3),
            "target_overlapped_tok_s": round(1 / target, 3),
            "rtl_as_built_tok_s": round(1 / as_built, 3),
            "bound": max(
                ("compute", compute_s + engine_s), ("weight memory", memory_s), key=lambda kv: kv[1]
            )[0],
            "int8_card_same_setup": None
            if int8_row is None
            else {
                "tiles": int8_row["tiles"],
                "today_tok_s": int8_row["per_token"]["today: engine + sequencer, serialized"][
                    "tokens_per_s"
                ],
                "target_tok_s": int8_row["per_token"]["target: overlapped"]["tokens_per_s"],
                "rtl_as_built_tok_s": int8_row["per_token"]["rtl as built: overlapped streaming"][
                    "tokens_per_s"
                ],
            },
        }
        print(name, json.dumps(rows[name]), flush=True)

    report = {
        "description": __doc__.split("\n\n")[0],
        "evidence_tier": "MODELLED (measured RTL cycles, nextpnr Fmax and resources, real layer shapes and route "
        "counts; assumed tile counts, memory bandwidth, MMIO cost)",
        "computed": time.strftime("%Y-%m-%d"),
        "model": f"Gemma3 1B, exact BF16 weights, 32-bit activations; {len(layers)} linears, {weights:,} weights "
        "per token; LM head and attention math not included",
        "measured_inputs": {
            "pass_cycles": f"{fit['cycles_per_input']} x in_features + {fit['fixed_cycles']} (results/pass_cycles_bf16w.json)",
            "fmax_MHz_4_tiles": fmax,
            "grid4_resources": res,
            "per_tile_estimate": per_tile,
            "tiles_that_fit_ecp5_85f": fit_ecp5,
            "distinct_routes_per_linear": [
                min(c for *_x, c in layers),
                max(c for *_x, c in layers),
            ],
        },
        "assumptions": {
            "mmio_write_us": MMIO_WRITE_US,
            "route_id_bytes_per_weight": ROUTE_ID_BYTES,
            "clock_for_larger_grids": "the measured 4-tile clock",
            "larger_fpgas": "enough block RAM for 64 / 256 tiles' whole-layer codebooks (assumed)",
        },
        "scenarios": rows,
    }
    out = ROOT / "results" / "card_throughput_model_bf16w.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
