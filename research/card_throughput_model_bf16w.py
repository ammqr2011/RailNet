"""What would the exact-weight (BF16-weight) card do per token? A model on measured inputs.

The companion of research/card_throughput_model.py (the INT8 card), for the card as
deployed: ResidentWeightTop(datapath="bf16w") behind the PCIe-side clock crossing,
weights resident in card memory, the on-card engine loading each layer's rails and whole
route set, the layer sequencer running every output group from six register writes. Three
configurations, each with its own measured inputs:

* 96 rails, 4 lanes -- the default until 2026-09-28 (routes of up to 4 terms);
* 256 rails, 3 lanes -- the default now (docs/RAILS.md);
* 256 rails, 3 lanes, overlapped passes (``overlap=True``: two accumulator banks per lane,
  each output group's Stage B under the next group's inputs);
* either of the last two with one codebook per pair of tiles (``codebook_share=2``: a true
  dual-port block RAM serves both tiles' codebook reads);
* codebook per pair with the two-level coded weight stream (``route_code_short=10``:
  hardware/rtl/route_code.py decodes 11- or 14-bit codes in front of the core, the
  driver putting a layer's 1,024 most frequent routes at the codebook's lowest addresses).

Inputs:

* measured -- cycles per linear from the RTL (results/card_layer_cycles.json: a layer of G
  output groups costs G x (in_features + per_group) + per_layer, fitted exactly on
  simulated layers of 2, 4 and 6 groups); the whole 4-tile card's LUT4 / block RAM and
  post-route core clock from nextpnr on ECP5-85F for each configuration
  (results/fpga_railnet_card4_bf16w_fp16*_pnr.json; the median over placement seeds where
  the card was swept, results/*_seeds_pnr.json); each linear's real rail and
  distinct-route counts from the compiled Gemma3 1B at that rail count; the coded stream's
  bits per weight over every weight of the model (results/route_id_entropy.json);
* assumed -- tile counts, card memory bandwidth, 13 bits of route id per weight fetched
  uncoded (an 8,192-entry codebook address), 0.5 us per register write, the 4-tile card's clock
  for larger grids, and per-tile resources = the whole 4-tile card's / 4 (conservative:
  the clock crossing, fetch engine and sequencer are counted as if every tile had them).

"RTL as built" overlaps weight streaming with compute, as the resident top's prefetch FIFO
does (results/dram_latency_sweep.json). Nothing here has run on a board: MODELLED.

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
ROUTE_ID_BITS = 13  # route_w=13: an 8,192-entry codebook address
ECP5_85F = {"lut4": 83640, "ebr": 208}
USABLE_LUT = 0.85
SCENARIOS = {
    # name: (tiles or None for "as many as fit an ECP5-85F", GB/s)
    "ECP5-85F dev board, max tiles that fit": (None, 1.1),
    # the PCIe board the card is aimed at (docs/CARD_INTERFACE.md section 6): the card as
    # placed and routed on its XC7A200T with open tools, its tiles and clock; DDR3-800 x16
    # is 1.6 GB/s peak, 80% of it assumed for the card's sequential reads
    "SQRL Acorn CLE-215+ (XC7A200T), the card as placed with open tools": ("acorn", 1.3),
    "Mid-range PCIe FPGA card, 64 tiles": (64, 9.0),
    "Large PCIe FPGA card, 256 tiles": (256, 17.9),
}
CONFIGS = {
    "96 rails, 4 lanes (old default)": {
        "artifact": ["compiled_r96", "compiled"],
        "rails": 96,
        "pnr": "fpga_railnet_card4_bf16w_fp16_r96_l4_pnr.json",
        "cycles": "rails=96, overlap=False",
    },
    "256 rails, 3 lanes (default)": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        "pnr": "fpga_railnet_card4_bf16w_fp16_r256_l3_pnr.json",
        "cycles": "rails=256, overlap=False",
    },
    "256 rails, 3 lanes, overlapped passes": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        "pnr": "fpga_railnet_card4_bf16w_fp16_overlap_r256_l3_pnr.json",
        "cycles": "rails=256, overlap=True",
    },
    "256 rails, 3 lanes, codebook per pair of tiles": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        "pnr": "fpga_railnet_card4_bf16w_fp16_cbshare_r256_l3_pnr.json",
        "cycles": "rails=256, overlap=False",
    },
    "256 rails, 3 lanes, codebook per pair, overlapped passes": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        "pnr": "fpga_railnet_card4_bf16w_fp16_overlap_cbshare_r256_l3_pnr.json",
        "cycles": "rails=256, overlap=True",
    },
    "256 rails, 3 lanes, codebook per pair, coded route ids": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        "pnr": "fpga_railnet_card4_bf16w_fp16_cbshare_code10_r256_l3_pnr.json",
        "cycles": "rails=256, overlap=False",
        "route_code_short": 10,
        # (its 12-tile build, fpga_railnet_card12_..._code10_r256_l3_pnr.json, is of the
        # decoder that chained through the beat: 37.94 MHz; superseded by the next config)
    },
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        "pnr": "fpga_railnet_card4_bf16w_fp16_cbshare_code10_railshare_r256_l3_pnr.json",
        "cycles": "rails=256, overlap=False",
        "route_code_short": 10,
        "pnr_ecp5_card": [
            "fpga_railnet_card12_bf16w_fp16_cbshare_code10_railshare_r256_l3_pnr.json",
            "fpga_railnet_card12_bf16w_fp16_cbshare_code10_railshare_r256_l3_50mhz_pnr.json",
        ],
    },
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms, "
    "a decoder per 4 tiles": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        # the 4-tile card (one decoder group), swept over seeds
        "pnr": "fpga_railnet_card4_bf16w_fp16_cbshare_code10_railshare_treg_r256_l3_pnr.json",
        "cycles": "rails=256, overlap=False",
        "route_code_short": 10,
        "pnr_ecp5_card": [
            # seed 1 before the first-term accumulator load (critical: the start pulse into
            # every tile's Stage B), seed 2 after it (critical: the programming engine's
            # broadcast); the same results in the same cycles, so the faster build counts
            "fpga_railnet_card12_bf16w_fp16_cbshare_code10_cg3_railshare_treg_r256_l3_s1_router2_50mhz_pnr.json",
            "fpga_railnet_card12_bf16w_fp16_cbshare_code10_cg3_railshare_treg_r256_l3_s2_router2_50mhz_pnr.json",
            # seed 1 with the programming engine's broadcast registered: 59.69 MHz, the
            # accumulator's read-modify-write critical (its host clock missed 100 MHz by
            # 0.03, a path registered since)
            "fpga_railnet_card12_bf16w_fp16_cbshare_code10_cg3_railshare_treg_progreg_r256_l3_s1_router2_50mhz_pnr.json",
        ],
        # its ECP5-85F row is the placed 12-tile card or nothing (the 4-tile card's
        # extrapolation is what the 12-tile card did not confirm)
        "needs_placed_ecp5_card": True,
        # one cycle more per group than the fit (the registered terms; measured)
        "extra_cycles_per_group": 1,
        "pnr_artix7_card": "artix7_card_pnr_t12_cg3.json",
    },
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms, "
    "a decoder per 4 tiles, overlapped passes": {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        # not placed at 4 tiles on ECP5 (and 12 overlapped tiles do not fit its block RAM):
        # only the card placed on the Acorn's XC7A200T gets a row
        "pnr": None,
        "cycles": "rails=256, overlap=True",
        "route_code_short": 10,
        "needs_placed_ecp5_card": True,
        # one cycle more per group with registered terms, overlapped or not (measured on
        # the Verilator card: in + 9 per group, in + 8 without)
        "extra_cycles_per_group": 1,
        "pnr_artix7_card": "artix7_card_pnr_t12_cg3_overlap.json",
    },
}
# Batched passes (batch=B: B tokens per weight pass, hardware/rtl/resident.py): a prompt's
# tokens (prefill) or B independent sequences share every weight word the card reads. Not
# one sequence's decode, whose tokens come one at a time. Their cycles come from
# results/card_batched_cycles.json; each gets a row only where its batched card was placed.
# 14 tiles on the ECP5-85F (194 / 208 EBR): a decoder per 2 tiles, registered terms and
# registered accumulator writes (one cycle more per group each)
CONFIGS[
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms "
    "and accumulator writes, a decoder per 2 tiles"
] = {
    "artifact": ["compiled", "compiled_r256"],
    "rails": 256,
    "pnr": None,
    "cycles": "rails=256, overlap=False",
    "route_code_short": 10,
    "needs_placed_ecp5_card": True,
    "pnr_ecp5_card": [
        "fpga_railnet_card14_bf16w_fp16_cbshare_code10_cg7_railshare_treg_rmwreg_r256_l3_s1_"
        "router2_50mhz_pnr.json",
    ],
    "extra_cycles_per_group": 2,
}
# the card with the abort engine (CLM-66): 12 tiles, a decoder per 4, placed on the ECP5-85F
# and on the Acorn's XC7A200T
CONFIGS[
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms "
    "and accumulator writes, a decoder per 4 tiles, abort engine"
] = {
    "artifact": ["compiled", "compiled_r256"],
    "rails": 256,
    "pnr": None,
    "cycles": "rails=256, overlap=False",
    "route_code_short": 10,
    "needs_placed_ecp5_card": True,
    "pnr_ecp5_card": [
        "fpga_railnet_card12_bf16w_fp16_cbshare_code10_cg3_railshare_treg_rmwreg_abort_r256_l3_"
        "s1_router2_50mhz_pnr.json",
    ],
    "extra_cycles_per_group": 2,
    "pnr_artix7_card": "artix7_card_pnr_t12_cg3_rmwreg_abort_startreg.json",
}
# 14 tiles with the abort engine on the ECP5-85F (a decoder per 2 tiles): routed timing-clean
# with the registered abort end condition and the per-tile activation copies (2026-10-06)
CONFIGS[
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms "
    "and accumulator writes, a decoder per 2 tiles, abort engine"
] = {
    "artifact": ["compiled", "compiled_r256"],
    "rails": 256,
    "pnr": None,
    "cycles": "rails=256, overlap=False",
    "route_code_short": 10,
    "needs_placed_ecp5_card": True,
    "pnr_ecp5_card": [
        "fpga_railnet_card14_bf16w_fp16_cbshare_code10_cg7_railshare_treg_rmwreg_abort_r256_l3_"
        "s1_router2_50mhz_pnr.json",
    ],
    "extra_cycles_per_group": 2,
    "only_scenarios": ["ECP5-85F dev board, max tiles that fit"],
}
# the same 12-tile card reading each weight word once for four tokens (batch=4): four users
# (railnet serve) or a prompt's tokens share every pass -- on the Acorn, whose DDR3 bounds one
# token per pass
CONFIGS[
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms "
    "and accumulator writes, a decoder per 4 tiles, abort engine, 4 tokens per pass"
] = {
    "artifact": ["compiled", "compiled_r256"],
    "rails": 256,
    "pnr": None,
    "cycles": "rails=256, overlap=False",
    "batch": 4,
    "route_code_short": 10,
    "extra_cycles_per_group": 2,
    "pnr_artix7_card": "artix7_card_pnr_t12_cg3_rmwreg_abort_startreg_b4.json",
    "only_scenarios": ["SQRL Acorn CLE-215+ (XC7A200T), the card as placed with open tools"],
}
# that card did not route with open tools (results/artix7_card_pnr_t12_b4_attempts.json), nor
# did eight tiles (stalled as twelve did); four tiles, four tokens a pass, routed on the Acorn
CONFIGS[
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms "
    "and accumulator writes, a decoder per 4 tiles, abort engine, 4 tokens per pass, 4 tiles"
] = {
    "artifact": ["compiled", "compiled_r256"],
    "rails": 256,
    "pnr": None,
    "cycles": "rails=256, overlap=False",
    "batch": 4,
    "route_code_short": 10,
    "extra_cycles_per_group": 2,
    "pnr_artix7_card": "artix7_card_pnr_t4_rmwreg_abort_startreg_b4.json",
    "only_scenarios": ["SQRL Acorn CLE-215+ (XC7A200T), the card as placed with open tools"],
}
# the same card with 24 tiles (six decoder groups) on the Acorn: its XC7A200T has the logic and
# block RAM for twice the ECP5-85F's tiles; at 24 the board's DDR3 sets the pace
CONFIGS[
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms "
    "and accumulator writes, a decoder per 4 tiles, abort engine, 24 tiles on the Acorn"
] = {
    "artifact": ["compiled", "compiled_r256"],
    "rails": 256,
    "pnr": None,
    "cycles": "rails=256, overlap=False",
    "route_code_short": 10,
    "extra_cycles_per_group": 2,
    "pnr_artix7_card": "artix7_card_pnr_t24_cg6_rmwreg_abort.json",
    "only_scenarios": ["SQRL Acorn CLE-215+ (XC7A200T), the card as placed with open tools"],
}
_BASE_NAME = (
    "256 rails, 3 lanes, codebook per pair, coded route ids, shared rails, registered terms, "
    "a decoder per 4 tiles"
)
# two tokens per pass without overlap: the ECP5-85F card, if its block RAM holds the wider
# accumulators (12 overlapped tiles do not fit it)
CONFIGS[f"{_BASE_NAME}, 2 tokens per pass"] = {
    "artifact": ["compiled", "compiled_r256"],
    "rails": 256,
    "pnr": None,
    "cycles": "rails=256, overlap=False",
    "batch": 2,
    "route_code_short": 10,
    "needs_placed_ecp5_card": True,
    "pnr_ecp5_card": [
        "fpga_railnet_card12_bf16w_fp16_cbshare_code10_cg3_railshare_treg_b2_r256_l3_s1_"
        "router2_50mhz_pnr.json",
    ],
    "extra_cycles_per_group": 1,
}
# overlapped, two or four tokens per pass: the Acorn's XC7A200T
for _b in (2, 4):
    CONFIGS[f"{_BASE_NAME}, overlapped passes, {_b} tokens per pass"] = {
        "artifact": ["compiled", "compiled_r256"],
        "rails": 256,
        "pnr": None,
        "cycles": "rails=256, overlap=True",
        "batch": _b,
        "route_code_short": 10,
        "needs_placed_ecp5_card": True,
        "extra_cycles_per_group": 1,
        "pnr_artix7_card": f"artix7_card_pnr_t12_cg3_overlap_b{_b}.json",
    }


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def linears(candidates, rails):
    """(out, in, rails, routes) of every linear, from the first artifact compiled at ``rails``."""
    for name in candidates:
        root = ROOT / name
        if not (root / "manifest.json").exists():
            continue
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["tensors"]
        if min(e["rails"] for e in manifest.values()) != rails:
            continue
        rows = []
        for e in manifest.values():
            art = json.loads((root / e["artifact"]).read_text(encoding="utf-8"))
            rows.append((e["shape"][0], e["shape"][1], int(art["rail_count"]), len(art["routes"])))
        return name, rows
    raise SystemExit(f"no compiled artifact at {rails} rails among {candidates}")


def seed_spread(pnr_name: str) -> dict | None:
    """min / median / max core clock over placement seeds (pnr_harness.py --seeds), if the
    card was swept; the model then uses the median."""
    path = ROOT / "results" / pnr_name.replace("_pnr.json", "_seeds_pnr.json")
    if not path.exists():
        return None
    sweep = json.loads(path.read_text(encoding="utf-8"))
    if not sweep.get("all_met_timing"):
        raise SystemExit(f"{path.name}: a seed missed the core clock")
    return dict(sweep["core_mhz"], seeds=sweep["seeds"], resources=sweep["runs"][0]["resources"])


def ecp5_card(cfg) -> dict | None:
    """The whole ECP5-85F card of this configuration as placed and routed, if it was: its
    tiles, resources and achieved post-route clock -- the same measure the 4-tile rows use,
    whether or not the build met the target it was placed for (the target only steers the
    placer; a board's PLL is set at or below the achieved clock). Of several builds, the one
    with the highest achieved clock."""
    names = cfg.get("pnr_ecp5_card") or []
    names = [names] if isinstance(names, str) else names
    best = None
    for name in names:
        if not (ROOT / "results" / name).exists():
            continue
        pnr = load(name)
        if not pnr.get("routed_success"):
            continue
        core = (pnr.get("clocks") or {}).get("$glbnet$core_clk") or {}
        mhz = core.get("post_route_mhz")
        for err in pnr.get("pnr_errors") or []:  # a missed target: the clock it did reach
            if mhz is None and "core_clk" in err and "MHz" in err:
                mhz = float(err.split("':")[1].split("MHz")[0])
        if mhz is None:
            continue
        res = pnr["resources"]
        card = {
            "pnr": name,
            "tiles": pnr["harness"]["num_tiles"],
            "target_MHz": pnr["target_freq_mhz"],
            "met_target": pnr.get("status") == "PNR_COMPLETED" and bool(pnr.get("timing_met")),
            "core_clock_MHz_post_route": float(mhz),
            "lut4": res["lut4"],
            "lut4_of_83640": round(res["lut4"] / ECP5_85F["lut4"], 3),
            "ebr": res["ebr_bram18k"],
            "ebr_of_208": round(res["ebr_bram18k"] / ECP5_85F["ebr"], 3),
        }
        if best is None or card["core_clock_MHz_post_route"] > best["core_clock_MHz_post_route"]:
            best = card
    return best


def artix7_card(cfg) -> dict | None:
    """The configuration's card placed and routed on the Acorn's XC7A200T with open tools
    (research/artix7_card_pnr.py), if it was: its tiles and routed core clock."""
    name = cfg.get("pnr_artix7_card")
    if not name or not (ROOT / "results" / name).exists():
        return None
    pnr = load(name)
    if not pnr.get("routed"):
        return None
    return {
        "pnr": name,
        "tiles": pnr["card"]["num_tiles"],
        "core_clock_MHz_post_route": pnr["clocks"]["core_clk"]["post_route_mhz"],
        "placer_beta": pnr.get("placer_beta"),
        "timing": "nextpnr-xilinx on the Project X-Ray database (not Vivado)",
    }


def batched_fit(batch: int, overlap: bool) -> dict:
    """A batched card's cycles per output group (research/card_batched_cycles.py)."""
    return load("card_batched_cycles.json")["fits"][f"batch={batch}, overlap={overlap}"]


def group_cycles(bfit: dict, in_f: int) -> float:
    """One output group of B tokens: with overlap its inputs and the previous group's
    Stage B run together and the longer sets the pace; without, the output side is part of
    the per-group cost at every input count (its small-input fit is below any layer's)."""
    return max(in_f + bfit["input_extra"], bfit["stage_b_bound_cycles_per_group"])


def layer_cycles(bfit: dict, in_f: int) -> float:
    """A batched layer's fixed cost: the first group takes the host's B x in_f activation
    words at one per cycle, so it grows with the input count."""
    return bfit["per_layer_at_small_in"] + bfit["per_layer_per_input"] * (in_f - bfit["small_in"])


def validate_on_a_real_layer() -> list:
    """The model's cycles for Gemma3 1B layer 0 on the 12-tile card against the card RTL's
    (results/card_batched_passes.json: every linear on an 8-token prompt's real inputs,
    Verilator), for every tokens-per-pass and overlap setting measured there: the batched
    fits' group and layer terms plus the codebook engine's entries, per weight pass."""
    path = ROOT / "results" / "card_batched_passes.json"
    if not path.exists():
        return []
    measured = load("card_batched_passes.json")
    manifest = json.loads((ROOT / "compiled" / "manifest.json").read_text(encoding="utf-8"))
    layer = []
    for name, e in manifest["tensors"].items():
        if f".layers.{measured['layer']}." in name:
            art = json.loads((ROOT / "compiled" / e["artifact"]).read_text(encoding="utf-8"))
            layer.append((e["shape"][0], e["shape"][1], int(art["rail_count"]), len(art["routes"])))
    tiles = measured["card"]["num_tiles"]
    rows = []
    for run in measured["runs"]:
        bfit = batched_fit(run["batch"], run["overlap"])
        passes = run["weight_passes_per_linear"]
        model = sum(
            passes
            * (
                math.ceil(o / tiles) * (group_cycles(bfit, i) + 1)  # + 1: registered terms
                + layer_cycles(bfit, i)
                + (r + c + 2)
            )
            for o, i, r, c in layer
        )
        rows.append(
            {
                "batch": run["batch"],
                "overlap": run["overlap"],
                "measured_layer_cycles": run["layer_cycles"],
                "modelled_layer_cycles": round(model),
                "measured_over_modelled": round(run["layer_cycles"] / model, 4),
            }
        )
    return rows


def host_ms_per_token(context: int = 256) -> float | None:
    """The host's work per token outside the linears (embedding, norms, attention, GELU,
    the LM head), measured on this repository's CPU (results/host_step_cost.json)."""
    path = ROOT / "results" / "host_step_cost.json"
    if not path.exists():
        return None
    rows = load("host_step_cost.json")["per_context"]
    row = min(rows, key=lambda r: abs(r["context"] - context))
    # greedy decoding's token from the LM head's int8 copy (CLM-67), measured in the same
    # steps (host_ms_per_token; the full LM head's is host_ms_per_token_full_lm_head)
    return float(row["host_ms_per_token"])


def route_bits(cfg) -> float:
    """Bits of weight stream per weight: route_w uncoded, measured for the coded stream."""
    short = cfg.get("route_code_short")
    if not short:
        return float(ROUTE_ID_BITS)
    ent = load("route_id_entropy.json")["summary"]
    if ent.get("card_code_short_bits") != short or ent.get("streamed_today_bits") != ROUTE_ID_BITS:
        raise SystemExit(f"route_id_entropy.json was not measured at short={short}")
    return float(ent["card_code_bits"])


HOST_MS = None


def main() -> int:
    global HOST_MS
    HOST_MS = host_ms_per_token()
    cycles = load("card_layer_cycles.json")["fits"]
    int8 = load("card_throughput_model.json")["scenarios"]
    report_configs = {}
    for cname, cfg in CONFIGS.items():
        art_name, layers = linears(cfg["artifact"], cfg["rails"])
        weights = sum(o * i for o, i, _r, _c in layers)
        fit = cycles[cfg["cycles"]]
        bits = route_bits(cfg)
        spread = seed_spread(cfg["pnr"]) if cfg["pnr"] else None
        if cfg["pnr"] is None:  # only its placed cards give rows
            pnr, fmax, res = {"harness": {}}, None, None
        elif (ROOT / "results" / cfg["pnr"]).exists():
            pnr = load(cfg["pnr"])
            if pnr.get("status") != "PNR_COMPLETED" or not pnr.get("timing_met"):
                raise SystemExit(f"{cfg['pnr']}: did not place, route and meet timing")
            fmax = float(pnr["clocks"]["$glbnet$core_clk"]["post_route_mhz"])
            res = pnr["resources"]
        elif spread is not None:  # a card only swept over seeds
            pnr = {"harness": {"codebook_share": 2}}
            fmax, res = float(spread["median"]), spread["resources"]
        else:
            raise SystemExit(f"{cfg['pnr']}: no place and route result")
        if spread is not None:
            fmax = float(spread["median"])  # the median placement, not one seed's
            res = spread["resources"]  # the swept build's (the same for every seed)
        per_tile = fit_ecp5 = bound_by = None
        if res is not None:
            per_tile = {"lut4": res["lut4"] / 4, "ebr": res["ebr_bram18k"] / 4}
            fit_ecp5 = int(
                min(
                    ECP5_85F["lut4"] * USABLE_LUT / per_tile["lut4"],
                    ECP5_85F["ebr"] / per_tile["ebr"],
                )
            )
            if pnr.get("harness", {}).get("codebook_share") == 2:
                fit_ecp5 -= fit_ecp5 % 2  # tiles come in pairs
            bound_by = (
                "block RAM"
                if ECP5_85F["ebr"] / per_tile["ebr"]
                < ECP5_85F["lut4"] * USABLE_LUT / per_tile["lut4"]
                else "LUTs"
            )
        placed = ecp5_card(cfg)
        rows = {}
        for sname, (tiles, bw) in SCENARIOS.items():
            if cfg.get("only_scenarios") and sname not in cfg["only_scenarios"]:
                continue
            n = tiles or fit_ecp5
            f_hz = fmax * 1e6 if fmax else None
            if f_hz is None and tiles not in (None, "acorn"):
                rows[sname] = {"pending": "no 4-tile card of this configuration placed"}
                print(cname, "|", sname, "pending", flush=True)
                continue
            if tiles == "acorn":
                a7 = artix7_card(cfg)
                if a7 is None:
                    continue  # this configuration was not placed on the Artix-7
                n, f_hz = a7["tiles"], a7["core_clock_MHz_post_route"] * 1e6
            if tiles is None and placed is None and cfg.get("needs_placed_ecp5_card"):
                rows[sname] = {"pending": "the ECP5-85F card is not placed and routed yet"}
                print(cname, "|", sname, "pending", flush=True)
                continue
            if tiles is None and placed is not None:
                # the ECP5-85F card itself was placed and routed: its tiles and its clock
                n, f_hz = placed["tiles"], placed["core_clock_MHz_post_route"] * 1e6
            extra = cfg.get("extra_cycles_per_group", 0)
            batch = cfg.get("batch", 1)
            if batch == 1:
                per_group = fit["per_group_beyond_inputs"] + extra
                cyc = sum(
                    math.ceil(o / n) * (i + per_group) + fit["per_layer"] for o, i, _r, _c in layers
                )
            else:
                # a group of B tokens: its inputs once, the rails once per token; with
                # overlap the longer of the two sides (results/card_batched_cycles.json)
                bfit = batched_fit(batch, "overlap=True" in cfg["cycles"])
                cyc = sum(
                    math.ceil(o / n) * (group_cycles(bfit, i) + extra) + layer_cycles(bfit, i)
                    for o, i, _r, _c in layers
                )
            # per token: a pass -- its weight stream, codebook loads, register writes --
            # serves B tokens
            compute_s = cyc / f_hz / batch
            memory_s = weights * bits / 8 / (bw * 1e9) / batch
            engine_s = sum(r + c + 2 for _o, _i, r, c in layers) / f_hz / batch
            host_s = len(layers) * WRITES_PER_LINEAR * MMIO_WRITE_US * 1e-6 / batch
            as_built = max(compute_s + engine_s, memory_s) + host_s
            # one sequence: the host's own work per token comes between the card's passes
            host_work_s = (HOST_MS or 0.0) / 1e3
            int8_row = next(
                (
                    v
                    for k, v in int8.items()
                    if v["tiles"] == n or (tiles is None and "max tiles" in k)
                ),
                None,
            )
            rows[sname] = {
                "tiles": n,
                "tokens_per_pass": batch,
                "weight_memory_GBps": bw,
                "compute_ms": round(compute_s * 1e3, 1),
                "weight_memory_ms": round(memory_s * 1e3, 1),
                "codebook_engine_ms": round(engine_s * 1e3, 2),
                "host_writes_ms": round(host_s * 1e3, 3),
                "rtl_as_built_tok_s": round(1 / as_built, 3),
                "host_work_ms_per_token": HOST_MS,
                "tok_s_with_host_work": round(1 / (as_built + host_work_s), 3)
                if HOST_MS is not None
                else None,
                "bound": max(
                    ("compute", compute_s + engine_s),
                    ("weight memory", memory_s),
                    key=lambda kv: kv[1],
                )[0],
                "int8_card_rtl_as_built_tok_s": None
                if int8_row is None
                else int8_row["per_token"]["rtl as built: overlapped streaming"]["tokens_per_s"],
            }
            print(cname, "|", sname, json.dumps(rows[sname]), flush=True)
        report_configs[cname] = {
            "artifact": art_name,
            "layer_cycles_fit": fit,
            "weight_stream_bits_per_weight": bits,
            "pnr": cfg["pnr"],
            "core_clock_MHz_post_route": fmax,
            "core_clock_MHz_over_seeds": spread,
            "card4_resources": res,
            "per_tile_estimate": per_tile,
            "tiles_that_fit_ecp5_85f": fit_ecp5,
            "ecp5_85f_bound_by": bound_by,
            "ecp5_85f_card_placed_and_routed": placed,
            "artix7_card_placed_and_routed": artix7_card(cfg),
            "scenarios": rows,
        }

    report = {
        "description": __doc__.split("\n\n")[0],
        "evidence_tier": "MODELLED (measured RTL layer cycles, nextpnr clock and resources of each "
        "card configuration, real layer shapes, rails and route counts; assumed tile counts, "
        "memory bandwidth, MMIO cost)",
        "computed": time.strftime("%Y-%m-%d"),
        "model": "Gemma3 1B, exact BF16 weights, 32-bit activations; 182 linears, 697,761,792 "
        "weights per token; LM head and attention math not included",
        "assumptions": {
            "mmio_write_us": MMIO_WRITE_US,
            "route_id_bits_per_weight_uncoded": ROUTE_ID_BITS,
            "usable_lut_fraction": USABLE_LUT,
            "clock_for_larger_grids": "the 4-tile card's post-route core clock",
            "per_tile_resources": "the whole 4-tile card's / 4",
            "larger_fpgas": "enough block RAM for 64 / 256 tiles' whole-layer codebooks (assumed)",
            "host_work": "tok_s_with_host_work adds the host's measured work per token outside "
            "the linears (results/host_step_cost.json at 256 tokens of context: embedding, "
            "norms, attention, GELU, LM head on this repository's CPU), sequential with the "
            "card's passes as in one sequence's decode; rtl_as_built_tok_s counts the "
            "linears only",
        },
        "configurations": report_configs,
        # the cycle model against the 12-tile card RTL on a real layer (measured / modelled)
        "validation_12_tiles_real_layer": validate_on_a_real_layer(),
    }
    out = ROOT / "results" / "card_throughput_model_bf16w.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
