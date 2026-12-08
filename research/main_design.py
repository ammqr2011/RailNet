"""The main card: a few thousand exact tiles, and what bounds a token on them.

The cards built so far have 4 to 14 tiles (FPGA) and are modelled at about one Gemma3 1B
token per second (results/card_throughput_model_bf16w.json). A main card would have
thousands. This takes the card's measured cycles per pass, the model's measured shapes,
route counts and route-term distribution, the host's measured per-token work and the
sky130 tile's measured area and power, and asks what one token costs on 12 ... 8,192 tiles,
and which part bounds it -- for the card as built and after each change that removes a
bound, applied in this order (each step keeps the ones before):

1. **as built**: the RTL's measured pass cycles; the programming engine loads each
   linear's rails and codebook, one entry a cycle, between linears;
2. **codebooks loaded under the previous linear**: a second codebook bank, filled ``w``
   entries a cycle while the current linear runs;
3. **linears that share an input in one dispatch** (q, k, v; gate, up): each on its own
   tiles, with its own codebook;
4. **long rows split across tiles** (K-split, built: ``RailNetTop(k_split)``, SIMULATED on a
   four-tile card): a row of more than ``pass_max`` inputs is summed in parts by several
   tiles, a beat carrying a part's activation word to each; the parts' exact Stage B
   integers are added into part 0's before the row's one rounding -- the same sum, so the
   same bits, and one registered addition a pass (not the rails' accumulators moved);
5. **the LM head on the card**: 262,144 x 1,152 weights with 6,094 distinct values (one
   codebook), measured; the host's 15.8 ms LM head goes;
6. **the layer's host work on the card** (norms, rotary, attention, GELU, residual): one
   dispatch a token instead of four a layer -- an assumption about RTL not written yet,
   counted only as removing the host's measured per-layer work and round trips.

And the tile itself: its lane count (3 today; 2 lanes take a 3-term weight in two cycles --
1.10 % of Gemma3 1B's weights, measured) and its Stage B rate (rails a cycle), which bounds
tokens per pass, against its measured sky130 area.

Inputs, measured: every linear's shape, rails and distinct routes (compiled/), each row's
3-term weights, the LM head's distinct values (model_data/), the card's cycles per output
group and per linear at 1, 2 and 4 tokens a pass (results/card_batched_cycles.json, RTL
simulation), the coded weight stream's bits per weight and the route ids' entropy
(results/route_id_entropy.json), the host's per-token work (results/host_step_cost.json),
the sky130 SRAM tile's and Stage B's area, power and clock (results/sky130_*.json).
Assumed (``ASSUMED`` below): clocks beyond the measured ones, memory bandwidths (the
parts' published peaks, 80 % usable), the register-write cost of a dispatch, SRAM density
at other nodes. Nothing here has been built at this size: MODELLED.

    python research/main_design.py   -> results/main_design.json
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAILS = 256
ACC_W = 48  # hardware/rtl/bf16w_tile.py: ACC_W
TERM_W = 10  # term_width(256): rail 8 | negative | active
CODEBOOK_DEPTH = 8192
TILES = (12, 256, 1024, 2048, 4096, 8192)
BATCHES = (1, 2, 4, 8, 16, 32, 64)
STAGE_B_RATES = (1, 2, 4, 8)

ASSUMED = {
    "asic_clock_GHz": 1.0,  # a modern node; sky130 is measured (50 MHz, the tile's period)
    "usable_memory_bandwidth": 0.8,
    # published peaks, GB/s
    "memories_GBps": {
        "DDR4-3200 x64": 25.6,
        "LPDDR5X-8533 x128": 136.5,
        "GDDR6 256-bit 16 Gb/s": 512.0,
        "HBM3 one stack (6.4 Gb/s)": 819.2,
        "HBM3 four stacks": 3276.8,
    },
    "dispatch_us": 3.0,  # six register writes of 0.5 us (card_throughput_model_bf16w.py)
    "hbm3_stack_GB": 24.0,  # a 12-high HBM3 stack (published: 16 or 24 GB)
    # step 6: the layer's own math on the card, float64 multiply-adds a cycle (attention's
    # q.k and p.v over the context, norms, rotary, GELU); a unit not designed yet
    "layer_unit_flops_per_cycle": 256,
    "pass_max_inputs": 1152,  # K-split: rows longer than this are split
    "merge_words_per_cycle": 1,  # the K-split chain moves one 48-bit word a cycle
    # SRAM macro density at a node (bitcell area / macro efficiency 0.6), Mbit per mm^2;
    # sky130 is OpenRAM's 1 KB macro as measured in the tile
    "sram_Mbit_per_mm2": {"N28 (0.127 um^2 cell)": 4.7, "N7 (0.027 um^2)": 22.2,
                          "N5 (0.021 um^2)": 28.6},
}  # fmt: skip


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


# ---- measured inputs -------------------------------------------------------------------


def model_linears(artifact: Path) -> list[dict]:
    """Every linear: layer, role, shape, rails, routes, and its rows' 3-term weights."""
    from railnet.artifacts.route_packing import load_route_ids

    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))["tensors"]
    rows = []
    for name, e in manifest.items():
        if e.get("role") not in ROLE_ORDER:  # a compiled LM head (railnet compile --lm-head)
            continue
        art = json.loads((artifact / e["artifact"]).read_text(encoding="utf-8"))
        terms = np.zeros(len(art["routes"]) + 1, dtype=np.int8)
        for k, v in art["routes"].items():
            terms[int(k)] = len(v)
        out_f, in_f = e["shape"]
        ids = np.asarray(load_route_ids(artifact, e)).reshape(out_f, in_f)
        n_terms = terms[ids]
        three = (n_terms == 3).sum(axis=1)
        rows.append(
            {
                "name": name,
                "layer": e["layer"],
                "role": e["role"],
                "out": out_f,
                "in": in_f,
                "rails": int(art["rail_count"]),
                "routes": len(art["routes"]),
                "weights_by_terms": np.bincount(n_terms.ravel(), minlength=4)[1:4].tolist(),
                "three_term_per_row_max": int(three.max()),
                "three_term_per_row_mean": round(float(three.mean()), 3),
            }
        )
    rows.sort(key=lambda r: (r["layer"], ROLE_ORDER.index(r["role"])))
    return rows


ROLE_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# linears that read the same input: one dispatch when fused (step 3)
DISPATCHES = [("q_proj", "k_proj", "v_proj"), ("o_proj",), ("gate_proj", "up_proj"), ("down_proj",)]


def lm_head_values(model: Path) -> dict:
    """The tied LM head's shape and distinct BF16 values (its codebook's size)."""
    with open(model, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    key = next(k for k in header if k.endswith("embed_tokens.weight"))
    start, end = header[key]["data_offsets"]
    rows, cols = header[key]["shape"]
    data = np.memmap(model, dtype=np.uint16, mode="r", offset=8 + n + start, shape=(rows * cols,))
    return {"tensor": key, "out": rows, "in": cols, "distinct_values": int(len(np.unique(data)))}


def sky130_tile() -> dict:
    """The sky130 SRAM tile, its Stage B and its macros, as placed and routed."""
    tile = load("sky130_exact_tile_sram.json")["metrics"]
    stage_b = load("sky130_stage_b_exact.json")["metrics"]
    lef = ROOT / "hardware/asic/ol2/exact_tile_sram/macros/sky130_sram_1kbyte_1rw1r_32x256_8.lef"
    if lef.exists():
        import re

        w, h = map(float, re.search(r"SIZE ([\d.]+) BY ([\d.]+)", lef.read_text()).groups())
        macro_mm2 = w * h / 1e6
    else:  # the macro's LEF is fetched by scripts/setup_sky130_tools.sh, not committed
        macro_mm2 = 479.78 * 397.5 / 1e6
    macros = 6
    instance = tile["design__instance__area"] / 1e6
    return {
        "die_mm2": tile["design__die__area"] / 1e6,
        "instance_mm2": round(instance, 4),
        "macros": macros,
        "macro_bits": 256 * 32,
        "macro_mm2": round(macro_mm2, 4),
        "macros_mm2": round(macros * macro_mm2, 4),
        "logic_mm2": round(instance - macros * macro_mm2, 4),
        "stage_b_mm2": round(stage_b["design__instance__area"] / 1e6, 4),
        "power_mW_typical": round(tile["power__total"] * 1e3, 2),
        "clock_MHz": 1e3 / 20,  # CLOCK_PERIOD 20 ns, met at all nine corners
    }


# ---- the cycle model -------------------------------------------------------------------


# Stage B R rails a cycle (built: stage_b_rate) costs this many cycles more a walk: the R
# terms' registered sum (results/card_batched_cycles_rate4.json: 84 cycles a group of 64
# inputs at R = 4, one token; 256 / 4 + 12 + 5 + 3)
STAGE_B_RATE_EXTRA = 3


def stage_b_cycles(batch: int, rate: int = 1) -> float:
    """An output group's Stage B: every rail of every token, ``rate`` rails a cycle.
    Measured at rate 1: 273, 534, 1,056 cycles for 1, 2, 4 tokens (256 x B + 12 + 5 x B
    gives 273, 534, 1,056); at rate 4 (results/card_batched_cycles_rate4.json) 64 B + 12 +
    5 B + 3."""
    extra = STAGE_B_RATE_EXTRA if rate > 1 else 0
    return math.ceil(RAILS * batch / rate) + 12 + 5 * batch + extra


def dispatch_fixed_cycles(batch: int, in_f: int, act_words: int = 1, rate: int = 1) -> float:
    """A dispatch's fixed cycles: the measured per-linear term (start, first group's
    activations, last Stage B), fitted to the three measured batches at rate 1: 395 + 63.3
    (B - 1) + (0.101 + 1.13 (B - 1) / act_words) (in - 64). With overlap a layer of G groups
    takes C + in + (G - 1) max(in + 8, sb) + sb, so its per-layer term is C + min(in,
    sb - 8): the last walk shows where the inputs hide the others. Stage B ``rate`` rails a
    cycle shortens sb, and the per-layer term by min(in, sb_1 - 8) - min(in, sb_R - 8)
    (checked against results/card_batched_cycles_rate4.json)."""
    fixed = 395 + 63.3 * (batch - 1) + (0.101 + 1.13 * (batch - 1) / act_words) * (in_f - 64)
    if rate > 1:  # the shorter last walk; and the R terms' summing stage, a cycle on its tail
        fixed -= min(in_f, stage_b_cycles(batch) - 8) - min(in_f, stage_b_cycles(batch, rate) - 8)
        fixed += 1
    return fixed


def check_fits() -> list:
    """The fitted terms against the measured ones (results/card_batched_cycles.json, and at
    Stage B 4 rails a cycle results/card_batched_cycles_rate4.json)."""
    rows = []
    for rate, name in ((1, "card_batched_cycles.json"), (4, "card_batched_cycles_rate4.json")):
        if not (ROOT / "results" / name).exists():
            continue
        fits = load(name)["fits"]
        for b in (1, 2, 4):
            f = fits.get(f"batch={b}, overlap=True")
            if f is None:
                continue
            for in_f in (64, 2048):
                measured = f["per_layer_at_small_in"] + f["per_layer_per_input"] * (in_f - 64)
                rows.append(
                    {
                        "stage_b_rate": rate,
                        "batch": b,
                        "in": in_f,
                        "stage_b_measured": f["stage_b_bound_cycles_per_group"],
                        "stage_b_model": stage_b_cycles(b, rate),
                        "fixed_measured": round(measured, 1),
                        "fixed_model": round(dispatch_fixed_cycles(b, in_f, rate=rate), 1),
                    }
                )
    return rows


BASE = {
    "engine": "serial",  # the codebook loads between linears
    "engine_w": 1,  # entries a cycle (prog_entries)
    "fused": False,
    "pass_max": None,  # K-split: rows longer than this many inputs are split
    "merge_words": 1,  # K-split chain: 48-bit words a cycle
    "lm_head_on_card": False,
    "layer_on_card": False,
    "lanes": 3,
    "stage_b_rate": 1,  # rails a cycle
    "act_words": 1,  # activation words a cycle into the tiles
    "layer_unit_as_built": False,  # the layer math at the sequencer's measured cycles
    # a local layer's attention walks (and its KV reads cover) only its window
    # (AttnHead(trim), SIMULATED: results/attn_long_context_trim.json); False: the whole
    # cache with the keys before the window masked, as the unit did before
    "attention_trim": True,
    # results out of the tile array a cycle, every token's (the RTL's gather and top-k unit:
    # one); at thousands of tiles a pass's thousands of results outlast the pass
    "result_words": 1,
    # layer units side by side (LayerSeqArray, built: SIMULATED bit-exact on a batched layer
    # card), a batch's sequences shared among them: its layer math ceil(B / units) sequences
    # long, not B
    "layer_units": 1,
}
STEPS = [
    ("1 as built", {}),
    ("2 + codebooks written 8 entries a cycle (built: prog_entries)", {"engine_w": 8}),
    (
        "3 + codebooks loaded under the previous linear (built: prog_overlap)",
        {"engine": "overlapped"},
    ),
    ("4 + linears sharing an input in one dispatch", {"fused": True}),
    ("5 + rows longer than 1,152 inputs split across tiles (built: k_split)", {"pass_max": 1152}),
    ("6 + LM head on the card", {"lm_head_on_card": True}),
    ("7 + the layer's own math on the card", {"layer_on_card": True}),
    (
        "8 + results out of the tile array 8 words a cycle (built: result_words)",
        {"result_words": 8},
    ),
    ("9 + Stage B 4 rails a cycle (built: stage_b_rate)", {"stage_b_rate": 4}),
    (
        "10 + short passes: rows split to 288 inputs, 4-word merge",
        {"pass_max": 288, "merge_words": 4},
    ),
]
LAYER_ON_CARD_STEP = 7
MAIN_STEP = 8  # the main design: every step up to the wide results
STAGE_B_STEP = 9  # and Stage B 4 rails a cycle (built; up to 4x Stage B's area a tile)


def options(step: int, **extra) -> dict:
    """The card's options at a step (1-10): every step's changes up to it, then ``extra``."""
    opts = dict(BASE)
    for _name, delta in STEPS[:step]:
        opts |= delta
    return opts | extra


def token_cycles(linears: list[dict], lm_head: dict, tiles: int, opts: dict, batch: int = 1):
    """Card cycles for one weight pass (``batch`` tokens), by part."""
    w = opts["engine_w"]
    by_layer: dict[int, dict[str, dict]] = {}
    for lin in linears:
        by_layer.setdefault(lin["layer"], {})[lin["role"]] = lin
    groups_of = DISPATCHES if opts["fused"] else [(r,) for r in ROLE_ORDER]
    dispatches = []
    for layer in sorted(by_layer):
        for roles in groups_of:
            members = [by_layer[layer][r] for r in roles if r in by_layer[layer]]
            if members:
                dispatches.append(members)
    if opts["lm_head_on_card"]:
        head = {
            "out": lm_head["out"],
            "in": lm_head["in"],
            "rails": RAILS,
            "routes": lm_head["distinct_values"],
            # its routes not compiled yet: twice the model's mean 3-term weights a row, and
            # the most bubbles any linear needs at the end of a pass (16-entry FIFO)
            "three_term_per_row_max": math.ceil(0.0110 * lm_head["in"] * 2),
            "two_lane_bubbles": 8,
        }
        dispatches.append([head])
    parts = {"passes": 0.0, "fixed": 0.0, "codebook_engine": 0.0}
    for members in dispatches:
        in_f = members[0]["in"]
        rows = sum(m["out"] for m in members)
        split = math.ceil(in_f / opts["pass_max"]) if opts["pass_max"] else 1
        pass_in = math.ceil(in_f / split)
        stall = 0
        if opts["lanes"] == 2:
            # the layer's bubbles for a 16-entry FIFO, measured (results/two_lane_tile.json);
            # without them, the slowest row's 3-term weights, one more cycle each
            stall = max(
                m.get("two_lane_bubbles", math.ceil(m["three_term_per_row_max"] / split))
                for m in members
            )
        # K-split as built: the parts' exact sums added into part 0's tile, a registered
        # addition before its rounding (RailNetBf16wTile k_split) -- a cycle a pass
        merge = 1 if split > 1 else 0
        stage_b = stage_b_cycles(batch, opts["stage_b_rate"]) + merge
        # a pass's results leave the tile array result_words a cycle (the RTL's gather: one),
        # every token's; None: not counted (the model before this term)
        rw = opts.get("result_words")
        gather = math.ceil(min(tiles // split, rows) * batch / rw) if rw else 0
        group = max(pass_in + 8 + stall, stage_b, gather) + 1  # + 1: registered route terms
        passes = math.ceil(rows * split / tiles) * group
        fixed = dispatch_fixed_cycles(batch, pass_in, opts["act_words"], opts["stage_b_rate"])
        load = sum(m["rails"] + m["routes"] + 2 for m in members)
        if opts["engine"] == "serial":  # between linears, w entries a cycle
            engine = math.ceil(load / w)
        else:  # loaded under the previous dispatch, w entries a cycle: what sticks out
            engine = max(0.0, load / w - (passes + fixed))
        parts["passes"] += passes
        parts["fixed"] += fixed
        parts["codebook_engine"] += engine
    weights = sum(m["out"] * m["in"] for d in dispatches for m in d)
    return {"parts": parts, "dispatches": len(dispatches), "weights": weights}


# Gemma3 1B (model_data/config.json)
HEADS, KV_HEADS, HEAD_DIM, HIDDEN, INTER, LAYERS = 4, 1, 256, 1152, 6912, 26


def layer_unit_cycles(context: int, batch: int) -> float:
    """A token's layer math on the card (step 6): per layer q.k and p.v over the context
    for every head (two multiply-adds a position and dimension), four RMSNorms, rotary on
    q and k, GELU times up, softmax -- at ``layer_unit_flops_per_cycle`` multiply-adds a
    cycle, an exp or tanh counted as 16."""
    attention = 2 * HEADS * HEAD_DIM * context
    elementwise = (
        4 * HIDDEN * 2 + (HEADS + KV_HEADS) * HEAD_DIM * 2 + INTER * 16 + HEADS * context * 16
    )
    return LAYERS * batch * (attention + elementwise) / ASSUMED["layer_unit_flops_per_cycle"]


WINDOW, GLOBAL_EVERY = 512, 6  # Gemma3 1B: a sliding window of 512, every sixth layer global
# the KV cache in card memory, bytes a cached value: a key float64 (normed and rotated by the
# layer unit), a value the card's float32 result -- every value of a linear's output is a
# float32 times the vector's power of two (Stage B's one rounding), so four bytes hold it
# exactly, the vector's exponent kept once (tests/hardware/test_kv_value_bits.py)
KV_KEY_BYTES, KV_VALUE_BYTES = 8, 4


def kv_cache_bytes(context: int, batch: int = 1, layers: int = LAYERS, kv_heads: int = KV_HEADS,
                   head_dim: int = HEAD_DIM, window: int | None = WINDOW,
                   global_every: int = GLOBAL_EVERY) -> int:  # fmt: skip
    """The KV cache a decode step reads (every cached key and value of every layer, the
    window's in a local layer), for ``batch`` sequences."""
    keys = sum(
        context if not window or (b + 1) % global_every == 0 else min(context, window)
        for b in range(layers)
    )
    return batch * keys * kv_heads * head_dim * (KV_KEY_BYTES + KV_VALUE_BYTES)


# a local layer's keys kept in card memory with CardMemory(windows) (hardware/rtl/card_mem.py):
# a ring of the next power of two over what a trimmed run reads -- the window, a round of
# keys (3 x the lanes) and the window's start rounded down to max(8, lanes): 1,024 keys
def kv_ring(lanes: int = 8, window: int = WINDOW) -> int:
    return 1 << (window + max(8, lanes) + 3 * lanes - 1).bit_length()


def kv_cache_stored_bytes(context: int, ring: bool = True, lanes: int = 8) -> int:
    """The KV cache one sequence keeps in card memory: every key of a global layer, a local
    layer's ring (``ring``) or every key too."""
    keys = sum(
        context if (b + 1) % GLOBAL_EVERY == 0 or not ring else min(context, kv_ring(lanes))
        for b in range(LAYERS)
    )
    return keys * KV_HEADS * HEAD_DIM * (KV_KEY_BYTES + KV_VALUE_BYTES)


# the main design's attention lanes (AttnHead(lanes=)): Gemma3 1B's four heads on one
# key-value head, eight lanes each, eight multiply-adds a lane -- the 256 multiply-adds a
# cycle of the assumed unit, in the dot products and again in the mixes
AS_BUILT_LANES = 8


def layer_unit_fit(lanes: int | None = None) -> dict:
    """The sequencer's measured costs a layer (results/layer_seq_cycles_context.json): the
    attention's intercept and cycles a key, the rest of the layer math -- for ``lanes``
    attention lanes (AS_BUILT_LANES by default)."""
    fit = load("layer_seq_cycles_context.json")
    if "lanes" not in fit:
        return fit
    key = str(lanes or AS_BUILT_LANES)
    if key in fit["lanes"]:
        return fit["lanes"][key]
    # lanes the sequencer was not measured at: its eight-lane fit, the cycles a key scaled by
    # the attention unit's own measured ratio (results/attn_lanes_cycles.json, Gemma3 1B's
    # head; MODELLED -- the unit alone, not the sequencer)
    unit = {r["lanes"]: r["cycles_per_key_a_kv_head"]
            for r in load("attn_lanes_cycles.json")["rows"] if r["model"] == "gemma3_1b"}  # fmt: skip
    base = fit["lanes"][str(AS_BUILT_LANES)]
    att = dict(base["attention_fit"])
    att["cycles_per_key_a_layer"] = round(
        att["cycles_per_key_a_layer"] * unit[int(key)] / unit[AS_BUILT_LANES], 3
    )
    return base | {"attention_fit": att}


def layer_unit_cycles_as_built(context: int, batch: int, lanes: int | None = None,
                               trim: bool = True) -> float:  # fmt: skip
    """A token's layer math on the layer sequencer as built (hardware/rtl/layer_seq.py),
    from its measured cycles (results/layer_seq_cycles_context.json, SIMULATED): per layer
    the norms, rotary, GELU and adds, eight elements a cycle, and the attention's intercept
    plus its cycles a key over the layer's keys (the window's in a local layer; with
    ``trim`` False every cached key) -- one sequence after another. Its linears' port (a
    word a cycle) is not counted here."""
    fit = layer_unit_fit(lanes)
    per_key = fit["attention_fit"]["cycles_per_key_a_layer"]
    fixed = fit["other_layer_math_a_layer"] + fit["attention_fit"]["intercept"]
    keys = [context if (b + 1) % GLOBAL_EVERY == 0 or not trim else min(context, WINDOW)
            for b in range(LAYERS)]  # fmt: skip
    return batch * sum(fixed + per_key * k for k in keys)


def evaluate(linears, lm_head, host_row, bits, clock_hz, memory_GBps, opts, tiles, batch=1,
             resident=False) -> dict:  # fmt: skip
    cyc = token_cycles(linears, lm_head, tiles, opts, batch)
    parts = cyc["parts"]
    if opts["layer_on_card"]:
        built = opts.get("layer_unit_as_built")  # False, True (AS_BUILT_LANES) or lanes
        per_unit = math.ceil(batch / opts["layer_units"])  # the sequences a unit runs in turn
        parts["layer_unit"] = (
            layer_unit_cycles_as_built(host_row["context"], per_unit,
                                       None if built is True else built, opts["attention_trim"])
            if built
            else layer_unit_cycles(host_row["context"], per_unit)
        )  # fmt: skip
    cycles = sum(parts.values())
    card_s = cycles / clock_hz
    memory_s = 0.0 if resident else cyc["weights"] * bits / 8 / (memory_GBps * 1e9)
    # with the layer math on the card its KV cache is in card memory (resident weights or
    # not), read once a step under compute like the weights
    kv_bytes = (
        kv_cache_bytes(host_row["context"], batch,
                       window=WINDOW if opts["attention_trim"] else None)
        if opts["layer_on_card"] else 0
    )  # fmt: skip
    kv_s = kv_bytes / (memory_GBps * 1e9) if memory_GBps else 0.0
    pass_s = max(card_s, memory_s + kv_s)  # weights stream under compute (the prefetch FIFO)
    host_s = (
        (0.0 if opts["layer_on_card"] else host_row["embed_norms_attention_gelu_ms"])
        + (0.0 if opts["lm_head_on_card"] else host_row["lm_head_q8_exact_ms"])
    ) / 1e3
    trips = 1 if opts["layer_on_card"] else cyc["dispatches"]
    dispatch_s = trips * ASSUMED["dispatch_us"] * 1e-6
    # one sequence: the host's work and the round trips come between the card's passes
    single = pass_s + host_s + dispatch_s
    # B sequences: a pass serves B tokens; the host's work for them (one core, as
    # measured) overlaps the card's when two such batches alternate
    aggregate = batch / max(pass_s + dispatch_s, batch * host_s) if batch > 1 else 1 / single
    bound = max(
        ("card compute", card_s),
        ("weight memory", memory_s + kv_s if memory_s >= kv_s else 0.0),
        ("KV cache memory", memory_s + kv_s if kv_s > memory_s else 0.0),
        ("host work", host_s * batch),
        ("round trips", dispatch_s),
        key=lambda kv: kv[1],
    )[0]
    return {
        "tiles": tiles,
        "tokens_per_pass": batch,
        "options": {k: v for k, v in opts.items() if v != BASE[k]},
        "card_cycles_per_pass": round(cycles),
        "card_cycle_parts": {k: round(v) for k, v in parts.items()},
        "card_ms_per_pass": round(card_s * 1e3, 4),
        "weight_memory_ms_per_pass": round(memory_s * 1e3, 4),
        "kv_cache_MB_per_pass": round(kv_bytes / 1e6, 2),
        "kv_memory_ms_per_pass": round(kv_s * 1e3, 4),
        "host_ms_per_token": round(host_s * 1e3, 2),
        "round_trips_ms": round(dispatch_s * 1e3, 4),
        "single_stream_tok_s": round(1 / single, 1),
        "aggregate_tok_s": round(aggregate, 1),
        "bound": bound,
    }


# ---- the tile --------------------------------------------------------------------------


def tile_storage_bits(lanes: int, batch: int, overlap: bool, codebook_share: int,
                      codebook_banks: int) -> dict:  # fmt: skip
    acc = lanes * RAILS * ACC_W * batch * (2 if overlap else 1)
    codebook = CODEBOOK_DEPTH * TERM_W * lanes * codebook_banks / codebook_share
    return {"accumulator_bits": acc, "codebook_bits": int(codebook)}


def tile_area_sky130(t: dict, lanes: int, batch: int, overlap: bool, stage_b_rate: int) -> dict:
    """The tile's area in sky130 from its measured parts: accumulator macros (two a lane
    per bank and token, as placed), the rest of its logic, and Stage B (``stage_b_rate``
    copies of the measured one, an upper bound: a wider Stage B shares its float
    conversion). Codebook and rails sit outside the measured tile and outside this."""
    macros = 2 * lanes * batch * (2 if overlap else 1)
    other_logic = t["logic_mm2"] - t["stage_b_mm2"]
    area = macros * t["macro_mm2"] + other_logic * lanes / 3 + stage_b_rate * t["stage_b_mm2"]
    return {"macros": macros, "instance_mm2": round(area, 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "results" / "main_design.json"))
    ap.add_argument(
        "--reuse-inputs", action="store_true",
        help="take the linears and the LM head's values from --out instead of measuring them",
    )  # fmt: skip
    args = ap.parse_args()

    if args.reuse_inputs:
        old = json.loads(Path(args.out).read_text(encoding="utf-8"))
        linears, lm_head = old["linears"], old["measured_inputs"]["lm_head"]
    else:
        linears = model_linears(Path(args.artifact))
        lm_head = lm_head_values(Path(args.model))
    two_lane = ROOT / "results" / "two_lane_tile.json"
    if two_lane.exists():  # each linear's bubbles on a two-lane tile, 16-entry FIFO
        bubbles = {
            r["tensor"]: r["by_depth"]["16"]["inside"] + r["by_depth"]["16"]["tail"]
            for r in json.loads(two_lane.read_text(encoding="utf-8"))["linears"]
        }
        for lin in linears:
            lin["two_lane_bubbles"] = bubbles[lin["name"]]
    hosts = load("host_step_cost.json")["per_context"]
    host_row = min(hosts, key=lambda r: abs(r["context"] - args.context))
    entropy = load("route_id_entropy.json")["summary"]
    bits = float(entropy["card_code_bits"])
    tile = sky130_tile()
    by_terms = np.sum([lin["weights_by_terms"] for lin in linears], axis=0)
    share = (by_terms / by_terms.sum()).round(5).tolist()
    clock = ASSUMED["asic_clock_GHz"] * 1e9
    usable = ASSUMED["usable_memory_bandwidth"]
    hbm = ASSUMED["memories_GBps"]["HBM3 one stack (6.4 Gb/s)"] * usable

    def run(opts, tiles, batch=1, resident=False, bw=hbm, clock_hz=clock):
        return evaluate(linears, lm_head, host_row, bits, clock_hz, bw, opts, tiles, batch,
                        resident)  # fmt: skip

    # 1. the steps, one sequence: weights resident on the card, or streamed from one HBM3
    steps = {}
    for step, (name, _delta) in enumerate(STEPS, start=1):
        rows = []
        for n in TILES:
            for resident in (True, False):
                r = run(options(step), n, resident=resident)
                r["weights"] = "resident" if resident else "streamed from one HBM3 stack"
                rows.append(r)
        steps[name] = rows
        print(name, [(r["tiles"], r["weights"][:3], r["single_stream_tok_s"], r["bound"])
                     for r in rows if r["tiles"] in (12, 1024, 4096, 8192)], flush=True)  # fmt: skip

    # 2. the tile: lanes, Stage B rate and tokens per pass (activation port B words wide),
    # 4,096 tiles at step 6, weights streamed from one HBM3 stack
    tile_rows = []
    for lanes in (3, 2):
        for rate in STAGE_B_RATES:
            for b in BATCHES:
                if b * RAILS / rate > 4 * 1152:
                    continue  # Stage B far longer than a pass
                r = run(
                    options(
                        MAIN_STEP, lanes=lanes, stage_b_rate=rate, act_words=b, result_words=8 * b
                    ),
                    4096,
                    b,
                )
                area = tile_area_sky130(tile, lanes, b, True, rate)
                r |= {
                    "tile_sky130_instance_mm2": area["instance_mm2"],
                    "tile_storage_bits": tile_storage_bits(lanes, b, True, 2, 2),
                    "aggregate_tok_s_per_mm2_of_tiles_sky130": round(
                        r["aggregate_tok_s"] / (4096 * area["instance_mm2"]), 4
                    ),
                }
                tile_rows.append(r)
    best = max(tile_rows, key=lambda r: r["aggregate_tok_s_per_mm2_of_tiles_sky130"])
    fastest = max(tile_rows, key=lambda r: r["aggregate_tok_s"])
    print("best tile per area:", json.dumps(best), flush=True)
    print("fastest:", json.dumps(fastest), flush=True)

    # 3. memory: many sequences at step 6, 4,096 tiles of the fastest tile, by memory
    mem_rows = []
    for mname, gbps in ASSUMED["memories_GBps"].items():
        for b in BATCHES:
            o = options(MAIN_STEP, lanes=fastest["options"].get("lanes", 3),
                        stage_b_rate=fastest["options"].get("stage_b_rate", 1),
                        act_words=b, result_words=8 * b)  # fmt: skip
            r = run(o, 4096, b, bw=gbps * usable)
            r["memory"] = mname
            mem_rows.append(r)

    # 4. resident weights: their storage and its die area at a node
    weights = sum(lin["out"] * lin["in"] for lin in linears) + lm_head["out"] * lm_head["in"]
    weight_bits = weights * bits
    resident = {
        "weights": weights,
        "bits_per_weight": bits,
        "weight_Gbit": round(weight_bits / 1e9, 2),
        "entropy_floor_Gbit": round(weights * entropy["entropy_bits"] / 1e9, 2),
        "per_tile_kbit_at_4096": round(weight_bits / 4096 / 1e3, 1),
        "sram_mm2_by_node": {
            node: round(weight_bits / 1e6 / dens)
            for node, dens in ASSUMED["sram_Mbit_per_mm2"].items()
        },
        "sram_mm2_sky130_openram_1kB": round(weight_bits / tile["macro_bits"] * tile["macro_mm2"]),
    }
    sky130_card = {
        "tile_die_mm2": tile["die_mm2"],
        "tiles_per_100_mm2": int(100 / tile["die_mm2"]),
        "clock_MHz": tile["clock_MHz"],
        "power_W_4096_tiles": round(4096 * tile["power_mW_typical"] / 1e3, 1),
        "single_stream_tok_s_4096_tiles_resident_layer_on_card": run(
            options(MAIN_STEP), 4096, resident=True, clock_hz=tile["clock_MHz"] * 1e6
        )["single_stream_tok_s"],
    }

    # 5. the layer unit as built (measured cycles) against the assumed one, one sequence
    as_built = []
    for n in TILES:
        for resident_w in (True, False):
            for step, built, label in (
                (MAIN_STEP, False, "assumed (256 a cycle)"),
                (MAIN_STEP, 1, "as built, one attention lane"),
                (MAIN_STEP, AS_BUILT_LANES, "as built (measured)"),
                (STAGE_B_STEP, AS_BUILT_LANES, "as built (measured), Stage B 4 rails a cycle"),
                (STAGE_B_STEP, 16, "and attention on 16 lanes (the unit's measured ratio)"),
            ):
                r = run(options(step, layer_unit_as_built=built), n, resident=resident_w)
                r["weights"] = "resident" if resident_w else "streamed from one HBM3 stack"
                r["layer_unit"] = label
                as_built.append(r)
    print("layer unit as built:", [(r["tiles"], r["weights"][:3], r["layer_unit"][:8],
                                    r["single_stream_tok_s"]) for r in as_built
                                   if r["tiles"] in (12, 4096)], flush=True)  # fmt: skip

    # 6. long contexts: one sequence on 4,096 tiles, weights resident, Stage B 4 rails a
    # cycle, the attention on 8 and on 16 lanes -- the attention's cycles grow with the
    # global layers' keys (the local ones' stop at the window)
    # -- and, for comparison, on 8 lanes walking every cached key in a local layer too (the
    # unit before it trimmed a windowed run to its window)
    long_ctx = []
    for context in (256, 1024, 4096, 8192, 32768):
        for lanes, trim in ((AS_BUILT_LANES, False), (AS_BUILT_LANES, True), (16, True)):
            row = dict(host_row, context=context)
            opts = options(STAGE_B_STEP, layer_unit_as_built=lanes, attention_trim=trim)
            r = evaluate(linears, lm_head, row, bits, clock, hbm, opts, 4096, 1, True)
            long_ctx.append({"context": context, "attention_lanes": lanes,
                             "local_layers_trimmed": trim,
                             "layer_unit_cycles": round(r["card_cycle_parts"]["layer_unit"]),
                             "card_cycles_per_pass": r["card_cycles_per_pass"],
                             "kv_read_mb_a_token": round(kv_cache_bytes(
                                 context, window=WINDOW if trim else None) / 1e6, 1),
                             "kv_stored_mb_a_sequence": round(kv_cache_stored_bytes(
                                 context, ring=trim, lanes=lanes) / 1e6, 1),
                             "single_stream_tok_s": r["single_stream_tok_s"]})  # fmt: skip
    print("long contexts:", [(r["context"], r["attention_lanes"], r["local_layers_trimmed"],
                              r["single_stream_tok_s"]) for r in long_ctx], flush=True)  # fmt: skip

    # 7. a prompt prefilled on the card (gemma3_program(prefill=True), SIMULATED bit-exact on
    # a B = 2 card): B of its tokens a weight pass, each attending over the keys up to its
    # own -- the time to the first token against feeding the prompt a token a pass. One
    # sequence on 4,096 tiles, weights resident, Stage B 4 rails a cycle, eight attention
    # lanes; a pass's attention at the prompt's middle position (its mean)
    # -- and on the 12-tile card as built, its weights read from one HBM3 stack every pass
    prefill = []
    for tiles, resident in ((4096, True), (12, False)):
        for prompt in (256, 1024, 4096):
            row = {"tiles": tiles, "weights": "resident" if resident else "streamed",
                   "prompt_tokens": prompt}  # fmt: skip
            for b in (1, 2, 4, 8):
                r = evaluate(linears, lm_head, dict(host_row, context=prompt // 2), bits, clock,
                             hbm, options(STAGE_B_STEP, layer_unit_as_built=AS_BUILT_LANES),
                             tiles, b, resident)  # fmt: skip
                pass_s = b / r["aggregate_tok_s"] if b > 1 else 1 / r["single_stream_tok_s"]
                row[f"ttft_ms_B{b}"] = round(-(-prompt // b) * pass_s * 1e3, 2)
            best = min((1, 2, 4, 8), key=lambda b: row[f"ttft_ms_B{b}"])
            row["best_B"] = best
            row["gain_best"] = round(row["ttft_ms_B1"] / row[f"ttft_ms_B{best}"], 2)
            prefill.append(row)
    print("prefill:", prefill, flush=True)

    # 8. how many sequences' KV caches one HBM3 stack holds beside the resident weights, a
    # local layer's in a ring (CardMemory windows) or every key of it
    coded = sum(lin["out"] * lin["in"] for lin in linears) + lm_head["out"] * lm_head["in"]
    coded_gb = coded * bits / 8 / 1e9
    capacity = []
    for context in (4096, 8192, 32768):
        row = {"context": context, "coded_weights_GB": round(coded_gb, 3)}
        for ring in (False, True):
            per = kv_cache_stored_bytes(context, ring=ring) / 1e9
            row["sequences_with_rings" if ring else "sequences_every_key"] = int(
                (ASSUMED["hbm3_stack_GB"] - coded_gb) // per
            )
        capacity.append(row)
    print("sequences a 24 GB HBM3 stack holds:", capacity, flush=True)

    # 9. layer units side by side (LayerSeqArray): B sequences a pass on 4,096 tiles, Stage B
    # 4 rails a cycle, the layer unit as built (eight attention lanes), its B / P sequences a
    # unit -- one sequencer runs a batch's layer math one sequence after another, so past a
    # few sequences it, not the tiles, bounds a pass. Weights resident or streamed from one
    # HBM3 stack (the KV caches read from it either way), contexts 256 and 4,096; each unit's
    # logic as synthesized (Yosys, ECP5 LUT4: an FPGA's count, not an ASIC's area). The
    # results return eight words a cycle for every token at once (result_words 8 B) -- NOT
    # built: as built (8 a beat, a token's after another's) they take rows x B / 8 cycles a
    # pass, the column aggregate_tok_s_results_as_built; with result lanes (a stream a unit,
    # 8 words each a cycle: rows x B / (8 P)) aggregate_tok_s_result_lanes
    unit_lut4 = load("layer_seq_synth_ecp5_wide.json")["cells"]["LUT4"]
    units_rows = []
    for context in (256, 4096):
        for resident_w in (True, False):
            for b in (8, 16, 64):
                for units in (1, 2, 4, 8, 16, 64):
                    if units > b:
                        continue
                    o = options(STAGE_B_STEP, layer_unit_as_built=AS_BUILT_LANES, act_words=b,
                                result_words=8 * b, layer_units=units)  # fmt: skip
                    r = evaluate(linears, lm_head, dict(host_row, context=context), bits, clock,
                                 hbm, o, 4096, b, resident_w)  # fmt: skip
                    o8 = options(STAGE_B_STEP, layer_unit_as_built=AS_BUILT_LANES, act_words=b,
                                 result_words=8, layer_units=units)  # fmt: skip
                    r8 = evaluate(linears, lm_head, dict(host_row, context=context), bits, clock,
                                  hbm, o8, 4096, b, resident_w)  # fmt: skip
                    # result lanes (ResultGatherConcentrator lanes = the units): 8 words a
                    # cycle a unit, every unit's token a beat
                    ol = options(STAGE_B_STEP, layer_unit_as_built=AS_BUILT_LANES, act_words=b,
                                 result_words=8 * units, layer_units=units)  # fmt: skip
                    rl = evaluate(linears, lm_head, dict(host_row, context=context), bits, clock,
                                  hbm, ol, 4096, b, resident_w)  # fmt: skip
                    units_rows.append({
                        "aggregate_tok_s_results_as_built": r8["aggregate_tok_s"],
                        "aggregate_tok_s_result_lanes": rl["aggregate_tok_s"],
                        "context": context,
                        "weights": "resident" if resident_w else "streamed from one HBM3 stack",
                        "tokens_per_pass": b, "layer_units": units,
                        "layer_unit_cycles": r["card_cycle_parts"]["layer_unit"],
                        "card_cycles_per_pass": r["card_cycles_per_pass"],
                        "aggregate_tok_s": r["aggregate_tok_s"], "bound": r["bound"],
                        "layer_units_lut4_ecp5": units * unit_lut4,
                    })  # fmt: skip
    for row in units_rows:
        one = next(x for x in units_rows if x["layer_units"] == 1
                   and all(x[k] == row[k] for k in ("context", "weights", "tokens_per_pass")))  # fmt: skip
        row["gain_vs_one_unit"] = round(row["aggregate_tok_s"] / one["aggregate_tok_s"], 2)
    # and at a logic budget: units of fewer attention lanes, more of them -- the norms,
    # rotary and GELU (two thirds of a unit's cycles at 256 keys) run no faster on more
    # lanes. A unit's LUT4: the eight-lane sequencer's less its attention (both synthesized)
    # plus the attention on its lanes -- synthesized at 8 and 16, a line through them at 1
    # and 4 (MODELLED); 64 sequences a pass, weights resident
    att8 = load("layer_seq_synth_ecp5_attn_wide.json")["cells"]["LUT4"]
    att16 = load("layer_seq_synth_ecp5_attn16_wide.json")["cells"]["LUT4"]
    rest = unit_lut4 - att8

    def unit_lut(lanes):
        return rest + att8 + (att16 - att8) * (lanes - 8) / 8

    by_lanes = []
    for context in (256, 4096):
        for lanes in (1, 4, 8, 16):
            for units in (1, 2, 4, 8, 16, 32, 64):
                o = options(STAGE_B_STEP, layer_unit_as_built=lanes, act_words=64,
                            result_words=8 * 64, layer_units=units)  # fmt: skip
                r = evaluate(linears, lm_head, dict(host_row, context=context), bits, clock,
                             hbm, o, 4096, 64, True)  # fmt: skip
                lut = units * unit_lut(lanes)
                by_lanes.append({
                    "context": context, "attention_lanes": lanes, "layer_units": units,
                    "aggregate_tok_s": r["aggregate_tok_s"], "bound": r["bound"],
                    "layer_units_lut4_ecp5": round(lut),
                    "lut4_synthesized": lanes in (8, 16),
                    "tok_s_per_million_lut4": round(r["aggregate_tok_s"] / (lut / 1e6), 1),
                })  # fmt: skip
    # a prompt prefilled over the units (built: LayerSeqArray with its caches in card memory,
    # a prefill's slots shared and its attention started together): B of its tokens a pass,
    # P units, the tile's ports B words wide; weights resident, attention on eight lanes
    prefill_units = []
    for prompt in (256, 1024, 4096):
        for units in (1, 2, 4, 8, 16):
            best_ms, best_b = None, None
            for b in (1, 2, 4, 8, 16, 32, 64):
                if units > b:
                    continue
                o = options(STAGE_B_STEP, layer_unit_as_built=AS_BUILT_LANES, act_words=b,
                            result_words=8 * b, layer_units=units)  # fmt: skip
                r = evaluate(linears, lm_head, dict(host_row, context=prompt // 2), bits, clock,
                             hbm, o, 4096, b, True)  # fmt: skip
                pass_s = b / r["aggregate_tok_s"] if b > 1 else 1 / r["single_stream_tok_s"]
                ms = -(-prompt // b) * pass_s * 1e3
                if best_ms is None or ms < best_ms:
                    best_ms, best_b = ms, b
            prefill_units.append({"prompt_tokens": prompt, "layer_units": units,
                                  "best_tokens_a_pass": best_b, "ttft_ms": round(best_ms, 1)})  # fmt: skip
    print("prefill over units:", [(r["prompt_tokens"], r["layer_units"], r["ttft_ms"])
                                  for r in prefill_units], flush=True)  # fmt: skip

    # the fewest LUT4 reaching a share of the most any of them gives (the memory's bound)
    cheapest = []
    for context in (256, 4096):
        rows = [x for x in by_lanes if x["context"] == context]
        top = max(x["aggregate_tok_s"] for x in rows)
        for frac in (0.5, 0.75, 0.9):
            fit = [x for x in rows if x["aggregate_tok_s"] >= frac * top]
            c = min(fit, key=lambda x: x["layer_units_lut4_ecp5"])
            cheapest.append({"context": context, "share_of_most": frac, "most_tok_s": top,
                             "attention_lanes": c["attention_lanes"],
                             "layer_units": c["layer_units"],
                             "aggregate_tok_s": c["aggregate_tok_s"],
                             "layer_units_lut4_ecp5": c["layer_units_lut4_ecp5"]})  # fmt: skip
    print("cheapest layer units:", [(c["context"], c["share_of_most"], c["layer_units"],
                                     c["attention_lanes"], c["aggregate_tok_s"])
                                    for c in cheapest], flush=True)  # fmt: skip
    print("layer units:", [(r["context"], r["weights"][:3], r["tokens_per_pass"],
                            r["layer_units"], r["aggregate_tok_s"], r["bound"][:4])
                           for r in units_rows if r["tokens_per_pass"] == 64], flush=True)  # fmt: skip

    report = {
        "description": __doc__.split("\n\n")[0],
        "computed": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MODELLED (measured RTL cycles per pass, model shapes, routes and "
        "route terms, host work, sky130 tile area; assumed clocks, memory bandwidth, "
        "dispatch cost, the layer unit's rate, SRAM density at other nodes)",
        "assumed": ASSUMED,
        "steps": [{"step": name, "changes": delta} for name, delta in STEPS],
        "measured_inputs": {
            "linears": len(linears),
            "linear_weights": sum(lin["out"] * lin["in"] for lin in linears),
            "weights_by_route_terms_share": dict(zip(("1", "2", "3"), share)),
            "mean_terms_per_weight": round(
                float((by_terms * np.arange(1, 4)).sum() / by_terms.sum()), 4
            ),
            "three_term_per_row_max": max(lin["three_term_per_row_max"] for lin in linears),
            "lm_head": lm_head,
            "coded_bits_per_weight": bits,
            "entropy_bits_per_weight": entropy["entropy_bits"],
            "host_ms_per_token": host_row,
            "sky130_tile": tile,
            "fit_check": check_fits(),
        },
        "steps_one_sequence": steps,
        "tile_options_4096_tiles_hbm3": tile_rows,
        "best_tile_per_area": best,
        "fastest_tile": fastest,
        "memories_4096_tiles": mem_rows,
        "resident_weights": resident,
        "sky130_card": sky130_card,
        "layer_unit_as_built": {
            "context": host_row["context"],
            "attention_lanes": AS_BUILT_LANES,
            "cycles_a_token": round(layer_unit_cycles_as_built(host_row["context"], 1)),
            "cycles_a_token_one_lane": round(layer_unit_cycles_as_built(host_row["context"], 1, 1)),
            "assumed_cycles_a_token": round(layer_unit_cycles(host_row["context"], 1)),
            "rows": as_built,
        },
        "long_contexts_4096_tiles": long_ctx,
        "kv_capacity_one_hbm3_stack": capacity,
        "prefill_4096_tiles": prefill,
        "layer_units_4096_tiles": units_rows,
        "layer_units_by_lanes_4096_tiles_64_sequences": by_lanes,
        "layer_units_cheapest": cheapest,
        "prefill_over_layer_units_4096_tiles": prefill_units,
        "linears": linears,
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
