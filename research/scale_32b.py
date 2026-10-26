"""A 32-billion-parameter model on RailNet: the speeds the card and the CPU path would reach.

No 32B checkpoint has been compiled or run here (none is available offline, and its route
indices alone, ~44 GB, exceed this machine's memory), so every speed below is MODELLED.
The shapes are Qwen2.5-32B's -- the common 32B architecture (QwQ-32B and DeepSeek-R1-Distill-
Qwen-32B share it): 64 layers, hidden 5,120, intermediate 27,648, 40 query heads on 8
key-value heads of width 128, a 152,064-word vocabulary, an untied LM head. What is measured
and carried over:

* per weight, from the compiled Qwen2.5-0.5B (the same family) and Gemma3 1B: 256 rails, the
  route-term shares (1 / 2 / 3 terms), the coded weight stream's 11.39 bits a weight, and how
  a linear's distinct routes (its codebook) grow with its size -- fitted on 21 measured
  linears and the 302 M-weight LM head, and checked against the 8,192-entry codebook;
* the card's cycles per pass and per dispatch (research/main_design.py's fits to the RTL);
* the layer unit's cycles as built (results/layer_seq_cycles_context.json: each instruction
  of a Gemma3 1B layer on LayerSeq, eight elements a cycle, the attention's query heads of a
  key-value head together on ``AS_BUILT_LANES`` lanes), rescaled to Qwen2.5-32B's widths --
  or the main design's assumed unit of 256 multiply-adds a cycle;
* the CPU exact path's measured speed on Gemma3 1B (this 4-vCPU host).

The same code run on Gemma3 1B's shapes reproduces research/main_design.py's numbers for it
(``calibration`` in the output).

    python research/scale_32b.py   -> results/scale_32b.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import main_design as md  # noqa: E402

QWEN25_32B = {
    "name": "Qwen2.5-32B (QwQ-32B, DeepSeek-R1-Distill-Qwen-32B)",
    "hidden": 5120, "inter": 27648, "layers": 64, "heads": 40, "kv_heads": 8, "head_dim": 128,
    "vocab": 152064, "tied": False, "norms": 2, "qk_norm": False, "window": None,
    "global_every": 1,
}  # fmt: skip
GEMMA3_1B = {
    "name": "Gemma3 1B (calibration)",
    "hidden": 1152, "inter": 6912, "layers": 26, "heads": 4, "kv_heads": 1, "head_dim": 256,
    "vocab": 262144, "tied": True, "norms": 4, "qk_norm": True, "window": 512,
    "global_every": 6,
}  # fmt: skip
CONTEXTS = (1024, 8192)
TILES = (4096, 8192)


def params(cfg: dict) -> dict:
    h, i, q = cfg["hidden"], cfg["inter"], cfg["heads"] * cfg["head_dim"]
    kv = cfg["kv_heads"] * cfg["head_dim"]
    layer = h * q + 2 * h * kv + q * h + 3 * h * i
    linears = cfg["layers"] * layer
    head = cfg["vocab"] * h
    return {
        "linear_weights": linears,
        "lm_head_weights": head,
        "weights_a_token": linears + head,  # the embedding is a lookup
        "parameters": linears + head * (1 if cfg["tied"] else 2),
    }


def routes_fit() -> dict:
    """A linear's distinct routes against log10 of its weights: Gemma3 1B's and Qwen2.5-0.5B's
    largest per role, and the Gemma3 1B LM head (302 M weights, 6,094)."""
    pts = []
    for name in ("main_design.json",):
        d = md.load(name)
        roles: dict = {}
        for lin in d["linears"]:
            roles.setdefault(lin["role"], []).append(lin)
        for ls in roles.values():
            pts.append((ls[0]["out"] * ls[0]["in"], max(lin["routes"] for lin in ls)))
        head = d["measured_inputs"]["lm_head"]
        pts.append((head["out"] * head["in"], head["distinct_values"]))
    qwen = ROOT / "results" / "qwen2_5_0_5b_linear_stats.json"
    if qwen.exists():
        for r in json.loads(qwen.read_text(encoding="utf-8"))["roles"].values():
            pts.append((r["weights"], r["routes_max"]))
    x = np.log10([p[0] for p in pts])
    y = np.array([p[1] for p in pts], dtype=float)
    b, a = np.polyfit(x, y, 1)
    return {"intercept": float(a), "per_decade": float(b), "points": pts}


def synth_linears(cfg: dict, fit: dict, three_share: float) -> tuple[list, dict]:
    """Every linear's shape with the measured per-weight statistics."""
    h, i = cfg["hidden"], cfg["inter"]
    q, kv = cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
    shapes = {"q_proj": (q, h), "k_proj": (kv, h), "v_proj": (kv, h), "o_proj": (h, q),
              "gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i)}  # fmt: skip

    def routes(n):
        return int(round(fit["intercept"] + fit["per_decade"] * math.log10(n)))

    lins = []
    for layer in range(cfg["layers"]):
        for role in md.ROLE_ORDER:
            out_f, in_f = shapes[role]
            lins.append({
                "layer": layer, "role": role, "out": out_f, "in": in_f, "rails": md.RAILS,
                "routes": routes(out_f * in_f),
                # the slowest row's 3-term weights: ~5x the mean share (measured, Qwen2.5-0.5B)
                "three_term_per_row_max": math.ceil(5 * three_share * in_f),
            })  # fmt: skip
    head = {"out": cfg["vocab"], "in": h, "distinct_values": routes(cfg["vocab"] * h)}
    return lins, head


def unit_assumed(cfg: dict, context: int) -> float:
    """main_design's assumed layer unit (256 multiply-adds a cycle), at this model's widths."""
    hd, H, KV = cfg["head_dim"], cfg["heads"], cfg["kv_heads"]
    total = 0.0
    for b in range(cfg["layers"]):
        keys = keys_of(cfg, b, context)
        attention = 2 * H * hd * keys
        elementwise = (cfg["norms"] * cfg["hidden"] * 2 + (H + KV) * hd * 2 + cfg["inter"] * 16
                       + H * keys * 16)  # fmt: skip
        total += attention + elementwise
    return total / md.ASSUMED["layer_unit_flops_per_cycle"]


def keys_of(cfg: dict, layer: int, context: int) -> int:
    local = cfg["window"] and (layer + 1) % cfg["global_every"]
    return min(context, cfg["window"]) if local else context


GEMMA_SHAPE = {"hidden": 1152, "inter": 6912, "heads": 4, "kv_heads": 1, "head_dim": 256}


def norm_row(n: int) -> float:
    """RmsNorm8 on a row of n (two passes of n / 8 and the scalar steps, whose tree grows
    with the row's leaves): 161 cycles at 256 and 456 at 1,152, measured."""
    return n / 4 + 64.3 + 32.7 * math.log2(n / 128)


def attn_lanes_groups(head_dim: int, lanes: int) -> tuple[int, int]:
    """A head's chunks of eight and its column groups padded to whole mix rounds -- AttnHead's:
    rounds of three to five groups a lane (its adders' latency three), the one that pads the
    head least (layer_unit._mix_round; tests/unit/test_scale_32b.py checks they agree)."""
    ch = head_dim // 8
    pad = min((-(-ch // (r * lanes)) * r * lanes, r) for r in range(3, 6))[0]
    return ch, pad


def attn_key_ratio(head_dim: int, group: int, lanes: int) -> float | None:
    """AttnHead's measured cycles a key at a head of ``head_dim`` with ``group`` query heads on
    ``lanes`` lanes over Gemma3 1B's (256 wide, four), both on the unit alone
    (results/attn_head_cycles.json); None where either was not measured."""
    try:
        runs = md.load("attn_head_cycles.json")["runs"]
    except FileNotFoundError:
        return None
    key = {(r["head_dim"], r["heads"], r["lanes"]): r["cycles_per_key"] for r in runs}
    g = GEMMA_SHAPE
    gemma = key.get((g["head_dim"], g["heads"] // g["kv_heads"], lanes))
    mine = key.get((head_dim, group, lanes))
    return mine / gemma if mine and gemma else None


def attn_overlap_ratio(head_dim: int, group: int, kv_heads: int, lanes: int) -> float | None:
    """AttnHead's measured cycles a key a key-value head with two runs in flight over one at
    a time (``banks`` 2 / 1), at a model's head shape with its key-value heads back to back
    (results/attn_overlap_cycles.json, Verilator); None where not measured or with one
    key-value head (nothing to overlap)."""
    if kv_heads < 2:
        return None
    try:
        runs = md.load("attn_overlap_cycles.json")["runs"]
    except FileNotFoundError:
        return None
    for r in runs:
        if (r["head_dim"], r["heads"], r["kv_heads"], r["lanes"]) == (
            head_dim, group, kv_heads, lanes,
        ):  # fmt: skip
            b = r["banks"]
            return b["2"]["cycles_per_key_a_kv_head"] / b["1"]["cycles_per_key_a_kv_head"]
    return None


def unit_as_built(cfg: dict, context: int, lanes: int | None = None) -> float:
    """LayerSeq's measured instruction costs (results/layer_seq_cycles.json and _context.json,
    Gemma3 1B, eight elements a cycle), rescaled to ``cfg``: a norm row ``norm_row(n)``, GELU
    (or SiLU) n / 8 + 142, an add n / 8 + 7, rotary a quarter cycle a value + 11, writing the
    cache 2 (chunks + 2) a key-value head. Attention runs a key-value head's query heads
    together, ``lanes`` dot products and mixes a head: per group the queries' gather (heads x
    chunks), a fixed part and per key (chunks + column groups) / lanes for the scores and the
    mix plus the softmax's ~2 -- the fixed part and the softmax's share taken from Gemma3 1B's
    measured fit. Where the unit was measured at ``cfg``'s head shape too (attn_key_ratio),
    the cycles a key are Gemma3 1B's measured ones scaled by the two heads' ratio instead: the
    split into scores, mix and softmax is not the same at every width (the softmax's share
    1.25 a key at Gemma3's heads, 1.75 at 128-wide ones on eight lanes)."""
    lanes = lanes or md.AS_BUILT_LANES
    fit = md.layer_unit_fit(lanes)
    g = GEMMA_SHAPE
    g_ch, g_groups = attn_lanes_groups(g["head_dim"], lanes)
    g_group = g["heads"] // g["kv_heads"]
    softmax_a_key = (
        fit["attention_fit"]["cycles_per_key_a_layer"] / g["kv_heads"] - (g_ch + g_groups) / lanes
    )
    fixed_a_group = fit["attention_fit"]["intercept"] / g["kv_heads"] - g_group * g_ch
    hd, H, KV, h = cfg["head_dim"], cfg["heads"], cfg["kv_heads"], cfg["hidden"]
    ch, groups = attn_lanes_groups(hd, lanes)
    rows = [h] * cfg["norms"] + ([hd] * (H + KV) if cfg["qk_norm"] else [])
    fixed = (sum(norm_row(n) for n in rows) + cfg["inter"] / 8 + 142 + 2 * (h / 8 + 7)
             + (H * hd / 4 + 11) + (KV * hd / 4 + 11) + 2 * KV * (ch + 2)
             + KV * ((H // KV) * ch + fixed_a_group))  # fmt: skip
    ratio = attn_key_ratio(hd, H // KV, lanes)
    if ratio is not None:
        per_key = KV * fit["attention_fit"]["cycles_per_key_a_layer"] / g["kv_heads"] * ratio
    else:
        per_key = KV * ((ch + groups) / lanes + softmax_a_key)
    # a layer's key-value heads back to back, two in flight (AttnHead banks=2): measured
    overlap = attn_overlap_ratio(hd, H // KV, KV, lanes)
    if overlap is not None:
        per_key *= overlap
    return sum(fixed + per_key * keys_of(cfg, b, context) for b in range(cfg["layers"]))


def run(cfg, lins, head, *, tiles, context, batch, unit, port_as_built, design, bw_GBps,
        clock_hz, bits, units=1):  # fmt: skip
    """One weight pass of ``batch`` tokens (one sequence each): its card cycles, by part.
    ``units``: layer units working side by side, each on its own sequences."""
    opts = (
        md.options(md.MAIN_STEP)
        if design == "main"
        else md.options(2, pass_max=1152, lm_head_on_card=True, layer_on_card=True)
    )
    if batch > 1:
        opts |= {"stage_b_rate": 8, "act_words": batch}
    by_layer: dict = {}
    for lin in lins:
        by_layer.setdefault(lin["layer"], {})[lin["role"]] = lin
    groups = md.DISPATCHES if opts["fused"] else [(r,) for r in md.ROLE_ORDER]
    dispatches = [[by_layer[b][r] for r in g] for b in sorted(by_layer) for g in groups]
    no_head = opts | {"lm_head_on_card": False}
    card = 0.0
    port_total = 0.0
    for members in dispatches:
        c = sum(md.token_cycles(members, head, tiles, no_head, batch)["parts"].values())
        # the sequencer's port as built: the input out a word a cycle and the results back
        # eight a beat (LayerSeq res_words=8), for every token of the pass (k and v after q,
        # up after gate: their own dispatch)
        port = (
            batch * sum(m["in"] + math.ceil(m["out"] / 8) for m in members)
            if port_as_built
            else 0.0
        )
        card += max(c, port)
        port_total += port
    c_head = md.token_cycles([], head, tiles, opts, batch)["parts"]
    c_head = sum(c_head.values())
    p_head = batch * (head["in"] + 2) if port_as_built else 0.0  # top-k: 2 x 8 words, 8 a beat
    card += max(c_head, p_head)
    layer_unit = math.ceil(batch / units) * (
        unit_as_built(cfg, context) if unit == "as built" else unit_assumed(cfg, context)
    )
    cycles = card + layer_unit
    weights = sum(m["out"] * m["in"] for m in lins) + head["out"] * head["in"]
    card_s = cycles / clock_hz
    memory_s = weights * bits / 8 / (bw_GBps * 1e9) if bw_GBps else 0.0
    # the KV cache in card memory too, read once a step (main_design.kv_cache_bytes)
    kv_bytes = md.kv_cache_bytes(context, batch, cfg["layers"], cfg["kv_heads"],
                                 cfg["head_dim"], cfg["window"], cfg["global_every"])  # fmt: skip
    kv_s = kv_bytes / (bw_GBps * 1e9) if bw_GBps else 0.0
    pass_s = max(card_s, memory_s + kv_s) + md.ASSUMED["dispatch_us"] * 1e-6
    return {
        "tiles": tiles,
        "context": context,
        "tokens_per_pass": batch,
        "design": design,
        "layer_unit": unit,
        "layer_units": units,
        "sequencer_port": "a word a cycle (as built)" if port_as_built else "not a bound",
        "weights_from": "resident" if not bw_GBps else f"{bw_GBps:.0f} GB/s usable",
        "card_cycles_per_pass": round(cycles),
        "of_them_layer_unit": round(layer_unit),
        "card_ms_per_pass": round(card_s * 1e3, 3),
        "weight_memory_ms_per_pass": round(memory_s * 1e3, 3),
        "kv_cache_GB_per_pass": round(kv_bytes / 1e9, 3),
        "kv_memory_ms_per_pass": round(kv_s * 1e3, 3),
        "ms_per_token_one_sequence": round(pass_s * 1e3 / 1, 2) if batch == 1 else None,
        "tok_s_one_sequence": round(1 / pass_s, 2) if batch == 1 else None,
        "tok_s_aggregate": round(batch / pass_s, 1),
        "bound": ("weight memory" if memory_s >= kv_s else "KV cache memory")
        if memory_s + kv_s > card_s
        else (
            "layer unit"
            if layer_unit > card - port_total and layer_unit > port_total
            else ("sequencer port" if port_total > card - port_total else "tiles")
        ),
    }


def cpu_path(p: dict) -> dict:
    """The CPU exact path scaled from its measured Gemma3 1B speed: the v3 kernel's plan is
    5.50 bytes a weight (CLM-43) and a decode token reads all of it."""
    gemma_weights = 26 * (1024 * 1152 * 2 + 256 * 1152 * 2 + 3 * 1152 * 6912)
    measured_s = 0.201  # the 182 linears' v3 kernel a token, 4 vCPU (CLM-43)
    rate = gemma_weights / measured_s
    plan_GB = p["weights_a_token"] * 5.50 / 1e9
    return {
        "measured_on": "Gemma3 1B, this 4-vCPU host: 201 ms a token for its 0.70 G linear weights",
        "weights_per_s_measured": round(rate / 1e9, 2),
        "this_host_s_per_token_compute": round(p["weights_a_token"] / rate, 1),
        "plan_GB": round(plan_GB, 1),
        "this_host": "does not fit: 15 GB of memory against the plan's "
        f"{plan_GB:.0f} GB (or {p['weights_a_token'] * 11.39 / 8 / 1e9:.0f} GB of coded indices)",
        "server_s_per_token_memory_bound": {
            f"{bw} GB/s": round(plan_GB / bw, 2) for bw in (200, 400, 800)
        },
    }


def qwen_stats(artifact: Path) -> dict:
    """The compiled Qwen2.5-0.5B's per-linear statistics (main_design.model_linears), by role,
    -> results/qwen2_5_0_5b_linear_stats.json."""
    lins = md.model_linears(artifact)
    tot = np.sum([lin["weights_by_terms"] for lin in lins], axis=0)
    roles: dict = {}
    for lin in lins:
        roles.setdefault(lin["role"], []).append(lin)
    out = {
        "description": "Qwen2.5-0.5B-Instruct compiled at 256 rails (compiled_qwen): per-role "
        "shapes, distinct routes, 3-term weights a row (research/scale_32b.py --qwen-artifact)",
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED (the compiled artifact)",
        "linears": len(lins),
        "rails": sorted({lin["rails"] for lin in lins}),
        "terms_share": (tot / tot.sum()).round(5).tolist(),
        "roles": {
            r: {
                "out": ls[0]["out"],
                "in": ls[0]["in"],
                "weights": ls[0]["out"] * ls[0]["in"],
                "routes_max": max(lin["routes"] for lin in ls),
                "routes_mean": round(float(np.mean([lin["routes"] for lin in ls])), 1),
                "three_term_per_row_max": max(lin["three_term_per_row_max"] for lin in ls),
                "three_term_per_row_mean": round(
                    float(np.mean([lin["three_term_per_row_mean"] for lin in ls])), 2
                ),
            }
            for r, ls in roles.items()
        },
    }
    (ROOT / "results" / "qwen2_5_0_5b_linear_stats.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "scale_32b.json"))
    ap.add_argument("--qwen-artifact", default=None,
                    help="re-measure the Qwen2.5-0.5B statistics from this compiled directory")  # fmt: skip
    args = ap.parse_args()
    stats = ROOT / "results" / "qwen2_5_0_5b_linear_stats.json"
    if args.qwen_artifact or not stats.exists():
        qwen_stats(Path(args.qwen_artifact or ROOT / "compiled_qwen"))
    qwen = md.load("qwen2_5_0_5b_linear_stats.json")
    three_share = qwen["terms_share"][2]
    fit = routes_fit()
    bits = float(md.load("route_id_entropy.json")["summary"]["card_code_bits"])
    clock = md.ASSUMED["asic_clock_GHz"] * 1e9
    usable = md.ASSUMED["usable_memory_bandwidth"]
    hbm1 = md.ASSUMED["memories_GBps"]["HBM3 one stack (6.4 Gb/s)"] * usable
    hbm4 = md.ASSUMED["memories_GBps"]["HBM3 four stacks"] * usable

    # calibration: Gemma3 1B through the same code against main_design's own rows
    g_lins, g_head = synth_linears(GEMMA3_1B, fit, three_share)
    calib = {}
    for unit in ("assumed", "as built"):
        r = run(GEMMA3_1B, g_lins, g_head, tiles=4096, context=256, batch=1, unit=unit,
                port_as_built=False, design="main", bw_GBps=0, clock_hz=clock, bits=bits)  # fmt: skip
        calib[unit] = r["tok_s_one_sequence"]
    ref = {r["layer_unit"]: r["single_stream_tok_s"]
           for r in md.load("main_design.json")["layer_unit_as_built"]["rows"]
           if r["tiles"] == 4096 and r["weights"] == "resident"}  # fmt: skip

    cfg = QWEN25_32B
    p = params(cfg)
    lins, head = synth_linears(cfg, fit, three_share)
    rows = []
    t0 = time.perf_counter()
    for tiles in TILES:
        for context in CONTEXTS:
            for design, unit, port in (("as built + K-split", "as built", True),
                                       ("main", "as built", False),
                                       ("main", "assumed", False)):  # fmt: skip
                for bw in (hbm1, hbm4):
                    for batch in (1, 8, 32):
                        for units in sorted({1, batch}):
                            rows.append(run(cfg, lins, head, tiles=tiles, context=context,
                                            batch=batch, unit=unit, port_as_built=port,
                                            design=design, bw_GBps=bw, clock_hz=clock,
                                            bits=bits, units=units))  # fmt: skip
    weight_bits = p["weights_a_token"] * bits
    # a tighter lossless code (research/route_id_coding.py: a Huffman code a tensor, no code
    # longer than 16 bits, on Gemma3 1B): the one-sequence rows at its bits
    huff = None
    coding = ROOT / "results" / "route_id_coding.json"
    if coding.exists():
        s16 = json.loads(coding.read_text(encoding="utf-8"))["summary"]
        hbits = s16["huffman16_bits"] + s16["table_bits"]
        huff = {"bits_per_weight": round(hbits, 4), "rows": []}
        for context in CONTEXTS:
            for bw in (hbm1, hbm4):
                r = run(cfg, lins, head, tiles=4096, context=context, batch=1, unit="as built",
                        port_as_built=False, design="main", bw_GBps=bw, clock_hz=clock,
                        bits=hbits)  # fmt: skip
                huff["rows"].append({k: r[k] for k in ("context", "weights_from",
                                                      "tok_s_one_sequence", "bound")})  # fmt: skip
    report = {
        "description": __doc__.split("\n\n")[0],
        "computed": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MODELLED (measured per-weight statistics, RTL cycle fits and layer "
        "unit costs carried to a 32B model's shapes; assumed 1 GHz clock and memory "
        "bandwidths, 80 % usable)",
        "model": cfg | p,
        "routes_fit": {k: v for k, v in fit.items() if k != "points"}
        | {"points": [[int(n), int(r)] for n, r in fit["points"]]},
        "largest_codebook": max(
            lin["routes"] for lin in lins + [{"routes": head["distinct_values"]}]
        ),
        "codebook_depth": md.CODEBOOK_DEPTH,
        "coded_bits_per_weight": bits,
        "weights_GB_coded": round(weight_bits / 8 / 1e9, 1),
        "resident_sram_mm2_by_node": {
            node: round(weight_bits / 1e6 / dens)
            for node, dens in md.ASSUMED["sram_Mbit_per_mm2"].items()
        },
        "calibration_gemma3_1b_4096_tiles_resident": {"this_code": calib, "main_design": ref},
        "fpga_14_tiles_63MHz": {
            "s_per_token_compute": round(p["weights_a_token"] / (14 * 63.01e6), 1),
            "card_memory_needed_GB": round(weight_bits / 8 / 1e9, 1),
            "note": "the ECP5 and Acorn boards carry at most 1 GB of DDR3: a 32B model does "
            "not fit; and the layer unit does not fit the FPGA (results/layer_seq_synth_ecp5.json)",
        },
        "cpu_exact_path": cpu_path(p),
        "with_huffman16_route_code": huff,
        "rows": rows,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        if r["tiles"] == 4096 and r["context"] == 1024:
            print(r["design"], "|", r["layer_unit"], r["layer_units"], "|", r["weights_from"],
                  "| B", r["tokens_per_pass"],
                  "|", r["tok_s_one_sequence"], r["tok_s_aggregate"], r["bound"])  # fmt: skip
    print("calibration", report["calibration_gemma3_1b_4096_tiles_resident"])
    print(
        "codebook",
        report["largest_codebook"],
        "GB",
        report["weights_GB_coded"],
        "CPU",
        report["cpu_exact_path"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
