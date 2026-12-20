"""Every compiled model at once: what RailNet's exactness costs and gives, model by model.

For each model of the campaign (``MODELS``: its checkpoint in ``model_data_<name>``, its
compile in ``compiled_<name>``) whose compile passed, from the artifacts and the results the
campaign wrote:

* **the model**: family, parameters, layers, widths, vocabulary;
* **the compile** (MEASURED, the artifact): linears, rails, distinct BF16 values a linear
  (its routes: the codebook it needs), route terms a weight (1 / 2 / 3), the route ids'
  entropy (bits of information a weight against BF16's 16), the LM head's distinct values,
  the compile's time on this machine;
* **exactness** (MEASURED, research/second_model_family.py): weights decoded to the
  checkpoint's own bits, logits and every layer's hidden state against the dense reference
  (BF16 bits), greedy generation, chat prompts served together and alone;
* **faithfulness** (MEASURED, research/crosscheck_hf.py): RailNet's float64 reference against
  Hugging Face transformers -- argmax, greedy continuation, logit cosine;
* **the card** (MODELLED, research/scale_32b.py's model from the compiled linears): one
  sequence's tokens a second on 4,096 tiles at 1 GHz, weights resident or read from one HBM3
  stack, the layer unit as built;
* **the card RTL** (SIMULATED), where a whole decode step was run on it.

    python research/model_campaign_stats.py -> results/model_campaign.json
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
sys.path.insert(0, str(ROOT / "research"))

# the campaign queue's compile times (compile_time_<name>.json), if given (--times)
CAMPAIGN: Path | None = None

# name, Hugging Face repository, checkpoint directory, compile directory
MODELS = [
    ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M-Instruct", None, None),
    ("gemma3_270m", "google/gemma-3-270m-it", None, None),
    ("smollm2_360m", "HuggingFaceTB/SmolLM2-360M-Instruct", None, None),
    ("qwen2_5_0_5b", "Qwen/Qwen2.5-0.5B-Instruct", "model_data_qwen", "compiled_qwen"),
    ("qwen3_0_6b", "Qwen/Qwen3-0.6B", None, None),
    ("gemma3_1b", "google/gemma-3-1b-it", "model_data_gemma3_1b", "compiled"),
    ("tinyllama_1_1b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", None, None),
    ("llama3_2_1b", "meta-llama/Llama-3.2-1B-Instruct", None, None),
    ("qwen2_5_1_5b", "Qwen/Qwen2.5-1.5B-Instruct", None, None),
    ("r1_distill_qwen_1_5b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", None, None),
    ("smollm2_1_7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", None, None),
    ("qwen3_1_7b", "Qwen/Qwen3-1.7B", None, None),
    ("qwen2_5_3b", "Qwen/Qwen2.5-3B-Instruct", None, None),
    ("llama3_2_3b", "meta-llama/Llama-3.2-3B-Instruct", None, None),
    ("gemma3_4b", "google/gemma-3-4b-it", None, None),
    ("mistral_7b", "mistralai/Mistral-7B-Instruct-v0.3", None, None),
]
# results an earlier run wrote under another name
E2E_ALIASES = {"qwen2_5_0_5b": "qwen2_5_0_5b_end_to_end.json"}
RTL_STEPS = {
    "qwen2_5_0_5b": [
        "rtl_token_on_card_verilator_qwen.json",
        "rtl_token_on_card_verilator_qwen_kv.json",
    ],  # fmt: skip
    "gemma3_1b": ["rtl_token_on_card_verilator_wide.json", "rtl_token_on_card_verilator.json"],
}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _family(cfg: dict) -> str:
    t = str(cfg.get("model_type", "")).lower()
    return {"gemma3_text": "gemma3", "qwen2": "qwen2", "qwen3": "qwen3", "llama": "llama"}.get(t, t)


def _card_cfg(name: str, cfg: dict) -> dict:
    """The model's shape in research/scale_32b.py's terms."""
    fam = _family(cfg)
    heads = int(cfg["num_attention_heads"])
    return {
        "name": name,
        "hidden": int(cfg["hidden_size"]),
        "inter": int(cfg["intermediate_size"]),
        "layers": int(cfg["num_hidden_layers"]),
        "heads": heads,
        "kv_heads": int(cfg.get("num_key_value_heads", heads)),
        "head_dim": int(cfg.get("head_dim") or cfg["hidden_size"] // heads),
        "vocab": int(cfg["vocab_size"]),
        "tied": bool(cfg.get("tie_word_embeddings", fam == "gemma3")),
        "norms": 4 if fam == "gemma3" else 2,
        "qk_norm": fam in ("gemma3", "qwen3"),
        "window": cfg.get("sliding_window") if fam == "gemma3" else None,
        "global_every": int(
            cfg.get("sliding_window_pattern") or cfg.get("_sliding_window_pattern") or 1
        )
        if fam == "gemma3"
        else 1,
    }


def _entropy_bits(artifact: Path, manifest: dict) -> dict:
    """The route ids' order-0 entropy, a tensor at a time, weighted by weights: the
    information a weight carries once its tensor's distinct values are known."""
    from railnet.artifacts.route_packing import load_route_ids

    bits, n = 0.0, 0
    for e in manifest.values():
        if e.get("status") != "PASS" or e.get("layer") is None:
            continue
        ids = np.asarray(load_route_ids(artifact, e)).ravel()
        counts = np.bincount(ids)
        p = counts[counts > 0] / ids.size
        bits += float(-(p * np.log2(p)).sum()) * ids.size
        n += ids.size
    return {"entropy_bits_per_weight": round(bits / n, 4) if n else None, "weights": n}


def model_row(name: str, repo: str, data: Path, comp: Path, card: bool) -> dict | None:
    import main_design as md
    import scale_32b as sc

    manifest_path = comp / "manifest.json"
    mf = _load(manifest_path)
    if not mf or mf.get("verdict") != "PASS":
        return None
    cfg = _load(data / "config.json")
    fam = _family(cfg)
    ccfg = _card_cfg(name, cfg)
    p = sc.params(ccfg)
    t0 = time.perf_counter()
    lins = md.model_linears(comp)
    tot = np.sum([lin["weights_by_terms"] for lin in lins], axis=0)
    routes = [lin["routes"] for lin in lins]
    if (data / "model.safetensors").exists():
        head = md.lm_head_values(data / "model.safetensors")
    else:  # the checkpoint was deleted after its checks: the compiled LM head has one route a value
        e = next(
            (
                v
                for v in mf["tensors"].values()
                if v.get("role") == "lm_head" and v.get("status") == "PASS"
            ),
            None,
        )
        head = None
        if e is not None:
            art = _load(comp / e["artifact"])
            head = {
                "tensor": "lm_head (compiled)",
                "out": e["shape"][0],
                "in": e["shape"][1],
                "distinct_values": len(art["routes"]) if art else None,
            }
    ent = _entropy_bits(comp, mf["tensors"])
    ctime = _load(CAMPAIGN / f"compile_time_{name}.json") if CAMPAIGN else None
    row = {
        "name": name,
        "repo": repo,
        "family": fam,
        "parameters": p["parameters"],
        "linear_weights": p["linear_weights"],
        "layers": ccfg["layers"],
        "hidden": ccfg["hidden"],
        "heads": f"{ccfg['heads']} / {ccfg['kv_heads']} kv, {ccfg['head_dim']} wide",
        "vocab": ccfg["vocab"],
        "compile": {
            "tensors_pass": mf["pass_count"],
            "tensors_fail": mf["fail_count"],
            "linears": len(lins),
            "rails": sorted({lin["rails"] for lin in lins}),
            "distinct_values_a_linear_mean": round(float(np.mean(routes)), 1),
            "distinct_values_a_linear_max": int(max(routes)),
            "terms_share_1_2_3": (tot / tot.sum()).round(5).tolist(),
            "mean_terms_a_weight": round(float((tot * np.arange(1, 4)).sum() / tot.sum()), 4),
            "three_term_per_row_max": max(lin["three_term_per_row_max"] for lin in lins),
            "lm_head_distinct_values": head["distinct_values"],
            **ent,
            "compile_s": ctime.get("compile_s") if ctime else None,
        },
        "stats_s": None,
    }
    e2e = _load(ROOT / "results" / E2E_ALIASES.get(name, f"{name}_end_to_end.json"))
    if e2e:
        fwd = e2e["forward_vs_dense"]
        row["exactness"] = {
            "all_exact": e2e["all_exact"],
            "weights_checked": e2e["source_check"]["weights_checked"],
            "bf16_bit_mismatches": e2e["source_check"]["bf16_bit_mismatches"],
            "prompts": len(fwd),
            "logits_compared": sum(f["vocab"] for f in fwd),
            "logit_bf16_mismatches": sum(f["logit_bf16_mismatch"] for f in fwd),
            "all_layers_exact": all(f["all_layers_exact"] for f in fwd),
            "greedy_identical": e2e["generation_vs_dense"]["token_sequence_exact"],
            "chats": len(e2e["chats"]),
            "chats_served_same_as_alone": sum(c["served_same_as_alone"] for c in e2e["chats"]),
            "sample_reply": e2e["chats"][0]["reply"][:80],
        }
    xc = _load(ROOT / "results" / f"crosscheck_hf_{name}.json")
    if xc:
        row["hf_faithfulness"] = {
            "verdict": xc["verdict"],
            "argmax": f"{xc['argmax_matches']} / {xc['of']}",
            "greedy": f"{xc['greedy_matches']} / {xc['of']}",
            "min_cosine": xc["min_cosine"],
            "hf_dtype": xc["hf_dtype"],
        }
    if card:  # one sequence, 4,096 tiles, the layer unit as built, context 1,024
        hbm = (
            md.ASSUMED["memories_GBps"]["HBM3 one stack (6.4 Gb/s)"]
            * md.ASSUMED["usable_memory_bandwidth"]
        )
        bits = float(md.load("route_id_entropy.json")["summary"]["card_code_bits"])
        common = dict(context=1024, batch=1, unit="as built", port_as_built=False,
                      design="main", clock_hz=1e9, bits=bits)  # fmt: skip
        res = sc.run(ccfg, lins, head, tiles=4096, bw_GBps=0, **common)
        stream = sc.run(ccfg, lins, head, tiles=4096, bw_GBps=hbm, **common)
        row["card_modelled"] = {
            "tok_s_4096_tiles_resident": res["tok_s_one_sequence"],
            "tok_s_4096_tiles_one_hbm3": stream["tok_s_one_sequence"],
            "bound_resident": res["bound"],
            "bound_hbm3": stream["bound"],
            "weights_GB_coded": round((p["linear_weights"] + p["lm_head_weights"]) * bits / 8e9, 3),
        }
    rtl = []
    for f in RTL_STEPS.get(name, []):
        d = _load(ROOT / "results" / f)
        if d and d.get("steps"):
            rtl.append({
                "file": f,
                "kv_in_card_memory": bool(d.get("kv_in_card_memory")),
                "all_exact": d.get("all_exact"),
                "steps": len(d["steps"]),
                "card_cycles_a_step": d["steps"][0]["card_cycles"],
            })  # fmt: skip
    if rtl:
        row["card_rtl"] = rtl
    row["stats_s"] = round(time.perf_counter() - t0, 1)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "model_campaign.json"))
    ap.add_argument("--only", default="", help="comma-separated names")
    ap.add_argument("--no-card", action="store_true", help="skip the card model")
    ap.add_argument("--times", default=None, help="the campaign queue's directory (compile times)")
    args = ap.parse_args()
    global CAMPAIGN
    CAMPAIGN = Path(args.times) if args.times else None
    out = Path(args.out)
    old = _load(out) or {}
    rows = {r["name"]: r for r in old.get("models", [])}
    for r in rows.values():  # a compile time an earlier run found is kept
        r.setdefault("compile", {})
    only = set(filter(None, args.only.split(",")))
    for name, repo, data, comp in MODELS:
        if only and name not in only:
            continue
        data = ROOT / (data or f"model_data_{name}")
        comp = ROOT / (comp or f"compiled_{name}")
        if not (comp / "manifest.json").exists():
            continue
        row = model_row(name, repo, data, comp, not args.no_card)
        if row:
            rows[name] = row
            print(json.dumps({k: row[k] for k in ("name", "family", "parameters")}
                             | {"exact": row.get("exactness", {}).get("all_exact"),
                                "hf": row.get("hf_faithfulness", {}).get("verdict")}),
                  flush=True)  # fmt: skip
    order = [m[0] for m in MODELS]
    models = sorted(
        rows.values(), key=lambda r: order.index(r["name"]) if r["name"] in order else 99
    )
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED (compiles, CPU exactness, Hugging Face agreement) / "
        "MODELLED (card throughput) / SIMULATED (card RTL steps)",
        "models": models,
        "summary": {
            "models": len(models),
            "families": sorted({r["family"] for r in models}),
            "parameters_total": sum(r["parameters"] for r in models),
            "all_exact": sum(1 for r in models if r.get("exactness", {}).get("all_exact")),
            "checked": sum(1 for r in models if "exactness" in r),
            "weights_checked": sum(
                r.get("exactness", {}).get("weights_checked", 0) for r in models
            ),
            "bf16_bit_mismatches": sum(
                r.get("exactness", {}).get("bf16_bit_mismatches", 0) for r in models
            ),  # fmt: skip
            "logits_compared": sum(
                r.get("exactness", {}).get("logits_compared", 0) for r in models
            ),
            "logit_mismatches": sum(
                r.get("exactness", {}).get("logit_bf16_mismatches", 0) for r in models
            ),  # fmt: skip
            "hf_pass": sum(
                1 for r in models if r.get("hf_faithfulness", {}).get("verdict") == "PASS"
            ),
        },
    }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]), f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
