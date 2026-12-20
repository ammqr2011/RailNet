"""Rails a tensor, chosen by energy: real tensors of several models at 128 and 256 rails.

CLM-112 measured, at the gate level, what one Stage A route term and one Stage B rail cost
(`results/gate_level_energy_ab.json`, per-op switched capacitance). A tensor with rows of K
inputs at R rails then costs, per weight,

    E(R) = t(R) * E_a + (R / K) * E_b        (t(R): its route terms a weight at R rails)

and fewer rails trade more terms (t grows) for fewer Stage B rails. Setting
E(128) = E(256) gives a row length below which 128 rails cost less:

    K* = 128 * E_b / ((t(128) - t(256)) * E_a)

This compiles real tensors (first, middle and last layer of each model) at 128 and 256
rails, measures t and exactness at each, and compares three policies over the tensors:
every tensor at 256 (today), the per-tensor optimum, and a rule on K alone (128 when
K < K*, 256 when 128 is not exact). It also reports what 128 rails do to the rest of the
tile: half the rail accumulators (SRAM), more Stage A read-modify-writes (t), and a Stage B
walk of 128 rails instead of 256.

MEASURED: exactness and route terms (the compiler on real BF16 tensors). MODELLED: energy
(CLM-112's per-op energies; memory not counted).

    python3.13 research/rail_choice_energy.py --out results/rail_choice_energy.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MODELS = {
    "SmolLM2-135M": "model_data_smollm2_135m/model.safetensors",
    "Gemma 3 270M": "model_data_gemma3_270m/model.safetensors",
    "Qwen3-0.6B": "model_data_qwen3_0_6b/model.safetensors",
}
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def layer_tensors(model_file: str, layers_wanted: str) -> list[str]:
    from railnet.safetensors_reader import read_header

    header, _ = read_header(model_file)
    n = 1 + max(int(k.split(".")[2]) for k in header if k.startswith("model.layers."))
    picks = (
        sorted({0, n // 2, n - 1})
        if layers_wanted == "ends"
        else [int(x) for x in layers_wanted.split(",")]
    )
    return [
        f"model.layers.{i}.{'self_attn' if p in PROJ[:4] else 'mlp'}.{p}.weight"
        for i in picks
        for p in PROJ
        if f"model.layers.{i}.{'self_attn' if p in PROJ[:4] else 'mlp'}.{p}.weight" in header
    ]


def compile_terms(raw, fmt, shape, rails: int, name: str):
    from railnet.compiler.compiler import RailNetCompiler

    comp = RailNetCompiler(model="generic", default_dtype=fmt)
    try:
        t = comp.compile_tensor(raw, dtype=fmt, rails=rails, max_terms=3, name=name, shape=shape)
    except RuntimeError:
        return None
    ids = np.asarray(t.route_ids).reshape(-1)
    uniq, counts = np.unique(ids, return_counts=True)
    tw = np.array([len(t.routes[int(u)]) for u in uniq])
    return float((tw * counts).sum() / counts.sum())


def compare_compiled(dirs: list[str], energy_path: str) -> dict:
    """Whole models: the same checkpoint compiled under two rail policies, every linear
    (MEASURED: rails, terms a weight; MODELLED: energy at CLM-112's per-op energies)."""
    sys.path.insert(0, os.path.dirname(__file__))
    import main_design as md

    per = json.load(open(energy_path))["models"]["per_op"]
    out = {}
    for d in dirs:
        lins = md.model_linears(__import__("pathlib").Path(d))
        w = np.array([lin["out"] * lin["in"] for lin in lins], dtype=np.float64)
        terms = np.array(
            [np.dot(lin["weights_by_terms"], [1, 2, 3]) for lin in lins], dtype=np.float64
        )
        stage_b = np.array([lin["out"] * lin["rails"] for lin in lins], dtype=np.float64)
        t = float(terms.sum() / w.sum())
        b = float(stage_b.sum() / w.sum())
        e = t * per["rail_a"] + b * per["rail_b"]
        rails = sorted({lin["rails"] for lin in lins})
        out[d] = {
            "linears": len(lins),
            "rails": rails,
            "terms_per_weight": round(t, 4),
            "stage_b_ops_per_weight": round(b, 4),
            "energy_per_weight": round(e, 1),
            "vs_dense_exact": round(e / per["dense_exact"], 3),
            "vs_dense_bf16": round(e / per["dense_bf16"], 3),
            "rail_accumulator_bits_per_lane_group": max(rails) * 48 * 3,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", action="append", default=[], help="name=path (default: three small models)"
    )
    ap.add_argument("--layers", default="ends", help="'ends' (first, middle, last) or a comma list")
    ap.add_argument("--energy", default="results/gate_level_energy_ab.json")
    ap.add_argument("--out", default="results/rail_choice_energy.json")
    ap.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="compiled model dirs to compare whole (writes only that comparison to --out)",
    )
    a = ap.parse_args()
    if a.compare:
        res = {
            "description": "Whole models compiled under different rail policies: every linear's rails and terms "
            "a weight (MEASURED), energy a weight at CLM-112's per-op energies (MODELLED).",
            "compiled": compare_compiled(a.compare, a.energy),
        }
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res["compiled"], indent=1))
        return 0
    models = dict(m.split("=", 1) for m in a.model) if a.model else MODELS

    from railnet.safetensors_reader import read_tensor_bits

    per = json.load(open(a.energy))["models"]["per_op"]
    ea, eb, ed, ebf = per["rail_a"], per["rail_b"], per["dense_exact"], per["dense_bf16"]
    t0 = time.perf_counter()
    rows = []
    for model, path in models.items():
        if not os.path.exists(path):
            print(f"skip {model}: {path} missing", flush=True)
            continue
        for name in layer_tensors(path, a.layers):
            raw, shape, fmt = read_tensor_bits(name, model_file=path)
            out_f, k = int(shape[0]), int(shape[1])
            s = time.perf_counter()
            t = {r: compile_terms(raw, fmt, (out_f, k), r, name) for r in (128, 256)}
            e = {r: (t[r] * ea + r / k * eb) if t[r] is not None else None for r in (128, 256)}
            best = min((r for r in e if e[r] is not None), key=lambda r: e[r])
            row = {
                "model": model,
                "tensor": name,
                "K": k,
                "rows": out_f,
                "weights": out_f * k,
                "distinct_values": int(np.unique(np.asarray(raw, np.uint16)).size),
                "terms": {str(r): (round(v, 4) if v is not None else None) for r, v in t.items()},
                "energy_per_weight": {
                    str(r): (round(v, 1) if v is not None else None) for r, v in e.items()
                },
                "best_rails": best,
                "s": round(time.perf_counter() - s, 1),
            }
            if t[128] is not None and t[256] is not None and t[128] > t[256]:
                row["k_star"] = round(128 * eb / ((t[128] - t[256]) * ea))
            rows.append(row)
            print(
                json.dumps(
                    {k_: row[k_] for k_ in ("model", "tensor", "K", "terms", "best_rails", "s")}
                ),
                flush=True,
            )

    # K* from the tensors themselves: the row length where the two costs meet (median)
    ks = [r["k_star"] for r in rows if "k_star" in r]
    k_star = float(np.median(ks)) if ks else 128 * eb / (0.29 * ea)

    def policy_energy(choose) -> dict:
        tot_w = tot_e = acc_bits = rmw = 0.0
        by_model: dict = {}
        for r in rows:
            rails = choose(r)
            e = r["energy_per_weight"][str(rails)]
            w = r["weights"]
            tot_w += w
            tot_e += e * w
            rmw += r["terms"][str(rails)] * w
            acc_bits += rails * 48 * 3
            m = by_model.setdefault(r["model"], [0.0, 0.0])
            m[0] += w
            m[1] += e * w
        return {
            "energy_per_weight": round(tot_e / tot_w, 1),
            "vs_dense_exact": round(tot_e / tot_w / ed, 3),
            "vs_dense_bf16": round(tot_e / tot_w / ebf, 3),
            "stage_a_terms_per_weight": round(rmw / tot_w, 4),
            "rail_accumulator_bits_per_tensor_mean": round(acc_bits / len(rows)),
            "by_model_vs_dense_bf16": {m: round(v[1] / v[0] / ebf, 3) for m, v in by_model.items()},
            "by_model_vs_dense_exact": {m: round(v[1] / v[0] / ed, 3) for m, v in by_model.items()},
        }

    def rule(r):
        return 128 if r["K"] < k_star and r["terms"]["128"] is not None else 256

    policies = {
        "all_256": policy_energy(lambda r: 256),
        "per_tensor_best": policy_energy(lambda r: r["best_rails"]),
        "rule_k_below_k_star": policy_energy(rule),
    }
    agree = sum(1 for r in rows if rule(r) == r["best_rails"])
    out = {
        "description": "Rails a tensor by energy: real tensors compiled at 128 and 256 rails (exactness and route "
        "terms MEASURED), energy per weight from CLM-112's gate-level per-op energies (MODELLED).",
        "evidence_tier": "MEASURED (compiler: exactness, terms a weight) / MODELLED (energy, memory not counted)",
        "per_op_energy": per,
        "k_star": round(k_star),
        "k_star_range": [min(ks), max(ks)] if ks else None,
        "rule_matches_best": f"{agree} / {len(rows)}",
        "policies": policies,
        "rows": rows,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(
        json.dumps({k: out[k] for k in ("k_star", "k_star_range", "rule_matches_best")}), flush=True
    )
    print(json.dumps(policies, indent=1))
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
