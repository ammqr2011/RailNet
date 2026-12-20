"""Multiplies RailNet removes, model by model: 1 - rails / K for every linear row of K inputs.

A dense row of K inputs costs K multiplies; a RailNet row costs one multiply per rail (Stage B),
so the saving depends on the model's row lengths, not on RailNet alone: small models save less,
large ones more. This prints the saving for the linear layers of several open models from their
published shapes (256 rails a tensor, LM head left out), and, where a compile of the model is on
disk, the figure `railnet.analysis.compute_cost` measures on it (LM head included when compiled).

    python3.13 research/mul_reduction_by_model.py --out results/mul_reduction_by_model.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# name: (hidden, intermediate, heads, kv_heads, head_dim, layers) from each model's config.json
SHAPES = {
    "SmolLM2-135M": (576, 1536, 9, 3, 64, 30),
    "Gemma 3 270M": (640, 2048, 4, 1, 256, 18),
    "SmolLM2-360M": (960, 2560, 15, 5, 64, 32),
    "Qwen2.5-0.5B": (896, 4864, 14, 2, 64, 24),
    "Gemma 3 1B": (1152, 6912, 4, 1, 256, 26),
    "Llama 3.2 1B": (2048, 8192, 32, 8, 64, 16),
    "Qwen2.5-3B": (2048, 11008, 16, 2, 128, 36),
    "Gemma 3 4B": (2560, 10240, 8, 4, 256, 34),
    "Llama 3.2 3B": (3072, 8192, 24, 8, 128, 28),
    "Mistral 7B": (4096, 14336, 32, 8, 128, 32),
    "Llama 3.1 8B": (4096, 14336, 32, 8, 128, 32),
    "Qwen2.5-32B": (5120, 27648, 40, 8, 128, 64),
    "Llama 3.1 70B": (8192, 28672, 64, 8, 128, 80),
}
COMPILED = {"SmolLM2-135M": "compiled_smollm2_135m", "Qwen2.5-0.5B": "compiled_qwen"}


def shape_reduction(h, inter, heads, kv, hd, layers, rails=256):
    rows = [
        (heads * hd, h),
        (kv * hd, h),
        (kv * hd, h),
        (h, heads * hd),
        (inter, h),
        (inter, h),
        (h, inter),
    ]
    dense = sum(o * k for o, k in rows)
    rail = sum(o * rails for o, _ in rows)
    return 1 - rail / dense, layers * dense


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mul_reduction_by_model.json")
    ap.add_argument("--no-measure", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    for name, s in SHAPES.items():
        r, w = shape_reduction(*s)
        row = {
            "model": name,
            "hidden": s[0],
            "intermediate": s[1],
            "linear_weights": w,
            "mul_reduction_from_shapes": round(r, 4),
        }
        d = COMPILED.get(name)
        if d and not a.no_measure and os.path.exists(os.path.join(d, "manifest.json")):
            from railnet.analysis.compute import compute_cost

            c = compute_cost(d)["totals"]
            row["measured"] = {
                "compiled_dir": d,
                "mul_reduction": round(c["mul_reduction"], 4),
                "add_ratio": round(c["add_ratio"], 3),
                "total_op_ratio": round(c["total_op_ratio"], 3),
            }
        rows.append(row)
        print(
            f"{name:15s} {100 * r:5.1f} %"
            + (
                f"   measured {100 * row['measured']['mul_reduction']:.1f} %"
                if "measured" in row
                else ""
            )
        )
    out = {
        "description": "Multiplies RailNet removes per model: 1 - rails/K per linear row (256 rails a tensor), "
        "from each model's published shapes; measured with railnet.analysis.compute_cost where compiled.",
        "evidence_tier": "ANALYTICAL (shapes) / MEASURED (compute_cost on a real compile)",
        "rails": 256,
        "note": "Not a constant: small models save ~60-80 %, 7B-70B models 95-97.5 %. Multiplies become adds "
        "(adds rise ~2.1-2.3x). The older '93.6 %' figure does not match the current 256-rail Gemma 3 1B (83.2 % from its shapes).",
        "models": rows,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
