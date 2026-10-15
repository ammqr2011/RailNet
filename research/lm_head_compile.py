"""Compile Gemma3 1B's LM head (the tied embedding, 262,144 x 1,152) for the card and check it.

``compile_model(..., lm_head=True)`` was killed at 10.5 GB of resident memory: the compact
relabeling sorted all 302 M route ids (np.unique) and the bit packing built a byte per bit
(3.9 GB). Both now run in bounded chunks (railnet/artifacts/route_packing.py). This compiles
the head alone, records the compile's peak resident memory and wall time, then reads the
artifact back and compares every weight's value with the checkpoint's BF16 bits.

    python research/lm_head_compile.py --model model_data/model.safetensors \
        --out compiled_lmhead --json results/lm_head_compile.json

Evidence tier: MEASURED (CPU, real checkpoint).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _peak_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)  # kB on Linux


def main() -> int:
    from railnet.artifacts.migrate import _rail_values, _route_value_table
    from railnet.artifacts.route_packing import load_route_ids
    from railnet.compiler.model import compile_model, read_tensor_bits

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="model_data/model.safetensors")
    ap.add_argument("--out", default="compiled_lmhead")
    ap.add_argument("--json", default="results/lm_head_compile.json")
    args = ap.parse_args()
    out = Path(args.out)

    t0 = time.perf_counter()
    report = compile_model(
        args.model, out_dir=str(out), rails=256, max_terms=3, only="__no_layer__", lm_head=True
    )
    compile_s = time.perf_counter() - t0
    compile_peak = _peak_gb()
    name, entry = next((n, e) for n, e in report["tensors"].items() if e.get("role") == "lm_head")

    # every weight's value from the artifact (its rails and routes, through its packed route
    # ids) against the checkpoint's bits
    art = json.loads((out / entry["artifact"]).read_text())
    keys, values = _route_value_table(art["routes"], _rail_values(art))
    table_bits = (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    exact_table = np.array_equal(
        (table_bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64), values
    )
    ids = load_route_ids(out, entry).reshape(-1)
    raw, shape, fmt = read_tensor_bits(name, model_file=args.model)
    raw = np.asarray(raw).reshape(-1)
    step = 1 << 24
    mismatched = sum(
        int(np.count_nonzero(table_bits[ids[s : s + step]] != raw[s : s + step]))
        for s in range(0, raw.size, step)
    )
    result = {
        "description": "Gemma3 1B's LM head compiled for the card in bounded memory, every "
        "weight checked against the checkpoint",
        "evidence_tier": "MEASURED (CPU, real checkpoint)",
        "measured": time.strftime("%Y-%m-%d"),
        "tensor": name,
        "shape": [int(d) for d in shape],
        "format": fmt,
        "verdict": report["verdict"],
        "rails": int(entry["rails"]),
        "distinct_values": int(keys.size),
        "route_bit_width": int(entry["route_bit_width"]),
        "route_map_bytes": (out / entry["route_map"]).stat().st_size,
        "compile_wall_s": round(compile_s, 1),
        "compile_peak_rss_gb": compile_peak,
        "before": "killed at 10.5 GB resident (np.unique over 302 M ids, a byte per packed bit)",
        "weights": int(raw.size),
        "rail_sums_are_bf16_values": bool(exact_table),
        "mismatched_weights": mismatched,
    }
    Path(args.json).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0 if mismatched == 0 and exact_table and report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
