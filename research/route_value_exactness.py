"""Is every route's rail sum EQUAL to its weight, not just equal after rounding to BF16?

The compiler accepts a route when its float64 rail sum, converted to BF16, gives the weight's
bits (railnet/rails/_compile.py). That conversion truncates, so a sum up to one BF16 ulp away
would pass. The rail-factored linear, Y = sum_r G_r * R_r, computes with the sums themselves,
so it computes exactly the dense product only if every sum equals its weight in real
arithmetic. This checks that for every compiled linear against the checkpoint.

A float64 sum of at most four BF16 values is exact unless their exponents span more than ~45
binades, so a float64 comparison is an exact real-number comparison here.

    python research/route_value_exactness.py --json-out results/route_value_exactness.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from railnet.dtypes.bf16 import bf16_array_to_float32
from railnet.safetensors_reader import read_tensor_raw

ROOT = Path(__file__).resolve().parent.parent
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


def route_values(c) -> np.ndarray:
    """Each codebook entry's rail sum in float64, first term initialising (as the compiler checks it)."""
    vals = np.zeros(c.term_rail.shape[0])
    signed = c.term_sign.astype(np.float64) * c.rails_f64[c.term_rail]
    for g in range(c.term_rail.shape[0]):
        terms = signed[g][c.term_active[g]]
        acc = terms[0] if terms.size else 0.0
        for v in terms[1:]:
            acc = acc + v
        vals[g] = acc
    return vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rnmodel", default=str(ROOT / "compiled.rnmodel"))
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    from railnet.runtime.transformer import RailNetModel

    m = RailNetModel.load(args.rnmodel, source_model=args.model)
    t0 = time.perf_counter()
    total = differ = 0
    worst = 0.0
    tensors = []
    for b in range(m.n_layers):
        for role, c in m._linears[b].items():
            name = f"model.layers.{b}.{'self_attn' if role in ATTN else 'mlp'}.{role}.weight"
            raw, _shape = read_tensor_raw(name, model_file=args.model)
            w = bf16_array_to_float32(np.asarray(raw)).astype(np.float64).reshape(-1)
            wp = route_values(c)[c.route_ids.reshape(-1)]
            bad = wp != w
            n_bad = int(np.count_nonzero(bad))
            if n_bad:
                nz = bad & (w != 0)
                if nz.any():
                    worst = max(
                        worst, float(np.max(np.abs(wp[nz] - w[nz]) / (np.abs(w[nz]) * 2.0**-7)))
                    )
            total += w.size
            differ += n_bad
            tensors.append({"tensor": name, "weights": int(w.size), "route_sum_differs": n_bad})
        print(f"layer {b:>2}: {total:,} weights checked, {differ} differ", flush=True)
        list.__setitem__(m._linears, b, None)  # drop the decoded layer; the list reloads on demand

    result = {
        "weights": total,
        "route_sum_differs_from_weight": differ,
        "max_difference_bf16_ulp": worst,
        "exact_in_real_arithmetic": differ == 0,
        "seconds": round(time.perf_counter() - t0, 1),
        "tensors": tensors,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "tensors"}, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if differ == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
