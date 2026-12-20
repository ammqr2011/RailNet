"""One of Table V's residual outputs, worked exactly: where 32-bit block-fixed activations and
an exact Stage B still land on other BF16 bits than the float64 CPU path.

The exact tile is exact for the activations it is given (Proposition 1): the dot product of
the checkpoint's weights with the 32-bit block-fixed activations q_i 2^e, rounded once. Table V
compares it with the CPU path, which multiplies the same weights by the float64 activations
x_i themselves. The two differ only by the activation conversion, sum_i w_i (q_i 2^e - x_i),
and that difference can carry an output across a BF16 rounding boundary. This script finds
such an output on the paper's data (Gemma 3 1B, prompt "The capital of France is", the
up_proj of layers 0 and 25) and evaluates both dot products in exact rational arithmetic.

    python3.13 research/table5_example.py --out results/table5_example.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))


def rne32(v: Fraction) -> float:
    """The float32 nearest to the exact rational v (ties to even), as a Python float."""
    if v == 0:
        return 0.0
    s = -1 if v < 0 else 1
    a = abs(v)
    e = math.floor(math.log2(a.numerator) - math.log2(a.denominator))
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    e = max(e, -126)
    ulp = Fraction(2) ** (e - 23)
    q, r = divmod(a, ulp)
    q = int(q)
    if r * 2 > ulp or (r * 2 == ulp and q % 2):
        q += 1
    return s * float(q * ulp)


def bf16_key(f32: float) -> str:
    """The comparison key of the study: the float32's top 16 bits (BF16 by truncation)."""
    return f"0x{int(np.array([f32], np.float32).view(np.uint32)[0]) >> 16:04x}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiled", default=str(ROOT / "compiled"))
    ap.add_argument("--model", default=str(ROOT / "model_data_gemma3_1b" / "model.safetensors"))
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--layers", default="0,25")
    ap.add_argument("--out", default=str(ROOT / "results" / "table5_example.json"))
    a = ap.parse_args()

    import bf16_datapath_study as st

    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.runtime.linear import rail_linear_batch
    from railnet.runtime.transformer import RailNetModel
    from railnet.safetensors_reader import read_tensor_raw

    m = RailNetModel.load(a.compiled, source_model=a.model)
    m.lean = True
    ids = list(m.get_tokenizer().encode(a.prompt).ids)
    layers = [int(v) for v in a.layers.split(",")]
    acts = st.capture(m, ids, set(layers))
    found = []
    for b in layers:
        c = m._linears[b]["up_proj"]
        x = acts[(b, "up_proj")]
        ref = rail_linear_batch(x, c, backend="auto", precision="fp64")
        deq, qs = [], []
        for v in x:
            q, scale = st.to_block_fixed(v, 32)
            qs.append((q, scale))
            deq.append(q * scale)
        fix = rail_linear_batch(np.stack(deq), c, backend="auto", precision="fp64")
        mism = np.argwhere(st.bf16_bits(ref) != st.bf16_bits(fix))
        raw, shape = read_tensor_raw(f"model.layers.{b}.mlp.up_proj.weight", model_file=a.model)
        w = bf16_array_to_float32(raw).reshape(shape).astype(np.float64)
        for t, j in mism:
            t, j = int(t), int(j)
            q, scale = qs[t]
            wf = [Fraction(float(v)) for v in w[j]]
            xf = [Fraction(float(v)) for v in x[t]]
            true = sum(wi * xi for wi, xi in zip(wf, xf))
            card = sum(wi * Fraction(int(qi)) for wi, qi in zip(wf, q)) * Fraction(scale)
            d = [wi * (Fraction(int(qi)) * Fraction(scale) - xi) for wi, qi, xi in zip(wf, q, xf)]
            order = sorted(range(len(d)), key=lambda i: -abs(d[i]))[:3]
            t32, c32 = rne32(true), rne32(card)
            # the BF16 boundary between them: the smallest float32 with the larger key
            hi = max(t32, c32)
            boundary = float(
                np.array(
                    [int(np.array([hi], np.float32).view(np.uint32)[0]) >> 16 << 16], np.uint32
                ).view(np.float32)[0]
            )
            found.append(
                {
                    "layer": b,
                    "tensor": "up_proj",
                    "token_position": t,
                    "output_row": j,
                    "inputs": len(wf),
                    "activation_scale_log2": int(round(math.log2(scale))),
                    "max_abs_activation": float(np.max(np.abs(x[t]))),
                    "exact_dot_float64_activations": float(true),
                    "exact_dot_block_fixed_activations": float(card),
                    "difference_from_conversion": float(card - true),
                    "relative_difference": float((card - true) / true) if true else None,
                    "float32_rne": {"cpu_reference": t32, "card": c32},
                    "bf16_keys": {"cpu_reference": bf16_key(t32), "card": bf16_key(c32)},
                    "bf16_boundary_between_them": boundary,
                    "largest_conversion_contributions": [
                        {
                            "input": i,
                            "x": float(x[t][i]),
                            "q": int(q[i]),
                            "x_after_conversion": float(Fraction(int(q[i])) * Fraction(scale)),
                            "weight": float(w[j][i]),
                            "contribution": float(d[i]),
                        }
                        for i in order
                    ],
                }
            )
            print(json.dumps(found[-1])[:600], flush=True)
    out = {
        "description": "Table V's residual outputs at BF16 granularity, evaluated exactly: the CPU path's dot "
        "product with float64 activations against the exact tile's with 32-bit block-fixed "
        "activations (both in exact rational arithmetic, each rounded once to float32).",
        "prompt": a.prompt,
        "layers": layers,
        "outputs": found,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("->", a.out, len(found), "outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
