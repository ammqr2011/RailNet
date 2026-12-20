"""Special values among the checkpoints' BF16 weights: signed zeros, subnormals, NaN, Inf.

How the compiler treats them (docs/EXACTNESS.md, railnet/rails/codec.py): a -0.0 weight's
route is one +1 term on a -0.0 rail, so its value is -0.0 again; a subnormal weight is a
rail value like any other (Stage B decodes a subnormal rail with exponent 1, its true
scale) as long as the tensor's rails span no more than the 47 binades the exact Stage B
shifts, else the driver refuses the layer; a NaN or Inf weight has no exact route
(``exact()`` requires a finite value) and the tensor fails to compile (manifest status
FAILED, the model's verdict not PASS). This counts each class in every 2-D weight of the
checkpoints on disk and the binades their nonzero values span.

    python research/weight_special_values.py -> results/weight_special_values.json
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "gemma3_270m": "model_data_gemma3_270m",
    "gemma3_1b": "model_data_gemma3_1b",
    "qwen2_5_0_5b": "model_data_qwen",
    "qwen3_0_6b": "model_data_qwen3_0_6b",
    "smollm2_135m": "model_data_smollm2_135m",
    "smollm2_360m": "model_data_smollm2_360m",
}


def scan(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    tot = {"weights": 0, "pos_zero": 0, "neg_zero": 0, "subnormal": 0, "nan": 0, "inf": 0,
           "tensors": 0, "tensors_with_subnormals": 0}  # fmt: skip
    span_max = 0
    for name, meta in header.items():
        if name == "__metadata__" or meta["dtype"] != "BF16" or len(meta["shape"]) != 2:
            continue
        a, b = meta["data_offsets"]
        bits = np.memmap(path, dtype=np.uint16, mode="r", offset=8 + n + a, shape=((b - a) // 2,))
        exp = (bits >> 7) & 0xFF
        mant = bits & 0x7F
        sub = int(np.count_nonzero((exp == 0) & (mant != 0)))
        tot["tensors"] += 1
        tot["weights"] += int(bits.size)
        tot["pos_zero"] += int(np.count_nonzero(bits == 0x0000))
        tot["neg_zero"] += int(np.count_nonzero(bits == 0x8000))
        tot["subnormal"] += sub
        tot["tensors_with_subnormals"] += int(sub > 0)
        tot["nan"] += int(np.count_nonzero((exp == 0xFF) & (mant != 0)))
        tot["inf"] += int(np.count_nonzero((exp == 0xFF) & (mant == 0)))
        live = np.maximum(exp[(bits & 0x7FFF) != 0].astype(np.int64), 1)
        live = live[live < 0xFF]
        if live.size:
            span_max = max(span_max, int(live.max() - live.min()))
    tot["weight_binades_span_max"] = span_max
    return tot


def main() -> int:
    out = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "evidence_tier": "MEASURED (every 2-D BF16 tensor of each checkpoint)",
        "models": {},
    }
    for name, d in MODELS.items():
        files = sorted((ROOT / d).glob("*.safetensors"))
        files = [f for f in files if f.stat().st_size > 1 << 20]
        if not files:
            print(name, "not on disk", flush=True)
            continue
        acc: dict = {}
        for f in files:
            for k, v in scan(f).items():
                acc[k] = (
                    max(acc.get(k, 0), v) if k == "weight_binades_span_max" else acc.get(k, 0) + v
                )
        out["models"][name] = acc
        print(name, acc, flush=True)
    (ROOT / "results" / "weight_special_values.json").write_text(json.dumps(out, indent=1))
    print("-> results/weight_special_values.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
