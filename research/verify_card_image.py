"""Verify a card image against its source checkpoint.

Opens the image (header checksum + every section's SHA-256), then for each
chosen linear decodes every int8 weight from rails + codebook + index and
requires it to equal an independent per-row int8 quantization of the BF16
checkpoint weight, and the stored scales to match.

Run: python research/verify_card_image.py scratch/gemma3_1b.rncard [--all]
Writes results/card_image_verification.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--model", default=str(ROOT / "model_data" / "model.safetensors"))
    ap.add_argument("--all", action="store_true", help="every tensor (default: layers 0 and 25)")
    ap.add_argument("--out", default=str(ROOT / "results" / "card_image_verification.json"))
    args = ap.parse_args()

    from railnet.artifacts.card_image import CardImage
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.safetensors_reader import read_tensor_raw

    t0 = time.perf_counter()
    img = CardImage(args.image)  # verifies header + all section hashes
    verify_s = time.perf_counter() - t0
    names = (
        img.names if args.all else [n for n in img.names if ".layers.0." in n or ".layers.25." in n]
    )
    checked, weights, mismatched = 0, 0, []
    for name in names:
        layer = img.layer(name)
        raw, shape = read_tensor_raw(name, model_file=args.model)
        w = bf16_array_to_float32(raw).reshape(shape).astype(np.float64)
        s = np.max(np.abs(w), axis=1) / 127.0
        s[s == 0] = 1.0
        want = np.clip(np.round(w / s[:, None]), -128, 127).astype(np.int64)
        ok = np.array_equal(layer.int8_weights(), want) and np.allclose(
            layer.scale, s, rtol=0, atol=0
        )
        checked += 1
        weights += want.size
        if not ok:
            mismatched.append(name)
    report = {
        "image": str(Path(args.image).name),
        "measured": time.strftime("%Y-%m-%d"),
        "bytes": Path(args.image).stat().st_size,
        "tensors_in_image": len(img.names),
        "sections_verified_sha256": len(img.header["sections"]),
        "verify_seconds": round(verify_s, 1),
        "tensors_decoded": checked,
        "weights_decoded": weights,
        "mismatched_tensors": mismatched,
        "ok": not mismatched,
        "quantization": img.header["quantization"],
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
