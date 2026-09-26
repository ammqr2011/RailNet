"""Per-layer inference profiling for RailNetModel.

Breaks down forward pass timing by:
- Embedding lookup
- Per-layer: norm, attention (q/k/v/o), MLP (gate/up/down), KV-cache ops
- Final norm + lm_head

Run: python benchmarks/profile_inference.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _now() -> float:
    return time.perf_counter()


def profile_one_forward(model, ids: list[int]) -> dict:
    """Run a single forward pass with per-layer timing."""
    from railnet.transformer import block_forward

    timings: dict = {
        "embed": 0.0,
        "layers": [],
        "final_norm_lm_head": 0.0,
    }

    # 1. Embedding
    t0 = _now()
    h = model.embed(ids)
    timings["embed"] = (_now() - t0) * 1000.0

    # 2. Layers
    caches: list = [None] * model.n_layers
    for b in range(model.n_layers):
        layer_t: dict = {"layer": b, "total_ms": 0.0}
        t_layer = _now()
        h, caches[b] = block_forward(
            h,
            model._norms[b],
            model._rail_backend(b),
            model.ctx,
            cache=caches[b],
            pos_offset=0,
            layer_idx=b,
            biases=model._biases[b],
        )
        layer_t["total_ms"] = (_now() - t_layer) * 1000.0
        timings["layers"].append(layer_t)

    # 3. Final norm + lm_head
    t0 = _now()
    _ = model.logits(h)
    timings["final_norm_lm_head"] = (_now() - t0) * 1000.0

    return timings


def main() -> int:
    from railnet.runtime.transformer import RailNetModel

    print("=" * 80)
    print("  RailNet Inference Profiler (Per-Layer Timing)")
    print("=" * 80)

    artifact = str(ROOT / "compiled.rnmodel")
    prompt_ids = [2, 9259]  # "Hello" tokenized

    # ---- FP32 Fast ----
    print("\n[1/2] Loading model (C++ auto, fp32) ...", flush=True)
    t0 = _now()
    m32 = RailNetModel.load(artifact, backend="auto", precision="fp32")
    print(f"      Loaded in {(_now() - t0) * 1000:.0f} ms", flush=True)

    print("      Running profiled forward pass (fp32) ...", flush=True)
    t0 = _now()
    prof32 = profile_one_forward(m32, prompt_ids)
    total32 = (_now() - t0) * 1000.0
    print(f"      Total: {total32:.0f} ms", flush=True)

    del m32

    # ---- FP64 Exact ----
    print("\n[2/2] Loading model (C++ auto, fp64) ...", flush=True)
    t0 = _now()
    m64 = RailNetModel.load(artifact, backend="auto", precision="fp64")
    print(f"      Loaded in {(_now() - t0) * 1000:.0f} ms", flush=True)

    print("      Running profiled forward pass (fp64) ...", flush=True)
    t0 = _now()
    prof64 = profile_one_forward(m64, prompt_ids)
    total64 = (_now() - t0) * 1000.0
    print(f"      Total: {total64:.0f} ms", flush=True)

    del m64

    # ---- Summary ----
    def summarize(prof: dict, total_ms: float, label: str) -> None:
        layer_times = [layer["total_ms"] for layer in prof["layers"]]
        mean_layer = float(np.mean(layer_times))
        max_layer = float(np.max(layer_times))
        min_layer = float(np.min(layer_times))
        slowest_idx = int(np.argmax(layer_times))
        layers_total = sum(layer_times)

        print(f"\n  --- {label} ---")

        print(f"  Embed:          {prof['embed']:7.1f} ms")
        print(f"  Layers (26):    {layers_total:7.1f} ms total")
        print(f"    mean/layer:   {mean_layer:7.1f} ms")
        print(f"    min/layer:    {min_layer:7.1f} ms  (layer {int(np.argmin(layer_times))})")
        print(f"    max/layer:    {max_layer:7.1f} ms  (layer {slowest_idx})")
        print(f"  Final norm/LM:  {prof['final_norm_lm_head']:7.1f} ms")
        print(f"  TOTAL:          {total_ms:7.1f} ms")

    print("\n" + "=" * 80)
    summarize(prof32, total32, "C++ AVX2 fp32 (Fast SIMD)")
    summarize(prof64, total64, "C++ AVX2 fp64 (Exact Order)")

    report = {
        "fp32": {
            "total_ms": total32,
            "embed_ms": prof32["embed"],
            "final_norm_lm_head_ms": prof32["final_norm_lm_head"],
            "layers": prof32["layers"],
        },
        "fp64": {
            "total_ms": total64,
            "embed_ms": prof64["embed"],
            "final_norm_lm_head_ms": prof64["final_norm_lm_head"],
            "layers": prof64["layers"],
        },
    }
    out = ROOT / "results/inference_profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull per-layer times saved to: {out}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
