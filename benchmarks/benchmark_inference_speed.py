"""Benchmark RailNet end-to-end inference and token generation speed.

Measures:
- Prefill / Time to First Token (TTFT)
- Per-token decode latency (ms/token)
- Generation throughput (tokens/second)
Across:
- C++ AVX2 SIMD fp32 (Fast SIMD)
- C++ AVX2 SIMD fp64 (Exact SIMD)
- Dense reference (from safetensors baseline)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def benchmark_generation(
    model, prompt: str, max_new_tokens: int = 5, backend_type: str = "rail"
) -> dict:
    """Run generation with fine-grained per-token timing."""
    from railnet.runtime.generation import _encode, _step_logits

    ids, tok = _encode(model, prompt, None)
    eos_ids = {int(x) for x in (model.config.get("eos_token_id") or [])}

    # Warmup 1 token if needed, or measure directly
    caches: list = [None] * model.n_layers

    # 1. Prefill / TTFT
    t0 = time.perf_counter()
    logits = _step_logits(model, model.embed(ids), caches, 0, backend_type)
    next_tok = int(np.argmax(logits))
    ttft_sec = time.perf_counter() - t0

    out_tokens = [next_tok]
    step_times = []
    pos = len(ids)

    # 2. Decode steps
    while len(out_tokens) < max_new_tokens and next_tok not in eos_ids:
        t_step0 = time.perf_counter()
        logits = _step_logits(model, model.embed([next_tok]), caches, pos, backend_type)
        next_tok = int(np.argmax(logits))
        t_step = time.perf_counter() - t_step0

        step_times.append(t_step)
        out_tokens.append(next_tok)
        pos += 1

    total_time_sec = ttft_sec + sum(step_times)
    decode_time_sec = sum(step_times)
    decode_tokens = len(step_times)
    tok_per_sec = (decode_tokens / decode_time_sec) if decode_time_sec > 0 else 0.0

    text = None
    if tok is not None:
        try:
            text = tok.decode(out_tokens)
        except Exception:
            pass

    return {
        "prompt": prompt,
        "prompt_tokens_count": len(ids),
        "generated_tokens_count": len(out_tokens),
        "generated_text": text,
        "ttft_ms": round(ttft_sec * 1000.0, 2),
        "mean_decode_step_ms": round(float(np.mean(step_times) * 1000.0), 2) if step_times else 0.0,
        "decode_tokens_per_sec": round(tok_per_sec, 2),
        "total_time_sec": round(total_time_sec, 3),
        "step_times_ms": [round(s * 1000.0, 2) for s in step_times],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark RailNet inference throughput and latency"
    )
    parser.add_argument("--artifact", default=str(ROOT / "compiled.rnmodel"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=5)
    parser.add_argument("--out", default=str(ROOT / "results/inference_speed_benchmark.json"))
    parser.add_argument("--include-dense", action="store_true", default=True)
    args = parser.parse_args()

    from railnet.runtime.transformer import RailNetModel

    print("=" * 80)
    print("  RailNet Inference & Token Generation Benchmark")
    print("=" * 80)
    print(f"Artifact: {args.artifact}")
    print(f"Prompt:   {args.prompt!r}")
    print(f"Tokens:   {args.tokens}")
    print("-" * 80)

    results = {}

    # Mode 1: C++ AVX2 FP32 (Fast SIMD)
    print("[1/3] Benchmarking C++ AVX2 (fp32 - Fast SIMD) ...", flush=True)
    m_fp32 = RailNetModel.load(args.artifact, backend="auto", precision="fp32")
    res_fp32 = benchmark_generation(
        m_fp32, args.prompt, max_new_tokens=args.tokens, backend_type="rail"
    )
    results["cpp_avx2_fp32"] = res_fp32
    print(
        f"      TTFT: {res_fp32['ttft_ms']} ms | Decode: {res_fp32['mean_decode_step_ms']} ms/tok "
        f"({res_fp32['decode_tokens_per_sec']} tok/s) | Output: {res_fp32['generated_text']!r}",
        flush=True,
    )

    # Mode 2: C++ AVX2 FP64 (Exact SIMD)
    print("[2/3] Benchmarking C++ AVX2 (fp64 - Exact Order) ...", flush=True)
    m_fp64 = RailNetModel.load(args.artifact, backend="auto", precision="fp64")
    res_fp64 = benchmark_generation(
        m_fp64, args.prompt, max_new_tokens=args.tokens, backend_type="rail"
    )
    results["cpp_avx2_fp64"] = res_fp64
    print(
        f"      TTFT: {res_fp64['ttft_ms']} ms | Decode: {res_fp64['mean_decode_step_ms']} ms/tok "
        f"({res_fp64['decode_tokens_per_sec']} tok/s) | Output: {res_fp64['generated_text']!r}",
        flush=True,
    )

    # Mode 3: Dense Safetensors reference baseline
    if args.include_dense:
        print("[3/3] Benchmarking Dense Baseline (reference) ...", flush=True)
        safetensors_path = ROOT / "model_data/model.safetensors"
        if safetensors_path.exists():
            m_dense = RailNetModel.from_source(str(safetensors_path))
            res_dense = benchmark_generation(
                m_dense, args.prompt, max_new_tokens=args.tokens, backend_type="dense"
            )
            results["dense_reference"] = res_dense
            print(
                f"      TTFT: {res_dense['ttft_ms']} ms | Decode: {res_dense['mean_decode_step_ms']} ms/tok "
                f"({res_dense['decode_tokens_per_sec']} tok/s) | Output: {res_dense['generated_text']!r}",
                flush=True,
            )
        else:
            print("      safetensors not found, skipping dense baseline")

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved inference benchmark report to: {out_file}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
