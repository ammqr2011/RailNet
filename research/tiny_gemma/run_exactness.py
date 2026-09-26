"""Path A (weight-exact) on the random 1M Gemma3: compile and verify end to end.

    py -3 research/tiny_gemma/make_random_gemma.py
    py -3 research/tiny_gemma/run_exactness.py

Same four steps as research/reproduce_gemma.py (compile_model, verify_compiled,
verify_forward, verify_generation), plus the information budget of every
compiled tensor: distinct BF16 values, empirical entropy, rails used.

The model has no tokenizer, so the prompt is a seeded list of token ids, longer
than the sliding window so local and global attention both run.

Writes results/tiny_gemma_repro.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from railnet.compiler.model import compile_model, verify_compiled
from railnet.runtime.transformer import RailNetModel
from railnet.safetensors_reader import read_tensor_raw
from railnet.verification import verify_forward, verify_generation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def entropy_bits(raw: np.ndarray) -> float:
    _, counts = np.unique(raw, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def information_budget(manifest: dict, src: Path) -> dict:
    rows = []
    total_weights = 0
    total_bits = 0.0
    for name, entry in manifest["tensors"].items():
        if entry.get("status") != "PASS":
            continue
        raw, _ = read_tensor_raw(name, model_file=src)
        h = entropy_bits(raw)
        rows.append(
            {
                "tensor": name,
                "weights": int(raw.size),
                "distinct_bf16": int(np.unique(raw).size),
                "entropy_bits_per_weight": round(h, 3),
                "rails": entry["rails"],
            }
        )
        total_weights += raw.size
        total_bits += h * raw.size
    return {
        "compiled_weights": total_weights,
        "mean_entropy_bits_per_weight": round(total_bits / total_weights, 3),
        "stored_bits_per_weight": 16,
        "tensors": rows,
    }


def forward_check(model, prompts: list[list[int]]) -> dict:
    """verify_forward over several prompts, every layer and the full vocabulary."""
    runs = [verify_forward(model, ids, per_layer=True) for ids in prompts]
    hidden = sum(layer["hidden_bf16_mismatch"] for r in runs for layer in r["layers"])
    logits = sum(r["logit_bf16_mismatch"] for r in runs)
    exact = hidden == 0 and logits == 0
    return {
        "prompts": len(runs),
        "logit_bf16_mismatch": logits,
        "hidden_bf16_mismatch": hidden,
        "first_divergent_layers": [r["first_divergent_layer"] for r in runs],
        "verdict": "PASS" if exact else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "model" / "model.safetensors"))
    ap.add_argument("--out", default=str(HERE / "compiled"))
    ap.add_argument("--rails", type=int, default=96)
    ap.add_argument("--terms", type=int, default=4)
    # The compiler's default of 300 basis-learning iterations costs ~50 min per
    # tensor here, yet 3 iterations already cover all ~2500 distinct values of a
    # tensor. Exactness does not rest on this number: every tensor is checked
    # exhaustively and escalates to more rails if any value is left uncovered.
    ap.add_argument("--max-iters", type=int, default=5)
    # The float64 reference kernel; see the note on "auto" in main().
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--prompts", type=int, default=10)
    ap.add_argument("--prompt-len", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    src = Path(args.model).resolve()
    report: dict = {"model": str(src), "out": args.out}

    if not args.skip_compile:
        t0 = time.perf_counter()
        m = compile_model(
            str(src),
            out_dir=args.out,
            rails=args.rails,
            max_terms=args.terms,
            max_iters=args.max_iters,
        )
        report["compile"] = {
            "verdict": m["verdict"],
            "pass_count": m["pass_count"],
            "fail_count": m["fail_count"],
            "seconds": round(time.perf_counter() - t0, 1),
        }

    report["verify_compiled"] = verify_compiled(args.out)
    model = RailNetModel.load(args.out, backend=args.backend)
    if not model.is_fully_compiled:
        report["verdict"] = "INCOMPLETE"
        _write(report)
        return 1

    vocab = int(model.config["vocab_size"])
    rng = np.random.default_rng(args.seed)
    prompts = [
        [int(t) for t in rng.integers(3, vocab, args.prompt_len)] for _ in range(args.prompts)
    ]
    report["prompts"] = prompts

    report["backend"] = args.backend
    report["verify_forward"] = forward_check(model, prompts)
    report["verify_generation"] = verify_generation(
        model, prompts[0], max_new_tokens=args.max_new_tokens
    )
    # Informational only. "auto" picks the C++ SIMD kernel at float32 when it is
    # built; its rounding reaches the BF16 bits of small hidden values, which is
    # a property of that kernel, not of the rail representation.
    if args.backend != "auto":
        report["auto_backend_forward"] = forward_check(
            RailNetModel.load(args.out, backend="auto"), prompts
        )
    report["information_budget"] = information_budget(model.manifest, src)

    # Weight-exact means every layer, not only the final logits.
    report["verdict"] = (
        "PASS"
        if report["verify_compiled"]["ok"]
        and report["verify_forward"]["verdict"] == "PASS"
        and report["verify_generation"]["verdict"] == "PASS"
        else "FAIL"
    )
    _write(report)
    return 0 if report["verdict"] == "PASS" else 1


def _write(report: dict) -> None:
    out = ROOT / "results" / "tiny_gemma_repro.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "information_budget"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    raise SystemExit(main())
