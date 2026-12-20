"""Rebuild the model campaign's checkpoints and compiled models on a new machine.

The checkpoints (``model_data_<name>/``) and the compiled models (``compiled_<name>/``) are
git-ignored: together about 33 GB, and each is regenerated from Hugging Face. This script
downloads a model's checkpoint with ``scripts/fetch_model.py`` (skipped when it is there),
compiles it as the campaign did (256 rails a tensor, at most 3 route terms, LM head included,
``--resume`` so an interrupted compile continues) and, with ``--verify``, decodes every weight
against the checkpoint's bits.

    python scripts/rebuild_campaign.py --list
    python scripts/rebuild_campaign.py smollm2_135m qwen2_5_0_5b --jobs 4 --verify
    python scripts/rebuild_campaign.py all --jobs 4

Gated repositories (Gemma, Mistral) need the account's Hugging Face token (``HF_TOKEN`` or
~/.cache/huggingface/token) and the model's licence accepted on its page. Compiles are heavy:
run one model at a time on a machine with at least 16 GB of RAM (Mistral 7B: the download takes
about 15 GB of disk, the compiled model 11 GB).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name -> (Hugging Face repository, checkpoint directory, compiled directory, extra compile flags)
MODELS: dict[str, tuple[str, str, str, tuple[str, ...]]] = {
    "smollm2_135m": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "model_data_smollm2_135m",
        "compiled_smollm2_135m",
        (),
    ),
    "smollm2_135m_energy": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "model_data_smollm2_135m",
        "compiled_smollm2_135m_energy",
        ("--rails-policy", "energy"),
    ),
    "gemma3_270m": ("google/gemma-3-270m-it", "model_data_gemma3_270m", "compiled_gemma3_270m", ()),
    "smollm2_360m": (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "model_data_smollm2_360m",
        "compiled_smollm2_360m",
        (),
    ),
    "qwen2_5_0_5b": ("Qwen/Qwen2.5-0.5B-Instruct", "model_data_qwen", "compiled_qwen", ()),
    "qwen3_0_6b": ("Qwen/Qwen3-0.6B", "model_data_qwen3_0_6b", "compiled_qwen3_0_6b", ()),
    "qwen3_0_6b_energy": (
        "Qwen/Qwen3-0.6B",
        "model_data_qwen3_0_6b",
        "compiled_qwen3_0_6b_energy",
        ("--rails-policy", "energy"),
    ),
    "gemma3_1b": ("google/gemma-3-1b-it", "model_data_gemma3_1b", "compiled", ()),
    "tinyllama_1_1b": (
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "model_data_tinyllama_1_1b",
        "compiled_tinyllama_1_1b",
        (),
    ),
    "qwen2_5_1_5b": (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "model_data_qwen2_5_1_5b",
        "compiled_qwen2_5_1_5b",
        (),
    ),
    "qwen3_1_7b": ("Qwen/Qwen3-1.7B", "model_data_qwen3_1_7b", "compiled_qwen3_1_7b", ()),
    "gemma3_4b": ("google/gemma-3-4b-it", "model_data_gemma3_4b", "compiled_gemma3_4b", ()),
    "mistral_7b": (
        "mistralai/Mistral-7B-Instruct-v0.3",
        "model_data_mistral_7b",
        "compiled_mistral_7b",
        (),
    ),
}


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def rebuild(name: str, jobs: int, verify: bool) -> None:
    repo, data_dir, out_dir, extra = MODELS[name]
    ckpt = ROOT / data_dir / "model.safetensors"
    t0 = time.time()
    if not ckpt.exists():
        _run([sys.executable, "scripts/fetch_model.py", repo, data_dir])
    flags = ("--rails-policy", "fixed", "--rails", "256") if not extra else extra
    _run(
        [sys.executable, "-m", "railnet.cli", "compile", str(ckpt.relative_to(ROOT))]
        + ["--out", out_dir, "--lm-head", "--resume", "--jobs", str(jobs), *flags]
    )
    if verify:
        _run([sys.executable, "-m", "railnet.cli", "verify-source", out_dir, "--source", str(ckpt)])
    print(f"{name}: done in {time.time() - t0:.0f} s -> {out_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", nargs="*", help="model names (see --list), or 'all'")
    ap.add_argument("--jobs", type=int, default=2, help="tensors compiled in parallel")
    ap.add_argument("--verify", action="store_true", help="check every weight after compiling")
    ap.add_argument("--list", action="store_true", help="list the models and exit")
    args = ap.parse_args()
    if args.list or not args.models:
        for name, (repo, data_dir, out_dir, extra) in MODELS.items():
            note = " ".join(extra) or "--rails-policy fixed --rails 256"
            print(f"{name:22s} {repo:38s} {data_dir} -> {out_dir}  ({note})")
        return 0
    names = list(MODELS) if args.models == ["all"] else args.models
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        ap.error(f"unknown model(s): {', '.join(unknown)}; see --list")
    for name in names:
        rebuild(name, args.jobs, args.verify)
    return 0


if __name__ == "__main__":
    sys.exit(main())
