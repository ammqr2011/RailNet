"""Fetch a Hugging Face checkpoint into ``model_data_<name>/`` as RailNet reads it.

RailNet reads one ``model.safetensors`` (railnet/safetensors_reader.py: a header and mmap
slices). A sharded checkpoint (``model.safetensors.index.json`` and its shards) is written
here as that one file: the shards' tensors under one header, their bytes copied as they are
-- the same bits, nothing converted. The config, generation config and tokenizer files come
along. A gated repository (Gemma, ...) takes the account's token: ``HF_TOKEN`` or
~/.cache/huggingface/token, sent only to huggingface.co in the requests' Authorization
header, never written anywhere. Nothing else is sent.

    python scripts/fetch_model.py Qwen/Qwen2.5-1.5B-Instruct model_data_qwen2_5_1_5b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
SIDE_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def _token() -> str | None:
    import os

    tok = os.environ.get("HF_TOKEN")
    path = Path.home() / ".cache" / "huggingface" / "token"
    if not tok and path.exists():
        tok = path.read_text().strip()
    return tok or None


def _get(repo: str, name: str, dest: Path, required: bool = True) -> bool:
    url = f"{HF}/{repo}/resolve/main/{name}"
    req = urllib.request.Request(url)
    tok = _token()
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    try:
        with urllib.request.urlopen(req) as r, open(dest, "wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f, length=1 << 24)
        return True
    except Exception:
        if required:
            raise
        dest.unlink(missing_ok=True)
        return False


def _header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def merge_shards(shards: list[Path], out: Path, rename=None, drop: bool = False) -> dict:
    """The shards' tensors as one safetensors file, each tensor's bytes as stored;
    ``rename``: a tensor's new name, or None to leave it out. ``drop``: delete each shard
    once its last bytes are copied, so the disk holds the merged file and one shard at most
    beyond the download (a 7B checkpoint peaks near 19 GB instead of 29)."""
    entries, sources = {}, []
    offset = 0
    for shard in shards:
        header, base = _header(shard)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if rename is not None:
                name = rename(name)
                if name is None:
                    continue
            start, end = meta["data_offsets"]
            entries[name] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "data_offsets": [offset, offset + end - start],
            }
            sources.append((shard, base + start, end - start))
            offset += end - start
    blob = json.dumps(entries, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)  # the data starts 8-byte aligned
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        last = {}
        for i, (shard, _start, _n) in enumerate(sources):
            last[shard] = i
        for i, (shard, start, n) in enumerate(sources):
            with open(shard, "rb") as src:
                src.seek(start)
                left = n
                while left:
                    chunk = src.read(min(left, 1 << 24))
                    f.write(chunk)
                    left -= len(chunk)
            if drop and last[shard] == i:
                f.flush()
                Path(shard).unlink(missing_ok=True)
    return {"tensors": len(entries), "bytes": offset}


def _text_rename(name: str) -> str | None:
    """Gemma3ForConditionalGeneration's language model as a text model's tensors."""
    for prefix in ("language_model.model.", "model.language_model."):
        if name.startswith(prefix):
            return "model." + name[len(prefix) :]
    if name in ("language_model.lm_head.weight", "lm_head.weight"):
        return "lm_head.weight"
    return None  # the vision tower and the projector


def _text_config(path: Path) -> None:
    """The text model's config as Gemma3ForCausalLM's (transformers 4.50's keys): the
    checkpoint's text_config over Gemma3TextConfig's defaults, the multimodal config kept
    beside it."""
    cfg = json.loads(path.read_text())
    if "text_config" not in cfg:
        return
    path.with_name("config.multimodal.json").write_text(json.dumps(cfg, indent=1))
    defaults = {  # Gemma3TextConfig's (transformers 4.50)
        "vocab_size": 262208, "num_attention_heads": 8, "num_key_value_heads": 4,
        "head_dim": 256, "query_pre_attn_scalar": 256, "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0, "rope_scaling": None,
        "sliding_window": 4096, "sliding_window_pattern": 6,
        "hidden_activation": "gelu_pytorch_tanh", "max_position_embeddings": 131072,
        "final_logit_softcapping": None, "attn_logit_softcapping": None,
        "attention_bias": False, "attention_dropout": 0.0, "tie_word_embeddings": True,
        "bos_token_id": 2, "pad_token_id": 0, "initializer_range": 0.02,
    }  # fmt: skip
    text = defaults | cfg["text_config"]
    text |= {"model_type": "gemma3_text", "architectures": ["Gemma3ForCausalLM"],
             "eos_token_id": cfg.get("eos_token_id", [1, 106]),
             "torch_dtype": cfg.get("torch_dtype", "bfloat16")}  # fmt: skip
    path.write_text(json.dumps(text, indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo", help="e.g. Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("out", help="the directory, e.g. model_data_qwen2_5_1_5b")
    ap.add_argument("--text-only", action="store_true",
                    help="a multimodal Gemma3 (Gemma3ForConditionalGeneration): only its "
                    "language model, as a text model (gemma3_text, model.* tensors)")  # fmt: skip
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in SIDE_FILES:
        _get(args.repo, name, out / name, required=name == "config.json")
    target = out / "model.safetensors"
    if not target.exists():
        index = out / "model.safetensors.index.json"
        if _get(args.repo, "model.safetensors.index.json", index, required=False):
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            shards = []
            for name in files:
                shard = out / name
                _get(args.repo, name, shard)
                shards.append(shard)
            info = merge_shards(shards, target, _text_rename if args.text_only else None, drop=True)
            for shard in shards:
                shard.unlink(missing_ok=True)
            print(f"merged {len(files)} shards: {info['tensors']} tensors, {info['bytes']} bytes")
        else:
            _get(args.repo, "model.safetensors", target)
            if args.text_only:
                whole = out / "model.whole.safetensors"
                target.rename(whole)
                merge_shards([whole], target, _text_rename)
                whole.unlink()
    if args.text_only:
        _text_config(out / "config.json")
    h = hashlib.sha256()
    with open(target, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    meta = {"repo": args.repo, "sha256_model_safetensors": h.hexdigest(),
            "bytes": target.stat().st_size}  # fmt: skip
    (out / "fetched.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
