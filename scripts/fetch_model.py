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


def merge_shards(shards: list[Path], out: Path) -> dict:
    """The shards' tensors as one safetensors file, each tensor's bytes as stored."""
    entries, sources = {}, []
    offset = 0
    for shard in shards:
        header, base = _header(shard)
        for name, meta in header.items():
            if name == "__metadata__":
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
        for shard, start, n in sources:
            with open(shard, "rb") as src:
                src.seek(start)
                left = n
                while left:
                    chunk = src.read(min(left, 1 << 24))
                    f.write(chunk)
                    left -= len(chunk)
    return {"tensors": len(entries), "bytes": offset}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo", help="e.g. Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("out", help="the directory, e.g. model_data_qwen2_5_1_5b")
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
            info = merge_shards(shards, target)
            for shard in shards:
                shard.unlink()
            print(f"merged {len(files)} shards: {info['tensors']} tensors, {info['bytes']} bytes")
        else:
            _get(args.repo, "model.safetensors", target)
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
