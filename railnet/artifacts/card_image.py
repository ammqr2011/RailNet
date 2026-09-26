"""Card image: an INT8-compiled model packed for the RailNet card.

``.rnmodel`` carries RailNet's lossless BF16 model for the CPU runtime. The
card's tile grid is INT8 (W8A16), so it needs a different artifact: for every
linear, the integer rails, the codebook entries of the routes it uses (the
27-bit words the tiles decode), a one-byte-per-weight index into that codebook,
and the dequantization scale(s). ``RailNetPCIeDriver.load_card_image`` loads it
into card memory once per model.

Nothing in it depends on the card's tile count: the driver packs the codebook
indices into its own per-group words at load time. The container is the
``.rnmodel`` v2 layout (magic, version, self-checksummed JSON header,
64-byte-aligned sections each with its own SHA-256), with ``"kind":
"card-int8"`` in the header so the two are never confused.

Quantization: symmetric int8 per output row (the default -- the integer dot
product on the card is the same, the host multiplies each output by its row's
scale) or per tensor. Exact INT8 compilation (``compile_int8_tensor(exact=True)``)
means every int8 weight decodes from its routes exactly; what the image loses
against BF16 is quantization, measured in results/int8_quality.json.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from railnet.artifacts.rnmodel import (
    ALIGN,
    FORMAT_VERSION,
    MAGIC,
    _PREFIX,
    _SectionWriter,
    _canonical,
)

KIND = "card-int8"

__all__ = ["KIND", "CardImage", "CardLayer", "pack_card_image"]


def _codebook_word(rt, key: int) -> int:
    """The 27-bit RouteDecoderInt8 entry for one route of an INT8 RailTensor."""
    word = 0
    for slot, (rail, neg) in enumerate(rt.routes[key]):
        word |= ((int(rail) & 0x7F) | ((1 if neg else 0) << 7) | (1 << 8)) << (9 * slot)
    return word


def pack_card_image(
    source_model: str,
    out_path: str,
    *,
    per_row: bool = True,
    rails: int = 32,
    names: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Quantize, INT8-compile and pack every linear of a safetensors model."""
    from railnet.compiler.int8 import compile_int8_tensor
    from railnet.compiler.model import MLP_ROLES, ATTN_ROLES
    from railnet.dtypes.bf16 import bf16_array_to_float32
    from railnet.safetensors_reader import read_tensor_raw, tensor_metadata  # noqa: F401

    src = Path(source_model)
    if names is None:
        import re

        header = json.loads(_read_st_header(src))
        pat = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.weight$")
        layer_of = {
            n: int(m.group(1))
            for n in header
            if (m := pat.match(n)) and m.group(3) in ATTN_ROLES + MLP_ROLES
        }
        names = sorted(layer_of, key=lambda n: (layer_of[n], n))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data_path = out.with_suffix(out.suffix + ".data.tmp")
    tensors = {}
    t0 = time.perf_counter()
    with open(data_path, "wb") as fh:
        w = _SectionWriter(fh)
        for i, name in enumerate(names):
            raw, shape = read_tensor_raw(name, model_file=str(src))
            wf = bf16_array_to_float32(raw).reshape(shape).astype(np.float64)
            if per_row:
                scale = np.max(np.abs(wf), axis=1) / 127.0
                scale[scale == 0] = 1.0
                q = np.clip(np.round(wf / scale[:, None]), -128, 127).astype(np.int8)
            else:
                s = float(np.max(np.abs(wf))) / 127.0 or 1.0
                scale = np.array([s])
                q = np.clip(np.round(wf / s), -128, 127).astype(np.int8)
            rt = compile_int8_tensor(
                raw=q,
                rails=rails,
                max_terms=3,
                name=name,
                scale=1.0,
                shape=tuple(shape),
                exact=True,
            )
            keys = np.array(sorted(rt.routes), dtype=np.int64)
            # route ids are the uint8 patterns (v & 0xFF); index them into the codebook
            index = np.searchsorted(keys, np.asarray(rt.route_ids, dtype=np.int64)).astype(np.uint8)
            tensors[name] = {
                "shape": [int(d) for d in shape],
                "rails": w.add(f"{name}/rails", np.asarray(rt.rails_bits, dtype=np.int8)),
                "codebook": w.add(
                    f"{name}/codebook",
                    np.array([_codebook_word(rt, int(k)) for k in keys], dtype=np.uint32),
                ),
                "index": w.add(f"{name}/index", index.reshape(shape)),
                "scale": w.add(f"{name}/scale", scale.astype(np.float64)),
                "per_row": bool(per_row),
            }
            if verbose:
                print(
                    f"[{i + 1}/{len(names)}] {name} {tuple(shape)} rails={rt.rail_count} "
                    f"routes={len(keys)}",
                    flush=True,
                )
        data_len = w.pos

    header = {
        "format": "rnmodel",
        "format_version": FORMAT_VERSION,
        "kind": KIND,
        "source_model": src.name,
        "quantization": {
            "weights": "int8 symmetric " + ("per output row" if per_row else "per tensor"),
            "activations": "int16 per vector, chosen by the host at run time",
        },
        "tensors": tensors,
        "sections": w.sections,
        "data_length": data_len,
    }
    header["header_sha256"] = hashlib.sha256(_canonical(header)).hexdigest()
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as fo:
        fo.write(_PREFIX.pack(MAGIC, FORMAT_VERSION, len(hjson)))
        fo.write(hjson)
        fo.write(b"\0" * ((-(_PREFIX.size + len(hjson))) % ALIGN))
        with open(data_path, "rb") as fi:
            while chunk := fi.read(1 << 24):
                fo.write(chunk)
    tmp.replace(out)
    data_path.unlink()
    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "tensors": len(tensors),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def _read_st_header(path: Path) -> bytes:
    import struct

    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n)


class CardLayer:
    """One linear of a card image, in the shape the driver loads."""

    def __init__(self, name, shape, rails, codebook, index, scale):
        self.tensor_name = name
        self.out_features, self.in_features = int(shape[0]), int(shape[1])
        self.rails = np.asarray(rails, dtype=np.int64)
        self.codebook = np.asarray(codebook, dtype=np.uint32)
        self.index = np.asarray(index)
        self.scale = np.asarray(scale, dtype=np.float64)

    def int8_weights(self) -> np.ndarray:
        """Decode every weight from rails + codebook + index (for references and checks)."""
        vals = np.zeros(self.codebook.size, dtype=np.int64)
        for c, word in enumerate(self.codebook):
            for slot in range(3):
                field = (int(word) >> (9 * slot)) & 0x1FF
                if field & 0x100:
                    r = int(self.rails[field & 0x7F])
                    vals[c] += -r if field & 0x80 else r
        return vals[self.index.astype(np.int64)]


class CardImage:
    """An opened card image; sections are memory-mapped and checksummed."""

    def __init__(self, path: str, verify: bool = True):
        from railnet.artifacts.rnmodel import RnModelFile

        self._file = RnModelFile(path, verify=verify)
        self.header = self._file.header
        if self.header.get("kind") != KIND:
            raise ValueError(f"{path}: not a card image (kind={self.header.get('kind')!r})")

    @property
    def names(self) -> list[str]:
        return list(self.header["tensors"])

    def layer(self, name: str) -> CardLayer:
        t = self.header["tensors"][name]
        s = self._file.section
        return CardLayer(
            name, t["shape"], s(t["rails"]), s(t["codebook"]), s(t["index"]), s(t["scale"])
        )
