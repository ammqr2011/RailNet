"""Single-file ``.rnmodel`` container, format version 2 — a runnable RailNet model.

Layout::

    b"RNET"  u32 version=2  u64 header_len  <header JSON, utf-8>  <pad to 64>
    <section 0> <pad to 64> <section 1> <pad to 64> ...

Every data section is a raw little-endian array at a 64-byte-aligned offset
(relative to the first section), read back through ``np.memmap`` so opening a
file costs nothing until a tensor is touched. The header records, per section,
its offset, length, dtype, shape and SHA-256; the header carries its own
SHA-256 over everything else in it. A file therefore verifies end to end:
header hash -> section hashes -> bytes.

What goes in (the three questions docs/ARTIFACT.md left open):

* **Compiled linears.** Per tensor: the BF16 rail basis, the routing table as
  binary arrays (``route_keys``, ``route_len`` = terms per route, flat
  ``route_rail`` ids and ``route_neg`` sign bits), and the route-id map exactly
  as the compiled directory stores it (bit-packed compact indices, or raw uint16
  for int8 tensors). The JSON routing table of the directory format is ~51x
  larger than this (docs/MEMORY.md).
* **Everything else small**: every non-compiled tensor of the source checkpoint
  except the embedding (norm weights, biases) is copied in raw, plus the HF
  config and the tokenizer.
* **The embedding** (~604 MB for Gemma3 1B; compression is not claimed for it)
  is by default *referenced* — the header pins its name, shape and SHA-256 and
  the loader checks the external safetensors against that hash. With
  ``include_embedding=True`` it is copied in raw and the file is fully
  self-contained. An untied ``lm_head`` is treated the same way.

``pack_compiled_dir`` builds a file from a verified ``compile_model`` output
directory; ``RnModelFile`` opens one. ``RailNetModel.load("x.rnmodel")`` runs
from it. Packing is lossless by construction and checked by
``tests/unit/test_rnmodel.py`` (bit-identical term tables, route ids and logits
versus the directory it came from).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

from railnet.artifacts.manifest import verify_checksum
from railnet.artifacts.route_packing import unpack_route_ids

MAGIC = b"RNET"
FORMAT_VERSION = 2
ALIGN = 64
_PREFIX = struct.Struct("<4sIQ")  # magic, version, header_len

__all__ = [
    "FORMAT_VERSION",
    "RnModelFile",
    "is_rnmodel_v2",
    "pack_compiled_dir",
    "read_rnmodel_v2_header",
]


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------


class _SectionWriter:
    """Append aligned raw arrays to a data file, recording offset + SHA-256."""

    def __init__(self, fh):
        self.fh = fh
        self.pos = 0
        self.sections: dict[str, dict] = {}

    def add(self, name: str, array: np.ndarray, **meta) -> str:
        if name in self.sections:
            raise ValueError(f"duplicate section {name!r}")
        arr = np.ascontiguousarray(array)
        if arr.dtype.byteorder == ">":
            arr = arr.astype(arr.dtype.newbyteorder("<"))
        pad = (-self.pos) % ALIGN
        if pad:
            self.fh.write(b"\0" * pad)
            self.pos += pad
        data = arr.tobytes()
        self.fh.write(data)
        self.sections[name] = {
            "offset": self.pos,
            "length": len(data),
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "sha256": hashlib.sha256(data).hexdigest(),
            **meta,
        }
        self.pos += len(data)
        return name


def _canonical(header: dict) -> bytes:
    body = {k: v for k, v in header.items() if k != "header_sha256"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _routes_to_arrays(routes: dict, rail_count: int):
    keys = np.array(sorted(int(k) for k in routes), dtype=np.int64)
    lens = np.empty(keys.size, dtype=np.uint8)
    rail_ids: list[int] = []
    negs: list[bool] = []
    for i, key in enumerate(keys):
        terms = routes[str(int(key))]
        lens[i] = len(terms)
        for rid, sign in terms:
            rail_ids.append(int(rid))
            negs.append(int(sign) < 0)
    key_dtype = np.uint16 if keys.size == 0 or keys.max() < 1 << 16 else np.uint32
    rail_dtype = np.uint8 if rail_count <= 256 else np.uint16
    return (
        keys.astype(key_dtype),
        lens,
        np.array(rail_ids, dtype=rail_dtype),
        np.packbits(np.array(negs, dtype=bool)),
        len(negs),
    )


def _sha256_of_region(path: Path, offset: int, nbytes: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        left = nbytes
        while left:
            chunk = f.read(min(left, 1 << 24))
            if not chunk:
                raise ValueError(f"{path}: truncated while hashing")
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def pack_compiled_dir(
    compiled_dir: str,
    out_path: str,
    *,
    source_model: str | None = None,
    include_embedding: bool = False,
    include_tokenizer: bool = True,
    verbose: bool = False,
) -> dict:
    """Pack a ``compile_model`` output directory into one ``.rnmodel`` file.

    The directory is checked first (manifest + every artifact checksum, via
    ``verify_compiled``); a directory that does not verify is refused. Returns
    a summary with the byte size of each part of the file.
    """
    from railnet.compiler.model import verify_compiled
    from railnet.safetensors_reader import list_tensors, read_tensor_bits, tensor_metadata
    from railnet.verification.source import resolve_source_model

    cdir = Path(compiled_dir)
    check = verify_compiled(str(cdir))
    if not check["ok"]:
        raise ValueError(f"{cdir} does not verify, refusing to pack: {check['problems'][:5]}")
    _ok, manifest = verify_checksum(str(cdir / "manifest.json"))

    src = resolve_source_model(manifest, cdir, source_model)
    if src is None:
        raise FileNotFoundError(
            f"source checkpoint not found (manifest records {manifest.get('source_model')!r}); "
            "pass source_model= -- norms and the embedding hash are read from it"
        )

    consts = manifest.get("constants", {})
    emb_name = consts.get("embedding", "model.embed_tokens.weight")
    lm_head = consts.get("lm_head")
    lookup_names = [emb_name]
    if lm_head and lm_head not in ("tied_to_embedding", emb_name):
        lookup_names.append(lm_head)

    compiled_names = {n for n, e in manifest["tensors"].items() if e.get("status") == "PASS"}
    all_names = list_tensors(model_file=src)
    raw_names = [n for n in all_names if n not in compiled_names and n not in lookup_names]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sizes = {"linears": 0, "raw_small": 0, "lookups": 0, "tokenizer": 0, "config": 0}

    with tempfile.TemporaryDirectory(dir=out.parent) as tmpdir:
        data_path = Path(tmpdir) / "sections.bin"
        with open(data_path, "wb") as fh:
            w = _SectionWriter(fh)

            tensors: dict[str, dict] = {}
            for idx, (name, entry) in enumerate(sorted(manifest["tensors"].items())):
                if entry.get("status") != "PASS":
                    continue
                ok, art = verify_checksum(str(cdir / entry["artifact"]))
                if not ok:
                    raise ValueError(f"{name}: artifact checksum mismatch")
                dtype = art.get("dtype", "bf16")
                rail_count = int(art["rail_count"])
                keys, lens, rails_ids, negs, n_terms = _routes_to_arrays(art["routes"], rail_count)
                rails = np.array(art["rails"], dtype=np.int32 if dtype == "int8" else np.uint16)
                route_map = np.load(cdir / entry["route_map"])
                p = f"t{idx}"
                before = w.pos
                tensors[name] = {
                    "layer": entry.get("layer"),
                    "role": entry.get("role"),
                    "dtype": dtype,
                    "scale": float(art.get("scale", entry.get("scale", 1.0))),
                    "shape": list(entry["shape"]),
                    "rail_count": rail_count,
                    "max_terms": int(art["max_terms"]),
                    "route_encoding": (art.get("metadata") or {}).get("route_encoding", "legacy"),
                    "route_bit_width": entry.get("route_bit_width"),
                    "route_count": int(keys.size),
                    "term_count": int(n_terms),
                    "artifact_sha256": art["checksum_sha256"],
                    "sections": {
                        "rails": w.add(f"{p}.rails", rails),
                        "route_keys": w.add(f"{p}.route_keys", keys),
                        "route_len": w.add(f"{p}.route_len", lens),
                        "route_rail": w.add(f"{p}.route_rail", rails_ids),
                        "route_neg": w.add(f"{p}.route_neg", negs),
                        "route_map": w.add(f"{p}.route_map", route_map),
                    },
                }
                sizes["linears"] += w.pos - before
                if verbose and (len(tensors) % 20 == 0):
                    print(f"  packed {len(tensors)}/{len(compiled_names)} linears", flush=True)

            raw: dict[str, dict] = {}
            for name in raw_names:
                bits, shape, _fmt = read_tensor_bits(name, model_file=src)  # BF16 or F16
                meta = tensor_metadata(name, model_file=src)
                before = w.pos
                raw[name] = {
                    "dtype": meta["dtype"],
                    "shape": list(shape),
                    "section": w.add(f"raw.{name}", bits.reshape(shape)),
                }
                sizes["raw_small"] += w.pos - before

            lookups: dict[str, dict] = {}
            for name in lookup_names:
                meta = tensor_metadata(name, model_file=src)
                record = {
                    "dtype": meta["dtype"],
                    "shape": list(meta["shape"]),
                    "sha256": _sha256_of_region(src, meta["offset"], meta["nbytes"]),
                    "included": bool(include_embedding),
                    "source_name": src.name,
                }
                if include_embedding:
                    bits, shape, _fmt = read_tensor_bits(name, model_file=src)
                    before = w.pos
                    record["section"] = w.add(f"lookup.{name}", bits.reshape(shape))
                    sizes["lookups"] += w.pos - before
                lookups[name] = record

            tokenizer = None
            tok_path = manifest.get("tokenizer")
            tok = None
            if tok_path:
                cand = Path(tok_path)
                for c in (cand, src.parent / cand.name, cdir.parent / "model_data" / cand.name):
                    if c.is_file():
                        tok = c
                        break
            if include_tokenizer and tok is not None:
                data = np.frombuffer(tok.read_bytes(), dtype=np.uint8)
                before = w.pos
                tokenizer = {"name": tok.name, "section": w.add("tokenizer", data)}
                sizes["tokenizer"] += w.pos - before

            data_len = w.pos
            sections = w.sections

        header = {
            "format": "rnmodel",
            "version": FORMAT_VERSION,
            "model": manifest.get("model"),
            "config": manifest.get("config"),
            "constants": consts,
            "compiler": manifest.get("compiler"),
            "num_hidden_layers": manifest.get("num_hidden_layers"),
            "runtime_weight_array": "ABSENT",
            "packed_from": {
                "manifest_sha256": manifest.get("checksum_sha256"),
                "verdict": manifest.get("verdict"),
                "pass_count": manifest.get("pass_count"),
            },
            "tensors": tensors,
            "raw": raw,
            "lookups": lookups,
            "tokenizer": tokenizer,
            "sections": sections,
            "data_length": data_len,
        }
        header["header_sha256"] = hashlib.sha256(_canonical(header)).hexdigest()
        hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
        sizes["config"] = len(hjson)

        tmp_out = out.with_suffix(out.suffix + ".tmp")
        with open(tmp_out, "wb") as fo:
            fo.write(_PREFIX.pack(MAGIC, FORMAT_VERSION, len(hjson)))
            fo.write(hjson)
            fo.write(b"\0" * ((-(_PREFIX.size + len(hjson))) % ALIGN))
            with open(data_path, "rb") as fi:
                shutil.copyfileobj(fi, fo, length=1 << 24)
        tmp_out.replace(out)

    total = out.stat().st_size
    return {
        "path": str(out),
        "bytes": total,
        "tensors": len(tensors),
        "raw_tensors": len(raw),
        "embedding_included": bool(include_embedding),
        "tokenizer_included": tokenizer is not None,
        "section_bytes": sizes,
    }


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------


def _read_prefix_and_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        prefix = f.read(_PREFIX.size)
        if len(prefix) < _PREFIX.size:
            raise ValueError(f"{path}: too short to be an .rnmodel")
        magic, version, hlen = _PREFIX.unpack(prefix)
        if magic != MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        if version != FORMAT_VERSION:
            raise ValueError(
                f"{path}: .rnmodel version {version}, this reader handles {FORMAT_VERSION}"
            )
        header = json.loads(f.read(hlen).decode("utf-8"))
    data_start = _PREFIX.size + hlen + ((-(_PREFIX.size + hlen)) % ALIGN)
    return header, data_start


def read_rnmodel_v2_header(path: str) -> dict:
    """The header of a v2 file, with its own checksum verified."""
    header, _ = _read_prefix_and_header(Path(path))
    if hashlib.sha256(_canonical(header)).hexdigest() != header.get("header_sha256"):
        raise ValueError(f"{path}: header checksum mismatch")
    return header


def is_rnmodel_v2(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            magic, version, _ = _PREFIX.unpack(f.read(_PREFIX.size))
        return magic == MAGIC and version == FORMAT_VERSION
    except (OSError, struct.error):
        return False


class RnModelFile:
    """An opened ``.rnmodel`` v2 file. Sections are memory-mapped lazily."""

    def __init__(self, path: str, verify: bool = True):
        self.path = Path(path)
        header, self._data_start = _read_prefix_and_header(self.path)
        if hashlib.sha256(_canonical(header)).hexdigest() != header.get("header_sha256"):
            raise ValueError(f"{self.path}: header checksum mismatch")
        self.header = header
        size = self.path.stat().st_size
        if self._data_start + int(header["data_length"]) > size:
            raise ValueError(f"{self.path}: truncated ({size} bytes)")
        self._mm: np.memmap | None = np.memmap(self.path, dtype=np.uint8, mode="r")
        # verify=False opens without hashing anything: neither the sections nor, later,
        # a referenced embedding (row_lookup) -- ~2.5 s of a 3 s open on Gemma3 1B.
        self.verified = bool(verify)
        if verify:
            self.verify()

    # -- raw access --------------------------------------------------------

    def _bytes(self, start: int, length: int) -> np.ndarray:
        if self._mm is None:
            raise ValueError(f"{self.path}: file is closed")
        return self._mm[start : start + length]

    def section(self, name: str) -> np.ndarray:
        s = self.header["sections"][name]
        buf = self._bytes(self._data_start + int(s["offset"]), int(s["length"]))
        return buf.view(np.dtype(s["dtype"])).reshape(s["shape"])

    def verify(self) -> None:
        """Check every section's SHA-256 against the (already verified) header."""
        bad = []
        for name, s in self.header["sections"].items():
            buf = self._bytes(self._data_start + int(s["offset"]), int(s["length"]))
            digest = hashlib.sha256(buf.data).hexdigest()
            if digest != s["sha256"]:
                bad.append(name)
        if bad:
            raise ValueError(f"{self.path}: {len(bad)} section(s) fail their checksum: {bad[:5]}")

    # -- model parts -------------------------------------------------------

    @property
    def self_contained(self) -> bool:
        return all(rec["included"] for rec in self.header["lookups"].values())

    def manifest(self, source_model: str | None = None) -> dict:
        """A compiled-directory-style manifest, for RailNetModel."""
        h = self.header
        src = source_model
        if src is None:
            names = [rec["source_name"] for rec in h["lookups"].values() if not rec["included"]]
            src = names[0] if names else None
        return {
            "model": h.get("model"),
            "config": h.get("config"),
            "constants": h.get("constants", {}),
            "num_hidden_layers": h.get("num_hidden_layers"),
            "source_model": src,
            "tokenizer": None,
            "tensors": {
                n: {
                    "status": "PASS",
                    "layer": t["layer"],
                    "role": t["role"],
                    "shape": t["shape"],
                    "rails": t["rail_count"],
                    "dtype": t["dtype"],
                    "route_bit_width": t["route_bit_width"],
                }
                for n, t in h["tensors"].items()
            },
        }

    def has_raw(self, name: str) -> bool:
        return name in self.header["raw"]

    def raw_bits(self, name: str) -> np.ndarray:
        return np.array(self.section(self.header["raw"][name]["section"]))

    def raw_format(self, name: str) -> str:
        """A raw tensor's float format, "bf16" or "fp16" (files before F16 support: BF16)."""
        from railnet.safetensors_reader import FLOAT16_FORMATS

        return FLOAT16_FORMATS[self.header["raw"][name].get("dtype", "BF16")]

    def route_ids(self, name: str) -> np.ndarray:
        t = self.header["tensors"][name]
        packed = self.section(t["sections"]["route_map"])
        n = int(np.prod(t["shape"]))
        if t["route_bit_width"] is None:
            return np.array(packed).reshape(t["shape"])
        # the dtype CompiledTensor keeps (uint16 when the ids fit): no intermediate to convert
        width = int(t["route_bit_width"])
        dtype = np.uint16 if width <= 16 else np.int32
        return unpack_route_ids(packed, width, n, dtype=dtype).reshape(t["shape"])

    def plan_source(self, name: str) -> str:
        """What a tensor's v3 plan is derived from: its sections' SHA-256 (the header's)."""
        s = self.header["tensors"][name]["sections"]
        parts = ("rails", "route_keys", "route_len", "route_rail", "route_neg", "route_map")
        return "rnmodel:" + ",".join(self.header["sections"][s[k]]["sha256"] for k in parts)

    def compiled_tensor(self, name: str, lazy: bool = False):
        """A tensor of the file; ``lazy``: its route ids read when first asked for."""
        import functools

        from railnet.kernel import CompiledTensor

        t = self.header["tensors"][name]
        s = t["sections"]
        negs = np.unpackbits(self.section(s["route_neg"]), count=int(t["term_count"]))
        return CompiledTensor.from_parts(
            name=name,
            dtype=t["dtype"],
            rail_count=t["rail_count"],
            max_terms=t["max_terms"],
            rails=self.section(s["rails"]),
            route_keys=self.section(s["route_keys"]),
            route_len=self.section(s["route_len"]),
            route_rail=self.section(s["route_rail"]),
            route_neg=negs,
            route_ids=None if lazy else self.route_ids(name),
            route_ids_loader=functools.partial(self.route_ids, name) if lazy else None,
            shape=t["shape"],
            scale=t["scale"],
        )

    def row_lookup(
        self, name: str, source_model: Path | None = None, check_hash: bool | None = None
    ):
        """Embedding-style (vocab, hidden) row lookup: from the file, or from the
        external safetensors after checking it against the recorded SHA-256
        (``check_hash`` defaults to whether the file was opened with ``verify``)."""
        if check_hash is None:
            check_hash = self.verified
        from railnet.embedding import MmapRowLookup

        rec = self.header["lookups"][name]
        if rec["included"]:
            from railnet.safetensors_reader import FLOAT16_FORMATS

            fmt = FLOAT16_FORMATS[rec.get("dtype", "BF16")]
            return _ArrayRowLookup(name, self.section(rec["section"]), fmt)
        if source_model is None:
            raise FileNotFoundError(f"{name} is referenced, not included: pass the source model")
        if check_hash:
            from railnet.safetensors_reader import tensor_metadata

            meta = tensor_metadata(name, model_file=source_model)
            digest = _sha256_of_region(Path(source_model), meta["offset"], meta["nbytes"])
            if digest != rec["sha256"]:
                raise ValueError(
                    f"{source_model}: {name} does not match the checkpoint this .rnmodel was "
                    "packed against (SHA-256 differs)"
                )
        return MmapRowLookup(name, model_file=source_model)

    def tokenizer_json(self) -> str | None:
        tok = self.header.get("tokenizer")
        if not tok:
            return None
        return self.section(tok["section"]).tobytes().decode("utf-8")

    def close(self) -> None:
        self._mm = None


class _ArrayRowLookup:
    """MmapRowLookup's interface over a (vocab, hidden) uint16 array."""

    def __init__(self, name: str, rows: np.ndarray, fmt: str = "bf16"):
        self.name = name
        self.fmt = fmt
        self._rows: np.ndarray | None = rows
        self.vocab, self.hidden = rows.shape

    def _table(self) -> np.ndarray:
        if self._rows is None:
            raise ValueError(f"{self.name}: row lookup is closed")
        return self._rows

    def rows_f64(self, token_ids) -> np.ndarray:
        from railnet.embedding import _bits_to_f64

        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= self.vocab):
            raise IndexError(f"token id out of vocab [0, {self.vocab})")
        return _bits_to_f64(self._table()[ids], self.fmt)

    def logits_chunked(self, h_last, chunk_rows=None) -> np.ndarray:
        from railnet.embedding import LOGITS_CHUNK_ROWS, tied_logits

        return tied_logits(self._table(), h_last, chunk_rows or LOGITS_CHUNK_ROWS, self.fmt)

    def logits_rows(self, hs) -> np.ndarray:
        from railnet.embedding import tied_logits_rows

        return tied_logits_rows(self._table(), hs, fmt=self.fmt)

    def argmax_rows(self, hs) -> np.ndarray:
        from railnet.embedding import q8_argmax_rows

        return q8_argmax_rows(self, hs)

    def topk_rows(self, hs, k: int):
        from railnet.embedding import q8_topk_rows

        return q8_topk_rows(self, hs, k)

    def close(self) -> None:
        self._rows = None
        self._q8_state = None
