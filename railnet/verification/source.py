"""Verify a compiled artifact directory against the checkpoint it came from.

This is Tier 1 (weight exactness, see docs/EXACTNESS.md) re-checked end to end
on real data and at full scale: for every compiled tensor, decode each weight
from `rails + routes + route_ids` exactly the way the artifact says to, and
require the result to be exact for the *same bit pattern* as the corresponding
weight in the source safetensors, in the tensor's own format (BF16 or FP16; the
exactness rule is the rail codec's, railnet/rails/codec.py).

Why this is worth its own entry point rather than living inside the compiler:

* The compiler's exactness check runs against the unique values it just solved
  for, in memory, at compile time. This runs against what actually landed on
  disk -- after route compaction, bit-packing, JSON serialization and checksum
  round-trips -- which is what a runtime (or an accelerator) will really load.
* It is encoding-agnostic: it reads route ids through
  `railnet.artifacts.route_packing.load_route_ids`, so a legacy raw-bit-pattern
  artifact and a compact bit-packed one are both checked by the same code, and
  can be compared against each other.
* It needs no forward pass, no tokenizer and no reference implementation, so it
  can be run on any machine that has the checkpoint.

`verify_forward` (rail path vs dense path of the same graph) remains the
separate, complementary Tier 2 check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from railnet.artifacts.manifest import verify_checksum
from railnet.artifacts.route_packing import load_route_ids
from railnet.rails.codec import codec_for

# Float formats whose compiled tensors are checked bit for bit against the checkpoint
# (int8 tensors are a quantization, not a lossless compile, and are not checked here).
_FLOAT_DTYPES = ("bf16", "fp16")

__all__ = ["resolve_source_model", "verify_tensor_against_source", "verify_against_source"]


def resolve_source_model(
    manifest: dict, compiled_dir: Path, override: str | None = None
) -> Path | None:
    """Locate the checkpoint a compiled directory was built from.

    `manifest["source_model"]` is an absolute path recorded on the machine that
    ran the compile, so it is routinely wrong on any other machine (a different
    OS, drive letter or mount point). Tries, in order: an explicit override, the
    recorded path, and `model_data/<basename>` next to the repository root.
    """
    if override:
        p = Path(override)
        return p if p.is_file() else None

    recorded = manifest.get("source_model")
    if recorded:
        p = Path(recorded)
        if p.is_file():
            return p
        local = compiled_dir.resolve().parent / "model_data" / p.name
        if local.is_file():
            return local
    return None


_CHUNK = 1 << 23  # weights decoded at a time: a 302 M-weight LM head would otherwise take ~14 GB


def _route_table(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Every route's value, float64, keyed by route id (sorted ids, values).

    The same scalar operations as decoding weight by weight (`railnet/kernel.py:
    CompiledTensor`'s term tables, `railnet/rails/_compile.py: _route_value`): the first
    term initializes, so -0.0 survives (see "Signed zero" in docs/EXACTNESS.md), later
    terms are added in order; a route with no term is 0.0.
    """
    rails_f64 = codec_for(data.get("dtype", "bf16")).to_f64(
        np.array(data["rails"], dtype=np.uint16)
    )
    keys = sorted(int(k) for k in data["routes"])
    vals = np.zeros(len(keys), dtype=np.float64)
    for row, key in enumerate(keys):
        v = None
        for rid, sgn in data["routes"][str(key)]:
            c = np.float64(np.int8(int(sgn))) * rails_f64[int(rid)]
            v = c if v is None else v + c
        if v is not None:
            vals[row] = v
    return np.array(keys, dtype=np.int64), vals


def _lookup(key_arr: np.ndarray, vals: np.ndarray, ids: np.ndarray) -> np.ndarray:
    flat = ids.reshape(-1).astype(np.int64)
    rows = np.searchsorted(key_arr, flat)
    if not np.array_equal(key_arr[np.clip(rows, 0, key_arr.size - 1)], flat):
        missing = np.setdiff1d(np.unique(flat), key_arr)
        raise ValueError(f"route_ids reference {missing.size} id(s) absent from the routing table")
    return vals[rows]


def _reconstruct_weights(data: dict, route_ids: np.ndarray) -> np.ndarray:
    """Decode every weight of a compiled tensor to float64 (a route's value per weight).

    Decoded a chunk at a time through the route table, so the peak is the result plus a
    chunk's indices rather than several full-size temporaries.
    """
    key_arr, vals = _route_table(data)
    flat = route_ids.reshape(-1)
    recon = np.empty(flat.size, dtype=np.float64)
    for a in range(0, flat.size, _CHUNK):
        recon[a : a + _CHUNK] = _lookup(key_arr, vals, flat[a : a + _CHUNK])
    return recon


def verify_tensor_against_source(
    artifact_path: Path, route_ids: np.ndarray, source_bits: np.ndarray
) -> dict:
    """Check one compiled tensor's weights against the checkpoint's bits (its own format).

    A chunk of weights at a time: an LM head of hundreds of millions of weights is checked
    in a few hundred MB instead of the whole tensor's float64 copies at once.
    """
    ok, data = verify_checksum(str(artifact_path))
    if not ok:
        return {"ok": False, "error": "artifact checksum mismatch", "artifact": str(artifact_path)}
    dtype = data.get("dtype", "bf16")
    codec = codec_for(dtype)
    target = np.asarray(source_bits, dtype=np.uint16).reshape(-1)
    flat = route_ids.reshape(-1)
    if flat.size != target.size:
        return {
            "ok": False,
            "error": f"weight count {flat.size} != checkpoint {target.size}",
            "artifact": str(artifact_path),
        }
    key_arr, vals = _route_table(data)
    mismatches = 0
    examples: list[dict] = []
    for a in range(0, flat.size, _CHUNK):
        try:
            recon = _lookup(key_arr, vals, flat[a : a + _CHUNK])
        except ValueError as exc:
            # A route map that does not index this artifact's table is exactly the
            # kind of corruption this tool exists to catch, so it is a reported
            # failure rather than a crash that aborts the whole run.
            return {"ok": False, "error": str(exc), "artifact": str(artifact_path)}
        tgt = target[a : a + _CHUNK]
        diff = ~codec.exact_array(tgt, recon)
        n = int(np.count_nonzero(diff))
        if n and len(examples) < 5:
            idx = np.flatnonzero(diff)[: 5 - len(examples)]
            got = codec.encode_array(recon[idx])
            examples += [
                {"index": int(a + i), "expected_bits": int(tgt[i]), "got_bits": int(g)}
                for i, g in zip(idx, got)
            ]
        mismatches += n
    result = {
        "ok": mismatches == 0,
        "dtype": dtype,
        "weights": int(flat.size),
        "bit_mismatches": mismatches,
        "bf16_bit_mismatches": mismatches,  # the name existing reports read; any float dtype
        "distinct_routes": len(data["routes"]),
        "route_encoding": data.get("metadata", {}).get("route_encoding", "legacy"),
    }
    if examples:
        result["examples"] = examples
    return result


def _decode_compiled_tensor(ct) -> np.ndarray:
    """Every weight of a CompiledTensor, decoded from its term tables (float64).
    First term initializes, so -0.0 survives (see "Signed zero", docs/EXACTNESS.md)."""
    g = ct.route_ids.reshape(-1)
    recon = np.zeros(g.size, dtype=np.float64)
    for t in range(ct.max_terms):
        act = ct.term_active[g, t]
        if not np.any(act):
            continue
        contrib = ct.term_sign[g[act], t] * ct.rails_f64[ct.term_rail[g[act], t]]
        if t == 0:
            recon[act] = contrib
        else:
            recon[act] += contrib
    return recon


def verify_rnmodel_against_source(
    rnmodel_path: str, source_model: str | None = None, *, verbose: bool = True
) -> dict:
    """Tier 1 weight exactness for a ``.rnmodel`` file: decode every compiled
    weight through the same term tables the runtime builds from the file, and
    require the checkpoint's exact bits in the tensor's own format (BF16 or FP16)."""
    from railnet.artifacts.rnmodel import RnModelFile
    from railnet.safetensors_reader import read_tensor_bits

    rn = RnModelFile(rnmodel_path, verify=True)
    manifest = rn.manifest(source_model)
    src = resolve_source_model(manifest, Path(rnmodel_path).parent, source_model)
    if src is None:
        return {
            "ok": False,
            "error": "source checkpoint not found",
            "hint": "pass --source /path/to/model.safetensors",
        }

    per_tensor: dict[str, dict] = {}
    total_weights = total_mismatches = 0
    failed: list[str] = []
    names = [n for n, t in rn.header["tensors"].items() if t["dtype"] in _FLOAT_DTYPES]
    for i, name in enumerate(names):
        ct = rn.compiled_tensor(name)
        recon = _decode_compiled_tensor(ct)
        target, _shape, fmt = read_tensor_bits(name, model_file=src)
        target = target.reshape(-1)
        if fmt != ct.dtype or recon.size != target.size:
            mismatches = -1  # a different format or size is never a match
        else:
            mismatches = int(np.count_nonzero(~codec_for(fmt).exact_array(target, recon)))
        ok = mismatches == 0
        per_tensor[name] = {
            "ok": ok,
            "dtype": ct.dtype,
            "weights": int(recon.size),
            "bit_mismatches": mismatches,
            "bf16_bit_mismatches": mismatches,
        }
        total_weights += int(recon.size)
        total_mismatches += max(mismatches, 0)
        if not ok:
            failed.append(name)
        if verbose and (i + 1) % 20 == 0:
            print(
                f"  [{i + 1}/{len(names)}] {total_weights:,} weights checked, "
                f"{total_mismatches} mismatches",
                flush=True,
            )

    return {
        "ok": not failed,
        "rnmodel": str(rnmodel_path),
        "source_model": str(src),
        "tensors_checked": len(names),
        "tensors_failed": len(failed),
        "failed_tensors": failed[:20],
        "weights_checked": total_weights,
        "bit_mismatches": total_mismatches,
        "bf16_bit_mismatches": total_mismatches,
        "per_tensor": per_tensor,
    }


def verify_against_source(
    compiled_dir: str, source_model: str | None = None, *, verbose: bool = True
) -> dict:
    """Verify every compiled float (BF16 or FP16) tensor in `compiled_dir` against its
    checkpoint.

    Returns a report; `ok` is True only when every weight of every PASS tensor
    reconstructs exactly to its bit pattern in the source file, in its own format.
    """
    from railnet.safetensors_reader import read_tensor_bits

    out = Path(compiled_dir)
    ok_manifest, manifest = verify_checksum(str(out / "manifest.json"))
    if not ok_manifest:
        return {"ok": False, "error": f"manifest checksum mismatch or unreadable: {out}"}

    src = resolve_source_model(manifest, out, source_model)
    if src is None:
        return {
            "ok": False,
            "error": "source checkpoint not found",
            "recorded_source": manifest.get("source_model"),
            "hint": "pass --source /path/to/model.safetensors",
        }

    entries = [
        (n, e)
        for n, e in manifest.get("tensors", {}).items()
        if e.get("status") == "PASS" and e.get("dtype", "bf16") in _FLOAT_DTYPES
    ]

    per_tensor: dict[str, dict] = {}
    total_weights = total_mismatches = 0
    failed: list[str] = []

    for i, (name, entry) in enumerate(entries):
        source_bits, src_shape, fmt = read_tensor_bits(name, model_file=src)
        if fmt != entry.get("dtype", "bf16"):
            per_tensor[name] = {
                "ok": False,
                "error": f"checkpoint stores {fmt}, artifact is {entry.get('dtype', 'bf16')}",
            }
            failed.append(name)
            continue
        if tuple(src_shape) != tuple(entry["shape"]):
            per_tensor[name] = {
                "ok": False,
                "error": f"checkpoint shape {tuple(src_shape)} != manifest {tuple(entry['shape'])}",
            }
            failed.append(name)
            continue

        route_ids = load_route_ids(out, entry)
        rep = verify_tensor_against_source(out / entry["artifact"], route_ids, source_bits)
        per_tensor[name] = rep
        total_weights += rep.get("weights", 0)
        total_mismatches += rep.get("bf16_bit_mismatches", 0)
        if not rep["ok"]:
            failed.append(name)

        if verbose and (i + 1) % 20 == 0:
            print(
                f"  [{i + 1}/{len(entries)}] {total_weights:,} weights checked, "
                f"{total_mismatches} mismatches",
                flush=True,
            )

    return {
        "ok": not failed,
        "compiled_dir": str(out),
        "source_model": str(src),
        "tensors_checked": len(entries),
        "tensors_failed": len(failed),
        "failed_tensors": failed[:20],
        "weights_checked": total_weights,
        "bit_mismatches": total_mismatches,
        "bf16_bit_mismatches": total_mismatches,
        "per_tensor": per_tensor,
    }
