"""compile_model(jobs=N) must write exactly what a serial compile writes.

Workers only compute; the parent process writes every artifact, and the
compiler is deterministic -- so the artifacts, route maps and manifest entries
of a parallel run are byte-identical to a serial run's.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from railnet.compiler.model import compile_model, verify_compiled
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits


def _write_safetensors(path, tensors: dict[str, np.ndarray]) -> None:
    header, blob, offset = {}, bytearray(), 0
    for name, arr in tensors.items():
        bits = fp32_array_to_bf16_bits(arr.astype(np.float32)).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(bits)]}
        blob += bits
        offset += len(bits)
    hjson = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(blob)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("parallel_compile")
    rng = np.random.default_rng(31)

    def w(*shape):
        return (np.round(rng.standard_normal(shape) * 40.0) / 512.0).astype(np.float32)

    tensors = {}
    for b in range(2):
        tensors[f"model.layers.{b}.self_attn.q_proj.weight"] = w(8, 8)
        tensors[f"model.layers.{b}.self_attn.k_proj.weight"] = w(4, 8)
        tensors[f"model.layers.{b}.mlp.gate_proj.weight"] = w(16, 8)
    st = root / "model.safetensors"
    _write_safetensors(st, tensors)
    (root / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}))
    return st


def _compile(st, out, jobs):
    return compile_model(str(st), out_dir=str(out), rails=96, max_terms=4, verbose=False,
                         jobs=jobs)


def test_parallel_compile_is_byte_identical_to_serial(source, tmp_path):
    serial = _compile(source, tmp_path / "serial", 1)
    parallel = _compile(source, tmp_path / "parallel", 3)

    assert serial["verdict"] == parallel["verdict"] == "PASS"
    assert serial["tensors"] == parallel["tensors"]
    for entry in serial["tensors"].values():
        for key in ("artifact", "route_map"):
            a = (tmp_path / "serial" / entry[key]).read_bytes()
            b = (tmp_path / "parallel" / entry[key]).read_bytes()
            assert a == b, f"{entry[key]} differs between serial and parallel compiles"
    assert verify_compiled(str(tmp_path / "parallel"))["ok"]


def test_parallel_compile_resumes_like_serial(source, tmp_path):
    out = tmp_path / "resumed"
    first = _compile(source, out, 2)
    again = compile_model(str(source), out_dir=str(out), rails=96, max_terms=4,
                          verbose=False, jobs=2, resume=True)
    assert again["tensors"] == first["tensors"]


def test_invalid_jobs_is_rejected(source, tmp_path):
    with pytest.raises(ValueError, match="jobs"):
        _compile(source, tmp_path / "x", 0)
