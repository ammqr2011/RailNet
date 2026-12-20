"""Container roundtrip: sentetik BF16 tensor, gercek codec + blok tablosu."""

import hashlib

import numpy as np

import ml_dtypes  # noqa: F401

from railnet_super_rail.bit_utils import as_contiguous_bytes
from railnet_super_rail.codecs import decode_candidate, encode_best
from railnet_super_rail.container import ContainerReader, ContainerWriter


def _make_records(block, dtype, block_elements=64):
    flat = np.ascontiguousarray(block).reshape(-1)
    records = []
    for start in range(0, flat.size, block_elements):
        chunk = flat[start : start + block_elements]
        enc = encode_best(chunk)
        dec = decode_candidate(enc, dtype, chunk.shape)
        assert as_contiguous_bytes(dec) == as_contiguous_bytes(chunk)
        enc["element_start"] = int(start)
        enc["element_count"] = int(chunk.size)
        enc["sha256"] = hashlib.sha256(as_contiguous_bytes(chunk)).hexdigest()
        enc["raw_bytes"] = int(chunk.nbytes)
        records.append(enc)
    return records


def test_write_read_roundtrip_tmp(tmp_path):
    rng = np.random.default_rng(2026)
    arr = np.asarray(rng.standard_normal((17, 9)), dtype=ml_dtypes.bfloat16)
    info = {
        "tensor_id": 0,
        "sequence_id": 0,
        "execution_sequence": 0,
        "storage_sequence": 0,
        "dtype": "bfloat16",
        "storage_dtype": "uint16",
        "endianness": "little",
        "bit_width": 16,
        "block_elements": 64,
        "encoding_policy": "adaptive_lossless",
        "shape": [17, 9],
        "role": "mlp.up_proj",
        "subrole": "up_proj",
        "category": "mlp_projection",
    }
    records = _make_records(arr, arr.dtype)
    raw = as_contiguous_bytes(arr)

    w = ContainerWriter(output_dir=tmp_path, model_info={}, catalog=[info])
    rec = w.write_tensor_streamed(
        info, records, original_bytes=len(raw), sha_hex=hashlib.sha256(raw).hexdigest()
    )
    assert rec["block_count"] == len(records)
    assert len(rec["blocks"]) == len(records)
    assert rec["blocks"][0]["payload_offset"] == 41  # 16B header + 25B blok header
    w.finalize()

    r = ContainerReader(tmp_path)
    dec = r.decode_tensor(r.tensor_table[0])
    assert dec.shape == (17, 9) and dec.dtype == arr.dtype
    assert as_contiguous_bytes(dec) == raw
