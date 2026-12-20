import hashlib
import json
from pathlib import Path

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import numpy as np

from .model_discovery import discover_model
from .tensor_catalog import build_tensor_catalog
from .container import ContainerWriter
from .codecs import encode_best, decode_candidate, should_use_small_path
from .bit_utils import as_contiguous_bytes
from .safetensors_io import ShardBlockReader


def encode_model(input_dir: Path, output_dir: Path, block_elements: int = 65536):
    """Streaming encoder: tensor asla tamamen RAM'e alınmaz.

    Akış: header offset -> block slice -> analyze/encode -> anında decode-verify -> commit.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    discovery = discover_model(input_dir)
    catalog = build_tensor_catalog(input_dir)

    for item in catalog:
        item["block_elements"] = int(block_elements)
        item["encoding_policy"] = (
            "raw_small_tensor"
            if should_use_small_path(item["original_bytes"])
            else "adaptive_lossless"
        )

    writer = ContainerWriter(
        output_dir=output_dir,
        model_info={
            "input_dir_name": input_dir.name,
            "config": discovery.get("config", {}),
            "source_format": "safetensors",
            "ordering_version": catalog[0].get("ordering_version") if catalog else None,
            "ordering_is_execution_verified": catalog[0].get(
                "ordering_is_execution_verified", False
            )
            if catalog
            else False,
        },
        catalog=catalog,
    )

    readers: dict[str, ShardBlockReader] = {}
    for item in catalog:
        if item["shard"] not in readers:
            readers[item["shard"]] = ShardBlockReader(item["shard"])

    progress_path = output_dir / "progress.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    progress = {
        "status": "running",
        "completed_tensors": [],
        "total_tensors": len(catalog),
    }

    try:
        for index, tensor_info in enumerate(catalog):
            name = tensor_info["name"]
            total_elements = int(tensor_info["element_count"])
            dtype = np.dtype(tensor_info.get("numpy_dtype", tensor_info["dtype"]))
            try:
                dtype = np.dtype(dtype)
            except TypeError:
                dtype = np.dtype(tensor_info["dtype"])
            itemsize = int(dtype.itemsize)
            small_path = should_use_small_path(tensor_info["original_bytes"])
            block_count = (
                (total_elements + block_elements - 1) // block_elements if total_elements else 0
            )

            print(
                f"[{index:04d}/{len(catalog)}] {name} "
                f"dtype={tensor_info['dtype']} shape={tensor_info['shape']} "
                f"blocks={block_count} policy={tensor_info['encoding_policy']}",
                flush=True,
            )

            reader = readers[tensor_info["shard"]]
            block_records = []
            sha = hashlib.sha256()
            encoded_payload_bytes = 0

            for start in range(0, total_elements, block_elements):
                end = min(start + block_elements, total_elements)
                block = reader.read_block(name, start, end - start)
                # ham byte hash: block raw (bit-exact, BF16 opaque)
                raw_bytes = np.ascontiguousarray(block).tobytes(order="C")
                sha.update(raw_bytes)

                result = encode_best(block, small_raw_only=small_path)
                decoded = decode_candidate(result, dtype, ((end - start),))

                if as_contiguous_bytes(decoded) != as_contiguous_bytes(block):
                    raise RuntimeError(f"Block verification failed: {name}, elements {start}:{end}")

                result["element_start"] = int(start)
                result["element_count"] = int(end - start)
                # Blok metadata (§4): checksum + boyutlar payload ile birlikte tutulur.
                import hashlib as _hl

                result["sha256"] = _hl.sha256(raw_bytes).hexdigest()
                result["raw_bytes"] = int(len(raw_bytes))
                block_records.append(result)
                encoded_payload_bytes += len(result["payload"])

            original = total_elements * itemsize
            writer.write_tensor_streamed(
                tensor_info,
                block_records,
                original_bytes=original,
                sha_hex=sha.hexdigest(),
            )

            progress["completed_tensors"].append(
                {
                    "sequence_id": tensor_info["sequence_id"],
                    "execution_sequence": tensor_info.get("execution_sequence"),
                    "storage_sequence": tensor_info.get("storage_sequence"),
                    "name": name,
                }
            )
            progress_path.write_text(
                json.dumps(progress, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            ratio = original / encoded_payload_bytes if encoded_payload_bytes else 0
            print(
                f"    original={original / 1024**2:.3f} MiB "
                f"encoded={encoded_payload_bytes / 1024**2:.3f} MiB "
                f"ratio={ratio:.3f}x PASS",
                flush=True,
            )
    finally:
        for r in readers.values():
            try:
                r.close()
            except Exception:
                pass

    writer.finalize()
    progress["status"] = "completed"
    progress_path.write_text(
        json.dumps(progress, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        print(f"\nEncode tamamlandi: {output_dir}")
    except UnicodeEncodeError:
        print("\nEncode tamamlandi: output")
