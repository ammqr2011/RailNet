from pathlib import Path

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import numpy as np
from .container import ContainerReader
from .tensor_catalog import build_tensor_catalog
from .bit_utils import as_contiguous_bytes, sha256_bytes
from .safetensors_io import ShardBlockReader


def verify_model(input_dir: Path, encoded_dir: Path) -> bool:
    input_dir = Path(input_dir)
    encoded_dir = Path(encoded_dir)
    reader = ContainerReader(encoded_dir)
    catalog = build_tensor_catalog(input_dir)

    encoded_by_name = {x["name"]: x for x in reader.tensor_table}
    if len(catalog) != len(encoded_by_name):
        raise RuntimeError(
            f"Tensor count mismatch: source={len(catalog)} encoded={len(encoded_by_name)}"
        )

    readers: dict[str, ShardBlockReader] = {}
    try:
        for item in catalog:
            if item["shard"] not in readers:
                readers[item["shard"]] = ShardBlockReader(item["shard"])

        all_ok = True
        for i, item in enumerate(catalog):
            name = item["name"]
            print(f"[{i + 1}/{len(catalog)}] verify {name}", flush=True)
            enc = encoded_by_name.get(name)
            if enc is None:
                print("    FAIL missing in encoded container")
                all_ok = False
                continue

            # Kaynak: streaming bloklar halinde ham byte birleştir (büyük tensor dostu)
            src_reader = readers[item["shard"]]
            total = int(item["element_count"])
            block_elems = int(enc.get("block_elements", 65536)) or 65536
            src_parts = []
            for start in range(0, total, block_elems):
                count = min(block_elems, total - start)
                src_parts.append(src_reader.read_block_raw_bytes(name, start, count))
            src_bytes = b"".join(src_parts)

            decoded = np.ascontiguousarray(reader.decode_tensor(enc))
            dec_bytes = as_contiguous_bytes(decoded)

            same_shape = (
                list(enc.get("shape", item["shape"])) == list(item["shape"]) == list(decoded.shape)
            )
            # Dogrudan cozulmus dtype karsilastirmasi (void-gorunum "<V2" degil).
            same_dtype = (
                np.dtype(enc.get("dtype", item["dtype"])).name == np.dtype(item["dtype"]).name
                and decoded.dtype.name == np.dtype(item["dtype"]).name
            )
            same_bytes = src_bytes == dec_bytes
            same_sha = (
                sha256_bytes(src_bytes)
                == enc.get("sha256_original", sha256_bytes(dec_bytes))
                == sha256_bytes(dec_bytes)
            )

            if not (same_shape and same_dtype and same_bytes and same_sha):
                all_ok = False
                print(
                    f"    FAIL shape={same_shape} dtype={same_dtype} "
                    f"bytes={same_bytes} sha={same_sha}"
                )
            else:
                print(f"    PASS sha256={sha256_bytes(dec_bytes)}")
    finally:
        for r in readers.values():
            try:
                r.close()
            except Exception:
                pass

    try:
        print("\nSONUC:", "PASS - bit-exact lossless" if all_ok else "FAIL")
    except UnicodeEncodeError:
        print("\nSONUC:", "PASS - bit-exact lossless" if all_ok else "FAIL")
    return all_ok
