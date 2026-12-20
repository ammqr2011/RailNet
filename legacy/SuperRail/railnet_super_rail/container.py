import json
import struct
from pathlib import Path

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import numpy as np
from .bit_utils import sha256_bytes
from .codecs import decode_candidate, CODEC_NAMES

MAGIC = b"RNSR"
VERSION = 1


def resolve_storage_dtype(record: dict) -> np.dtype:
    """Kaydin storage dtype'ini coz.

    `numpy_dtype` alani "<V2" gibi void-string olabilir (BF16'nin ham
    storage gorunumu); isim alani (`dtype="bfloat16"`, ml_dtypes kayitli)
    semantigi tasir. Bu yuzden isim once denenir.
    """
    # Semantik isimler once ("bfloat16" -> ml_dtypes dtype, name=="bfloat16").
    # "<V2" void-gorunumdur (name=="void16") ve yalnizca son care olarak kullanilir.
    # Not: bfloat16'nin kind'i da "V"dir; ayrim `name` uzerinden yapilir.
    for key in ("dtype", "logical_dtype"):
        name = record.get(key)
        if not name:
            continue
        try:
            dt = np.dtype(name)
        except TypeError:
            continue
        if dt.name == name or dt.name != "void16":
            return dt
    # Son care: void da olsa dondur (byte-level islemler icin).
    return np.dtype(record.get("numpy_dtype", record.get("dtype")))


# Blok birimi ELEMENT'tir (byte değil) → dtype-bağımsız.
# BF16 için 65536 element = 131072 byte (128 KiB).
# Kullanıcının "65536 byte ≈ 243 blok" hesabı byte-bazlıdır;
# bizde aynı tensor 7962624/65536 ≈ 122 blok olur.
AVAILABLE_CODECS = [CODEC_NAMES[k] for k in sorted(CODEC_NAMES)]

try:
    from . import __version__ as ENCODER_VERSION
except Exception:
    ENCODER_VERSION = "0.2.0"


class ContainerWriter:
    """Per-tensor payload dosyaları (v0.2 düzeni).

    v0.2: payloads/tensor_XXXXXX.bin (her tensor ayrı, içinde blok header+payload).
      - Paralel encode, resume ve tensor-bazlı verify için iyi.
      - Tek payload.bin'e göre daha fazla dosya, ama SSD/random-access dostu.
    Uzun vade (v0.3): tek payload.bin + tensor_table offsetleri (PCIe/DMA).
      Migrasyon için blok tablosu şimdiden absolute mantıkla tutuluyor:
      her bloğun tensor-dosya içi payload_offset/payload_size/raw_size bilgisi var.
    """

    def __init__(self, output_dir: Path, model_info: dict, catalog: list[dict]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.payload_dir = self.output_dir / "payloads"
        self.payload_dir.mkdir(exist_ok=True)
        self.model_info = model_info
        self.catalog = catalog
        self.tensor_records = []
        self._block_elements = int((catalog[0].get("block_elements", 65536)) if catalog else 65536)

    def write_tensor(self, tensor_info: dict, tensor_array: np.ndarray, block_records: list[dict]):
        raw = np.ascontiguousarray(tensor_array).tobytes()
        # Geriye dönük uyumluluk: blok sha yoksa payload'tan türetilemez,
        # bu yüzden ham bloklar bilinmiyorsa tensor sha yeterli.
        return self.write_tensor_streamed(
            tensor_info,
            block_records,
            original_bytes=len(raw),
            sha_hex=sha256_bytes(raw),
        )

    def write_tensor_streamed(
        self,
        tensor_info: dict,
        block_records: list[dict],
        *,
        original_bytes: int,
        sha_hex: str,
    ):
        tensor_id = int(
            tensor_info.get("tensor_id", tensor_info.get("sequence_id", len(self.tensor_records)))
        )
        payload_name = f"tensor_{tensor_id:06d}.bin"
        payload_path = self.payload_dir / payload_name
        itemsize = int(tensor_info.get("bit_width", 16) // 8) or 2

        with payload_path.open("wb") as f:
            f.write(struct.pack("<4sIQ", MAGIC, VERSION, len(block_records)))
            offset = 16  # tensor dosya header sonrası
            blocks_table = []
            for block_id, record in enumerate(block_records):
                payload = record["payload"]
                block_offset = offset  # bu bloğun header'ının başladığı yer
                payload_offset = offset + 25  # 25B blok header sonrası payload
                f.write(
                    struct.pack(
                        "<BQQQ",
                        record["mode"],
                        record["element_start"],
                        record["element_count"],
                        len(payload),
                    )
                )
                f.write(payload)
                raw_size = int(record["element_count"]) * itemsize
                blocks_table.append(
                    {
                        "block_id": int(block_id),
                        "codec": record.get("name", "unknown"),
                        "mode": int(record["mode"]),
                        "element_start": int(record["element_start"]),
                        "element_count": int(record["element_count"]),
                        "original_size": raw_size,
                        "raw_size": raw_size,
                        "encoded_size": int(len(payload)),
                        "payload_size": int(len(payload)),
                        "payload_offset": int(payload_offset),
                        "block_offset": int(block_offset),
                        "sha256": record.get("sha256"),
                        "candidate_sizes": record.get("candidate_sizes", {}),
                    }
                )
                offset += 25 + len(payload)

        record = {
            **tensor_info,
            "tensor_id": tensor_id,
            "storage_sequence": int(tensor_info.get("storage_sequence", tensor_id)),
            "execution_sequence": int(
                tensor_info.get("execution_sequence", tensor_info.get("sequence_id", tensor_id))
            ),
            "category": tensor_info.get("category", "other"),
            "subrole": tensor_info.get("subrole", tensor_info.get("role", "other")),
            "logical_dtype": tensor_info.get("dtype"),
            "storage_dtype": tensor_info.get("storage_dtype"),
            "endianness": tensor_info.get("endianness", "little"),
            "bit_width": int(tensor_info.get("bit_width", 0)),
            "block_elements": int(tensor_info.get("block_elements", self._block_elements)),
            "block_size_elements": int(tensor_info.get("block_elements", self._block_elements)),
            "block_size_bytes": int(tensor_info.get("block_elements", self._block_elements))
            * itemsize,
            "encoding_policy": tensor_info.get("encoding_policy", "adaptive_lossless"),
            "lossless": True,
            "payload": str(Path("payloads") / payload_name),
            "payload_file": str(Path("payloads") / payload_name),
            "block_count": len(block_records),
            "blocks": blocks_table,
            "encoded_bytes": int(payload_path.stat().st_size),
            "original_bytes": int(original_bytes),
            "sha256_original": sha_hex,
            "sha256": sha_hex,
            "encoding_modes": [r["name"] for r in block_records],
            "candidate_sizes": [r.get("candidate_sizes", {}) for r in block_records],
        }
        self.tensor_records.append(record)
        return record

    def finalize(self):
        original_bytes = sum(r["original_bytes"] for r in self.tensor_records)
        encoded_bytes = sum(r["encoded_bytes"] for r in self.tensor_records)
        cfg = self.model_info.get("config", {}) if isinstance(self.model_info, dict) else {}
        manifest = {
            "format": "railnet-artifact",
            "format_version": VERSION,
            "model": {
                "name": self.model_info.get("input_dir_name", "unknown"),
                "architecture": cfg.get("architectures", cfg.get("model_type", "unknown")),
                "dtype": cfg.get("torch_dtype", "bfloat16"),
                "hidden_size": cfg.get("hidden_size"),
                "intermediate_size": cfg.get("intermediate_size"),
                "num_hidden_layers": cfg.get("num_hidden_layers"),
            },
            "encoder": {
                "name": "railnet-super-rail",
                "version": ENCODER_VERSION,
                "ordering_version": self.model_info.get("ordering_version", "gemma3-logical-v1"),
                "ordering_is_execution_verified": self.model_info.get(
                    "ordering_is_execution_verified", False
                ),
            },
            "encoding": {
                "mode": "lossless",
                "block_elements": self._block_elements,
                "block_unit": "elements (dtype-independent); bytes = elements * (bit_width/8)",
                "available_codecs": AVAILABLE_CODECS,
            },
            "tensors": len(self.tensor_records),
            "tensor_count": len(self.tensor_records),
            "payload_layout": "per-tensor-files",
            "payload_dir": "payloads",
            "payload_file_note": "v0.3 roadmap: single payload.bin + global offsets (PCIe/DMA). v0.2 uses per-tensor files for parallel encode/resume.",
            "total_original_bytes": original_bytes,
            "total_encoded_bytes": encoded_bytes,
            "compression_ratio": (original_bytes / encoded_bytes if encoded_bytes else 0.0),
            "verification": {
                # Encode sırasında her blok decode edilip ham byte ile karşılaştırıldı.
                # Tam model verify ayrı komuttur (verify).
                "status": "encode_self_checked",
                "method": "per_block_decode_equals_raw_bytes",
            },
        }
        (self.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        # execution sırasına göre deterministik yaz
        self.tensor_records.sort(
            key=lambda r: int(r.get("execution_sequence", r.get("tensor_id", 0)))
        )
        (self.output_dir / "tensor_table.json").write_text(
            json.dumps(self.tensor_records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


class ContainerReader:
    def __init__(self, encoded_dir: Path):
        self.encoded_dir = Path(encoded_dir)
        self.manifest = json.loads((self.encoded_dir / "manifest.json").read_text(encoding="utf-8"))
        self.tensor_table = json.loads(
            (self.encoded_dir / "tensor_table.json").read_text(encoding="utf-8")
        )

    def decode_tensor(self, record: dict) -> np.ndarray:
        dtype = resolve_storage_dtype(record)
        shape = tuple(record["shape"])
        numel = 1
        for d in shape:
            numel *= d
        output = np.empty(int(numel), dtype=dtype)

        path = self.encoded_dir / (record.get("payload", record.get("payload_file")))
        with path.open("rb") as f:
            magic, version, block_count = struct.unpack("<4sIQ", f.read(16))
            if magic != MAGIC or version != VERSION:
                raise ValueError(f"Invalid payload header: {path}")

            for _ in range(block_count):
                mode, start, count, payload_len = struct.unpack("<BQQQ", f.read(25))
                payload = f.read(payload_len)
                if len(payload) != payload_len:
                    raise ValueError(f"Truncated payload block: {path}")
                candidate = {
                    "mode": mode,
                    "payload": payload,
                }
                block = decode_candidate(candidate, dtype, (count,))
                output[start : start + count] = block

        return output.reshape(shape)

    def decode_range(self, record: dict, start: int, end: int) -> np.ndarray:
        """Yalnizca [start:end) element araligini decode eder (slice loading).

        Tam tensoru RAM'e almaz; araliga degmeyen bloklar okunmaz/decode edilmez.
        Donus her zaman 1-D storage-dtype array'dir.
        """
        dtype = resolve_storage_dtype(record)
        numel = 1
        for d in record["shape"]:
            numel *= d
        if not (0 <= start <= end <= numel):
            raise ValueError(f"range [{start}:{end}) out of bounds (numel={numel})")
        if start == end:
            return np.empty((0,), dtype=dtype)

        path = self.encoded_dir / (record.get("payload", record.get("payload_file")))
        output = np.empty(int(end - start), dtype=dtype)
        with path.open("rb") as f:
            magic, version, block_count = struct.unpack("<4sIQ", f.read(16))
            if magic != MAGIC or version != VERSION:
                raise ValueError(f"Invalid payload header: {path}")
            for _ in range(block_count):
                mode, bstart, bcount, payload_len = struct.unpack("<BQQQ", f.read(25))
                bend = bstart + bcount
                if bend <= start or bstart >= end:
                    f.seek(payload_len, 1)  # ilgili degil: atla
                    continue
                payload = f.read(payload_len)
                if len(payload) != payload_len:
                    raise ValueError(f"Truncated payload block: {path}")
                block = decode_candidate({"mode": mode, "payload": payload}, dtype, (bcount,))
                lo, hi = max(bstart, start), min(bend, end)
                output[lo - start : hi - start] = block[lo - bstart : hi - bstart]
        return output
