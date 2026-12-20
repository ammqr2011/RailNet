"""PHASE 1 — ArtifactTensorStore: full_artifact'tan runtime tensor yukleme.

Akis: manifest -> tensor_id lookup -> payload dosyasi -> blok metadata ->
blok decode -> raw bytes -> dtype/shape reconstruction -> numpy array.

Dtype politikasi (acik, sessiz cast yok):
- storage dtype: artifact'taki orijinal dtype (BF16). Cache bu formda tutulur (bit-exact).
- compute dtype: `float32` (varsayilan) veya `bfloat16`.
  BF16->FP32 donusumu kayipsiz genislemedir (documented, reversible degil:
  FP32->BF16 geri donus yuvarlama gerektirir ve bit-exact degildir).
- `get(..., dtype=None)` compute dtype dondurur; ham bitler icin `get_raw()` kullanilir.

Tied alias (`lm_head` -> `embed_tokens`): ayni cache objesi paylasilir,
kopya uretilmez. `get()` ayni `tensor_id` icin ayni objeyi dondurur
(compute dtype storage ile ayniysa `is` ile dogrulanabilir).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import numpy as np

from railnet_super_rail.container import ContainerReader

COMPUTE_DTYPES = ("float32", "bfloat16")
TIED_EMBEDDING_NAME = "model.embed_tokens.weight"


def _to_compute(arr: np.ndarray, compute_dtype: str) -> np.ndarray:
    """Storage -> compute donusumu. Tek donusum noktasi (dokumante)."""
    target = np.dtype(compute_dtype)
    if arr.dtype == target:
        return arr
    # BF16->FP32: kayipsiz genisleme. Tersi bit-exact degildir.
    return arr.astype(target)


class ArtifactTensorStore:
    def __init__(
        self,
        artifact_dir: str | Path,
        compute_dtype: str = "float32",
        verify_hashes: bool = False,
        enable_cache: bool = True,
    ):
        if compute_dtype not in COMPUTE_DTYPES:
            raise ValueError(f"compute_dtype must be one of {COMPUTE_DTYPES}")
        self.artifact_dir = Path(artifact_dir)
        self.compute_dtype = compute_dtype
        self.verify_hashes = bool(verify_hashes)
        self.enable_cache = bool(enable_cache)
        self._reader = ContainerReader(self.artifact_dir)
        self._by_id: dict[int, dict] = {}
        self._by_name: dict[str, dict] = {}
        for rec in self._reader.tensor_table:
            self._by_id[int(rec["tensor_id"])] = rec
            self._by_name[rec["name"]] = rec
        self._cache: dict[int, np.ndarray] = {}  # tensor_id -> storage-dtype array
        self.stats = {"loads": 0, "hits": 0, "misses": 0, "verifications": 0}

    # -- lookup ------------------------------------------------------------
    def _record(self, tensor_id: int) -> dict:
        try:
            return self._by_id[int(tensor_id)]
        except KeyError:
            raise KeyError(f"unknown tensor_id: {tensor_id}") from None

    def _load_storage(self, tensor_id: int) -> np.ndarray:
        """Storage-dtype array dondurur (cache'li, bit-exact)."""
        tid = int(tensor_id)
        if self.enable_cache and tid in self._cache:
            self.stats["hits"] += 1
            return self._cache[tid]
        self.stats["misses"] += 1
        rec = self._record(tid)
        arr = np.ascontiguousarray(self._reader.decode_tensor(rec))
        if self.verify_hashes and not self._check_sha(rec, arr):
            raise ValueError(f"SHA-256 mismatch on load: {rec['name']} (strict verify_hashes)")
        if self.enable_cache:
            self._cache[tid] = arr
        self.stats["loads"] += 1
        return arr

    @staticmethod
    def _check_sha(record: dict, arr: np.ndarray) -> bool:
        raw = np.ascontiguousarray(arr).tobytes(order="C")
        return hashlib.sha256(raw).hexdigest() == record.get(
            "sha256_original", record.get("sha256")
        )

    # -- public API ----------------------------------------------------------
    def get(self, tensor_id: int, *, dtype: str | None = None) -> np.ndarray:
        """load_tensor: compute dtype array (varsayilan self.compute_dtype)."""
        arr = self._load_storage(tensor_id)
        return _to_compute(arr, dtype or self.compute_dtype)

    def get_raw(self, tensor_id: int) -> np.ndarray:
        """Ham storage-dtype array (bit-exact, cache objesi)."""
        return self._load_storage(tensor_id)

    def get_by_name(self, name: str, *, dtype: str | None = None) -> np.ndarray:
        """load_tensor_by_name. Tied ref (`... (tied, ...)`) embed'e cozulur."""
        rec = self._resolve_record(name)
        return self.get(int(rec["tensor_id"]), dtype=dtype)

    def get_slice(
        self, tensor_id: int, start: int, end: int, *, dtype: str | None = None
    ) -> np.ndarray:
        """load_tensor_slice: yalnizca [start:end) araligini decode eder."""
        rec = self._record(tensor_id)
        blk = self._reader.decode_range(rec, int(start), int(end))
        return _to_compute(np.ascontiguousarray(blk), dtype or self.compute_dtype)

    def metadata(self, tensor_id: int) -> dict[str, Any]:
        """load_tensor_metadata: tensor_table kaydi (kopya)."""
        return dict(self._record(tensor_id))

    def verify(self, tensor_id: int) -> bool:
        """verify_tensor: shape + dtype + ham-byte SHA dogrulamasi."""
        from railnet_super_rail.container import resolve_storage_dtype

        rec = self._record(tensor_id)
        arr = np.ascontiguousarray(self._reader.decode_tensor(rec))
        self.stats["verifications"] += 1
        shape_ok = tuple(rec["shape"]) == tuple(arr.shape)
        dtype_ok = resolve_storage_dtype(rec).name == arr.dtype.name
        return bool(shape_ok and dtype_ok and self._check_sha(rec, arr))

    def release(self, tensor_id: int) -> None:
        """release_tensor: cache'ten cikar."""
        self._cache.pop(int(tensor_id), None)

    def clear_cache(self) -> None:
        self._cache.clear()

    def resolve_tied(self, name: str) -> dict:
        """Tied weight ref'ini gercek kayda cozer (kopya yok)."""
        return dict(self._resolve_record(name))

    def _resolve_record(self, name: str) -> dict:
        if name in self._by_name:
            return self._by_name[name]
        if "tied" in name:
            # IR'daki `model.embed_tokens.weight (tied, assumed)` formu.
            return self._by_name[TIED_EMBEDDING_NAME]
        raise KeyError(f"unknown tensor name: {name}")

    @property
    def tensor_count(self) -> int:
        return len(self._by_id)
