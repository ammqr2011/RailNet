"""PHASE 1 testleri: ArtifactTensorStore gercek full_artifact uzerinde.

- 5 rastgele tensor: SafeTensors ham byte ile karsilastirma (shape/dtype/SHA).
- 10 tensor: byte-level eslesme.
- Tied alias ayni obje.
- Slice dogrulugu, lazy-vs-eager esitligi, cache olculebilirligi.
Yavas model dosyalari yoksa skip.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import ml_dtypes  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
NEEDS_MODEL = pytest.mark.skipif(
    not (ROOT / "model_data").exists() or not (ROOT / "full_artifact").exists(),
    reason="model_data veya full_artifact yok",
)

rng = np.random.default_rng(11)


def _store(**kw):
    from railnet_runtime.tensor_store import ArtifactTensorStore

    args = {"artifact_dir": ROOT / "full_artifact", "compute_dtype": "float32"}
    args.update(kw)
    return ArtifactTensorStore(**args)


def _source_bytes(name, start=0, end=None):
    from railnet_super_rail.safetensors_io import ShardBlockReader
    from railnet_super_rail.tensor_catalog import build_tensor_catalog

    cat = {t["name"]: t for t in build_tensor_catalog(ROOT / "model_data")}
    meta = cat[name]
    total = meta["element_count"]
    end = total if end is None else end
    r = ShardBlockReader(meta["shard"])
    try:
        return r.read_block_raw_bytes(name, start, end - start)
    finally:
        r.close()


@NEEDS_MODEL
def test_random_five_tensors_match_source():
    store = _store()
    ids = rng.choice(store.tensor_count, size=5, replace=False).tolist()
    for tid in ids:
        meta = store.metadata(tid)
        raw = np.ascontiguousarray(store.get_raw(tid)).tobytes(order="C")
        src = _source_bytes(meta["name"])
        assert tuple(meta["shape"]) == tuple(store.get_raw(tid).shape)
        assert store.get_raw(tid).dtype.name == meta["dtype"]
        assert raw == src
        assert hashlib.sha256(raw).hexdigest() == meta["sha256_original"]


@NEEDS_MODEL
def test_ten_tensors_byte_level():
    store = _store()
    ids = rng.choice(store.tensor_count, size=10, replace=False).tolist()
    assert len(ids) == 10
    for tid in ids:
        meta = store.metadata(tid)
        assert np.ascontiguousarray(store.get_raw(tid)).tobytes(order="C") == _source_bytes(
            meta["name"]
        )


@NEEDS_MODEL
def test_tied_alias_shares_storage():
    from railnet_runtime.tensor_store import ArtifactTensorStore

    store = ArtifactTensorStore(ROOT / "full_artifact", compute_dtype="bfloat16")
    embed = store.get_by_name("model.embed_tokens.weight")
    tied = store.get_by_name("model.embed_tokens.weight (tied, assumed)")
    assert embed is tied  # kopya yok
    assert store.resolve_tied("model.embed_tokens.weight (tied, assumed)")["tensor_id"] == 0


@NEEDS_MODEL
def test_slice_matches_full():
    store = _store()
    tid = 336  # up_proj, 122 blok
    full = store.get_raw(tid)
    n = full.size
    for start, end in [(0, 100), (65530, 65550), (n - 7, n)]:
        sl = store._reader.decode_range(store.metadata(tid), start, end)
        assert (
            np.ascontiguousarray(sl).tobytes()
            == np.ascontiguousarray(full.reshape(-1)[start:end]).tobytes()
        )
        assert store.get_slice(tid, start, end).shape == (end - start,)


@NEEDS_MODEL
def test_lazy_vs_eager_and_cache_stats():
    lazy = _store()
    eager = _store()
    tid = 10
    for t in [lazy, eager]:  # eager: onceden isit
        t.get(tid)
    assert lazy.get(tid).tobytes() == eager.get(tid).tobytes()
    assert lazy.stats["hits"] >= 1 and lazy.stats["loads"] >= 1
    lazy.release(tid)
    misses_before = lazy.stats["misses"]
    lazy.get(tid)
    assert lazy.stats["misses"] == misses_before + 1


@NEEDS_MODEL
def test_verify_and_metadata_and_unknown():
    store = _store()
    assert store.verify(336) is True
    meta = store.metadata(336)
    assert meta["shape"] == [6912, 1152] and meta["dtype"] == "bfloat16"
    with pytest.raises(KeyError):
        store.get(10**9)
    with pytest.raises(KeyError):
        store.get_by_name("nope.weight")


@NEEDS_MODEL
def test_all_340_tensors_loadable():
    store = _store()
    assert store.tensor_count == 340
    for tid in range(store.tensor_count):
        assert store.metadata(tid)["element_count"] > 0
