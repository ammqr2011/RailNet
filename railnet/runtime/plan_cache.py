"""The exact kernel's v3 plans, kept on disk between runs.

A v3 plan is derived from a tensor's route ids and route terms by the native library --
about 8 s of four cores and 2.76 GB for Gemma3 1B -- and every run built it again, after
unpacking the route ids it is built from. Plans are now kept in the user's cache
(``<RAILNET_CACHE_DIR or ~/.cache/railnet>/plans/``), named by a hash of what they are
derived from: the tensor's content (its artifact's and route map's SHA-256, or a
``.rnmodel``'s section hashes), its shape and term layout, and the native library's source
(the plan builder). A later run maps a tensor's plan from its file (``np.load(mmap_mode=
"r")``): it neither unpacks the route ids nor builds anything, and the plan's pages are
the file's -- shared between processes, evictable -- instead of the process's own memory.
The plan read back is the one built (tests/unit/test_plan_cache.py), so the kernel's
results are the same bits. ``RAILNET_PLAN_CACHE=0`` turns the cache off.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
from pathlib import Path
from typing import Optional

import numpy as np

PLAN_CACHE_VERSION = 1
_lock = threading.Lock()
_state: dict = {}


def enabled() -> bool:
    return os.environ.get("RAILNET_PLAN_CACHE", "1") != "0" and _root() is not None


def _root() -> Optional[Path]:
    from railnet.kernel import _cache_root

    root = _cache_root()
    return None if root is None else root / "plans"


def _native_tag() -> str:
    """The plan builder's version: a hash of the native library's source."""
    tag = _state.get("native")
    if tag is None:
        from railnet.csrc.builder import _source_hash

        tag = _state["native"] = _source_hash()[:16]
    return tag


def _source(c) -> Optional[str]:
    """What ``c``'s plan is derived from (set by the loader; a callable is evaluated once)."""
    src = c.__dict__.get("plan_source")
    if callable(src):
        src = src()
        c.plan_source = src
    return src


def _paths(c) -> Optional[tuple[Path, Path]]:
    root = _root()
    src = _source(c)
    if root is None or not src:
        return None
    ident = "|".join(
        str(v)
        for v in (
            PLAN_CACHE_VERSION,
            src,
            tuple(c.shape),
            c.rail_count,
            c.max_terms,
            c.term_rail.shape,
            c.dtype,
        )
    )
    key = hashlib.sha256(ident.encode()).hexdigest()[:40]
    d = root / _native_tag()
    return d / f"{key}.offsets.npy", d / f"{key}.words.npy"


def load(c) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """``c``'s plan from the cache, ``(plan words, row offsets)``, or None."""
    if not enabled():
        return None
    paths = _paths(c)
    if paths is None or not paths[1].exists():
        return None
    try:
        offsets = np.load(paths[0], allow_pickle=False)
        words = np.load(paths[1], mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):  # unreadable or half-written: build it
        return None
    out_f = int(c.out_features)
    if (
        offsets.dtype != np.int64
        or offsets.shape != (out_f + 1,)
        or words.dtype != np.uint16
        or words.ndim != 1
        or int(offsets[-1]) > words.size
    ):
        return None
    return words, offsets


def store(c, words: np.ndarray, offsets: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Write ``c``'s plan to the cache and return it mapped from there (None: not kept --
    no cache, no room, a read-only cache)."""
    if not enabled():
        return None
    paths = _paths(c)
    if paths is None:
        return None
    off_path, words_path = paths
    try:
        off_path.parent.mkdir(parents=True, exist_ok=True)
        _prune_other_versions(off_path.parent)
        if shutil.disk_usage(off_path.parent).free < words.nbytes + (1 << 30):
            return None  # keep a gigabyte free
        tag = f".{os.getpid()}.{threading.get_ident()}.tmp.npy"
        for path, arr in ((off_path, offsets), (words_path, words)):  # words last: the marker
            tmp = path.with_name(path.name[: -len(".npy")] + tag)
            np.save(tmp, np.ascontiguousarray(arr), allow_pickle=False)
            os.replace(tmp, path)
    except OSError:
        return None
    return load(c)


def _prune_other_versions(current: Path) -> None:
    """Once per process: plans of other native-library versions go (they are never read)."""
    with _lock:
        if _state.get("pruned"):
            return
        _state["pruned"] = True
    for d in current.parent.iterdir():
        if d.is_dir() and d != current:
            shutil.rmtree(d, ignore_errors=True)


def file_digest(path) -> str:
    """SHA-256 of a file's bytes, remembered in the cache by the file's path, size,
    modification time and inode (so a route map is hashed once, not every run)."""
    from railnet.kernel import _cache_root

    p = Path(path).resolve()
    st = p.stat()
    ident = f"{p}|{st.st_size}|{st.st_mtime_ns}|{st.st_ino}"
    root = _cache_root()
    marker = None
    if root is not None:
        marker = root / "digests" / hashlib.sha256(ident.encode()).hexdigest()[:40]
        try:
            return marker.read_text().strip()
        except OSError:
            pass
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    digest = h.hexdigest()
    if marker is not None:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(digest)
        except OSError:
            pass
    return digest


__all__ = ["PLAN_CACHE_VERSION", "enabled", "file_digest", "load", "store"]
