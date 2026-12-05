"""RailNet runtime linear kernel (bit-pattern indexed topology).

API contract (Stage-12 rule):

    output = rail_linear(x, compiled)

`compiled` carries rails + topology + this tensor's route-id
map. It NEVER contains or accepts dense weights.
"""

import hashlib
import itertools
import json
import os
import time
from typing import Callable, Optional
from pathlib import Path

import numpy as np

from railnet.rails.codec import codec_for


def _route_id_array(route_ids) -> np.ndarray:
    """The route-id dtype a CompiledTensor keeps. uint16 ids (every Gemma3 1B tensor has
    < 65,536 routes, and legacy raw BF16 bit patterns are 16-bit) stay uint16: half the
    memory and memory traffic of int32, read directly by the branch-free C++ kernel.
    Anything else becomes int32, as before."""
    ids = np.asarray(route_ids)
    if ids.dtype == np.uint16:
        return ids
    return ids.astype(np.int32, copy=False)


def _cache_root() -> Path | None:
    """The user's cache (RAILNET_CACHE_DIR, else ~/.cache/railnet); None when it is "0"."""
    root = os.environ.get("RAILNET_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "railnet"
    )
    if not root or root == "0":
        return None
    return Path(root)


def _verified_marker(raw: bytes, stored: str, digest: str | None = None) -> Path | None:
    """Where the cache remembers that these exact bytes passed the canonical checksum
    ``stored``, or None without a cache."""
    root = _cache_root()
    if root is None:
        return None
    digest = digest or hashlib.sha256(raw).hexdigest()
    return root / "verified" / f"{digest}-{stored}"


# An artifact parsed once is kept in the user's cache as arrays (``parsed/<SHA-256 of its
# bytes>.npz``): its metadata, rails and route-term tables. The JSON parse and the term
# scatter were ~4 s of a Gemma3 1B model's first token; the arrays load in milliseconds.
# Only bytes that passed the checksum are kept, named by their own hash, so a changed file
# is a miss and is parsed and checked in full. Bump the version when the layout changes.
_PARSED_VERSION = 1
_PARSED_FIELDS = ("rails", "term_rail", "term_sign", "term_active")


def _parsed_path(digest: str) -> Path | None:
    root = _cache_root()
    return None if root is None else root / "parsed" / f"v{_PARSED_VERSION}-{digest}.npz"


def _parsed_load(digest: str) -> dict | None:
    path = _parsed_path(digest)
    if path is None or not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            out = {k: z[k] for k in _PARSED_FIELDS}
            out["meta"] = json.loads(str(z["meta"]))
        return out
    except (OSError, ValueError, KeyError):  # unreadable or foreign: parse the artifact
        return None


def _parsed_store(digest: str, parsed: dict) -> None:
    path = _parsed_path(digest)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(
            tmp, meta=np.array(json.dumps(parsed["meta"])), **{k: parsed[k] for k in _PARSED_FIELDS}
        )
        os.replace(tmp, path)  # whole files only, for a concurrent reader
    except OSError:  # a read-only cache: parse every time
        pass


def _checksum_ok(raw: bytes, data: dict, stored: str, digest: str | None = None) -> bool:
    """The artifact's checksum: SHA-256 of its canonical JSON without the checksum field.
    Re-encoding the canonical form costs ~1 s over a whole model's artifacts, so once a
    file's exact bytes have passed, a marker named by their SHA-256 (and the checksum) is
    kept in the user's cache, and the same bytes are not re-encoded again: any change to
    the file changes its hash and is checked in full."""
    marker = _verified_marker(raw, stored, digest)
    if marker is not None and marker.exists():
        return True
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ok = hashlib.sha256(canonical).hexdigest() == stored
    if ok and marker is not None:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        except OSError:  # a read-only cache: verify every time
            pass
    return ok


class CompiledTensor:
    # The route-id map (out, in), the largest part of a tensor (2 bytes a weight). A tensor
    # given route_ids_loader (the runtime sets one: it can read them from its artifact
    # again) lets it go once the v3 kernel's plan is built -- that kernel reads only its
    # plan -- and reads it again if anything asks for it later (release_route_ids). Gemma3
    # 1B: 1.4 GB of a 5.3 GB process.
    route_ids_loader: Optional[Callable[[], np.ndarray]] = None
    # What the tensor's v3 plan is derived from (a string, or a callable giving one), set by
    # the loader: the plan cache's key (railnet/runtime/plan_cache.py); None: not cached.
    plan_source: object = None

    @property
    def route_ids(self) -> np.ndarray:
        ids = self.__dict__.get("_route_ids")
        if ids is None:
            loader = self.__dict__.get("route_ids_loader")
            if loader is None:
                raise AttributeError("route_ids")
            ids = _route_id_array(loader()).reshape(self.shape)
            self._route_ids = ids
        return ids

    @route_ids.setter
    def route_ids(self, value) -> None:
        self._route_ids = value

    def release_route_ids(self) -> bool:
        """Let the route-id map go where it can be read again; True if it was let go."""
        if self.route_ids_loader is None or self.__dict__.get("_route_ids") is None:
            return False
        self.__dict__["_route_ids"] = None  # (the getter reads it again on demand)
        self.__dict__.pop("_route_ids_i32", None)
        return True

    def __init__(self, artifact_path, raw_bits=None, shape=None, route_ids_loader=None):
        """``raw_bits``: the route ids; or None and ``route_ids_loader``, which reads them
        when something first asks (a tensor whose v3 plan comes from the plan cache never
        does: railnet/runtime/plan_cache.py)."""
        t0 = time.perf_counter()
        with open(artifact_path, "rb") as f:
            raw = f.read()
        digest = hashlib.sha256(raw).hexdigest()
        self.artifact_digest = digest
        parsed = _parsed_load(digest)
        data: dict = {}
        if parsed is None:
            data = json.loads(raw)
            stored = data.pop("checksum_sha256")
            if not _checksum_ok(raw, data, stored, digest):
                self.checksum_ok = False
                raise RuntimeError(f"Artifact checksum FAIL: {artifact_path}")
            parsed = self._parse(data)
            if "compressed_routes" not in data:  # the rare form that needs its JSON again
                _parsed_store(digest, parsed)
        self.checksum_ok = True
        meta = parsed["meta"]
        self.tensor_name = meta["tensor_name"]
        self.rail_count = meta["rail_count"]
        self.max_terms = meta["max_terms"]
        self.dtype = meta["dtype"]
        self.scale = float(meta["scale"])
        if self.dtype == "int8":
            self.rails_f64 = parsed["rails"].astype(np.float64)
            self.rails_int32 = parsed["rails"].astype(np.int32)
        else:
            self.rails_f64 = codec_for(self.dtype).to_f64(parsed["rails"].astype(np.uint16))
            self.rails_int32 = None
        self.term_rail = parsed["term_rail"].astype(np.int32, copy=False)
        self.term_sign = parsed["term_sign"]
        self.term_active = parsed["term_active"]

        if shape is None:
            shape = meta["shape"]
            if shape is None:
                raise ValueError("shape must be provided or present in the artifact JSON")

        if "compressed_routes" in data:
            from railnet.artifacts.compression import decompress_route_ids

            self.route_ids = _route_id_array(
                decompress_route_ids(data["compressed_routes"])
            ).reshape(shape)
        elif raw_bits is None and route_ids_loader is not None:
            self.route_ids_loader = route_ids_loader  # read on first use
        else:
            if raw_bits is None:
                raise ValueError(
                    "raw_bits must be provided if compressed_routes is missing from artifact"
                )
            self.route_ids = _route_id_array(raw_bits).reshape(shape)

        self.shape = tuple(shape)
        self.out_features = int(shape[0])
        self.in_features = int(shape[1])
        self.load_seconds = time.perf_counter() - t0

    @staticmethod
    def _parse(data: dict) -> dict:
        """An artifact's JSON (checksum verified) as the arrays a CompiledTensor keeps."""
        dtype = data.get("dtype", "bf16")
        mt = data["max_terms"]
        is_compact = data.get("metadata", {}).get("route_encoding") == "compact"
        rows = len(data["routes"]) if is_compact else 65_536
        term_rail = np.zeros((rows, mt), dtype=np.int32)
        term_sign = np.zeros((rows, mt), dtype=np.int8)
        term_active = np.zeros((rows, mt), dtype=bool)

        # every route's terms in one flat array, scattered at once (a per-element loop
        # assigning numpy scalars was ~1 s of a Gemma3 1B model's first token)
        routes = data["routes"]
        n_routes = len(routes)
        keys = np.fromiter(map(int, routes), dtype=np.int64, count=n_routes)
        lens = np.fromiter(map(len, routes.values()), dtype=np.int64, count=n_routes)
        total = int(lens.sum())
        if total:
            chain = itertools.chain.from_iterable  # C-level flattening, no Python frames
            flat = np.fromiter(
                chain(chain(routes.values())), dtype=np.int64, count=2 * total
            ).reshape(total, 2)
            starts = np.cumsum(lens) - lens
            row = np.repeat(keys, lens)
            slot = np.arange(total, dtype=np.int64) - np.repeat(starts, lens)
            term_rail[row, slot] = flat[:, 0]
            term_sign[row, slot] = flat[:, 1]
            term_active[row, slot] = True
        return {
            "meta": {
                "tensor_name": data.get("tensor", data.get("scope", "<global>")),
                "rail_count": data["rail_count"],
                "max_terms": mt,
                "dtype": dtype,
                "scale": float(data.get("scale", 1.0)),
                "shape": data.get("shape"),
            },
            "rails": np.array(data["rails"], dtype=np.int64),
            # term_rail fits 16 bits where the rails do (half the cache); widened on load
            "term_rail": term_rail.astype(np.uint16)
            if int(data["rail_count"]) <= 65_535
            else term_rail,
            "term_sign": term_sign,
            "term_active": term_active,
        }

    @classmethod
    def from_parts(
        cls,
        *,
        name: str,
        dtype: str,
        rail_count: int,
        max_terms: int,
        rails: np.ndarray,
        route_keys: np.ndarray,
        route_len: np.ndarray,
        route_rail: np.ndarray,
        route_neg: np.ndarray,
        route_ids: Optional[np.ndarray],
        shape,
        scale: float = 1.0,
        route_ids_loader: Optional[Callable[[], np.ndarray]] = None,
    ) -> "CompiledTensor":
        """Build a CompiledTensor from flat binary route-table arrays.

        This is what the `.rnmodel` container stores (railnet/artifacts/rnmodel.py):
        route `route_keys[k]` has `route_len[k]` terms, taken in order from the
        flat `route_rail` / `route_neg` arrays. The term tables are filled with one
        vectorized scatter instead of a Python loop over a JSON dict, and are
        identical to what `__init__` builds from the equivalent JSON artifact.
        Integrity is checked by the container (per-section SHA-256), not here.
        """
        t0 = time.perf_counter()
        self = cls.__new__(cls)
        self.checksum_ok = True
        self.tensor_name = name
        self.rail_count = int(rail_count)
        self.max_terms = int(max_terms)
        self.dtype = dtype
        self.scale = float(scale)
        if dtype == "int8":
            self.rails_f64 = np.asarray(rails, dtype=np.float64)
            self.rails_int32 = np.asarray(rails, dtype=np.int32)
        else:
            self.rails_f64 = codec_for(dtype).to_f64(np.asarray(rails, dtype=np.uint16))
            self.rails_int32 = None

        keys = np.asarray(route_keys, dtype=np.int64)
        lens = np.asarray(route_len, dtype=np.int64)
        rows = int(keys.max()) + 1 if keys.size else 0
        mt = self.max_terms
        self.term_rail = np.zeros((rows, mt), dtype=np.int32)
        self.term_sign = np.zeros((rows, mt), dtype=np.int8)
        self.term_active = np.zeros((rows, mt), dtype=bool)
        if lens.size and lens.max() > mt:
            raise ValueError(f"{name}: a route has {int(lens.max())} terms > max_terms={mt}")
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]) if lens.size else lens
        row_of_term = np.repeat(keys, lens)
        pos_in_route = np.arange(int(lens.sum())) - np.repeat(starts, lens)
        self.term_rail[row_of_term, pos_in_route] = np.asarray(route_rail, dtype=np.int32)
        self.term_sign[row_of_term, pos_in_route] = np.where(
            np.asarray(route_neg, dtype=bool), -1, 1
        ).astype(np.int8)
        self.term_active[row_of_term, pos_in_route] = True

        if route_ids is None:
            if route_ids_loader is None:
                raise ValueError(f"{name}: route_ids or route_ids_loader is needed")
            self.route_ids_loader = route_ids_loader  # read on first use
        else:
            self.route_ids = _route_id_array(route_ids).reshape(tuple(shape))
        self.shape = tuple(int(d) for d in shape)
        self.out_features = int(self.shape[0])
        self.in_features = int(self.shape[1])
        self.load_seconds = time.perf_counter() - t0
        return self


# ---------------------------------------------------------------------------
# The exact accumulation order
#
# Floating-point addition is not associative, so "exact" backends must agree on
# ONE order, not merely on the math. Every exact backend (this reference, the
# C++ fp64 kernel, the numba fp64 kernel) computes each output as:
#
#   Stage A  G[j, r] = sum over input i = 0, 1, 2, ... (ascending) of
#            sign * x[i], for each term of route(j, i) that uses rail r
#            (a rail appears at most once per route, so within one weight
#            there is nothing to order). Accumulator starts at 0.0.
#   Stage B  Y[j] = G[j, 0] * R[0]; then Y[j] += G[j, r] * R[r] for r = 1..R-1,
#            each product rounded before it is added (no fused multiply-add).
#   Scale    Y *= scale when scale != 1.
#
# Stage A uses np.bincount, whose weighted accumulation is a plain sequential
# loop over its input -- so feeding it the terms in element-major order is what
# fixes the order. Stage B is an explicit loop over rails instead of
# `.sum(axis=1)`, whose pairwise reduction is a numpy implementation detail.
# tests/unit/test_exact_backends.py pins every exact backend to bit-identical
# output.
# ---------------------------------------------------------------------------

_CHUNK_ELEMENTS = 1 << 20


def _stage_b(G, rails_f64, out_features, rail_count):
    Gm = G.reshape(out_features, rail_count)
    Y = Gm[:, 0] * rails_f64[0]
    for r in range(1, rail_count):
        Y += Gm[:, r] * rails_f64[r]
    return Y


def _stage_a_chunks(c):
    """Yield (row_start, row_stop, ii, idx, ss) per chunk of whole rows, with the
    active terms in element-major order (element ascending, term position
    ascending within an element). Row chunks never split a G slot, so chunking
    does not change any accumulation order."""
    in_f = c.in_features
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // in_f)
    flat = c.route_ids.reshape(-1)
    for j0 in range(0, c.out_features, rows_per_chunk):
        j1 = min(c.out_features, j0 + rows_per_chunk)
        g = flat[j0 * in_f : j1 * in_f]
        n = g.size
        act = c.term_active[g]  # (n, max_terms), element-major when flattened
        ii = np.broadcast_to((np.arange(n) % in_f)[:, None], act.shape)[act].astype(np.int32)
        local = ((np.arange(n) // in_f) * c.rail_count).astype(np.int64)
        idx = (local[:, None] + c.term_rail[g])[act]
        ss = c.term_sign[g][act]
        yield j0, j1, ii, idx, ss


def rail_linear(x, compiled):
    """Reference rail linear, float64, in the exact accumulation order above."""
    c = compiled
    x = np.asarray(x, dtype=np.float64)
    R = c.rail_count
    G = np.zeros(c.out_features * R, dtype=np.float64)
    for j0, j1, ii, idx, ss in _stage_a_chunks(c):
        G[j0 * R : j1 * R] = np.bincount(idx, weights=ss * x[ii], minlength=(j1 - j0) * R)
    Y = _stage_b(G, c.rails_f64, c.out_features, R)
    scale = getattr(c, "scale", 1.0)
    if scale != 1.0:
        Y = Y * scale
    return Y


def prepare(c):
    """
    Hoist invariant index/sign structures out of the hot loop.

    Pure restructuring: the element-major term order is the same as
    rail_linear's, so float64 results are bit-identical. Called once per
    tensor before generation.
    """
    if getattr(c, "prepared", False):
        return
    R = c.rail_count
    ii_parts, idx_parts, ss_parts = [], [], []
    for j0, _j1, ii, idx, ss in _stage_a_chunks(c):
        ii_parts.append(ii)  # input index: identical in chunk-local and global terms
        idx_parts.append(idx + j0 * R)
        ss_parts.append(ss)
    if ii_parts:
        c.p_ii = np.concatenate(ii_parts).astype(np.int32)
        c.p_idx = np.concatenate(idx_parts).astype(np.int64)
        c.p_ss = np.concatenate(ss_parts)
    else:
        c.p_ii = np.zeros(0, dtype=np.int32)
        c.p_idx = np.zeros(0, dtype=np.int64)
        c.p_ss = np.zeros(0, dtype=np.int8)
    c.prepared = True


def rail_linear_fast(x, c):
    """
    Prepared fast path. Bit-identical results to rail_linear
    (same accumulation order), roughly 2x faster per call.
    """

    if not getattr(c, "prepared", False):
        prepare(c)

    x = np.asarray(x, dtype=np.float64)
    G = np.bincount(
        c.p_idx,
        weights=c.p_ss * x[c.p_ii],
        minlength=c.out_features * c.rail_count,
    )
    Y = _stage_b(G, c.rails_f64, c.out_features, c.rail_count)
    scale = getattr(c, "scale", 1.0)
    if scale != 1.0:
        Y = Y * scale
    return Y
