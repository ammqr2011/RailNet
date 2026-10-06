"""RailNet runtime linear layer with high-speed C++/SIMD and Numba JIT auto-dispatch.

Provides unified interface:
    rail_linear_dispatch(x, compiled, backend="auto", precision="fp64", num_threads=0)

Backends:
    - "cpp": High-performance AVX2/AVX-512 OpenMP C++ SIMD kernel.
    - "numba": JIT-compiled parallel CPU gather kernel.
    - "numpy": Original bincount-based reference implementation.
    - "auto": the fastest backend that is EXACT at the requested precision.

Precision:
    - "fp64" (default): every backend follows the exact accumulation order
      defined in railnet/kernel.py and returns results bit-identical to the
      numpy reference -- so the exactness results measured with the reference
      hold for `auto` too. `auto` uses the C++ kernel only if the loaded
      library reports that order (railnet_exact_order_version), else numba,
      else numpy. The C++ kernel runs rail-major (v3) from a per-tensor plan
      built on first use and kept on the tensor (see ``v3_plan``); without a
      plan it runs the branch-free v2 kernel, else v1. All three give the same
      bits.
    - "fp32": the 8-wide FMA SIMD path. Not exact: ~3e-5 max absolute logit
      error on Gemma3 1B. Opt-in only -- and not faster: it gathers rails with
      AVX2 gathers, which are slow on current Xeons (measured 2026-09-26 on a
      4-vCPU cloud Xeon: ~4.1 s per decode token against ~0.4 s exact, and an
      AVX-512 gather 2.5x slower than scalar loads, research/v3_step_microbench.cpp).
"""

from __future__ import annotations

import ctypes
import os
import warnings
from typing import List

import numpy as np

from railnet.kernel import CompiledTensor, prepare, rail_linear, rail_linear_fast
from railnet.runtime.numba_kernel import is_numba_available, numba_rail_linear


def _load_cpp_module():
    try:
        from railnet.csrc.builder import get_native_kernel

        return get_native_kernel()
    except Exception:
        return None


def is_cpp_available() -> bool:
    """Returns True if the native C++ SIMD library is compiled and loadable."""
    return _load_cpp_module() is not None


def is_cpp_exact() -> bool:
    """True if the loaded C++ library implements the exact fp64 order this
    Python code expects -- i.e. it was built from the current rail_kernel.cpp."""
    dll = _load_cpp_module()
    if dll is None:
        return False
    from railnet.csrc.builder import EXPECTED_EXACT_ORDER_VERSION, exact_order_version

    return exact_order_version(dll) == EXPECTED_EXACT_ORDER_VERSION


def get_available_backends() -> List[str]:
    """Returns a list of currently available runtime linear backends."""
    backends = []
    if is_cpp_available():
        backends.append("cpp")
    if is_numba_available():
        backends.append("numba")
    backends.append("numpy")
    return backends


_FP32_WARNED = False


def _warn_fp32() -> None:
    """Once per process: the fp32 path is neither exact nor fast (see the module doc)."""
    global _FP32_WARNED
    if not _FP32_WARNED:
        _FP32_WARNED = True
        warnings.warn(
            "precision='fp32' is not exact and, on current Xeons, ~10x slower than the exact "
            "fp64 kernel (its AVX2 rail gathers); use precision='fp64'",
            RuntimeWarning,
            stacklevel=3,
        )


def cpp_rail_linear(
    x: np.ndarray,
    compiled: CompiledTensor,
    precision: str = "fp32",
    num_threads: int = 0,
    plan: bool = True,
) -> np.ndarray:
    """Execute RailNet linear layer via native C++ SIMD kernel.

    At fp64, ``plan`` lets the rail-major v3 kernel build (once) and keep its
    per-tensor plan; with ``plan=False`` a cached plan is still used, but none
    is built (the v2 kernel runs, same bits, no extra memory).
    """
    dll = _load_cpp_module()
    if dll is None:
        raise RuntimeError(
            "Native C++ RailNet kernel is not available. Please ensure a C++ compiler "
            "(MSVC cl.exe, GCC, or Clang) is installed or pre-compile railnet/csrc/rail_kernel.cpp."
        )

    c = compiled
    out_f = int(c.out_features)
    in_f = int(c.in_features)
    if precision == "fp32":
        _warn_fp32()

    v3 = v3_plan(c, build=plan) if precision == "fp64" else None
    if v3 is not None:
        plan_words, row_offsets = v3
        x_cast = np.ascontiguousarray(x, dtype=np.float64)
        rails_cast = np.ascontiguousarray(c.rails_f64, dtype=np.float64)
        y = np.empty(out_f, dtype=np.float64)
        status = dll.railnet_linear_fp64_v3(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            plan_words.ctypes.data_as(ctypes.c_void_p),
            row_offsets.ctypes.data_as(ctypes.c_void_p),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(out_f),
            ctypes.c_int64(in_f),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_fp64_v3 returned error code {status}")
        scale = float(getattr(c, "scale", 1.0))
        if scale != 1.0:
            y *= scale
        return y

    term_r = np.ascontiguousarray(c.term_rail.reshape(-1), dtype=np.int32)
    term_s = np.ascontiguousarray(c.term_sign.reshape(-1), dtype=np.int8)
    v2 = getattr(dll, "railnet_linear_fp64_v2", None) if precision == "fp64" else None
    if v2 is not None and _v2_fits(c):
        # branch-free exact kernel: reads uint16 or int32 route ids as stored
        routes_v2, route_bytes = _routes_for_v2(c)
        x_cast = np.ascontiguousarray(x, dtype=np.float64)
        rails_cast = np.ascontiguousarray(c.rails_f64, dtype=np.float64)
        y = np.empty(out_f, dtype=np.float64)
        status = v2(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            routes_v2.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int32(route_bytes),
            term_r.ctypes.data_as(ctypes.c_void_p),
            term_s.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(term_r.size // int(c.max_terms)),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(out_f),
            ctypes.c_int64(in_f),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(c.max_terms),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_fp64_v2 returned error code {status}")
        scale = float(getattr(c, "scale", 1.0))
        if scale != 1.0:
            y *= scale
        return y

    routes = _routes_int32(c)

    is_int8 = getattr(c, "dtype", "bf16") == "int8"
    scale = float(getattr(c, "scale", 1.0))

    if precision == "w8a16":
        x_cast = np.ascontiguousarray(x, dtype=np.int16)
        rails_cast = (
            np.ascontiguousarray(c.rails_int32, dtype=np.int32)
            if getattr(c, "rails_int32", None) is not None
            else np.ascontiguousarray(c.rails_f64, dtype=np.int32)
        )
        y = np.empty(out_f, dtype=np.int32)
        status = dll.railnet_linear_int8_w8a16(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            routes.ctypes.data_as(ctypes.c_void_p),
            term_r.ctypes.data_as(ctypes.c_void_p),
            term_s.ctypes.data_as(ctypes.c_void_p),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(out_f),
            ctypes.c_int64(in_f),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(c.max_terms),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_int8_w8a16 returned error code {status}")
        return y

    if is_int8:
        x_cast = np.ascontiguousarray(x, dtype=np.float32)
        rails_cast = (
            np.ascontiguousarray(c.rails_int32, dtype=np.int32)
            if getattr(c, "rails_int32", None) is not None
            else np.ascontiguousarray(c.rails_f64, dtype=np.int32)
        )
        y = np.empty(out_f, dtype=np.float32)
        status = dll.railnet_linear_int8_w8a_float(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            routes.ctypes.data_as(ctypes.c_void_p),
            term_r.ctypes.data_as(ctypes.c_void_p),
            term_s.ctypes.data_as(ctypes.c_void_p),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_float(scale),
            ctypes.c_int64(out_f),
            ctypes.c_int64(in_f),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(c.max_terms),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_int8_w8a_float returned error code {status}")
        return y

    if precision == "fp64":
        x_cast = np.ascontiguousarray(x, dtype=np.float64)
        rails_cast = np.ascontiguousarray(c.rails_f64, dtype=np.float64)
        y = np.empty(out_f, dtype=np.float64)
        status = dll.railnet_linear_fp64(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            routes.ctypes.data_as(ctypes.c_void_p),
            term_r.ctypes.data_as(ctypes.c_void_p),
            term_s.ctypes.data_as(ctypes.c_void_p),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(out_f),
            ctypes.c_int64(in_f),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(c.max_terms),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_fp64 returned error code {status}")
        if scale != 1.0:
            y *= scale
        return y
    else:
        x_cast = np.ascontiguousarray(x, dtype=np.float32)
        rails_cast = np.ascontiguousarray(c.rails_f64, dtype=np.float32)
        y = np.empty(out_f, dtype=np.float32)
        status = dll.railnet_linear_fp32(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            routes.ctypes.data_as(ctypes.c_void_p),
            term_r.ctypes.data_as(ctypes.c_void_p),
            term_s.ctypes.data_as(ctypes.c_void_p),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(out_f),
            ctypes.c_int64(in_f),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(c.max_terms),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_fp32 returned error code {status}")
        if scale != 1.0:
            y *= np.float32(scale)
        return y


_V2_MAX_RAILS = 65_535 - 8  # the v2 kernels index rails + 8 sink slots with 16 bits


def _v2_fits(c) -> bool:
    """A tensor the branch-free v2 kernels take; anything else stays on v1 (same bits)."""
    return getattr(c, "dtype", "bf16") != "int8" and int(c.rail_count) <= _V2_MAX_RAILS


def _routes_for_v2(c) -> tuple[np.ndarray, int]:
    """Route ids as the v2 kernels read them: uint16 or int32, contiguous, no copy when stored so."""
    ids = c.route_ids.reshape(-1)
    if ids.dtype == np.uint16:
        return np.ascontiguousarray(ids), 2
    return np.ascontiguousarray(ids, dtype=np.int32), 4


def _routes_int32(c) -> np.ndarray:
    """int32 route ids for the kernels that take only int32 (fp32, int8, v1). A tensor that
    stores uint16 ids converts once and keeps the copy, instead of copying on every call."""
    ids = c.route_ids.reshape(-1)
    if ids.dtype == np.int32:
        return np.ascontiguousarray(ids)
    cached = getattr(c, "_route_ids_i32", None)
    if cached is None or cached.size != ids.size:
        cached = np.ascontiguousarray(ids, dtype=np.int32)
        try:
            c._route_ids_i32 = cached
        except AttributeError:  # an object that refuses new attributes: convert per call
            pass
    return cached


_V3_MAX_IN = 32_767  # plan entries index [x, +0.0, -x] (2 * in + 1 doubles) with 16 bits


def _v3_fits(c) -> bool:
    """A tensor the rail-major v3 kernels take; anything else stays on v2/v1 (same bits)."""
    return (
        getattr(c, "dtype", "bf16") != "int8"
        and int(c.in_features) <= _V3_MAX_IN
        and int(c.rail_count) <= 8_191  # a plan block's store slots (8 rows) fit 16 bits
    )


def v3_plan(c, build: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    """The rail-major v3 kernel's plan for ``c``: ``(plan words, row offsets)``.

    Built by the C++ library on first use and kept on the tensor (``c._v3_plan``).
    For every row it lists each rail's signed input indices in exact-order-version-1
    order, nine lanes running the rails of eight rows back to back: about 4-5.7 bytes
    per weight on Gemma3 1B (route ids are 2; fewer with more rails, which route in
    fewer terms) -- derived from the artifact, never stored in it, but kept in the user's
    plan cache for the next run (railnet/runtime/plan_cache.py). Returns None, and the caller
    falls back to v2 (same bits), if the library has no v3, the tensor does not fit
    (``_v3_fits``), the plan cannot be encoded, or ``build`` is False and no plan is cached.
    """
    out_f = int(c.out_features)
    cached = getattr(c, "_v3_plan", None)
    if cached is not None and cached[1].size == out_f + 1:
        return cached
    if not _v3_fits(c):
        return None
    dll = _load_cpp_module()
    fn = getattr(dll, "railnet_fp64_v3_plan", None) if dll is not None else None
    if fn is None or getattr(dll, "railnet_linear_fp64_v3", None) is None:
        return None
    from railnet.runtime import plan_cache

    kept = plan_cache.load(c)  # built by an earlier run: mapped from its file
    if kept is not None:
        return _keep_plan(c, kept)
    if not build:
        return None
    routes, route_bytes = _routes_for_v2(c)
    term_r = np.ascontiguousarray(c.term_rail.reshape(-1), dtype=np.int32)
    term_s = np.ascontiguousarray(c.term_sign.reshape(-1), dtype=np.int8)
    row_offsets = np.zeros(out_f + 1, dtype=np.int64)
    head = (
        routes.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int32(route_bytes),
        term_r.ctypes.data_as(ctypes.c_void_p),
        term_s.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(term_r.size // int(c.max_terms)),
        ctypes.c_int64(out_f),
        ctypes.c_int64(int(c.in_features)),
        ctypes.c_int32(c.rail_count),
        ctypes.c_int32(c.max_terms),
        row_offsets.ctypes.data_as(ctypes.c_void_p),
    )
    words = int(fn(*head, None, ctypes.c_int64(0), ctypes.c_int32(0)))
    if words == -4:  # more groups than the plan header encodes: v2 runs this tensor
        return None
    if words < 0:
        raise RuntimeError(f"railnet_fp64_v3_plan returned error code {words}")
    plan_words = np.empty(words, dtype=np.uint16)
    filled = int(
        fn(
            *head,
            plan_words.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(words),
            ctypes.c_int32(0),
        )
    )
    if filled != words:
        raise RuntimeError(f"railnet_fp64_v3_plan returned {filled}, expected {words}")
    # kept for the next run, and used from the file (the pages are the file's)
    built = plan_cache.store(c, plan_words, row_offsets) or (plan_words, row_offsets)
    return _keep_plan(c, built)


def _keep_plan(c, plan: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    try:
        c._v3_plan = plan
    except AttributeError:  # an object that refuses new attributes: plan per call
        return plan
    # the plan is all the v3 kernels read: the route ids go where they can be read again
    if os.environ.get("RAILNET_KEEP_ROUTE_IDS", "0") != "1":
        release = getattr(c, "release_route_ids", None)
        if release is not None:
            release()
    return plan


def auto_backend(precision: str = "fp64") -> str:
    """Which backend "auto" resolves to at this precision on this machine."""
    if precision == "fp64":
        if is_cpp_exact():
            return "cpp"
        if is_numba_available():
            return "numba"
        return "numpy"
    if is_cpp_available():
        return "cpp"
    if is_numba_available():
        return "numba"
    return "numpy"


def _resolve_backend(backend: str, precision: str) -> str:
    choice = backend.lower()
    if choice == "auto":
        choice = os.environ.get("RAILNET_BACKEND", "").lower() or auto_backend(precision)
    return choice


def rail_linear_batch(
    x: np.ndarray,
    compiled: CompiledTensor,
    backend: str = "auto",
    precision: str = "fp64",
    num_threads: int = 0,
    plan: bool = True,
) -> np.ndarray:
    """Rail linear over every row of ``x`` ([n_tokens, in_features]).

    Returns ``[n_tokens, out_features]`` float64. When the backend resolves to
    the C++ kernel at fp64, all rows go through one batched kernel (v3 from the
    tensor's plan, which reads each row's plan once per 4 tokens; else v2/v1,
    which decode each weight's route once per 16 tokens), bit-identical to one
    call per row; otherwise this is one ``rail_linear_dispatch`` per row.
    ``plan`` is as in ``cpp_rail_linear``.
    """
    x = np.asarray(x)
    c = compiled
    if x.ndim != 2 or x.shape[1] != int(c.in_features):
        # the native kernels read n x in_features values: anything else would read past x
        raise ValueError(f"x must be (n, {int(c.in_features)}), not {x.shape}")
    n = int(x.shape[0])
    choice = _resolve_backend(backend, precision)
    dll = _load_cpp_module() if choice in ("cpp", "c++", "simd") else None
    batch_v3 = getattr(dll, "railnet_linear_fp64_batch_v3", None) if dll is not None else None
    batch_v2 = getattr(dll, "railnet_linear_fp64_batch_v2", None) if dll is not None else None
    batch_fn = getattr(dll, "railnet_linear_fp64_batch", None) if dll is not None else None
    v3 = v3_plan(c, build=plan) if n > 1 and precision == "fp64" and batch_v3 is not None else None
    if v3 is not None and batch_v3 is not None:
        plan_words, row_offsets = v3
        x_cast = np.ascontiguousarray(x, dtype=np.float64)
        rails_cast = np.ascontiguousarray(c.rails_f64, dtype=np.float64)
        y = np.empty((n, int(c.out_features)), dtype=np.float64)
        status = batch_v3(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            plan_words.ctypes.data_as(ctypes.c_void_p),
            row_offsets.ctypes.data_as(ctypes.c_void_p),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(n),
            ctypes.c_int64(int(c.out_features)),
            ctypes.c_int64(int(c.in_features)),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_fp64_batch_v3 returned error code {status}")
        scale = float(getattr(c, "scale", 1.0))
        if scale != 1.0:
            y *= scale
        return y
    if n > 1 and precision == "fp64" and batch_v2 is not None and _v2_fits(c):
        x_cast = np.ascontiguousarray(x, dtype=np.float64)
        routes_v2, route_bytes = _routes_for_v2(c)
        term_r = np.ascontiguousarray(c.term_rail.reshape(-1), dtype=np.int32)
        term_s = np.ascontiguousarray(c.term_sign.reshape(-1), dtype=np.int8)
        rails_cast = np.ascontiguousarray(c.rails_f64, dtype=np.float64)
        y = np.empty((n, int(c.out_features)), dtype=np.float64)
        status = batch_v2(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            routes_v2.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int32(route_bytes),
            term_r.ctypes.data_as(ctypes.c_void_p),
            term_s.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(term_r.size // int(c.max_terms)),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(n),
            ctypes.c_int64(int(c.out_features)),
            ctypes.c_int64(int(c.in_features)),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(c.max_terms),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_fp64_batch_v2 returned error code {status}")
        scale = float(getattr(c, "scale", 1.0))
        if scale != 1.0:
            y *= scale
        return y
    if (
        n > 1
        and precision == "fp64"
        and batch_fn is not None
        and getattr(c, "dtype", "bf16") != "int8"
    ):
        x_cast = np.ascontiguousarray(x, dtype=np.float64)
        routes = _routes_int32(c)
        term_r = np.ascontiguousarray(c.term_rail.reshape(-1), dtype=np.int32)
        term_s = np.ascontiguousarray(c.term_sign.reshape(-1), dtype=np.int8)
        rails_cast = np.ascontiguousarray(c.rails_f64, dtype=np.float64)
        y = np.empty((n, int(c.out_features)), dtype=np.float64)
        status = batch_fn(
            x_cast.ctypes.data_as(ctypes.c_void_p),
            routes.ctypes.data_as(ctypes.c_void_p),
            term_r.ctypes.data_as(ctypes.c_void_p),
            term_s.ctypes.data_as(ctypes.c_void_p),
            rails_cast.ctypes.data_as(ctypes.c_void_p),
            y.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(n),
            ctypes.c_int64(int(c.out_features)),
            ctypes.c_int64(int(c.in_features)),
            ctypes.c_int32(c.rail_count),
            ctypes.c_int32(c.max_terms),
            ctypes.c_int32(num_threads),
        )
        if status != 0:
            raise RuntimeError(f"railnet_linear_fp64_batch returned error code {status}")
        scale = float(getattr(c, "scale", 1.0))
        if scale != 1.0:
            y *= scale
        return y

    out = np.empty((n, int(c.out_features)), dtype=np.float64)
    for r in range(n):
        out[r] = rail_linear_dispatch(
            x[r], c, backend=backend, precision=precision, num_threads=num_threads, plan=plan
        )
    return out


def rail_linear_dispatch(
    x: np.ndarray,
    compiled: CompiledTensor,
    backend: str = "auto",
    precision: str = "fp64",
    num_threads: int = 0,
    plan: bool = True,
) -> np.ndarray:
    """Unified linear dispatch for RailNet.

    Args:
        x: Input activation vector [in_features].
        compiled: CompiledTensor instance.
        backend: "auto", "cpp", "numba", "numpy".
        precision: "fp64" (default; exact, bit-identical across backends) or
            "fp32" (fast SIMD, not exact).
        num_threads: Thread count for multi-threading (0 = default).
        plan: let the C++ fp64 path build the tensor's v3 plan (see ``v3_plan``).
    """
    backend_choice = _resolve_backend(backend, precision)

    if backend_choice in ("cpp", "c++", "simd"):
        return cpp_rail_linear(x, compiled, precision=precision, num_threads=num_threads, plan=plan)

    elif backend_choice == "numba":
        return numba_rail_linear(x, compiled, precision=precision)

    elif backend_choice in ("numpy", "reference"):
        return rail_linear_fast(x, compiled)

    else:
        raise ValueError(f"Unknown backend '{backend}'. Available: {get_available_backends()}")


__all__ = [
    "CompiledTensor",
    "prepare",
    "rail_linear",
    "rail_linear_fast",
    "cpp_rail_linear",
    "numba_rail_linear",
    "rail_linear_dispatch",
    "rail_linear_batch",
    "v3_plan",
    "is_cpp_available",
    "is_cpp_exact",
    "auto_backend",
    "is_numba_available",
    "get_available_backends",
]
