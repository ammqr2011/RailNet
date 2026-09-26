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
      else numpy.
    - "fp32": the fast SIMD path (FMA, 8-wide lanes). Not exact: ~3e-5 max
      absolute logit error on Gemma3 1B. Opt-in only.
"""

from __future__ import annotations

import ctypes
import os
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


def cpp_rail_linear(
    x: np.ndarray,
    compiled: CompiledTensor,
    precision: str = "fp32",
    num_threads: int = 0,
) -> np.ndarray:
    """Execute RailNet linear layer via native C++ SIMD kernel."""
    dll = _load_cpp_module()
    if dll is None:
        raise RuntimeError(
            "Native C++ RailNet kernel is not available. Please ensure a C++ compiler "
            "(MSVC cl.exe, GCC, or Clang) is installed or pre-compile railnet/csrc/rail_kernel.cpp."
        )

    c = compiled
    out_f = int(c.out_features)
    in_f = int(c.in_features)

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
) -> np.ndarray:
    """Rail linear over every row of ``x`` ([n_tokens, in_features]).

    Returns ``[n_tokens, out_features]`` float64. When the backend resolves to
    the C++ kernel at fp64, all rows go through ``railnet_linear_fp64_batch``,
    which decodes each weight's route once per 16 tokens and is bit-identical
    to one call per row; otherwise this is one ``rail_linear_dispatch`` per row.
    """
    x = np.asarray(x)
    c = compiled
    n = int(x.shape[0])
    choice = _resolve_backend(backend, precision)
    dll = _load_cpp_module() if choice in ("cpp", "c++", "simd") else None
    batch_v2 = getattr(dll, "railnet_linear_fp64_batch_v2", None) if dll is not None else None
    batch_fn = getattr(dll, "railnet_linear_fp64_batch", None) if dll is not None else None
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
            x[r], c, backend=backend, precision=precision, num_threads=num_threads
        )
    return out


def rail_linear_dispatch(
    x: np.ndarray,
    compiled: CompiledTensor,
    backend: str = "auto",
    precision: str = "fp64",
    num_threads: int = 0,
) -> np.ndarray:
    """Unified linear dispatch for RailNet.

    Args:
        x: Input activation vector [in_features].
        compiled: CompiledTensor instance.
        backend: "auto", "cpp", "numba", "numpy".
        precision: "fp64" (default; exact, bit-identical across backends) or
            "fp32" (fast SIMD, not exact).
        num_threads: Thread count for multi-threading (0 = default).
    """
    backend_choice = _resolve_backend(backend, precision)

    if backend_choice in ("cpp", "c++", "simd"):
        return cpp_rail_linear(x, compiled, precision=precision, num_threads=num_threads)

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
    "is_cpp_available",
    "is_cpp_exact",
    "auto_backend",
    "is_numba_available",
    "get_available_backends",
]
