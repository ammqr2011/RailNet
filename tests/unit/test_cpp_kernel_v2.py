"""The branch-free C++ fp64 kernels (railnet_linear_fp64_v2 / _batch_v2) are bit-identical
to the v1 kernels, which tests/unit/test_exact_backends.py ties to the numpy reference.

v2 changes how the work is scheduled, never which additions happen in which order:
inactive or out-of-range terms add into spare "sink" accumulators that Stage B never
reads (instead of being skipped by a branch), signs are an XOR of the sign bit (instead
of a multiply), four output rows run interleaved, and route ids may be uint16. Each of
those is exercised here against v1, bit for bit, including the edge cases a changed
order would show: signed zeros, values ~80 binary orders apart, rails out of range,
zero signs, and every max_terms the dispatcher specializes (1-4) or not (5, 6).
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from railnet.kernel import CompiledTensor, rail_linear
from railnet.runtime.linear import (
    _load_cpp_module,
    cpp_rail_linear,
    is_cpp_available,
    rail_linear_batch,
)

pytestmark = pytest.mark.skipif(not is_cpp_available(), reason="C++ kernel not buildable here")

P = ctypes.c_void_p


def _ptr(a):
    return a.ctypes.data_as(P)


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


@pytest.fixture(scope="module")
def dll():
    lib = _load_cpp_module()
    # Otherwise the runtime silently keeps using v1 and the wrapper tests pass vacuously.
    assert hasattr(lib, "railnet_linear_fp64_v2"), "stale C++ build: no railnet_linear_fp64_v2"
    assert hasattr(lib, "railnet_linear_fp64_batch_v2"), (
        "stale C++ build: no railnet_linear_fp64_batch_v2"
    )
    return lib


def _v1(dll, x, routes, tr, ts, rails, out_f, in_f, R, T, threads=0):
    y = np.empty(out_f)
    st = dll.railnet_linear_fp64(
        _ptr(x),
        _ptr(routes.astype(np.int32)),
        _ptr(tr),
        _ptr(ts),
        _ptr(rails),
        _ptr(y),
        out_f,
        in_f,
        R,
        T,
        threads,
    )
    assert st == 0
    return y


def _v2(dll, x, routes, tr, ts, rails, out_f, in_f, R, T, threads=0):
    y = np.empty(out_f)
    st = dll.railnet_linear_fp64_v2(
        _ptr(x),
        _ptr(routes),
        routes.dtype.itemsize,
        _ptr(tr),
        _ptr(ts),
        tr.size // T,
        _ptr(rails),
        _ptr(y),
        out_f,
        in_f,
        R,
        T,
        threads,
    )
    assert st == 0
    return y


def _b1(dll, X, routes, tr, ts, rails, out_f, in_f, R, T):
    y = np.empty((X.shape[0], out_f))
    st = dll.railnet_linear_fp64_batch(
        _ptr(X),
        _ptr(routes.astype(np.int32)),
        _ptr(tr),
        _ptr(ts),
        _ptr(rails),
        _ptr(y),
        X.shape[0],
        out_f,
        in_f,
        R,
        T,
        0,
    )
    assert st == 0
    return y


def _b2(dll, X, routes, tr, ts, rails, out_f, in_f, R, T):
    y = np.empty((X.shape[0], out_f))
    st = dll.railnet_linear_fp64_batch_v2(
        _ptr(X),
        _ptr(routes),
        routes.dtype.itemsize,
        _ptr(tr),
        _ptr(ts),
        tr.size // T,
        _ptr(rails),
        _ptr(y),
        X.shape[0],
        out_f,
        in_f,
        R,
        T,
        0,
    )
    assert st == 0
    return y


def _raw_case(seed):
    """Raw kernel inputs with every term-table oddity the kernels must agree on."""
    rng = np.random.default_rng(seed)
    T = 1 + seed % 6  # 1-4 take the specialized paths, 5-6 the generic one
    R = int(rng.integers(1, 130))
    G = int(rng.integers(1, 300))
    out_f, in_f = int(rng.integers(1, 40)), int(rng.integers(1, 300))
    tr = rng.integers(-2, R + 3, (G, T)).astype(np.int32)  # some rails out of range
    ts = rng.choice(np.array([-1, 0, 1], dtype=np.int8), (G, T))  # some zero signs
    rails = rng.standard_normal(R) * 2.0 ** rng.integers(-30, 30, R)
    x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-40, 40, in_f)
    x[rng.random(in_f) < 0.1] = -0.0
    routes = rng.integers(0, G, (out_f, in_f)).astype(np.int32)
    X = rng.standard_normal((int(rng.integers(1, 40)), in_f)) * 2.0 ** rng.integers(
        -40, 40, (1, in_f)
    )
    return x, X, routes, (tr, ts, rails, out_f, in_f, R, T)


@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("route_dtype", [np.int32, np.uint16])
def test_v2_matches_v1_bit_for_bit(dll, seed, route_dtype):
    x, _X, routes, args = _raw_case(seed)
    np.testing.assert_array_equal(
        _bits(_v2(dll, x, routes.astype(route_dtype), *args)), _bits(_v1(dll, x, routes, *args))
    )


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("route_dtype", [np.int32, np.uint16])
def test_batch_v2_matches_batch_v1_bit_for_bit(dll, seed, route_dtype):
    _x, X, routes, args = _raw_case(seed)
    np.testing.assert_array_equal(
        _bits(_b2(dll, X, routes.astype(route_dtype), *args)), _bits(_b1(dll, X, routes, *args))
    )


@pytest.mark.parametrize("threads", [1, 2, 3, 8])
def test_v2_thread_count_does_not_change_bits(dll, threads):
    """Rows are the unit of parallelism, including the partial last group of four."""
    x, _X, routes, (tr, ts, rails, _o, in_f, R, T) = _raw_case(5)
    out_f = 4 * 7 + 3
    routes = np.random.default_rng(9).integers(0, tr.shape[0], (out_f, in_f)).astype(np.uint16)
    args = (tr, ts, rails, out_f, in_f, R, T)
    np.testing.assert_array_equal(
        _bits(_v2(dll, x, routes, *args, threads)), _bits(_v1(dll, x, routes, *args, 1))
    )


def test_v2_rejects_a_bad_route_width(dll):
    x, _X, routes, (tr, ts, rails, out_f, in_f, R, T) = _raw_case(3)
    y = np.empty(out_f)
    st = dll.railnet_linear_fp64_v2(
        _ptr(x),
        _ptr(routes),
        3,
        _ptr(tr),
        _ptr(ts),
        tr.size // T,
        _ptr(rails),
        _ptr(y),
        out_f,
        in_f,
        R,
        T,
        0,
    )
    assert st != 0


def _tensor(rng, out_f, in_f, routes=700, route_dtype=np.uint16):
    rails, max_terms = 96, 4
    lens = rng.integers(1, max_terms + 1, routes)
    rail_bits = np.concatenate(
        [rng.integers(14000, 15950, 48), rng.integers(46800, 48750, 48)]
    ).astype(np.uint16)
    rail_bits[3] = 0x8000  # a -0.0 rail
    return CompiledTensor.from_parts(
        name="t",
        dtype="bf16",
        rail_count=rails,
        max_terms=max_terms,
        rails=rail_bits,
        route_keys=np.arange(routes),
        route_len=lens,
        route_rail=np.concatenate([rng.choice(rails, n, replace=False) for n in lens]).astype(
            np.uint8
        ),
        route_neg=rng.random(int(lens.sum())) < 0.5,
        route_ids=rng.integers(0, routes, (out_f, in_f)).astype(route_dtype),
        shape=(out_f, in_f),
        scale=1.0,
    )


def test_compiled_tensor_keeps_uint16_route_ids():
    ct = _tensor(np.random.default_rng(0), 5, 7)
    assert ct.route_ids.dtype == np.uint16
    ct64 = _tensor(np.random.default_rng(0), 5, 7, route_dtype=np.int64)
    assert ct64.route_ids.dtype == np.int32


@pytest.mark.parametrize("route_dtype", [np.uint16, np.int32])
def test_runtime_wrapper_matches_the_reference(dll, route_dtype):
    """cpp_rail_linear / rail_linear_batch take v2 and still equal the numpy reference.
    plan=False keeps them off the v3 kernel (tests/unit/test_cpp_kernel_v3.py)."""
    rng = np.random.default_rng(42)
    ct = _tensor(rng, 37, 1152, routes=3000, route_dtype=route_dtype)
    x = rng.standard_normal(ct.in_features) * np.exp(rng.uniform(-18, 18, ct.in_features))
    x[:2] = [0.0, -0.0]
    np.testing.assert_array_equal(
        _bits(cpp_rail_linear(x, ct, precision="fp64", plan=False)), _bits(rail_linear(x, ct))
    )
    X = np.stack([x, x[::-1].copy(), -x])
    np.testing.assert_array_equal(
        _bits(rail_linear_batch(X, ct, backend="cpp", precision="fp64", plan=False)),
        _bits(np.stack([rail_linear(r, ct) for r in X])),
    )
    assert getattr(ct, "_v3_plan", None) is None


def test_int32_only_kernels_convert_uint16_routes_once():
    """The fp32 kernel takes int32 ids: a uint16 tensor converts once and reuses the copy."""
    from railnet.runtime.linear import _routes_int32

    ct = _tensor(np.random.default_rng(1), 9, 64)
    a = _routes_int32(ct)
    assert a.dtype == np.int32 and np.array_equal(a, ct.route_ids.reshape(-1))
    assert _routes_int32(ct) is a
    x = np.random.default_rng(2).standard_normal(ct.in_features)
    y32 = cpp_rail_linear(x, ct, precision="fp32")
    np.testing.assert_allclose(y32, rail_linear(x, ct), rtol=1e-5, atol=1e-6)
