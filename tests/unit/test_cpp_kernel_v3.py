"""The rail-major C++ fp64 kernels (railnet_linear_fp64_v3 / _batch_v3) are bit-identical
to the v1 kernels, which tests/unit/test_exact_backends.py ties to the numpy reference.

v3 reorders the work, never the additions any accumulator sees: a per-tensor plan lists
each rail of a row with its signed input indices in v1's (input, term) order, and nine
lanes run the rails of eight rows at a time, each lane's rails one after another across
groups of steps, summed in registers. At a group's end a lane stores its accumulator and
restarts from +0.0 (a bitwise AND) or goes on untouched. Lists are padded with an index
of a +0.0 slot; a padded add is a no-op because no accumulator is ever -0.0. Negative
terms index a pre-negated copy of x.

Each of those is checked against v1, bit for bit: signed zeros and infinities, values ~80
binary orders apart, rails out of range, zero signs, a rail repeated inside one route,
every max_terms 1-6, odd row counts (a last block of one row), rows with one rail or
none, one rail much longer than all others, a list longer than a group's step count,
8,191 rails (the largest store slot), batches that split into several passes, and
accumulator slots no lane writes (a rail a row never uses) after a call that left them dirty.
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
    v3_plan,
)

pytestmark = pytest.mark.skipif(not is_cpp_available(), reason="C++ kernel not buildable here")

P = ctypes.c_void_p


def _ptr(a):
    return a.ctypes.data_as(P) if a is not None else None


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


@pytest.fixture(scope="module")
def dll():
    lib = _load_cpp_module()
    # Otherwise the runtime silently falls back to v2 and the wrapper tests pass vacuously.
    for name in ("railnet_fp64_v3_plan", "railnet_linear_fp64_v3", "railnet_linear_fp64_batch_v3"):
        assert hasattr(lib, name), f"stale C++ build: no {name}"
    return lib


def _plan(dll, routes, tr, ts, out_f, in_f, R, T, threads=0):
    off = np.zeros(out_f + 1, dtype=np.int64)
    head = (_ptr(routes), routes.dtype.itemsize, _ptr(tr), _ptr(ts), tr.size // T)
    words = dll.railnet_fp64_v3_plan(*head, out_f, in_f, R, T, _ptr(off), None, 0, threads)
    assert words > 0, words
    plan = np.empty(words, dtype=np.uint16)
    filled = dll.railnet_fp64_v3_plan(
        *head, out_f, in_f, R, T, _ptr(off), _ptr(plan), words, threads
    )
    assert filled == words
    return plan, off


def _v1(dll, x, routes, tr, ts, rails, out_f, in_f, R, T):
    y = np.empty(out_f)
    r32 = routes.astype(np.int32)
    st = dll.railnet_linear_fp64(
        _ptr(x), _ptr(r32), _ptr(tr), _ptr(ts), _ptr(rails), _ptr(y), out_f, in_f, R, T, 0
    )
    assert st == 0
    return y


def _v3(dll, x, plan, off, rails, out_f, in_f, R, threads=0):
    y = np.empty(out_f)
    st = dll.railnet_linear_fp64_v3(
        _ptr(x), _ptr(plan), _ptr(off), _ptr(rails), _ptr(y), out_f, in_f, R, threads
    )
    assert st == 0
    return y


def _b3(dll, X, plan, off, rails, out_f, in_f, R, threads=0):
    y = np.empty((X.shape[0], out_f))
    st = dll.railnet_linear_fp64_batch_v3(
        _ptr(X), _ptr(plan), _ptr(off), _ptr(rails), _ptr(y), X.shape[0], out_f, in_f, R, threads
    )
    assert st == 0
    return y


def _raw_case(seed):
    """Raw kernel inputs with every term-table oddity the kernels must agree on."""
    rng = np.random.default_rng(seed)
    T = 1 + seed % 6
    R = int(rng.integers(1, 130))
    G = int(rng.integers(1, 300))
    out_f, in_f = int(rng.integers(1, 40)), int(rng.integers(1, 300))
    tr = rng.integers(-2, R + 3, (G, T)).astype(np.int32)  # out of range; repeats in a route
    ts = rng.choice(np.array([-1, 0, 1], dtype=np.int8), (G, T))  # some zero signs
    rails = rng.standard_normal(R) * 2.0 ** rng.integers(-30, 30, R)
    x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-40, 40, in_f)
    x[rng.random(in_f) < 0.1] = -0.0
    x[rng.random(in_f) < 0.03] = np.inf
    x[rng.random(in_f) < 0.03] = -np.inf
    routes = rng.integers(0, G, (out_f, in_f)).astype(np.int32)
    X = rng.standard_normal((int(rng.integers(1, 40)), in_f)) * 2.0 ** rng.integers(
        -40, 40, (1, in_f)
    )
    X[rng.random(X.shape) < 0.05] = -0.0
    return x, X, routes, (tr.reshape(-1), ts.reshape(-1), rails, out_f, in_f, R, T)


@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("route_dtype", [np.int32, np.uint16])
def test_v3_matches_v1_bit_for_bit(dll, seed, route_dtype):
    x, _X, routes, (tr, ts, rails, out_f, in_f, R, T) = _raw_case(seed)
    plan, off = _plan(dll, routes.astype(route_dtype), tr, ts, out_f, in_f, R, T)
    np.testing.assert_array_equal(
        _bits(_v3(dll, x, plan, off, rails, out_f, in_f, R)),
        _bits(_v1(dll, x, routes, tr, ts, rails, out_f, in_f, R, T)),
    )


@pytest.fixture(params=["avx2", "avx512"])
def isa(request, dll):
    """The batched kernel's eight-token blocks with two AVX2 vectors per lane, and with one
    AVX-512 vector where the CPU and the OS have it (chosen at run time): the same bits."""
    was = dll.railnet_v3_avx512(-1)
    on = dll.railnet_v3_avx512(1 if request.param == "avx512" else 0)
    if request.param == "avx512" and not on:
        pytest.skip("no AVX-512 on this machine")
    yield request.param
    dll.railnet_v3_avx512(1 if was else 0)


@pytest.mark.parametrize("seed", range(12))
def test_batch_v3_matches_v1_per_token(dll, seed, isa):
    _x, X, routes, (tr, ts, rails, out_f, in_f, R, T) = _raw_case(seed)
    plan, off = _plan(dll, routes.astype(np.uint16), tr, ts, out_f, in_f, R, T)
    want = np.stack([_v1(dll, row, routes, tr, ts, rails, out_f, in_f, R, T) for row in X])
    np.testing.assert_array_equal(_bits(_b3(dll, X, plan, off, rails, out_f, in_f, R)), _bits(want))


def test_batch_v3_in_several_passes(dll, isa):
    """A token table too big for one pass over the rows (in_features 20,000: 1.3 MB per
    4-token block) runs one block per pass; 9 tokens leave a partial last block."""
    rng = np.random.default_rng(3)
    out_f, in_f, R, T, G = 5, 20_000, 96, 4, 500
    tr = rng.integers(0, R, G * T).astype(np.int32)
    ts = rng.choice(np.array([-1, 0, 1], dtype=np.int8), G * T)
    rails = rng.standard_normal(R)
    routes = rng.integers(0, G, (out_f, in_f)).astype(np.uint16)
    X = rng.standard_normal((9, in_f))
    plan, off = _plan(dll, routes, tr, ts, out_f, in_f, R, T)
    want = np.stack([_v1(dll, row, routes, tr, ts, rails, out_f, in_f, R, T) for row in X])
    np.testing.assert_array_equal(_bits(_b3(dll, X, plan, off, rails, out_f, in_f, R)), _bits(want))


@pytest.mark.parametrize("threads", [1, 2, 3, 8])
def test_v3_thread_count_does_not_change_bits(dll, threads):
    x, X, routes, (tr, ts, rails, _o, in_f, R, T) = _raw_case(5)
    out_f = 31
    routes = np.random.default_rng(9).integers(0, tr.size // T, (out_f, in_f)).astype(np.uint16)
    plan, off = _plan(dll, routes, tr, ts, out_f, in_f, R, T, threads)
    want = _v1(dll, x, routes, tr, ts, rails, out_f, in_f, R, T)
    np.testing.assert_array_equal(
        _bits(_v3(dll, x, plan, off, rails, out_f, in_f, R, threads)), _bits(want)
    )
    batch = _b3(dll, X, plan, off, rails, out_f, in_f, R, threads)
    np.testing.assert_array_equal(
        _bits(batch[0]), _bits(_v1(dll, X[0], routes, tr, ts, rails, out_f, in_f, R, T))
    )


def test_rows_with_one_rail_or_none(dll):
    """Row 0: every weight takes one term on one rail -- one lane runs the whole row while
    the others idle. Row 1: no active term at all. Row 2: one rail much longer than the
    rest, so its lane goes on across many groups."""
    in_f, R, T = 200, 16, 3
    tr = np.array([[5, 0, 0], [2, 7, 9], [1, 2, 3], [5, 11, 4]], dtype=np.int32).reshape(-1)
    ts = np.array([[-1, 0, 0], [0, 0, 0], [1, -1, 1], [1, 1, -1]], dtype=np.int8).reshape(-1)
    rng = np.random.default_rng(4)
    routes = np.stack(
        [
            np.zeros(in_f, dtype=np.int32),
            np.ones(in_f, dtype=np.int32),
            rng.choice([0, 2, 3], in_f, p=[0.6, 0.2, 0.2]).astype(np.int32),
        ]
    )
    rails = rng.standard_normal(R)
    rails[0] = -0.0
    x = rng.standard_normal(in_f)
    plan, off = _plan(dll, routes.astype(np.uint16), tr, ts, 3, in_f, R, T)
    np.testing.assert_array_equal(
        _bits(_v3(dll, x, plan, off, rails, 3, in_f, R)),
        _bits(_v1(dll, x, routes, tr, ts, rails, 3, in_f, R, T)),
    )


@pytest.mark.parametrize("batch", [False, True])
def test_empty_slots_are_zeroed_not_left_from_an_earlier_call(dll, batch):
    """Stage B reads every slot of a block, but a lane stores only to rails a row uses:
    the rest (and every rail of the rows past the end) must read +0.0. A sparse tensor --
    200 rails, 5 inputs, 13 rows -- right after a dense call whose accumulators the
    allocator hands back full of other values: any slot left unzeroed shows."""
    rng = np.random.default_rng(3)
    R, T = 200, 3
    for trial in range(3):
        # dense: every slot of every block written with large values
        G = 400
        tr = rng.integers(0, R, (G, T)).astype(np.int32).reshape(-1)
        ts = np.ones(G * T, dtype=np.int8)
        rails = rng.standard_normal(R) * 1e30
        in_f, out_f = 600, 40
        routes = rng.integers(0, G, (out_f, in_f)).astype(np.uint16)
        plan, off = _plan(dll, routes, tr, ts, out_f, in_f, R, T)
        X = rng.standard_normal((5, in_f)) * 1e30
        _b3(dll, X, plan, off, rails, out_f, in_f, R) if batch else _v3(
            dll, X[0], plan, off, rails, out_f, in_f, R
        )
        # sparse
        in_f, out_f = 5, 13
        routes = rng.integers(0, G, (out_f, in_f)).astype(np.uint16)
        plan, off = _plan(dll, routes, tr, ts, out_f, in_f, R, T)
        X = rng.standard_normal((3, in_f))
        want = np.stack([_v1(dll, row, routes, tr, ts, rails, out_f, in_f, R, T) for row in X])
        got = (
            _b3(dll, X, plan, off, rails, out_f, in_f, R)
            if batch
            else np.stack([_v3(dll, row, plan, off, rails, out_f, in_f, R) for row in X])
        )
        np.testing.assert_array_equal(_bits(got), _bits(want), err_msg=f"trial {trial}")


def test_plan_rejects_what_it_cannot_encode(dll):
    x, _X, routes, (tr, ts, rails, out_f, in_f, R, T) = _raw_case(3)
    off = np.zeros(out_f + 1, dtype=np.int64)
    args = (_ptr(tr), _ptr(ts), tr.size // T, out_f, in_f, R, T, _ptr(off))
    r32 = routes.astype(np.int32)
    assert dll.railnet_fp64_v3_plan(_ptr(r32), 3, *args, None, 0, 0) == -2  # route width
    bad = r32.copy()
    bad[0, 0] = tr.size // T  # one past the table
    assert dll.railnet_fp64_v3_plan(_ptr(bad), 4, *args, None, 0, 0) == -2
    big = (_ptr(tr), _ptr(ts), tr.size // T, 1, 32_768, R, T, _ptr(off))
    assert dll.railnet_fp64_v3_plan(_ptr(np.zeros(32_768, np.int32)), 4, *big, None, 0, 0) == -2
    words = dll.railnet_fp64_v3_plan(_ptr(r32), 4, *args, None, 0, 0)
    assert words > 0
    short = np.empty(words, dtype=np.uint16)
    assert dll.railnet_fp64_v3_plan(_ptr(r32), 4, *args, _ptr(short), words - 1, 0) == -5
    # 8,192 rails: a block's store slots (8 rows, rail-major) would not fit 16 bits
    many = (_ptr(tr), _ptr(ts), tr.size // T, out_f, in_f, 8_192, T, _ptr(off))
    assert dll.railnet_fp64_v3_plan(_ptr(r32), 4, *many, None, 0, 0) == -2
    y = np.empty(out_f)
    rails = np.zeros(8_192)
    head = (_ptr(x), _ptr(short), _ptr(off), _ptr(rails), _ptr(y))
    assert dll.railnet_linear_fp64_v3(*head, out_f, in_f, 8_192, 0) == -2


def test_the_largest_store_slot(dll):
    """8,191 rails, eight rows per block: rail-major slots reach 65,527 and the scratch
    slot 65,528 of 16 bits; 11 rows leave a last block of three."""
    rng = np.random.default_rng(21)
    R, T, G, out_f, in_f = 8_191, 3, 60, 11, 90
    tr = rng.integers(R - 200, R, (G, T)).astype(np.int32).reshape(-1)
    tr[::7] = rng.integers(0, R, tr[::7].size)
    ts = rng.choice(np.array([-1, 1], dtype=np.int8), G * T)
    rails = rng.standard_normal(R)
    routes = rng.integers(0, G, (out_f, in_f)).astype(np.uint16)
    x = rng.standard_normal(in_f)
    X = rng.standard_normal((6, in_f))
    plan, off = _plan(dll, routes, tr, ts, out_f, in_f, R, T)
    np.testing.assert_array_equal(
        _bits(_v3(dll, x, plan, off, rails, out_f, in_f, R)),
        _bits(_v1(dll, x, routes, tr, ts, rails, out_f, in_f, R, T)),
    )
    want = np.stack([_v1(dll, row, routes, tr, ts, rails, out_f, in_f, R, T) for row in X])
    np.testing.assert_array_equal(_bits(_b3(dll, X, plan, off, rails, out_f, in_f, R)), _bits(want))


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


@pytest.mark.parametrize("route_dtype", [np.uint16, np.int32])
def test_runtime_wrapper_builds_the_plan_once_and_matches_the_reference(dll, route_dtype):
    rng = np.random.default_rng(42)
    ct = _tensor(rng, 37, 1152, routes=3000, route_dtype=route_dtype)
    x = rng.standard_normal(ct.in_features) * np.exp(rng.uniform(-18, 18, ct.in_features))
    x[:2] = [0.0, -0.0]
    assert getattr(ct, "_v3_plan", None) is None
    np.testing.assert_array_equal(
        _bits(cpp_rail_linear(x, ct, precision="fp64")), _bits(rail_linear(x, ct))
    )
    built = v3_plan(ct, build=False)
    assert built is not None and built is ct._v3_plan  # kept, not rebuilt
    X = np.stack([x, x[::-1].copy(), -x, 2 * x, x * 0.5])
    np.testing.assert_array_equal(
        _bits(rail_linear_batch(X, ct, backend="cpp", precision="fp64")),
        _bits(np.stack([rail_linear(r, ct) for r in X])),
    )
    assert ct._v3_plan is built


def test_plan_false_builds_nothing_and_keeps_the_bits(dll):
    """What a lean model does: no plan memory, the v2 kernel, the same bits."""
    rng = np.random.default_rng(7)
    ct = _tensor(rng, 21, 300)
    x = rng.standard_normal(ct.in_features)
    X = rng.standard_normal((3, ct.in_features))
    y = cpp_rail_linear(x, ct, precision="fp64", plan=False)
    yb = rail_linear_batch(X, ct, backend="cpp", precision="fp64", plan=False)
    assert getattr(ct, "_v3_plan", None) is None
    np.testing.assert_array_equal(_bits(y), _bits(rail_linear(x, ct)))
    np.testing.assert_array_equal(_bits(yb), _bits(np.stack([rail_linear(r, ct) for r in X])))


def test_a_list_longer_than_a_group(dll):
    """One rail taking every term of 32,767 inputs x 3 repeats: 98,301 entries, more than
    one group's 65,535 steps, so the lane goes on into a second group. (The kernel before
    lane scheduling could not plan it and ran v2.)"""
    in_f = 32_767
    ct = CompiledTensor.from_parts(
        name="t",
        dtype="bf16",
        rail_count=4,
        max_terms=3,
        rails=np.array([0x3F80, 0x4000, 0x3F00, 0xBF80], dtype=np.uint16),
        route_keys=np.arange(1),
        route_len=np.array([3]),
        route_rail=np.array([2, 2, 2], dtype=np.uint8),
        route_neg=np.array([False, True, False]),
        route_ids=np.zeros((1, in_f), dtype=np.uint16),
        shape=(1, in_f),
        scale=1.0,
    )
    plan = v3_plan(ct)
    assert plan is not None
    assert int(plan[0][0]) + (int(plan[0][1]) << 16) == 2  # two groups
    rng = np.random.default_rng(1)
    x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-30, 30, in_f)
    np.testing.assert_array_equal(
        _bits(cpp_rail_linear(x, ct, precision="fp64")), _bits(rail_linear(x, ct))
    )
    X = np.stack([x, -x, x * 3.0])
    np.testing.assert_array_equal(
        _bits(rail_linear_batch(X, ct, backend="cpp", precision="fp64")),
        _bits(np.stack([rail_linear(r, ct) for r in X])),
    )


def test_a_rail_count_past_the_slot_limit_runs_v2():
    from railnet.runtime.linear import _v3_fits

    class T:
        dtype, in_features = "bf16", 1152

    t = T()
    t.rail_count = 8_191
    assert _v3_fits(t)
    t.rail_count = 8_192
    assert not _v3_fits(t)
