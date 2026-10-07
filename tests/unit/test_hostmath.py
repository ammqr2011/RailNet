"""The host's float64 math: the same bits as its numpy definition, natively, and on CPUs of
other kinds (railnet/hostmath.py)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from railnet import hostmath as hm

ROOT = Path(__file__).resolve().parents[2]
NATIVE = hm._lib() is not None


def _bits(a: np.ndarray) -> np.ndarray:
    """The values' bit patterns, every NaN as one pattern."""
    a = np.asarray(a, dtype=np.float64)
    return np.where(np.isnan(a), np.nan, a).view(np.int64)


def _inputs() -> np.ndarray:
    rng = np.random.default_rng(0)
    special = [0.0, -0.0, np.inf, -np.inf, np.nan, 709.782712893384, 709.7827128933841]
    special += [-745.1332191019411, -745.14, -708.4, -708.39, 1e-300, -1e-300, 5e-324]
    special += [22.0, 22.000000001, -22.0, 21.9999, 1e-8, -1e-8, 0.5 * math.log(3), 44.0]
    return np.concatenate(
        [
            rng.standard_normal(20000) * 5,
            rng.uniform(-750, 712, 20000),
            rng.uniform(-30, 30, 20001),
            np.array(special),
        ]
    )


@pytest.mark.skipif(not NATIVE, reason="needs the native library")
@pytest.mark.parametrize("name", ["exp", "tanh"])
def test_native_elementwise_equals_the_reference(name):
    x = _inputs()
    native, reference = getattr(hm, name), getattr(hm, f"{name}_reference")
    for offset in range(4):  # every alignment of the vector loop and its scalar tail
        assert np.array_equal(_bits(native(x[offset:])), _bits(reference(x[offset:])))


def test_elementwise_accuracy():
    x = _inputs()
    with np.errstate(all="ignore"):
        for ours, theirs, ulps in ((hm.exp_reference, np.exp, 1), (hm.tanh_reference, np.tanh, 3)):
            a, t = ours(x), theirs(x)
            assert np.array_equal(np.isnan(a), np.isnan(t))
            fin = np.isfinite(t)
            assert np.array_equal(a[np.isinf(t)], t[np.isinf(t)])
            assert np.all(np.abs(a[fin] - t[fin]) <= ulps * np.spacing(np.abs(t[fin])))
    assert np.array_equal(np.signbit(hm.tanh_reference(np.array([-0.0, 0.0]))), [True, False])


def test_sincos_log_power_accuracy():
    rng = np.random.default_rng(1)
    th = np.concatenate([rng.uniform(-40000, 40000, 20000), rng.uniform(-4, 4, 1000), [0.0]])
    s, c = hm.sincos(th)
    assert np.abs(s - np.sin(th)).max() < 4e-16
    assert np.abs(c - np.cos(th)).max() < 4e-16
    with pytest.raises(ValueError):
        hm.sincos(np.array([2e6]))
    lx = np.concatenate([rng.uniform(1e-5, 1e7, 5000), [1e6, 1e4, 2.0, 1.0, 0.5]])
    lg = hm.log(lx)
    assert np.all(np.abs(lg - np.log(lx)) <= np.spacing(np.abs(np.log(lx))) + 1e-300)
    half = np.arange(0, 256, 2.0)
    for base in (1e6, 1e4, 5e5):
        want = base ** -(half / 256)
        assert np.abs(hm.power(base, -(half / 256)) - want).max() <= 4e-15 * want.max()


def _attn_cases():
    rng = np.random.default_rng(2)
    for g, r, t, d in [
        (1, 4, 1, 256),
        (1, 4, 37, 256),
        (2, 3, 13, 20),
        (1, 9, 40, 130),
        (3, 2, 9, 3),
    ]:
        q = rng.standard_normal((g, r, d))
        k = rng.standard_normal((g, t + 5, d))[:, :t]  # a view of a longer cache
        p = rng.random((g, r, t))
        v = rng.standard_normal((g, t + 3, d))[:, :t]
        yield q, k, p, v


@pytest.mark.skipif(not NATIVE, reason="needs the native library")
def test_native_attention_products_equal_the_reference():
    for q, k, p, v in _attn_cases():
        assert np.array_equal(hm.attn_scores(q, k), hm.attn_scores_reference(q, k))
        assert np.array_equal(hm.attn_mix(p, v), hm.attn_mix_reference(p, v))


def test_attention_products_are_the_products():
    for q, k, p, v in _attn_cases():
        np.testing.assert_allclose(
            hm.attn_scores_reference(q, k), q @ k.transpose(0, 2, 1), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(hm.attn_mix_reference(p, v), p @ v, rtol=0, atol=1e-12)


def test_the_sums_are_in_the_defined_order():
    """Sums that round differently in another order."""
    q = np.ones((1, 1, 16))
    k = np.zeros((1, 1, 16))
    k[0, 0, 0], k[0, 0, 8], k[0, 0, 1] = 1e16, -1e16, 1.0  # lane 0: 1e16 - 1e16; lane 1: 1
    assert hm.attn_scores_reference(q, k)[0, 0, 0] == 1.0  # in index order: 0
    p = np.ones((1, 1, 3))
    v = np.array([1e16, 1.0, -1e16]).reshape(1, 3, 1)  # in key order: (1e16 + 1) - 1e16
    assert hm.attn_mix_reference(p, v)[0, 0, 0] == 0.0  # pairwise from the end: 1


_PROBE = r"""
import hashlib, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from railnet import hostmath as hm
from railnet.transformer import gelu_tanh, rope_cos_sin, softmax_last
rng = np.random.default_rng(3)
x = rng.standard_normal(4099) * 4
q, k, v = rng.standard_normal((1, 8, 256)), rng.standard_normal((1, 70, 256)), rng.standard_normal((1, 70, 256))
class Ctx:
    head_dim = 256
    def rope_base(self, i):
        return 1e6
cos, sin = rope_cos_sin(np.arange(300, 340), Ctx(), base=1e6)
s = hm.attn_scores(q, k)
out = [hm.exp(x), hm.tanh(x), gelu_tanh(x), cos, sin, s, hm.attn_mix(softmax_last(s), v)]
print(json.dumps({"sha256": hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in out)).hexdigest()}))
"""

# numpy 2.x's dispatch groups and numpy 1.x's feature names: all of them off leaves the
# baseline (SSE), AVX-512's off leaves AVX2
_AVX512 = "X86_V4 AVX512_ICL AVX512_SPR AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL"
_AVX2 = "X86_V3 AVX2 FMA3 AVX F16C"


def _probe(env_extra: dict) -> str:
    env = dict(os.environ, **env_extra)
    res = subprocess.run(
        [sys.executable, "-c", _PROBE, str(ROOT)], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr[-2000:]
    return json.loads(res.stdout.strip().splitlines()[-1])["sha256"]


def test_the_same_bits_on_other_cpus():
    """numpy's SIMD code and OpenBLAS's kernel for an older or different CPU: numpy's own
    exp, tanh, power and products change their last bits (research/host_cross_machine.py);
    the host's do not."""
    here = _probe({})
    for extra in (
        {"NPY_DISABLE_CPU_FEATURES": _AVX512, "OPENBLAS_CORETYPE": "Haswell"},
        {"NPY_DISABLE_CPU_FEATURES": f"{_AVX512} {_AVX2}", "OPENBLAS_CORETYPE": "Sandybridge"},
    ):
        assert _probe(extra) == here, extra


def test_the_numpy_definition_on_its_own():
    """Without the native library the reference gives the same bits (the fallback)."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal(1000) * 3
    saved = hm._native
    try:
        hm._native = None
        a = hm.tanh(x), hm.exp(x)
    finally:
        hm._native = saved
    b = hm.tanh(x), hm.exp(x)
    assert all(np.array_equal(_bits(u), _bits(w)) for u, w in zip(a, b))
    assert hashlib.sha256(a[0].tobytes()).digest() == hashlib.sha256(b[0].tobytes()).digest()


def _scalar_build(tmp_path):
    """The native library built without AVX2 (the scalar code beside every vector loop)."""
    import ctypes
    import shutil

    from railnet.csrc.builder import CPP_SRC

    cc = shutil.which("g++") or shutil.which("clang++")
    if cc is None:
        pytest.skip("needs a C++ compiler")
    out = tmp_path / "scalar.so"
    cmd = [cc, "-O2", "-shared", "-fPIC", "-std=c++17", "-ffp-contract=off", "-fopenmp"]
    res = subprocess.run([*cmd, str(CPP_SRC), "-o", str(out)], capture_output=True, text=True)
    if res.returncode:
        pytest.skip(f"the scalar build failed: {res.stderr[-500:]}")
    dll = ctypes.CDLL(str(out))
    for name in ("railnet_host_exp", "railnet_host_tanh"):
        getattr(dll, name).argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    dll.railnet_host_gelu_tanh.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    for name in ("railnet_host_attn_scores", "railnet_host_attn_mix"):
        getattr(dll, name).argtypes = (
            [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64] * 2
            + [ctypes.c_int64] * 4
            + [ctypes.c_void_p]
        )
    return dll


@pytest.mark.skipif(sys.platform != "linux", reason="builds with g++ / clang++")
def test_the_scalar_code_gives_the_same_bits(tmp_path, monkeypatch):
    """Built for a CPU without AVX2 the kernels run their scalar loops: the same bits."""
    dll = _scalar_build(tmp_path)
    monkeypatch.setattr(hm, "_native", dll)
    x = _inputs()
    assert np.array_equal(_bits(hm.exp(x)), _bits(hm.exp_reference(x)))
    assert np.array_equal(_bits(hm.tanh(x)), _bits(hm.tanh_reference(x)))
    u = np.random.default_rng(6).standard_normal(x.size)
    assert np.array_equal(_bits(hm.gelu_tanh(x, u)), _bits(hm.gelu_tanh_reference(x, u)))
    for q, k, p, v in _attn_cases():
        assert np.array_equal(hm.attn_scores(q, k), hm.attn_scores_reference(q, k))
        assert np.array_equal(hm.attn_mix(p, v), hm.attn_mix_reference(p, v))


def test_log_softmax_is_its_definition_and_close_to_numpys():
    """(x - max) - log(sum exp(x - max)), the sum in the eight-lane order: the defined
    loop's bits, within 1e-12 of numpy's float64 log softmax, finite where the probability
    itself would round to zero."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((20, 1003)) * 12
    x[0, 5] = 800.0  # one token far above the rest: the others' probabilities underflow
    got = hm.log_softmax(x)
    for row, g in zip(x, got):
        z = row - row.max()
        e = hm.exp_reference(z)
        lanes = np.zeros(8)
        for blk in np.pad(e, (0, -len(e) % 8)).reshape(-1, 8):
            lanes += blk
        total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + (
            (lanes[4] + lanes[5]) + (lanes[6] + lanes[7])
        )
        np.testing.assert_array_equal(g, z - hm.log(np.array([total]))[0])
    z = x - x.max(axis=-1, keepdims=True)
    np.testing.assert_allclose(got, z - np.log(np.exp(z).sum(-1, keepdims=True)), atol=1e-12)
    assert np.all(np.isfinite(got[0])) and got[0, 5] == 0.0
    with pytest.raises(ValueError):
        hm.log_softmax(np.array([0.0, np.inf]))
