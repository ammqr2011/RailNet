"""railnet/blas.py: the host's BLAS on RAILNET_BLAS_THREADS threads (1 by default) when a
model is made, unless the user set the BLAS's own thread count."""

from __future__ import annotations

import pytest

from railnet import blas

pytestmark = pytest.mark.skipif(blas.blas_threads() is None, reason="numpy's BLAS is not OpenBLAS")


@pytest.fixture
def restore():
    before = blas.blas_threads()
    yield
    blas.set_blas_threads(before)
    blas._state.pop("threads", None)


def test_one_thread_by_default_and_the_variable_raises_it(restore, monkeypatch):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAILNET_BLAS_THREADS"):
        monkeypatch.delenv(name, raising=False)
    blas.set_blas_threads(3)
    blas._state.pop("threads", None)
    assert blas.use_blas_threads() == 1 and blas.blas_threads() == 1
    monkeypatch.setenv("RAILNET_BLAS_THREADS", "2")
    assert blas.use_blas_threads() == 2 and blas.blas_threads() == 2


@pytest.mark.parametrize(
    "env", [{"RAILNET_BLAS_THREADS": "0"}, {"OPENBLAS_NUM_THREADS": "3"}, {"OMP_NUM_THREADS": "3"}]
)
def test_the_blas_is_left_alone(restore, monkeypatch, env):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAILNET_BLAS_THREADS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    blas.set_blas_threads(3)
    blas._state.pop("threads", None)
    assert blas.use_blas_threads() is None and blas.blas_threads() == 3
