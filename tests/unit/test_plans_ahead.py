"""v3 plans built in a background thread (RailNetModel.build_plans_ahead): the forward
does not wait for them -- a linear whose plan is not ready runs v2, the same bits -- and
the logits and generated tokens are the eager path's, bit for bit. The lazy layer list
loads each layer once however many threads ask."""

from __future__ import annotations

import threading

import numpy as np
import pytest

import railnet.runtime.linear as L
from railnet.compiler.model import compile_model
from railnet.runtime.generation import generate
from railnet.runtime.transformer import RailNetModel, _LazyLinearsList
from tests.exactness.test_end_to_end_runtime import _build_model

pytestmark = pytest.mark.skipif(not L.is_cpp_exact(), reason="exact C++ kernel not buildable")

TOKENS = [3, 1, 4, 1, 5, 9]


@pytest.fixture(autouse=True)
def _no_plan_cache(monkeypatch):
    """Plans built here, not mapped from an earlier run's (tests/unit/test_plan_cache.py)."""
    monkeypatch.setenv("RAILNET_PLAN_CACHE", "0")


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("plans_ahead")
    src, _t = _build_model(np.random.default_rng(0), tmp)
    out = tmp / "compiled"
    compile_model(str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False)
    return out


def _plans(model):
    return [getattr(c, "_v3_plan", None) for layer in model._linears for c in layer.values()]


def test_the_forward_runs_v2_while_plans_are_pending(compiled, monkeypatch):
    """The builder is held before its first plan: the whole forward runs meanwhile, builds
    no plan itself, and equals the eager forward bit for bit; then every plan is built."""
    eager = RailNetModel.load(str(compiled), backend="cpp", precision="fp64")
    want = eager.forward(TOKENS, backend="rail")
    assert all(p is not None for p in _plans(eager))  # eager: built on first use

    release = threading.Event()
    real = L.v3_plan

    def gated(c, build=True):
        if build and threading.current_thread().name == "railnet-v3-plans":
            release.wait(30)
        return real(c, build=build)

    monkeypatch.setattr(L, "v3_plan", gated)
    model = RailNetModel.load(str(compiled), backend="cpp", precision="fp64")
    thread = model.build_plans_ahead()
    assert thread is not None and model.plans_pending
    got = model.forward(TOKENS, backend="rail")
    assert all(p is None for p in _plans(model)), "the forward built a plan while pending"
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))
    release.set()
    thread.join(30)
    assert not model.plans_pending and model.plan_error is None
    assert all(p is not None for p in _plans(model))
    again = model.forward(TOKENS, backend="rail")  # now on v3
    np.testing.assert_array_equal(again.view(np.uint64), want.view(np.uint64))


def test_generation_is_the_same_with_and_without_plans_ahead(compiled):
    a = generate(RailNetModel.load(str(compiled), backend="cpp"), TOKENS, 4, plans_ahead=True)
    b = generate(RailNetModel.load(str(compiled), backend="cpp"), TOKENS, 4, plans_ahead=False)
    assert a["tokens"] == b["tokens"]


def test_no_builder_where_no_plan_would_be_used(compiled):
    lean = RailNetModel.load(str(compiled), backend="cpp")
    lean.lean = True
    assert lean.build_plans_ahead() is None
    assert RailNetModel.load(str(compiled), backend="numpy").build_plans_ahead() is None
    assert (
        RailNetModel.load(str(compiled), backend="cpp", precision="fp32").build_plans_ahead()
        is None
    )


def test_a_failing_builder_is_reported_and_the_forward_builds_as_before(compiled, monkeypatch):
    def broken(c, build=True):
        if threading.current_thread().name == "railnet-v3-plans":
            raise RuntimeError("simulated")
        return real(c, build=build)

    real = L.v3_plan
    monkeypatch.setattr(L, "v3_plan", broken)
    model = RailNetModel.load(str(compiled), backend="cpp")
    model.build_plans_ahead().join(30)
    assert isinstance(model.plan_error, RuntimeError)
    model.forward(TOKENS, backend="rail")
    assert all(p is not None for p in _plans(model))


def test_each_layer_loads_once_under_concurrent_access():
    calls = []
    gate = threading.Barrier(8)

    def loader(i):
        calls.append(i)
        return {"layer": i}

    lazy = _LazyLinearsList(loader, 3)

    def worker():
        gate.wait()
        for i in (0, 1, 2):
            assert lazy[i] == {"layer": i}

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(calls) == [0, 1, 2]
