"""The v3 plans kept on disk between runs (railnet/runtime/plan_cache.py): a later run maps
them from the cache, never unpacks a route id, and computes the same bits."""

from __future__ import annotations

import numpy as np
import pytest

from railnet.artifacts import route_packing
from railnet.artifacts.rnmodel import pack_compiled_dir
from railnet.runtime import plan_cache
from railnet.runtime.linear import is_cpp_exact
from railnet.runtime.transformer import RailNetModel

pytestmark = pytest.mark.skipif(not is_cpp_exact(), reason="needs the native exact kernel")


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    from railnet.compiler.model import compile_model
    from tests.exactness.test_end_to_end_runtime import _build_model

    root = tmp_path_factory.mktemp("plan_cache")
    src, _ = _build_model(np.random.default_rng(3), root)
    out = root / "compiled"
    report = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
    )
    assert report["verdict"] == "PASS"
    return src, out


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RAILNET_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("RAILNET_PLAN_CACHE", raising=False)
    return tmp_path / "cache" / "plans"


def _forward(path, **kw):
    model = RailNetModel.load(str(path), backend="cpp", **kw)
    logits = model.forward([3, 1, 4, 1, 5, 9])
    plans = [c._v3_plan for layer in model._linears for c in layer.values()]
    return model, logits, plans


def _count_unpacks(monkeypatch) -> list:
    calls: list = []
    real = route_packing.load_route_ids

    def counting(*a, **k):
        calls.append(a)
        return real(*a, **k)

    monkeypatch.setattr(route_packing, "load_route_ids", counting)
    return calls


def test_a_later_run_maps_the_plans_and_reads_no_route_ids(compiled, cache, monkeypatch):
    _src, out = compiled
    _, first, built = _forward(out)
    files = sorted(cache.rglob("*.words.npy"))
    assert len(files) == len(built) > 0
    calls = _count_unpacks(monkeypatch)
    model, second, mapped = _forward(out)
    assert calls == []  # every plan from the cache: no route map unpacked
    assert all(isinstance(w, np.memmap) for w, _ in mapped)
    for (w0, o0), (w1, o1) in zip(built, mapped):
        np.testing.assert_array_equal(w0, w1)
        np.testing.assert_array_equal(o0, o1)
    np.testing.assert_array_equal(first, second)
    # the route ids are still there for whatever asks (a card, the v2 kernel)
    c = model._linears[0]["q_proj"]
    assert c.route_ids.shape == c.shape and len(calls) == 1


def test_the_cache_off_and_a_changed_route_map(compiled, cache, monkeypatch, tmp_path):
    _src, out = compiled
    monkeypatch.setenv("RAILNET_PLAN_CACHE", "0")
    _, off, _ = _forward(out)
    assert not cache.exists()
    monkeypatch.delenv("RAILNET_PLAN_CACHE")
    _, on, _ = _forward(out)
    np.testing.assert_array_equal(off, on)
    model = RailNetModel.load(str(out), backend="cpp")
    c = model._linears[0]["q_proj"]
    key = plan_cache._paths(c)
    c2 = model._linears[0]["k_proj"]
    assert plan_cache._paths(c2) != key  # another tensor, another plan
    c.plan_source = "dir:something-else"
    assert plan_cache._paths(c) != key  # other content, other plan


def test_an_rnmodel_maps_its_plans_too(compiled, cache, monkeypatch, tmp_path):
    src, out = compiled
    path = tmp_path / "m.rnmodel"
    pack_compiled_dir(str(out), str(path), source_model=str(src))
    _, first, _ = _forward(path, source_model=str(src))
    n = len(list(cache.rglob("*.words.npy")))
    assert n > 0
    _, direct, _ = _forward(out)  # the directory's plans: other keys, the same bits
    np.testing.assert_array_equal(first, direct)
    _, second, mapped = _forward(path, source_model=str(src))
    assert all(isinstance(w, np.memmap) for w, _ in mapped)
    np.testing.assert_array_equal(first, second)
