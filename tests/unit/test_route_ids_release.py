"""A compiled tensor's route ids go once its v3 plan is built, and come back on demand.

The v3 kernel reads only its plan (railnet/runtime/linear.py: v3_plan), so the runtime
lets each tensor's route-id map go after building it (1.4 GB of Gemma3 1B's 5.3 GB
process) and reads it again from the compiled directory if anything asks for it. The
outputs are the same bits either way; RAILNET_KEEP_ROUTE_IDS=1 keeps them.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.runtime.linear import v3_plan
from railnet.runtime.transformer import RailNetModel
from tests.exactness.test_end_to_end_runtime import _build_model


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    from railnet.compiler.model import compile_model

    root = tmp_path_factory.mktemp("route_ids_release")
    src, _ = _build_model(np.random.default_rng(0), root)
    out = root / "compiled"
    compile_model(str(src), out_dir=str(out), rails=256, max_terms=3, max_iters=8, verbose=False)
    return out


@pytest.fixture(autouse=True)
def _no_plan_cache(monkeypatch):
    """Plans built here, not mapped from an earlier run's (tests/unit/test_plan_cache.py)."""
    monkeypatch.setenv("RAILNET_PLAN_CACHE", "0")


def _tensors(model):
    return [c for layer in model._linears for c in layer.values()]


def test_route_ids_go_with_the_plan_and_come_back(compiled, monkeypatch):
    monkeypatch.delenv("RAILNET_KEEP_ROUTE_IDS", raising=False)
    model = RailNetModel.load(str(compiled))
    c = _tensors(model)[0]
    ids = np.array(c.route_ids)
    if v3_plan(c) is None:
        pytest.skip("no v3 kernel (native library not built)")
    assert c.__dict__["_route_ids"] is None  # let go
    np.testing.assert_array_equal(c.route_ids, ids)  # read again from the compiled dir
    assert c.__dict__["_route_ids"] is not None


def test_the_same_tokens_with_and_without_them(compiled, monkeypatch):
    ids = [3, 1, 4, 1, 5]
    monkeypatch.setenv("RAILNET_KEEP_ROUTE_IDS", "1")
    kept = RailNetModel.load(str(compiled))
    want = kept.forward(ids, backend="rail")
    if v3_plan(_tensors(kept)[0], build=False) is None:
        pytest.skip("no v3 kernel (native library not built)")
    assert all(c.__dict__["_route_ids"] is not None for c in _tensors(kept))
    monkeypatch.delenv("RAILNET_KEEP_ROUTE_IDS")
    lean = RailNetModel.load(str(compiled))
    got = lean.forward(ids, backend="rail")
    np.testing.assert_array_equal(got, want)
    released = [c for c in _tensors(lean) if c.__dict__["_route_ids"] is None]
    assert released  # every tensor with a plan
    tokens = lean.generate(ids, max_new_tokens=3, backend="rail")["tokens"]
    assert tokens == kept.generate(ids, max_new_tokens=3, backend="rail")["tokens"]
