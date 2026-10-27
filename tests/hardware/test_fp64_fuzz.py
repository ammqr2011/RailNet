"""research/fp64_fuzz_verilator.py: the layer unit's float64 operators and the exact tile's
float32 rounding, compiled by Verilator, against the host's -- and the bench's own checks:
its operands reach every class of result an operator can give, and its comparison catches a
single flipped bit.

The full run (results/fp64_fuzz_verilator.json) streams ten million operand sets or more
through each operator; here a few tens of thousands each. The Verilator tests are skipped
without verilator.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("amaranth")

ROOT = Path(__file__).resolve().parents[2]


def _bench():
    name = "fp64_fuzz_verilator"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "research" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


UNITS = ("add", "mul", "div", "sqrt", "rint", "exp", "gelu", "rope", "i2f", "silu")
# the result classes an operator cannot give: a square root or an integral value is never
# subnormal; GELU and SiLU take finite operands only (the host never feeds them a NaN)
NEVER = {"sqrt": {"subnormal"}, "rint": {"subnormal"}, "gelu": {"nan"}, "silu": {"nan"}}


@pytest.mark.parametrize("unit", UNITS)
def test_the_operands_reach_every_class_of_result(unit):
    fz = _bench()
    cols = fz.operands(unit, np.random.default_rng(1), 60_000, first=True)
    assert len({len(c) for c in cols}) == 1
    if unit == "i2f":  # Stage B's conversion: exact, ties, carries into the next binade
        classes = fz._i2f_classes(*cols[:2])
    else:
        classes = fz._classes(fz.reference(unit, *cols))
    for name, count in classes.items():
        assert (count == 0) == (name in NEVER.get(unit, ())), (name, classes)


@pytest.mark.parametrize("unit", UNITS)
def test_a_flipped_bit_is_caught(unit):
    fz = _bench()
    cols = fz.operands(unit, np.random.default_rng(2), 6_000, first=False)
    want = fz.reference(unit, *cols)
    assert fz.compare(unit, want.copy(), want, cols[0]).size == 0
    finite = np.flatnonzero(np.isfinite(want.view(np.float64)))
    i = finite[len(finite) // 2]
    got = want.copy()
    got[i] ^= np.uint64(1)
    assert list(fz.compare(unit, got, want, cols[0])) == [i]


@pytest.mark.skipif(shutil.which("verilator") is None, reason="needs verilator")
@pytest.mark.parametrize("unit", UNITS)
def test_the_operators_are_the_hosts_in_verilator(unit):
    run = _bench().fuzz(unit, cases=40_000, chunk=20_000, seed=7)
    assert run["cases"] >= 40_000
    assert run["mismatches"] == 0, run["examples"]
