"""research/sky130_power.py: liberty Boolean functions and the cell-library simulator.

The sky130 A/B (research/gate_level_energy_ab.py --liberty) simulates mapped netlists with
each cell's function read from the liberty file; a wrong operator precedence would make
cells compute something else (its netlists are checked against golden sums, but this pins
the parser down on its own, without the PDK)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research"))

import sky130_power as sp  # noqa: E402

LIB = """library (tiny) {
  nom_voltage : 1.80;
  cell ("aoi") {
    pin ("A1") { direction : "input"; capacitance : 0.002; }
    pin ("A2") { direction : "input"; capacitance : 0.002; }
    pin ("B1") { direction : "input"; capacitance : 0.003; }
    pin ("Y") { direction : "output"; function : "(!A1&!B1) | (!A2&!B1)"; }
  }
  cell ("x3") {
    pin ("A") { direction : "input"; capacitance : 0.001; }
    pin ("B") { direction : "input"; capacitance : 0.001; }
    pin ("C") { direction : "input"; capacitance : 0.001; }
    pin ("X") { direction : "output"; function : "(A^B^C)"; }
  }
}
"""


def _eval(func: str, pins: dict) -> np.ndarray:
    n = len(next(iter(pins.values())))
    f = eval(f"lambda p, _c0, _c1: {sp._to_python(func)}")  # noqa: S307
    return np.broadcast_to(f(pins, np.zeros(n, bool), np.ones(n, bool)), (n,))


@pytest.mark.parametrize(
    "func,ref",
    [
        ("(A1&A2) | (B1)", lambda a, b, c: (a and b) or c),
        ("!(A1^A2)", lambda a, b, c: not (a ^ b)),
        ("(A1*!A2)+B1", lambda a, b, c: (a and not b) or c),
        ("A1 A2 + B1", lambda a, b, c: (a and b) or c),  # juxtaposition is AND
        ("A1^A2&B1", lambda a, b, c: (a ^ b) and c),  # ^ binds tighter than &
        ("A1' | A2&B1", lambda a, b, c: (not a) or (b and c)),
        ("!A1 + !A2 + !B1", lambda a, b, c: not (a and b and c)),
        ("1", lambda a, b, c: True),
    ],
)
def test_liberty_functions(func, ref):
    combos = np.array(list(itertools.product([False, True], repeat=3)))
    pins = {"A1": combos[:, 0], "A2": combos[:, 1], "B1": combos[:, 2]}
    got = _eval(func, pins)
    want = np.array([ref(*c) for c in combos], dtype=bool)
    assert (got == want).all(), func


def test_liberty_cells_and_libsim(tmp_path):
    lib = tmp_path / "tiny.lib"
    lib.write_text(LIB)
    cells = sp.liberty_cells(lib, ["aoi", "x3"])
    assert cells["aoi"]["inputs"] == ["A1", "A2", "B1"] and "Y" in cells["aoi"]["outputs"]
    assert cells["aoi"]["caps"]["B1"] == pytest.approx(0.003)
    assert sp.liberty_voltage(lib) == pytest.approx(1.8)
    # y = aoi(a, b, x3(a, b, c)): a netlist as Yosys's write_json gives it
    net = {
        "ports": {
            "a": {"direction": "input", "bits": [2]},
            "b": {"direction": "input", "bits": [3]},
            "c": {"direction": "input", "bits": [4]},
            "y": {"direction": "output", "bits": [6]},
        },
        "cells": {
            "_1_": {"type": "x3", "connections": {"A": [2], "B": [3], "C": [4], "X": [5]}},
            "_2_": {"type": "aoi", "connections": {"A1": [2], "A2": [3], "B1": [5], "Y": [6]}},
        },
    }
    sim = sp.LibSim(net, lib)
    rng = np.random.default_rng(0)
    v = rng.random((64, 3)) < 0.5
    outs, _, last = sim.run({"a": v[:, :1], "b": v[:, 1:2], "c": v[:, 2:]}, None)
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    x = a ^ b ^ c
    want = (~a & ~x) | (~b & ~x)
    assert (outs["y"][:, 0] == want).all()
    # toggles and high counts per net, and the input port's load for its switching energy
    assert sim.toggles[6] == int(np.count_nonzero(want[1:] != want[:-1]))
    assert sim.ones[5] == int(x.sum()) and sim.vectors == 64
    assert sim.port_load[2] == pytest.approx(0.001 + 0.002)  # a drives x3.A and aoi.A1
    assert sim.pin_of[5] == "_1_/X" and sim.port_bit[4] == "c"
    # a second run continues the counts across the boundary
    outs2, _, _ = sim.run({"a": v[:1, :1], "b": v[:1, 1:2], "c": v[:1, 2:]}, last)
    assert sim.vectors == 65
