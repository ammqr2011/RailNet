"""The gate-level A/B's simulator: a synthesized netlist computes what its RTL means."""

import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "research"))

gl = pytest.importorskip("gate_level_energy_ab")

pytestmark = pytest.mark.skipif(gl.YOSYS is None, reason="needs yosys")


def _wrap(v, w):
    return gl.wrap(v, w)


def test_stage_a_netlist_adds_and_subtracts():
    syn = gl.synthesize("rail_a", Path(tempfile.mkdtemp()))
    assert syn["transistors"] and syn["transistors"] > 1000
    sim = gl.GateSim(syn["netlist"])
    rnd = random.Random(1)
    xs = [rnd.randrange(-(2**31), 2**31) for _ in range(300)]
    negs = [rnd.randrange(2) for _ in range(300)]
    accs = [rnd.randrange(-(2**46), 2**46) for _ in range(300)]
    stream = {"x": gl.to_bits(xs, 32), "neg": gl.to_bits(negs, 1), "acc": gl.to_bits(accs, 48)}
    seen = []

    def check(s, outs):
        seen.extend(gl.from_bits(outs["out"], True))
        return 0

    energy, n, _ = gl.simulate(sim, stream, check, chunk=128)  # chunks carry toggles across
    assert n == 300 and energy > 0
    assert seen == [_wrap(a - x if g else a + x, 48) for a, x, g in zip(accs, xs, negs)]


def test_constant_inputs_switch_nothing():
    syn = gl.synthesize("rail_a", Path(tempfile.mkdtemp()))
    sim = gl.GateSim(syn["netlist"])
    stream = {
        "x": gl.to_bits([12345] * 50, 32),
        "neg": gl.to_bits([1] * 50, 1),
        "acc": gl.to_bits([-7] * 50, 48),
    }
    energy, _, _ = gl.simulate(sim, stream, None, chunk=16)
    assert energy == 0


def test_dense_exact_netlist_multiplies_and_shifts():
    syn = gl.synthesize("dense_exact", Path(tempfile.mkdtemp()))
    sim = gl.GateSim(syn["netlist"])
    rnd = random.Random(2)
    n = 200
    xs = [rnd.randrange(-(2**31), 2**31) for _ in range(n)]
    ws = [rnd.randrange(0, 1 << 16) for _ in range(n)]
    base = 100
    accs = [rnd.randrange(-(2**90), 2**90) for _ in range(n)]
    stream = {
        "x": gl.to_bits(xs, 32),
        "w": gl.to_bits(ws, 16),
        "base": gl.to_bits([base] * n, 8),
        "acc": gl.to_bits(accs, gl.DENSE_W),
    }
    outs, _, _ = sim.run(stream, None)
    got = gl.from_bits(outs["out"], True)
    want = []
    for x, w, a in zip(xs, ws, accs):
        e = (w >> 7) & 0xFF
        sig = (w & 0x7F) | (0x80 if e else 0)
        sig = -sig if w >> 15 else sig
        k = (max(e, 1) - base) & ((1 << gl.SHIFT_W) - 1)
        want.append(_wrap(a + _wrap((x * sig) << k, 32 + 9 + gl.SHIFT_MAX), gl.DENSE_W))
    assert got == want
    assert np.all(np.isfinite([syn["transistors"]]))
