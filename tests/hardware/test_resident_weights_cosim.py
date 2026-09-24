"""Resident weights: route ids in card memory, activations sent once per layer.

hardware.rtl.resident.ResidentWeightTop puts a weight memory, a fetch engine and
an activation record/replay buffer in front of RailNetTop(weight_stream=True).
The driver loads a layer's route ids once (load_resident); each inference then
programs the codebook, streams the activation vector once, and replays it on
the card for every further output group. Runs on the RTL through
hardware.rtl.cosim.RtlSimBridge. Evidence tier: SIMULATED -- both memories are
on-chip stand-ins for card DRAM.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
from railnet.runtime.pcie import RailNetPCIeDriver
from tests.hardware.cosim_helpers import exact_product, int8_tensor


@pytest.fixture(scope="module")
def card():
    b = RtlSimBridge(num_tiles=4, rails=32, codebook_depth=64, resident_words=1024, x_depth=128)
    yield b
    b.close()


def test_resident_layer_is_exact_and_activations_cross_the_bus_once(card):
    rng = np.random.default_rng(1)
    ct = int8_tensor(rng, out_f=10, in_f=40)  # 3 output groups
    driver = RailNetPCIeDriver(bridge=card)
    handle = driver.load_resident(ct)
    assert handle["words"] == 3 * 40

    x = rng.integers(-100, 101, ct.in_features)
    beats_before, csr_before = card.beats_in, card.csr_writes
    np.testing.assert_array_equal(driver.dispatch_linear(x, ct), exact_product(ct, x))
    assert card.beats_in - beats_before == ct.in_features  # not x 3 groups
    # rails + codebook + 6 control writes per group; nothing per weight.
    assert card.csr_writes - csr_before < 4 * (32 + 40) * 3 + 3 * 8


def test_two_resident_layers_and_a_batch(card):
    rng = np.random.default_rng(2)
    driver = RailNetPCIeDriver(bridge=card)
    a = int8_tensor(rng, out_f=5, in_f=24)
    b = int8_tensor(rng, out_f=7, in_f=33, rails=12, routes=30)
    ha, hb = driver.load_resident(a), driver.load_resident(b)
    assert hb["base"] >= ha["base"] + ha["words"]  # separate regions
    xs = rng.integers(-60, 61, (2, 24))
    xb = rng.integers(-60, 61, 33)
    np.testing.assert_array_equal(driver.dispatch_linear(xs, a), np.stack([exact_product(a, r) for r in xs]))
    np.testing.assert_array_equal(driver.dispatch_linear(xb, b), exact_product(b, xb))
    np.testing.assert_array_equal(driver.dispatch_linear(xs[1], a), exact_product(a, xs[1]))


def test_resident_int8_compiler_output():
    card = RtlSimBridge(num_tiles=4, rails=32, codebook_depth=256, resident_words=256, x_depth=64)
    try:
        rng = np.random.default_rng(3)
        w = rng.normal(0, 0.02, (6, 48))
        int8_w, scale = quantize_to_int8(w)
        ct = int8_compiled_tensor(compile_int8_tensor(raw=int8_w, rails=32, max_terms=3,
                                                      name="w", scale=scale, shape=w.shape))
        driver = RailNetPCIeDriver(bridge=card)
        driver.load_resident(ct)
        x = rng.integers(-400, 401, 48)
        y = driver.dispatch_linear(x, ct)
        np.testing.assert_array_equal(np.rint(y / scale), int8_w.astype(np.int64) @ x)
    finally:
        card.close()


def test_resident_refusals(card):
    rng = np.random.default_rng(4)
    driver = RailNetPCIeDriver(bridge=card)
    with pytest.raises(ValueError, match="codebook"):
        driver.load_resident(int8_tensor(rng, out_f=2, in_f=90, routes=80))  # 80 > 64 entries
    with pytest.raises(MemoryError):
        driver.load_resident(int8_tensor(rng, out_f=400, in_f=12))  # 100 groups x 12 > room left
    plain = RailNetPCIeDriver(bridge=card, hw_caps={"resident_words": 0})
    with pytest.raises(RuntimeError, match="no resident weight memory"):
        plain.load_resident(int8_tensor(rng, out_f=2, in_f=8))
