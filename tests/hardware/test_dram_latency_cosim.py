"""Weights fetched through a DRAM-like port: exact at any latency and rate.

ResidentWeightTop(weight_port="external") fetches weight words through a
request/response port with a prefetch FIFO; the co-sim bridge answers it like
a DRAM controller -- in order, dram_latency cycles later, accepting at most one
request every dram_interval cycles. Results must stay exact whatever the
memory does, and a FIFO at least as deep as the latency must hide it.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.runtime.pcie import RailNetPCIeDriver
from tests.hardware.cosim_helpers import exact_product, int8_tensor


def _run(ct, x, **dram):
    card = RtlSimBridge(
        num_tiles=4,
        rails=32,
        codebook_depth=64,
        resident_words=2048,
        x_depth=128,
        weight_port="external",
        **dram,
    )
    try:
        driver = RailNetPCIeDriver(bridge=card)
        driver.load_resident(ct)
        c0 = card.cycles
        y = driver.dispatch_linear(x, ct)
        return y, card.cycles - c0, card.dram_reads
    finally:
        card.close()


@pytest.mark.parametrize(
    "latency,interval,depth", [(1, 1, 4), (37, 1, 64), (60, 1, 8), (25, 3, 32)]
)
def test_exact_whatever_the_memory_does(latency, interval, depth):
    rng = np.random.default_rng(latency)
    ct = int8_tensor(rng, out_f=6, in_f=48)
    x = rng.integers(-100, 101, ct.in_features)
    y, _cycles, reads = _run(ct, x, dram_latency=latency, dram_interval=interval, fifo_depth=depth)
    np.testing.assert_array_equal(y, exact_product(ct, x))
    assert reads == 2 * ct.in_features  # one word per (group, input), fetched once


def test_a_fifo_as_deep_as_the_latency_hides_it():
    rng = np.random.default_rng(9)
    ct = int8_tensor(rng, out_f=8, in_f=64)
    x = rng.integers(-100, 101, ct.in_features)
    _, fast, _ = _run(ct, x, dram_latency=1, dram_interval=1, fifo_depth=16)
    _, hidden, _ = _run(ct, x, dram_latency=40, dram_interval=1, fifo_depth=64)
    _, starved, _ = _run(ct, x, dram_latency=40, dram_interval=1, fifo_depth=16)
    assert hidden < fast * 1.1, (fast, hidden)  # latency hidden
    assert starved > hidden * 1.3, (hidden, starved)  # too shallow a FIFO starves the tiles
