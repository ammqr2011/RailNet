"""Cycles per pass of the exact BF16-weight card, by the RTL's own counter.

A pass streams its inputs (one cycle each), then Stage B walks the rails once. Stage B
also clears each accumulator as it reads it (read-and-clear, CTRL bit 7, which the driver
sets on a linear's last chunk), so the pass after it skips the flush walk: the first pass
after reset costs in_features + 2 x rails + 27 cycles, every later one in_features + rails
+ 23 (CLM-49; 25 and 21 before Stage B's start was registered in every tile, 24 and 20
before the float conversion took a fourth stage). Without the bit a pass flushes as before. Every result is checked against
the golden model.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")


def _card(rails, **kw):
    from hardware.rtl.cosim import RtlSimBridge

    return RtlSimBridge(
        num_tiles=4,
        rails=rails,
        codebook_depth=64,
        route_depth=16,
        weight_stream=True,
        datapath="bf16w",
        lanes=4,
        **kw,
    )


@pytest.mark.parametrize("rails", [48, 96])
def test_a_cleared_pass_skips_the_flush(rails):
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(rails)
    card = _card(rails)
    try:
        driver = RailNetPCIeDriver(bridge=card)
        cycles = []
        for in_f in (32, 128, 32):
            ct = bf16_tensor(rng, 4, in_f, rails=rails, routes=48)
            x = rng.standard_normal(in_f)
            np.testing.assert_array_equal(driver.dispatch_linear(x, ct), golden(ct, x))
            cycles.append(card.read_csr(REG_CYCLE_COUNT))
        assert cycles[0] == 32 + 2 * rails + 27  # after reset: flush
        assert cycles[1] == 128 + rails + 23  # cleared by the pass before
        assert cycles[2] == 32 + rails + 23
    finally:
        card.close()


def test_without_the_clear_bit_every_pass_flushes(monkeypatch):
    """An old driver (no bit 7): the card behaves as before, and stays exact."""
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    monkeypatch.setattr(
        RailNetPCIeDriver, "_ctrl_word", staticmethod(lambda c, n: 1 | (4 if c else 0))
    )
    rng = np.random.default_rng(7)
    card = _card(48)
    try:
        driver = RailNetPCIeDriver(bridge=card)
        for in_f in (32, 128):
            ct = bf16_tensor(rng, 4, in_f, rails=48, routes=48)
            x = rng.standard_normal(in_f)
            np.testing.assert_array_equal(driver.dispatch_linear(x, ct), golden(ct, x))
            assert card.read_csr(REG_CYCLE_COUNT) == in_f + 2 * 48 + 27
    finally:
        card.close()


def test_registered_route_terms_cost_one_cycle_a_pass():
    """term_reg: the decoded route terms are registered before the lanes (x waits a cycle
    more) and the drain before Stage B waits a cycle more: exact, one cycle per pass."""
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(11)
    card = _card(48, term_reg=True)
    try:
        driver = RailNetPCIeDriver(bridge=card)
        cycles = []
        for in_f in (32, 128):
            ct = bf16_tensor(rng, 4, in_f, rails=48, routes=48)
            x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-6, 3, in_f)
            np.testing.assert_array_equal(driver.dispatch_linear(x, ct), golden(ct, x))
            cycles.append(card.read_csr(REG_CYCLE_COUNT))
        assert cycles == [32 + 2 * 48 + 28, 128 + 48 + 24]
    finally:
        card.close()


def test_registered_accumulator_writes_cost_one_more_cycle_a_pass():
    """rmw_reg: the lanes write their accumulators a cycle after computing them (two writes
    forwarded) and the drain before Stage B waits a cycle more: exact, one cycle per pass on
    top of the registered route terms."""
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(12)
    card = _card(48, term_reg=True, rmw_reg=True)
    try:
        driver = RailNetPCIeDriver(bridge=card)
        cycles = []
        for in_f in (32, 128):
            ct = bf16_tensor(rng, 4, in_f, rails=48, routes=48)
            x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-6, 3, in_f)
            np.testing.assert_array_equal(driver.dispatch_linear(x, ct), golden(ct, x))
            cycles.append(card.read_csr(REG_CYCLE_COUNT))
        assert cycles == [32 + 2 * 48 + 29, 128 + 48 + 25]
    finally:
        card.close()
