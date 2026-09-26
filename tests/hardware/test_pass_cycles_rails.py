"""A pass of the exact BF16-weight card costs in_features + 2 x rails + 24 cycles, by the
RTL's own counter: the Stage A flush and the exact Stage B each walk the rails once
(research/rails_tradeoff.py, CLM-49). Every result is checked against the golden model."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")


@pytest.mark.parametrize("rails", [48, 96])
def test_pass_cycles_grow_two_per_rail(rails):
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(rails)
    card = RtlSimBridge(
        num_tiles=4,
        rails=rails,
        codebook_depth=64,
        route_depth=16,
        weight_stream=True,
        datapath="bf16w",
        lanes=4,
    )
    try:
        for in_f in (32, 128):
            ct = bf16_tensor(rng, 4, in_f, rails=rails, routes=48)
            x = rng.standard_normal(in_f)
            y = RailNetPCIeDriver(bridge=card).dispatch_linear(x, ct)
            np.testing.assert_array_equal(y, golden(ct, x))
            assert card.read_csr(REG_CYCLE_COUNT) == in_f + 2 * rails + 24
    finally:
        card.close()
