"""Stage B walking R rails a cycle on the card: the same bits, a shorter reduction.

``stage_b_rate = R`` (hardware/rtl/bf16w_tile.py): each lane's accumulators are R memories
(rail r in memory r mod R) and Stage B reads, scales and sums a group of R rails a cycle, so
a pass's reduction takes rails / R cycles instead of rails. On a card with one rail memory
for every tile that memory gives R rails a read, however many it is written a cycle
(``prog_entries``). Integer addition in any order is the same sum: every result must be the
golden model's, with the layers' rails and codebooks rewritten between dispatches, and a
dispatch must take fewer cycles -- the last pass's walk, which nothing hides, is R times
shorter.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.runtime.pcie import RailNetPCIeDriver
from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden


def _bridge(**kw):
    from hardware.rtl.cosim import RtlSimBridge

    base = dict(num_tiles=4, rails=256, datapath="bf16w", lanes=3, codebook_banks=1,
                codebook_depth=64, resident_words=2048, x_depth=128, prog_words=1024,
                max_wait_cycles=400_000)  # fmt: skip
    return RtlSimBridge(**(base | kw))


@pytest.mark.parametrize(
    "rate,kw",
    [
        (4, {}),  # each tile its own rails
        (2, {"rail_share": True, "codebook_share": 2, "prog_entries": 4}),  # memories > R
        (4, {"rail_share": True, "codebook_share": 2, "prog_entries": 4}),  # memories = R
        (8, {"rail_share": True, "codebook_share": 2}),  # written one, read eight a cycle
        (4, {"rail_share": True, "overlap": True, "acc_lanes": 2, "rmw_reg": True}),
        (4, {"overlap": True, "batch": 2}),
    ],
)
def test_a_card_with_stage_b_r_rails_a_cycle_equals_the_golden_model(rate, kw):
    """Two layers resident, run a, b, a: each dispatch rewrites the rails and codebook, each
    output is the golden model's (every token's, batched)."""
    rng = np.random.default_rng(700 + rate + 10 * len(kw))
    a = bf16_tensor(rng, 10, 48, rails=256, routes=50, max_terms=3)
    b = bf16_tensor(rng, 6, 40, rails=256, routes=37, max_terms=3)
    batch = kw.get("batch", 1)
    bridge = _bridge(stage_b_rate=rate, **kw)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(a)
        drv.load_resident(b)
        for ct in (a, b, a):
            shape = (batch, ct.in_features) if batch > 1 else ct.in_features
            x = rng.standard_normal(shape) * 2.0 ** rng.integers(-6, 3, shape)
            y = drv.dispatch_linear(x, ct)
            for r in range(batch):
                xr, yr = (x[r], y[r]) if batch > 1 else (x, y)
                np.testing.assert_array_equal(yr, golden(ct, xr, lanes=3))
            assert drv.last_dispatch["sequencer"]
    finally:
        bridge.close()


def test_stage_b_r_rails_a_cycle_shortens_a_dispatch():
    """The same small layer (two output groups of four rows, 64 inputs) on cards whose Stage B
    walks 1, 2 and 4 rails a cycle: the dispatch is shorter by about the rails the last walk
    no longer takes (256 - 256 / R), and the results are the same."""
    rng = np.random.default_rng(711)
    ct = bf16_tensor(rng, 8, 64, rails=256, routes=48, max_terms=3)
    x = rng.standard_normal(64) * 2.0 ** rng.integers(-6, 3, 64)
    cycles = {}
    for rate in (1, 2, 4):
        bridge = _bridge(stage_b_rate=rate, overlap=True)
        try:
            drv = RailNetPCIeDriver(bridge=bridge)
            drv.load_resident(ct)
            drv.dispatch_linear(x, ct)  # warm: the layer loaded
            c0 = bridge.cycles
            y = drv.dispatch_linear(x, ct)
            cycles[rate] = bridge.cycles - c0
            np.testing.assert_array_equal(y, golden(ct, x, lanes=3))
        finally:
            bridge.close()
    for rate in (2, 4):
        saved = cycles[1] - cycles[rate]
        assert saved >= 256 - 256 // rate - 8, cycles


def test_stage_b_rate_is_a_power_of_two_dividing_the_rails():
    from hardware.rtl.bf16w_tile import RailNetBf16wTile
    from hardware.rtl.grid import RailNetGrid

    with pytest.raises(ValueError, match="power of two"):
        RailNetBf16wTile(rails=32, stage_b_rate=3)
    with pytest.raises(ValueError, match="power of two"):
        RailNetBf16wTile(rails=8, stage_b_rate=8)  # a group of every rail: at most half
    with pytest.raises(ValueError, match="exact Stage B"):
        RailNetBf16wTile(rails=32, stage_b="float", stage_b_rate=2)
    with pytest.raises(ValueError, match="BF16-weight"):
        RailNetGrid(num_tiles=2, rails=32, stage_b_rate=2)
