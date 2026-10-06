"""Overlapped passes on the exact card: a pass's Stage B runs while the next one streams.

RailNetTop(overlap=True) gives every Stage A lane two accumulator banks. When a pass
hands its bank to Stage B (which reads and clears it), Stage A moves to the other bank,
and the on-card layer sequencer starts the next output group's pass at once. A layer of
G groups then costs about G x in_features cycles plus one walk over the rails, instead of
G x (in_features + rails + 21): the rail count stops costing the card time per pass.

Every result must equal the golden model exactly: across groups, repeated dispatches of
one layer (the banks alternate), layer switches, the last partial group (its tile mask is
latched for the output side), and host-driven passes that accumulate over chunks (which
keep Stage A on the bank Stage B reads, so they do not overlap).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")


def _bridge(overlap, rails=48, resident=True, **kw):
    from hardware.rtl.cosim import RtlSimBridge

    base = dict(num_tiles=4, rails=rails, datapath="bf16w", lanes=4, overlap=overlap)
    if resident:
        base.update(
            codebook_depth=64,
            resident_words=2048,
            x_depth=128,
            prog_words=512,
            codebook_banks=1,
        )
    return RtlSimBridge(**(base | kw))


def _run_layer(bridge, ct, xs):
    """Load ``ct`` resident, dispatch each x; return results and simulated cycles each."""
    from railnet.runtime.pcie import RailNetPCIeDriver

    drv = RailNetPCIeDriver(bridge=bridge)
    drv.load_resident(ct)
    ys, cycles = [], []
    for x in xs:
        c0 = bridge.cycles
        ys.append(drv.dispatch_linear(x, ct))
        cycles.append(bridge.cycles - c0)
        assert drv.last_dispatch["sequencer"]
    return ys, cycles


@pytest.mark.parametrize("rails", [48, 96])
def test_overlapped_layer_is_exact_and_hides_the_rails(rails):
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(rails)
    # 5 groups, the last of 2 rows; more inputs than rails, as in every Gemma3 1B linear
    # (with fewer, the next pass's inputs end before Stage B does, and only they hide)
    ct = bf16_tensor(rng, 18, 128, rails=rails, routes=48)
    xs = [rng.standard_normal(128) * 2.0 ** rng.integers(-6, 3, 128) for _ in range(3)]
    runs = {}
    for overlap in (False, True):
        bridge = _bridge(overlap, rails)
        try:
            ys, cycles = _run_layer(bridge, ct, xs)
        finally:
            bridge.close()
        for x, y in zip(xs, ys):
            np.testing.assert_array_equal(y, golden(ct, x))
        runs[overlap] = cycles
    # the steady dispatches (the first after reset flushes): 4 of the 5 groups' Stage B
    # walks hide behind the next group's inputs
    saved = [a - b for a, b in zip(runs[False][1:], runs[True][1:])]
    assert all(s >= 4 * rails for s in saved), (runs, saved)


def test_overlap_switches_layers_and_stays_exact():
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(5)
    a = bf16_tensor(rng, 9, 40, rails=48, routes=40)
    b = bf16_tensor(rng, 6, 72, rails=48, routes=30)
    bridge = _bridge(True)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(a)
        drv.load_resident(b)
        for ct in (a, b, a, b):
            x = rng.standard_normal(ct.in_features)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x))
    finally:
        bridge.close()


@pytest.mark.parametrize("weight_stream", [False, True])
def test_host_passes_with_overlap_stay_exact(weight_stream):
    """Host-started passes wait for the previous one, as without overlap; a small codebook
    splits each pass into chunks that accumulate (no bank swap until the last chunk)."""
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(9 + weight_stream)
    bridge = _bridge(
        True,
        rails=16,
        resident=False,
        codebook_depth=8,
        route_depth=16,
        weight_stream=weight_stream,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        for _ in range(3):
            ct = bf16_tensor(rng, 6, 40)
            x = rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x))
            info = drv.last_dispatch
            assert info["passes"] > info["output_groups"], "expected several chunks"
    finally:
        bridge.close()


def test_host_pass_cycles_with_overlap():
    """A host pass costs what it did without overlap -- in + R + 23 once its bank is clean
    -- except that after reset each of the two banks is flushed once (in + 2R + 27)."""
    from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(3)
    rails = 16
    bridge = _bridge(
        True, rails=rails, resident=False, codebook_depth=64, route_depth=16, weight_stream=True
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        cycles = []
        for in_f in (32, 64, 32, 64):
            ct = bf16_tensor(rng, 4, in_f, rails=rails, routes=30)
            x = rng.standard_normal(in_f)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x))
            assert drv.last_dispatch["passes"] == 1
            cycles.append(bridge.read_csr(REG_CYCLE_COUNT))
        flushed, cleared = 2 * rails + 27, rails + 23
        assert cycles == [32 + flushed, 64 + flushed, 32 + cleared, 64 + cleared]
    finally:
        bridge.close()


def test_overlap_needs_the_exact_grid():
    from hardware.rtl.top import RailNetTop

    with pytest.raises(ValueError, match="BF16-weight"):
        RailNetTop(datapath="int8", overlap=True)


@pytest.mark.parametrize("overlap", [False, True])
def test_the_resident_card_at_the_default_rails(overlap):
    """256 rails and 3 lanes (the compiler's default), weights resident, the on-card engine
    loading the rails: 256 does not fit REG_PLAYER_GO's old 8-bit rail field, which read it
    as 0 rails -- every rail would have gone into the codebook. Exact either way."""
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(256)
    ct = bf16_tensor(rng, 10, 288, rails=256, routes=60, max_terms=3)
    bridge = _bridge(overlap, rails=256, lanes=3, resident_words=1024, x_depth=288)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(ct)
        for _ in range(2):
            x = rng.standard_normal(288) * 2.0 ** rng.integers(-6, 3, 288)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x, lanes=3))
            assert drv.last_dispatch["sequencer"]
    finally:
        bridge.close()
