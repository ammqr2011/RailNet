"""Aborting a dispatch the card did not finish, and what the card says about it.

A host whose DMA stops part way, a process that dies before reading its results, a driver
that times out: the card is left mid-layer, with activations half taken, card-memory
responses in flight, results backed up in its output path. CTRL bit 1 (the soft reset)
aborts it -- the core's pass, the tiles' Stage B, the result gather, and in the resident
top the layer sequencer, the fetch, the decoders and the result path -- and the card
reports what it was doing at REG_CARD_STATE / REG_CARD_PROGRESS. The next dispatch must be
exact, on the same card, with the same model loaded (hardware/rtl/resident.py,
railnet/runtime/pcie.py ``abort`` / ``CardTimeoutError``).

The bench holds results back until the host reads them (``hold_results``), as the board's
FramePad does, so an unread layer's results back up into the card.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")

from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge  # noqa: E402
from railnet.cli import SIM_CARD  # noqa: E402
from railnet.runtime.card_dma import CardDmaBridge  # noqa: E402
from railnet.runtime.card_selftest import golden, synthetic_layer  # noqa: E402
from railnet.runtime.pcie import (  # noqa: E402
    REG_CTRL,
    REG_WEIGHT_BASE,
    CardTimeoutError,
    RailNetPCIeDriver,
)

RTL = dict(SIM_CARD, weight_port="external", prog_port="external", dram_latency=12)


def _card(rtl, card_top=False):
    if card_top:
        return CardDmaBridge(RtlDmaTransport(rtl))
    return rtl


def _loaded(bridge, seed=0):
    drv = RailNetPCIeDriver(bridge=bridge)
    rng = np.random.default_rng(seed)
    ct = synthetic_layer(drv.card_caps(), rng)
    drv.load_resident(ct)
    return drv, ct, rng


def _exact(drv, ct, rng, batch=1):
    x = rng.standard_normal((batch, ct.in_features)) * 2.0 ** rng.integers(-8, 8, (batch, 1))
    y = np.asarray(drv.dispatch_linear(x if batch > 1 else x[0], ct)).reshape(batch, -1)
    return all(np.array_equal(y[b], golden(ct, x[b], 3)) for b in range(batch))


def _cut_stream(rtl, fraction=0.5):
    """stream_activations for a DMA that stops part way (no tlast) and times out."""

    def cut(x16, timeout=None):
        mask = (1 << rtl.dut.act_w) - 1
        beats = [int(v) & mask for v in np.asarray(x16).astype(np.int64)]
        rtl._call("stream", beats[: int(len(beats) * fraction)], False)
        raise TimeoutError("the activation DMA stopped")

    return cut


@pytest.mark.parametrize("batch", [1, 2])
def test_a_dma_that_stops_part_way_is_aborted_and_the_card_recovers(batch):
    rtl = RtlSimBridge(hold_results=True, **dict(RTL, batch=batch))
    try:
        drv, ct, rng = _loaded(rtl)
        assert _exact(drv, ct, rng, batch)
        rtl.stream_activations = _cut_stream(rtl)
        x = rng.standard_normal((batch, ct.in_features))
        with pytest.raises(CardTimeoutError) as info:
            drv.dispatch_linear(x if batch > 1 else x[0], ct)
        state = info.value.state
        # the card says where it stopped: group 1 of the layer, half the inputs taken
        assert state["layer_running"] and state["output_group"] == 0
        assert state["output_groups"] == -(-ct.out_features // drv.card_caps()["num_tiles"])
        assert state["inputs_taken"] == ct.in_features // 2
        assert state["activation_mode"] == "record"
        assert "output group 1 of" in str(info.value)
        del rtl.stream_activations  # the bridge's own again
        idle = drv.card_state()
        assert not idle["layer_running"] and not idle["aborting"] and not idle["fetch_armed"]
        assert _exact(drv, ct, rng, batch) and _exact(drv, ct, rng, batch)
    finally:
        rtl.close()


@pytest.mark.parametrize("card_top", [False, True])
def test_a_layer_whose_results_were_never_read_is_aborted_by_the_next_driver(card_top):
    """A run dies after streaming a layer: its results back up in the card (the result
    gather, and on the card top the clock crossing). A new driver loading a model aborts
    whatever is left; its dispatches get their own results, not the dead run's."""
    rtl = RtlSimBridge(hold_results=True, card_top=card_top, **RTL)
    try:
        bridge = _card(rtl, card_top)
        drv, ct, rng = _loaded(bridge)
        x = rng.standard_normal(ct.in_features)
        # the run dies before reading its results
        bridge.read_results = lambda *a, **k: (_ for _ in ()).throw(SystemExit)
        with pytest.raises(SystemExit):
            drv.dispatch_linear(x, ct)
        del bridge.read_results
        rtl.drain_results(cycles=3000)  # time passes; results back up (held, not read)

        drv2 = RailNetPCIeDriver(bridge=bridge)
        left = drv2.card_state()
        assert not left["aborting"]
        drv2.load_resident(ct)  # aborts what the dead run left before loading
        assert not drv2.card_state()["layer_running"]
        rng2 = np.random.default_rng(1)
        assert _exact(drv2, ct, rng2) and _exact(drv2, ct, rng2)
    finally:
        rtl.close()


def test_abort_mid_layer_across_the_clock_crossing():
    """The card top: the host on its PCIe clock, the card on another, results held back."""
    rtl = RtlSimBridge(hold_results=True, card_top=True, **RTL)
    try:
        bridge = _card(rtl, True)
        drv, ct, rng = _loaded(bridge)
        assert _exact(drv, ct, rng)
        transport = bridge.transport
        orig = transport.h2c

        def cut(channel, data, timeout=None):
            if channel:
                return orig(channel, data, timeout=timeout)
            beats = transport._split(data, transport._beat, 8 * transport._beat)
            rtl._call("stream", beats[: len(beats) // 3], False)
            raise TimeoutError("the activation DMA stopped")

        transport.h2c = cut
        with pytest.raises(CardTimeoutError) as info:
            drv.dispatch_linear(rng.standard_normal(ct.in_features), ct)
        transport.h2c = orig
        assert info.value.state["layer_running"]
        assert _exact(drv, ct, rng) and _exact(drv, ct, rng)
    finally:
        rtl.close()


def test_abort_while_the_card_replays_a_later_group():
    """All activations sent, results unread: the card is on a later group, replaying the
    activations it recorded, with card-memory reads in flight. Aborted there, then exact."""
    rtl = RtlSimBridge(hold_results=True, **RTL)
    try:
        drv, ct, rng = _loaded(rtl)
        x = rng.standard_normal(ct.in_features)
        rtl.read_results = lambda n, scale=1.0, timeout=None: (_ for _ in ()).throw(
            TimeoutError("no results")
        )
        with pytest.raises(CardTimeoutError) as info:
            drv.dispatch_linear(x, ct)
        del rtl.read_results
        state = info.value.state
        # the first group's results are held (unread), so its pass cannot finish ...
        assert state["layer_running"] and state["inputs_taken"] <= ct.in_features
        assert _exact(drv, ct, rng) and _exact(drv, ct, rng)
    finally:
        rtl.close()


def test_a_card_memory_that_stops_answering_does_not_wedge_the_card():
    """The DRAM takes the card's reads and never answers (a controller fault). The
    programming engine, then the abort, would wait for those responses forever, register
    writes held all the while; each gives up after mem_limit cycles without one, and the
    card says its memory stopped answering. With the memory back, the card is exact again."""
    rtl = RtlSimBridge(mem_limit=800, max_wait_cycles=6000, **RTL)
    try:
        drv, ct, rng = _loaded(rtl)
        assert _exact(drv, ct, rng)
        rtl.dram_dead = True
        with pytest.raises(CardTimeoutError) as info:
            drv.dispatch_linear(rng.standard_normal(ct.in_features), ct)
        assert info.value.state["card_memory_silent"]
        assert "memory stopped answering" in str(info.value)
        assert not drv.card_state()["aborting"]
        rtl.dram_dead = False
        assert _exact(drv, ct, rng) and _exact(drv, ct, rng)
        assert drv.abort() and not drv.last_abort.get("card_memory_silent")
    finally:
        rtl.close()


def test_the_soft_reset_is_a_pulse():
    """CTRL bit 1 used to stay set until the host's next CTRL write, which a card driven by
    its layer sequencer never makes: the core stayed in reset and every later layer hung."""
    rtl = RtlSimBridge(**RTL)
    try:
        drv, ct, rng = _loaded(rtl)
        drv.soft_reset()
        assert rtl.read_csr(REG_CTRL) & 0x2 == 0
        assert _exact(drv, ct, rng)
        drv.abort()
        assert _exact(drv, ct, rng)
    finally:
        rtl.close()


def test_writes_wait_for_the_abort_to_finish():
    """Register writes are held while the card aborts, so a driver never starts a layer on
    a card still draining the last; the abort ends abort_quiet cycles after the last beat."""
    rtl = RtlSimBridge(**RTL)
    try:
        drv, ct, rng = _loaded(rtl)
        rtl.write_csr(REG_CTRL, 0x2)
        c0 = rtl.cycles
        assert drv.card_state()["aborting"]
        rtl.write_csr(REG_WEIGHT_BASE, 0)  # held until the abort is over
        assert rtl.cycles - c0 >= 64
        assert not drv.card_state()["aborting"]
        assert _exact(drv, ct, rng)
    finally:
        rtl.close()


def test_a_card_without_the_abort_capability_reports_nothing():
    rtl = RtlSimBridge(num_tiles=2, rails=8, codebook_depth=16)
    try:
        drv = RailNetPCIeDriver(bridge=rtl)
        assert drv.card_caps().get("abort") is False
        assert drv.card_state() == {}
        assert drv.abort() == {}
    finally:
        rtl.close()


@pytest.mark.skipif(__import__("shutil").which("verilator") is None, reason="needs verilator")
def test_the_verilated_card_aborts_and_recovers():
    """The same card compiled with Verilator (the bridge full-model runs use): a cut stream,
    then a run that dies with results backed up; each time the next dispatch is exact."""
    from hardware.rtl.verilator_sim import VerilatorBridge

    card = {k: v for k, v in RTL.items() if k not in ("weight_port", "prog_port", "dram_latency")}
    rtl = VerilatorBridge(dram_latency=12, max_wait_cycles=20000, **card)
    try:
        drv, ct, rng = _loaded(rtl)
        assert _exact(drv, ct, rng)
        orig = rtl.stream_activations

        def cut(x16, timeout=None):
            orig(np.asarray(x16)[: len(x16) // 2], last=False)
            raise TimeoutError("the activation DMA stopped")

        rtl.stream_activations = cut
        with pytest.raises(CardTimeoutError) as info:
            drv.dispatch_linear(rng.standard_normal(ct.in_features), ct)
        del rtl.stream_activations
        assert info.value.state["inputs_taken"] == ct.in_features // 2
        assert _exact(drv, ct, rng)

        rtl.read_results = lambda *a, **k: (_ for _ in ()).throw(SystemExit)
        with pytest.raises(SystemExit):
            drv.dispatch_linear(rng.standard_normal(ct.in_features), ct)
        del rtl.read_results
        drv2 = RailNetPCIeDriver(bridge=rtl)
        drv2.load_resident(ct)
        assert drv2.last_abort["layer_running"] or drv2.last_abort["results_dropped"]
        assert _exact(drv2, ct, rng) and _exact(drv2, ct, rng)
    finally:
        rtl.close()


def test_a_card_built_without_the_abort_engine_says_so_and_still_runs():
    """ResidentWeightTop(abort=False), a fit study at a device's routing limit: no abort
    capability, no state registers (the driver reports nothing and only pulses the soft
    reset), dispatches exact."""
    rtl = RtlSimBridge(abort=False, **RTL)
    try:
        drv, ct, rng = _loaded(rtl)
        assert drv.card_caps()["abort"] is False
        assert drv.card_state() == {} and drv.abort() == {}
        assert rtl.read_csr(0xA0) == 0  # no state register
        assert _exact(drv, ct, rng) and _exact(drv, ct, rng)
    finally:
        rtl.close()


@pytest.mark.parametrize("seed", [10, 21])
def test_random_aborts_recover(seed):
    """research/card_abort_fuzz.py's cases (40 there, all exact): seed 10 never reads a
    batched layer's results behind the clock crossing with a 40-cycle card memory; seed 21
    cuts a one-token DMA a tenth of the way in, the same memory."""
    from research.card_abort_fuzz import run_case

    case = run_case(seed)
    assert case["ok"], case
