"""The card self-test (railnet/runtime/card_selftest.py): passes on a working card, fails on
a card that returns a wrong bit, and refuses a card that is not what it needs.

It is what runs first on a board (``railnet card-selftest --litepcie ...``); here it runs on
the card's RTL: directly, behind the card top's clock crossing and DMA byte interface, and
batched.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")

from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge  # noqa: E402
from railnet.cli import SIM_CARD  # noqa: E402
from railnet.runtime.card_dma import CardDmaBridge  # noqa: E402
from railnet.runtime.card_selftest import run_selftest  # noqa: E402
from railnet.runtime.pcie import RailNetPCIeDriver  # noqa: E402

RTL = dict(SIM_CARD, weight_port="external", prog_port="external", dram_latency=12)


@pytest.mark.parametrize("batch", [1, 2])
def test_a_working_card_passes(batch):
    bridge = RtlSimBridge(**dict(RTL, batch=batch))
    try:
        report = run_selftest(RailNetPCIeDriver(bridge=bridge), vectors=3)
    finally:
        bridge.close()
    assert report["verdict"] == "PASS", report
    assert report["checks"]["dispatches_exact"] == "3/3"
    assert report["coded_stream"]
    if batch > 1:
        assert report["checks"]["batched_pass_tokens_exact"] == f"{batch}/{batch}"


def test_the_card_top_behind_its_dma_bytes_passes():
    rtl = RtlSimBridge(card_top=True, **RTL)
    try:
        report = run_selftest(RailNetPCIeDriver(bridge=CardDmaBridge(RtlDmaTransport(rtl))), 2)
    finally:
        rtl.close()
    assert report["verdict"] == "PASS", report


def test_one_wrong_bit_fails_it():
    """A result word with one low bit flipped (a stuck DMA line, a bad accumulator): FAIL."""
    bridge = RtlSimBridge(**RTL)
    read = bridge.read_results

    def flipped(n, scale=1.0, timeout=None):
        y = np.asarray(read(n, scale=scale, timeout=timeout)).copy()
        y[n // 2] = float(int(y[n // 2]) ^ 1)
        return y

    bridge.read_results = flipped
    try:
        report = run_selftest(RailNetPCIeDriver(bridge=bridge), vectors=2)
    finally:
        bridge.close()
    assert report["verdict"] == "FAIL"
    assert report["checks"]["dispatches_exact"] == "0/2"
    assert report["checks"]["worst_dispatch_rows_wrong"] == 1


def test_a_card_that_is_not_an_exact_card_is_refused():
    bridge = RtlSimBridge(num_tiles=4, rails=16, codebook_depth=32, resident_words=4096)
    try:
        report = run_selftest(RailNetPCIeDriver(bridge=bridge), vectors=1)
    finally:
        bridge.close()
    assert report["verdict"] == "FAIL"
    assert "not an exact card" in report["reason"]
