"""The card describes itself: capability registers read through the RTL.

Every configuration's registers must decode to exactly what the RTL is (its hw_caps()), and
a driver told nothing -- a bridge that publishes no configuration, a DMA bridge built without
one, as on a real board -- must read them and drive a shared-codebook, coded-stream card
exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")

from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge  # noqa: E402
from railnet.runtime.card_dma import CardDmaBridge  # noqa: E402
from railnet.runtime.pcie import RailNetPCIeDriver  # noqa: E402

CONFIGS = {
    "int8 route tables": dict(num_tiles=2, rails=16, codebook_depth=8, route_depth=16),
    "bf16w weight stream": dict(
        num_tiles=2, rails=16, datapath="bf16w", lanes=4, weight_stream=True, route_w=8
    ),
    "resident, fp16 rails, overlap": dict(
        num_tiles=2,
        rails=16,
        datapath="bf16w",
        lanes=3,
        codebook_depth=16,
        resident_words=256,
        x_depth=32,
        prog_words=128,
        fp16_rails=True,
        overlap=True,
    ),
    "card top, shared codebooks, coded stream": dict(
        card_top=True,
        num_tiles=4,
        rails=16,
        datapath="bf16w",
        lanes=3,
        codebook_depth=64,
        codebook_banks=1,
        codebook_share=2,
        resident_words=2048,
        x_depth=128,
        weight_port="external",
        prog_port="external",
        route_w=8,
        route_code_short=3,
        rail_share=True,
        route_code_groups=2,
    ),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_registers_describe_the_rtl(name):
    rtl = RtlSimBridge(**CONFIGS[name])
    try:
        card = RailNetPCIeDriver(bridge=rtl).card_caps()
        assert card == rtl.dut.hw_caps() == rtl.hw_caps
        assert card["num_tiles"] == (rtl.read_csr(0x04) >> 8) & 0xFF  # REG_STATUS agrees
    finally:
        rtl.close()


class _Silent:
    """A bridge that says nothing about the card (no hw_caps), as a board's would."""

    def __init__(self, rtl):
        self._rtl = rtl

    def __getattr__(self, name):
        if name == "hw_caps":
            raise AttributeError(name)
        return getattr(self._rtl, name)


def _tensor(rng):
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor

    ct = bf16_tensor(rng, 10, 96, rails=16, routes=40, max_terms=3)
    ct.route_ids = np.minimum(rng.geometric(0.12, ct.route_ids.shape) - 1, 39)
    return ct


def test_a_driver_told_nothing_reads_the_card_and_is_exact():
    from tests.hardware.test_bf16w_card_cosim import golden

    rng = np.random.default_rng(61)
    cfg = dict(CONFIGS["card top, shared codebooks, coded stream"], card_top=False)
    rtl = RtlSimBridge(**cfg)
    try:
        drv = RailNetPCIeDriver(bridge=_Silent(rtl))
        assert drv.hw_caps()["codebook_share"] == 2 and drv.hw_caps()["route_code_short"] == 3
        ct = _tensor(rng)
        assert drv.hw_caps()["route_code_groups"] == 2
        handle = drv.load_resident(ct)
        assert handle["code_short"] == 3 and len(handle["code_lens"]) == 2
        for _ in range(2):
            x = rng.standard_normal(96) * 2.0 ** rng.integers(-6, 3, 96)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x, lanes=3))
    finally:
        rtl.close()


def test_a_dma_bridge_without_hw_caps_takes_the_card_widths():
    from tests.hardware.test_bf16w_card_cosim import golden

    rng = np.random.default_rng(67)
    rtl = RtlSimBridge(**CONFIGS["card top, shared codebooks, coded stream"])
    try:
        bridge = CardDmaBridge(RtlDmaTransport(rtl))  # no hw_caps: read from the card
        assert (bridge.hw_caps["word_w"], bridge.hw_caps["load_w"]) == (
            rtl.hw_caps["word_w"],
            rtl.hw_caps["load_w"],
        )
        drv = RailNetPCIeDriver(bridge=bridge)
        ct = _tensor(rng)
        drv.load_resident(ct)
        x = rng.standard_normal(96)
        np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x, lanes=3))
    finally:
        rtl.close()


def test_a_dma_bridge_on_a_card_without_registers_needs_hw_caps():
    class _Blank:
        def mmio_read(self, offset):
            return 0

    with pytest.raises(ValueError, match="no capability registers"):
        CardDmaBridge(_Blank())
