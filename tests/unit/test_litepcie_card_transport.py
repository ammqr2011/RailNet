"""LitePCIeBridge as the card's DmaTransport (railnet/runtime/card_dma.py).

CardDmaBridge formats the card's bytes and LitePCIeBridge carries them over its BAR0
mmap and DMA writer/reader nodes -- here a fake BAR0 and two OS pipes, so the bytes
that would reach the device are the ones checked. What the bridge has no node for
(the model-load channel, writes into card memory) must refuse clearly, not send
something the card would misread. The device-node layout itself is an assumption of
this repository, not checked against the LitePCIe kernel driver.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from railnet.runtime.card_dma import CardDmaBridge, pack_activations, pack_results
from railnet.runtime.pcie import LitePCIeBridge, RailNetPCIeDriver
from tests.hardware.cosim_helpers import int8_tensor
from tests.unit.test_pcie_fakedriver import FakeMmap

CAPS = {
    "word_w": 32,
    "load_w": 32,
    "weight_port": "external",
    "num_tiles": 4,
    "rails": 32,
    "codebook_depth": 256,
    "resident_words": 4096,
    "x_depth": 64,
    "route_w": 8,
    "prog_engine": True,
    "layer_sequencer": True,
    "prog_port": "external",
}


@pytest.fixture
def lite():
    bridge = LitePCIeBridge(dev_path="/dev/nonexistent_litepcie_card_test")
    assert not bridge.is_connected
    h2c_r, h2c_w = os.pipe()
    c2h_r, c2h_w = os.pipe()
    bridge._mmap, bridge.is_connected = FakeMmap(), True
    bridge._fd_dma_w, bridge._fd_dma_r = h2c_w, c2h_r
    yield bridge, h2c_r, c2h_w
    bridge.close()
    for fd in (h2c_r, c2h_w):
        os.close(fd)


def test_csr_activations_and_results_travel_as_the_card_bytes(lite):
    bridge, h2c_r, c2h_w = lite
    card = CardDmaBridge(bridge, CAPS)
    card.write_csr(0x40, 0x1234)
    assert bridge._mmap.regs[0x40] == 0x1234 and card.read_csr(0x40) == 0x1234
    x = [-2, 1, 32767, -32768, 100000]
    card.stream_activations(x)
    assert os.read(h2c_r, 64) == pack_activations(x)  # 4 bytes per activation, one per beat
    os.write(c2h_w, pack_results([-5, 7, 1 << 20]))
    np.testing.assert_array_equal(card.read_results(3), [-5, 7, 1 << 20])


def test_legacy_stream_activations_is_the_route_table_format(lite):
    bridge, h2c_r, _c2h_w = lite
    bridge.stream_activations(np.array([-2, 1]))
    assert (
        os.read(h2c_r, 64) == np.array([-2, 1], dtype="<i2").tobytes()
    )  # 2 bytes each: not the card's


def test_what_the_bridge_cannot_carry_is_refused(lite):
    bridge, _h2c_r, _c2h_w = lite
    with pytest.raises(NotImplementedError, match="card memory"):
        CardDmaBridge(bridge, CAPS).load_words([1, 2, 3])  # weights into card DRAM
    with pytest.raises(NotImplementedError, match="channel 1"):
        CardDmaBridge(bridge, dict(CAPS, weight_port="onchip")).load_words(
            [1, 2, 3]
        )  # on-chip program memory
    with pytest.raises(NotImplementedError, match="channel 2"):
        bridge.c2h(2, 4)


def test_the_driver_says_why_a_model_cannot_be_loaded(lite):
    bridge, _h2c_r, _c2h_w = lite
    ct = int8_tensor(np.random.default_rng(0), out_f=4, in_f=16)
    # through the card bridge: the transport refuses the card-memory write
    with pytest.raises(NotImplementedError, match="card memory"):
        RailNetPCIeDriver(bridge=CardDmaBridge(bridge, CAPS)).load_resident(ct)
    # the bare legacy bridge has no model load at all
    with pytest.raises(NotImplementedError, match="load_words"):
        RailNetPCIeDriver(bridge=bridge, hw_caps=CAPS).load_resident(ct)
