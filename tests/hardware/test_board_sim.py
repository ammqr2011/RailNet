"""The board top's PCIe path in simulation (hardware/fpga/board_sim.py).

LitePCIe's endpoint, DMA engines, MSI block and the LiteX bus, the board's framing and
loader, and the card, compiled together with Verilator; on the host side TLP-level memory
and a model of the stock LitePCIe kernel driver, with railnet's transport and driver over
it unchanged. Layers through it must come out exact, again and again around the rings.
"""

from __future__ import annotations

import logging
import shutil

import numpy as np
import pytest

pytest.importorskip("litepcie")
pytest.importorskip("litex")
if shutil.which("verilator") is None:
    pytest.skip("verilator is not installed", allow_module_level=True)

CARD = dict(
    num_tiles=4,
    rails=16,
    codebook_depth=64,
    weight_words=1024,
    x_depth=64,
    datapath="bf16w",
    lanes=4,
    codebook_banks=1,
    route_w=13,
)


@pytest.fixture(scope="module")
def board():
    from hardware.fpga.board_sim import BoardSim

    logging.disable(logging.INFO)  # LiteX's SoC report
    try:
        b = BoardSim(CARD, seed=1)
    finally:
        logging.disable(logging.NOTSET)
    yield b
    b.close()


def test_registers_through_bar0(board):
    """Register reads and writes as TLPs through LitePCIe's BAR0 master and the LiteX bus:
    a CSR, and the card's own registers at BAR0 + 0x10000 (its AXI-Lite slave)."""
    from railnet.runtime.card_caps import decode_caps
    from railnet.runtime.litepcie_card import CARD_BAR0_OFFSET, read_csr_map

    csr = read_csr_map(board.csr_csv)
    assert board.mmio_read(csr["ctrl_scratch"]) == 0x12345678  # LiteX's reset value
    board.mmio_write(csr["ctrl_scratch"], 0xCAFEF00D)
    assert board.mmio_read(csr["ctrl_scratch"]) == 0xCAFEF00D
    caps = decode_caps(lambda off: board.mmio_read(CARD_BAR0_OFFSET + off))
    assert caps is not None
    assert (caps["num_tiles"], caps["rails"], caps["word_w"]) == (4, 16, 52)


def test_layers_through_the_stock_driver_rings_are_exact(board):
    """Two layers loaded into card memory and dispatched over and over through a ring of
    16 buffers (it wraps several times): every result is the card's software model's."""
    from hardware.fpga.board_sim import SimLitePCIeKernel
    from railnet.runtime.card_dma import CardDmaBridge
    from railnet.runtime.litepcie_card import LitePCIeCardTransport
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    kernel = SimLitePCIeKernel(board, buffer_count=16, max_block_cycles=2_000_000)
    transport = LitePCIeCardTransport.open(
        "/dev/litepcie0", "/dev/litepcie1", board.csr_csv, ops=kernel.ops()
    )
    driver = RailNetPCIeDriver(bridge=CardDmaBridge(transport))  # widths from the card
    rng = np.random.default_rng(5)
    layers = [bf16_tensor(rng, 10, 24), bf16_tensor(rng, 6, 16)]
    for ct in layers:
        driver.load_resident(ct)
    for i in range(8):
        ct = layers[i % 2]
        x = rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-8, 4, ct.in_features)
        np.testing.assert_array_equal(driver.dispatch_linear(x, ct), golden(ct, x))
    reader, writer = kernel.chans[0]["reader_sw"], kernel.chans[0]["writer_sw"]
    assert reader > 2 * 16  # the activation ring went round more than twice
    assert writer >= 8  # every result frame read, with the trailer of the one before
    assert kernel.lost["overflows"] == 0  # no result buffer lost
