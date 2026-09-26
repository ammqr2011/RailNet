"""The card top-level (RailNetCardTop) through the real PCIe driver, with two unrelated clocks.

RailNetCardTop puts the resident-weight accelerator in its own clock domain behind
Gray-coded asynchronous FIFOs for AXI-Lite, activations, model load and results
(hardware/rtl/card.py) -- the block a PCIe endpoint and DMA engine attach to. Here
the driver's CSR writes, DMA beats and result reads cross from a 100 MHz host clock
into a core clock running slower and faster, and every layer must come out exact.
With the core slower, the model-load FIFO is still draining when the driver's next
register write arrives; without the card's write gate (card.py) every output is wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
from railnet.runtime.pcie import RailNetPCIeDriver
from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden


def _card(core_period, **kw):
    return RtlSimBridge(card_top=True, core_period=core_period, **kw)


@pytest.mark.parametrize("core_period", [1.3e-8, 0.7e-8])  # core slower, then faster than the host
def test_int8_card_top_runs_a_resident_layer_across_the_clock_boundary(core_period):
    rng = np.random.default_rng(3)
    w = rng.normal(0, 0.02, (10, 48))
    int8_w, scale = quantize_to_int8(w)
    ct = int8_compiled_tensor(
        compile_int8_tensor(raw=int8_w, rails=32, max_terms=3, name="w", scale=scale, shape=w.shape)
    )
    card = _card(
        core_period,
        num_tiles=4,
        rails=32,
        codebook_depth=256,
        resident_words=256,
        x_depth=64,
        prog_words=512,
        route_w=8,
    )
    try:
        driver = RailNetPCIeDriver(bridge=card)
        driver.load_resident(ct)
        w0, r0 = card.csr_writes, card.csr_reads
        x = rng.integers(-400, 401, 48)
        y = driver.dispatch_linear(x, ct)
        np.testing.assert_array_equal(np.rint(y / scale), int8_w.astype(np.int64) @ x)
        assert driver.last_dispatch["sequencer"]
        assert (card.csr_writes - w0, card.csr_reads - r0) == (6, 0)
        # a second layer call on the same card: nothing left over in the crossings
        x2 = rng.integers(-400, 401, 48)
        np.testing.assert_array_equal(
            np.rint(driver.dispatch_linear(x2, ct) / scale), int8_w.astype(np.int64) @ x2
        )
    finally:
        card.close()


def test_bf16w_card_top_runs_the_exact_datapath_across_the_clock_boundary():
    rng = np.random.default_rng(29)
    ct = bf16_tensor(rng, 10, 24)
    x = rng.standard_normal(24) * 2.0 ** rng.integers(-8, 4, 24)
    card = _card(
        1.3e-8,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=1024,
        x_depth=64,
        prog_words=256,
        datapath="bf16w",
        lanes=4,
        codebook_banks=1,
        route_w=6,
    )
    try:
        driver = RailNetPCIeDriver(bridge=card)
        driver.load_resident(ct)
        np.testing.assert_array_equal(driver.dispatch_linear(x, ct), golden(ct, x))
    finally:
        card.close()


@pytest.mark.parametrize("core_period", [1.3e-8, 0.7e-8])
def test_card_top_with_weights_and_programs_in_card_dram(core_period):
    """The configuration the Verilog wrapper exposes: weights and each layer's rails +
    codebook in card DRAM (answered on the core clock, 15 core cycles of latency), the
    host on its own clock. Two layers loaded, each run twice in turn: exact."""
    rng = np.random.default_rng(8)
    cts = []
    for shape in ((10, 48), (6, 32)):
        w = rng.normal(0, 0.02, shape)
        int8_w, scale = quantize_to_int8(w)
        cts.append(
            (
                int8_compiled_tensor(
                    compile_int8_tensor(
                        raw=int8_w, rails=32, max_terms=3, name="w", scale=scale, shape=w.shape
                    )
                ),
                int8_w,
                scale,
            )
        )
    card = _card(
        core_period,
        num_tiles=4,
        rails=32,
        codebook_depth=256,
        resident_words=4096,
        x_depth=64,
        prog_words=64,
        route_w=8,
        weight_port="external",
        prog_port="external",
        dram_latency=15,
        fifo_depth=32,
    )
    try:
        driver = RailNetPCIeDriver(bridge=card)
        for ct, _w, _s in cts:
            driver.load_resident(ct)
        for ct, int8_w, scale in cts + cts:
            x = rng.integers(-400, 401, ct.in_features)
            w0, r0 = card.csr_writes, card.csr_reads
            np.testing.assert_array_equal(
                np.rint(driver.dispatch_linear(x, ct) / scale), int8_w.astype(np.int64) @ x
            )
            assert (card.csr_writes - w0, card.csr_reads - r0) == (6, 0)
    finally:
        card.close()
