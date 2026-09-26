"""The card's host interface at the byte level (railnet/runtime/card_dma.py).

The driver runs over ``CardDmaBridge``, which turns every activation vector, model-load word
and result into the bytes a PCIe DMA engine carries; ``RtlDmaTransport`` turns those bytes
back into the card's beats using the RTL's own port widths. Layers must come out exact, with
exactly the bytes the format says -- and a driver packing activations the way the old
route-table wrapper took them (int16) must not.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlDmaTransport, RtlSimBridge
from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
from railnet.runtime.card_dma import (
    CardDmaBridge,
    pack_activations,
    pack_results,
    pack_words,
    stride_bytes,
    unpack_activations,
    unpack_results,
    unpack_words,
)
from railnet.runtime.pcie import RailNetPCIeDriver
from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden


def test_byte_formats():
    assert [stride_bytes(b) for b in (8, 27, 32, 33, 36, 52, 64, 65)] == [4, 4, 4, 8, 8, 8, 8, 16]
    assert pack_activations([-2, 1]) == b"\xfe\xff\xff\xff\x01\x00\x00\x00"
    assert pack_activations([-(1 << 31), (1 << 31) - 1]) == b"\x00\x00\x00\x80\xff\xff\xff\x7f"
    with pytest.raises(ValueError):
        pack_activations([1 << 31])
    x = np.random.default_rng(0).integers(-(1 << 31), 1 << 31, 50)
    np.testing.assert_array_equal(unpack_activations(pack_activations(x)), x)
    words = [0, 1, (1 << 52) - 1, 0x123456789AB]
    assert pack_words([0x0102], 52)[:3] == b"\x02\x01\x00" and len(pack_words(words, 52)) == 32
    assert unpack_words(pack_words(words, 52), 52) == words
    with pytest.raises(ValueError):
        pack_words([1 << 32], 32)
    np.testing.assert_array_equal(unpack_results(pack_results([-5, 7])), [-5, 7])


def _int8_layer(rng, shape):
    w = rng.normal(0, 0.02, shape)
    int8_w, scale = quantize_to_int8(w)
    ct = int8_compiled_tensor(
        compile_int8_tensor(raw=int8_w, rails=32, max_terms=3, name="w", scale=scale, shape=w.shape)
    )
    return ct, int8_w.astype(np.int64), scale


def _dma_card(**kw):
    rtl = RtlSimBridge(**kw)
    return rtl, CardDmaBridge(RtlDmaTransport(rtl), rtl.hw_caps)


def test_int8_card_top_over_dma_bytes_with_programs_in_card_memory():
    rng = np.random.default_rng(21)
    layers = [_int8_layer(rng, (10, 48)), _int8_layer(rng, (6, 32))]
    rtl, bridge = _dma_card(
        card_top=True,
        core_period=1.3e-8,
        num_tiles=4,
        rails=32,
        codebook_depth=256,
        resident_words=4096,
        x_depth=64,
        route_w=8,
        weight_port="external",
        prog_port="external",
        dram_latency=11,
        fifo_depth=32,
    )
    try:
        driver = RailNetPCIeDriver(bridge=bridge)
        handles = [driver.load_resident(ct) for ct, _w, _s in layers]
        # 32-bit card-memory words (8-bit route ids x 4 tiles): 4 bytes each, weights + programs
        words = sum(h["words"] + h["prog"]["rails"] + h["prog"]["codebook"] for h in handles)
        assert bridge.bytes_card_mem == 4 * words and bridge.bytes_h2c == 0
        for ct, int8_w, scale in layers + layers:
            x = rng.integers(-32768, 32768, ct.in_features)
            h0, c0 = bridge.bytes_h2c, bridge.bytes_c2h
            y = driver.dispatch_linear(x, ct)
            np.testing.assert_array_equal(np.rint(y / scale), int8_w @ x)
            assert (bridge.bytes_h2c - h0, bridge.bytes_c2h - c0) == (
                4 * ct.in_features,
                4 * ct.out_features,
            )
    finally:
        bridge.close()


def test_bf16w_card_over_dma_bytes_with_52_bit_card_memory_words():
    rng = np.random.default_rng(23)
    ct = bf16_tensor(rng, 10, 24)
    x = rng.standard_normal(24) * 2.0 ** rng.integers(-8, 4, 24)
    rtl, bridge = _dma_card(
        card_top=True,
        core_period=0.7e-8,
        num_tiles=4,
        rails=16,
        codebook_depth=64,
        resident_words=1024,
        x_depth=64,
        datapath="bf16w",
        lanes=4,
        codebook_banks=1,
        route_w=13,
        weight_port="external",
        prog_port="external",
        dram_latency=9,
    )
    try:
        driver = RailNetPCIeDriver(bridge=bridge)
        h = driver.load_resident(ct)
        assert bridge.bytes_card_mem == 8 * (
            h["words"] + h["prog"]["rails"] + h["prog"]["codebook"]
        )
        np.testing.assert_array_equal(driver.dispatch_linear(x, ct), golden(ct, x))
    finally:
        bridge.close()


def test_on_chip_program_memory_loads_over_h2c_channel_1():
    rng = np.random.default_rng(25)
    ct, int8_w, scale = _int8_layer(rng, (8, 40))
    rtl, bridge = _dma_card(
        card_top=True,
        num_tiles=4,
        rails=32,
        codebook_depth=256,
        resident_words=1024,
        x_depth=64,
        prog_words=512,
        route_w=8,
    )
    try:
        driver = RailNetPCIeDriver(bridge=bridge)
        h = driver.load_resident(ct)
        # weights and program both over the load stream: LOAD_W-bit words at stride_bytes(LOAD_W)
        n = stride_bytes(rtl.hw_caps["load_w"])
        assert bridge.bytes_h2c == n * (h["words"] + h["prog"]["rails"] + h["prog"]["codebook"])
        x = rng.integers(-3000, 3001, ct.in_features)
        np.testing.assert_array_equal(np.rint(driver.dispatch_linear(x, ct) / scale), int8_w @ x)
    finally:
        bridge.close()


class _Int16Bridge(CardDmaBridge):
    """Activations the way the route-table wrapper took them: two per 32-bit beat."""

    def stream_activations(self, x, timeout=None):
        self.transport.h2c(0, np.asarray(x, dtype="<i2").tobytes())


def test_int16_packed_activations_do_not_work_on_the_card():
    rng = np.random.default_rng(27)
    ct, int8_w, scale = _int8_layer(rng, (4, 16))
    rtl = RtlSimBridge(
        num_tiles=4,
        rails=32,
        codebook_depth=256,
        resident_words=1024,
        x_depth=64,
        route_w=8,
        max_wait_cycles=3000,
    )
    bridge = _Int16Bridge(RtlDmaTransport(rtl), rtl.hw_caps)
    try:
        driver = RailNetPCIeDriver(bridge=bridge)
        driver.load_resident(ct)
        x = rng.integers(-3000, 3001, ct.in_features)
        try:
            exact = np.array_equal(np.rint(driver.dispatch_linear(x, ct) / scale), int8_w @ x)
        except TimeoutError:  # the card may also sit waiting for the beats it never got
            exact = False
        assert not exact
    finally:
        bridge.close()
