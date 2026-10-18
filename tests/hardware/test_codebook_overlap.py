"""A layer's codebook loaded under the layer before: ResidentWeightTop(prog_overlap=True).

The exact card's shared codebooks (codebook_share=2) and rail memory have two banks; with
the core's auto-swap on, the programming engine writes the bank the tiles do not read, and
reads card memory beside the weight fetch (which goes first) while the layer before runs.
Each layer's dispatch then swaps the banks (CTRL bit 6, held until the load is done) and
starts the next layer's load (``RailNetPCIeDriver.resident_dispatch(next_compiled=)``).

Every result must equal the golden model -- layers with different rails, codebooks and rail
exponent bases, in a cycle run twice, against card memory with a DRAM's latency -- and the
cycles between one layer's results and the next's must lose the engine's load.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")


def _card(**kw):
    from hardware.rtl.cosim import RtlSimBridge

    base = dict(
        num_tiles=4,
        rails=256,
        datapath="bf16w",
        lanes=3,
        codebook_depth=64,
        codebook_banks=2,
        codebook_share=2,
        rail_share=True,
        resident_words=2048,
        x_depth=160,
        weight_port="external",
        prog_port="external",
        prog_overlap=True,
    )
    return RtlSimBridge(**(base | kw))


def _layers(rng):
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor

    # three layers, each its own rails (exponent bases apart) and route set
    return [
        bf16_tensor(rng, 6, 96, rails=256, routes=40 + 9 * i, max_terms=3, spread=4 + 12 * i)
        for i in range(3)
    ]


@pytest.mark.parametrize("prog_entries", [1, 2])
def test_codebooks_loaded_under_the_layer_before_give_the_golden_results(prog_entries):
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import golden

    rng = np.random.default_rng(41 + prog_entries)
    layers = _layers(rng)
    bridge = _card(prog_entries=prog_entries)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.hw_caps()["prog_overlap"]
        for ct in layers:
            drv.load_resident(ct)
        bases = {drv._resident[id(ct)]["rail_exp_base"] for ct in layers}
        assert len(bases) > 1, "expected layers with different rail exponent bases"
        for offset, value in drv.resident_preload(layers[0]):
            drv.write_csr(offset, value)
        order = [0, 1, 2, 0, 1, 2]
        for n, i in enumerate(order):
            ct, nxt = layers[i], layers[order[(n + 1) % len(order)]]
            x = rng.standard_normal(96) * 2.0 ** rng.integers(-6, 3, 96)
            y = drv.dispatch_linear(x, ct, next_compiled=nxt)
            np.testing.assert_array_equal(y, golden(ct, x, lanes=3), err_msg=f"layer {n}")
        # and back to loading between layers: auto-swap off, the active bank programmed
        x = rng.standard_normal(96)
        np.testing.assert_array_equal(drv.dispatch_linear(x, layers[1]), golden(layers[1], x, 3))
    finally:
        bridge.close()


def test_the_load_leaves_the_time_between_layers():
    """The same three layers, a cycle of them twice: loaded between layers (the card's
    default) and under the layer before. Overlapped, every layer saves at least the engine's
    load -- its rails and codebook entries, one card-memory read each -- and takes the same
    cycles whatever its load."""
    from railnet.runtime.pcie import RailNetPCIeDriver

    rng = np.random.default_rng(47)
    layers = _layers(rng)
    xs = [rng.standard_normal(96) for _ in range(6)]
    order = [0, 1, 2, 0, 1, 2]
    cycles, outs, loads = {}, {}, []
    for mode in ("serial", "overlap"):
        bridge = _card()
        try:
            drv = RailNetPCIeDriver(bridge=bridge)
            for ct in layers:
                drv.load_resident(ct)
            if mode == "overlap":
                for offset, value in drv.resident_preload(layers[0]):
                    drv.write_csr(offset, value)
            ys, per = [], []
            for n, i in enumerate(order):
                nxt = layers[order[(n + 1) % len(order)]] if mode == "overlap" else None
                start = bridge.cycles
                ys.append(drv.dispatch_linear(xs[n], layers[i], next_compiled=nxt))
                per.append(bridge.cycles - start)
                if mode == "serial":
                    prog = drv._resident[id(layers[i])]["prog"]
                    loads.append(prog["rails"] + prog["codebook"])
            cycles[mode], outs[mode] = per, ys
        finally:
            bridge.close()
    for a, b in zip(outs["serial"], outs["overlap"], strict=True):
        np.testing.assert_array_equal(a, b)
    for serial, overlap, load in zip(cycles["serial"], cycles["overlap"], loads, strict=True):
        assert serial - overlap >= load, (cycles, loads)  # and the DRAM's latency, once
    assert len(set(cycles["overlap"][1:])) == 1, cycles  # the loads differ; the layers do not
