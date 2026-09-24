"""The PCIe driver's hardware code path, run against the RTL (not a model of it).

RailNetPCIeDriver drives hardware.rtl.cosim.RtlSimBridge, which executes every
CSR access and DMA beat as real AXI-Lite / AXI-Stream handshakes on RailNetTop
in the Amaranth simulator. The result must equal the exact integer product --
through output groups (more rows than tiles) and input chunks accumulated in
Stage-A (rows longer than the route table). Evidence tier: SIMULATED (RTL).
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
from railnet.kernel import CompiledTensor
from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver
from tests.hardware.cosim_helpers import exact_product as _exact
from tests.hardware.cosim_helpers import int8_tensor as _int8_tensor


@pytest.fixture(scope="module")
def bridge():
    b = RtlSimBridge(num_tiles=4, rails=32, codebook_depth=32, route_depth=16)
    yield b
    b.close()


def test_driver_on_rtl_matches_exact_integer_product(bridge):
    rng = np.random.default_rng(7)
    ct = _int8_tensor(rng, out_f=6, in_f=40)  # 2 output groups x 3 input chunks
    x = rng.integers(-100, 101, ct.in_features)
    driver = RailNetPCIeDriver(bridge=bridge)
    assert driver.is_hardware and driver.hardware_backend == "rtlsim"

    beats_before = bridge.beats_in
    y = driver.dispatch_linear(x, ct)

    np.testing.assert_array_equal(y, _exact(ct, x))
    # Every activation went through s_axis once per output group.
    assert bridge.beats_in - beats_before == 2 * ct.in_features
    assert driver.read_csr(REG_CYCLE_COUNT) > 0


def test_driver_on_rtl_batch_and_a_second_layer(bridge):
    """Reprogramming for a different layer leaves nothing stale behind."""
    rng = np.random.default_rng(11)
    driver = RailNetPCIeDriver(bridge=bridge)
    a = _int8_tensor(rng, out_f=3, in_f=16)
    b = _int8_tensor(rng, out_f=5, in_f=20, rails=12, routes=25)
    xs = rng.integers(-50, 51, (2, 16))
    np.testing.assert_array_equal(driver.dispatch_linear(xs, a), np.stack([_exact(a, r) for r in xs]))
    xb = rng.integers(-50, 51, 20)
    np.testing.assert_array_equal(driver.dispatch_linear(xb, b), _exact(b, xb))


def test_block_programming_is_exact_and_cheaper_than_per_entry(bridge):
    """Broadcast + REG_PROG_DATA_INC (the bridge advertises prog_block) and the
    old three-writes-per-entry-per-tile sequence must program the same thing."""
    rng = np.random.default_rng(12)
    ct = _int8_tensor(rng, out_f=6, in_f=40)
    x = rng.integers(-100, 101, ct.in_features)
    want = _exact(ct, x)
    counts = {}
    for label, caps in (("block", None), ("per_entry", {"prog_block": False})):
        driver = RailNetPCIeDriver(bridge=bridge, hw_caps=caps)
        before = bridge.csr_writes
        np.testing.assert_array_equal(driver.dispatch_linear(x, ct), want)
        counts[label] = bridge.csr_writes - before
    assert counts["block"] * 2 < counts["per_entry"], counts


def test_simulated_bridge_sets_the_done_timeout_unless_the_caller_does(bridge):
    """A simulated pass takes wall-clock seconds; the 1 s hardware default made
    long co-simulated passes time out (seen with 1,024-input passes)."""
    assert RailNetPCIeDriver(bridge=bridge).timeout == RtlSimBridge.default_timeout
    assert RailNetPCIeDriver(bridge=bridge, timeout=5.0).timeout == 5.0


def test_driver_refuses_bf16_rails_instead_of_truncating(bridge):
    rng = np.random.default_rng(3)
    ct = _int8_tensor(rng, out_f=2, in_f=8, dtype="bf16")
    with pytest.raises(ValueError, match="INT8"):
        RailNetPCIeDriver(bridge=bridge).dispatch_linear(np.ones(8), ct)


def test_driver_refuses_float_activations(bridge):
    rng = np.random.default_rng(4)
    ct = _int8_tensor(rng, out_f=2, in_f=8)
    with pytest.raises(ValueError, match="int16"):
        RailNetPCIeDriver(bridge=bridge).dispatch_linear(np.full(8, 0.5), ct)


def test_driver_splits_rows_to_fit_a_small_codebook():
    """Real rows use a different route for almost every weight: the codebook,
    not the route table, then bounds a pass, and the driver must split."""
    small = RtlSimBridge(num_tiles=2, rails=16, codebook_depth=4, route_depth=16)
    try:
        rng = np.random.default_rng(5)
        ct = _int8_tensor(rng, out_f=2, in_f=16, routes=40)
        x = rng.integers(-5, 6, 16)
        driver = RailNetPCIeDriver(bridge=small)
        np.testing.assert_array_equal(driver.dispatch_linear(x, ct), _exact(ct, x))
        # The route table alone allows 1 pass; 16 inputs with <= 4 distinct routes
        # per pass need at least 4 per output group.
        assert driver.last_dispatch["passes"] >= 4
    finally:
        small.close()


def test_int8_compiler_output_runs_exactly_on_rtl(bridge):
    """Compiler -> driver -> RTL: what compile_int8_tensor emits is programmable
    (every rail fits the signed 8-bit rail memory) and exact on the tile grid."""
    rng = np.random.default_rng(21)
    w = rng.normal(0, 0.02, (5, 24))
    w[0, 0] = -np.abs(w).max()  # quantizes to -128, the value that once needed rail 128
    int8_w, scale = quantize_to_int8(w)
    ct = int8_compiled_tensor(compile_int8_tensor(raw=int8_w, rails=32, max_terms=3,
                                                  name="w", scale=scale, shape=w.shape))
    x = rng.integers(-300, 301, 24)
    y = RailNetPCIeDriver(bridge=bridge).dispatch_linear(x, ct)
    np.testing.assert_array_equal(np.rint(y / scale), int8_w.astype(np.int64) @ x)


def test_route_with_the_same_rail_twice_is_exact_on_rtl(bridge):
    """Up to 3 terms of one route can land on one rail in the same cycle."""
    ct = CompiledTensor.from_parts(
        name="same_rail", dtype="int8", rail_count=4, max_terms=3,
        rails=np.array([3, 5, 7, 11]), route_keys=np.arange(3), route_len=np.array([2, 2, 3]),
        route_rail=np.array([1, 1, 2, 0, 3, 3, 3], dtype=np.uint8),
        route_neg=np.array([0, 0, 0, 1, 0, 0, 0], dtype=bool),
        route_ids=np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [0, 1, 2, 0]]),
        shape=(4, 4),
    )
    x = np.array([1, 2, 3, 4])
    np.testing.assert_array_equal(RailNetPCIeDriver(bridge=bridge).dispatch_linear(x, ct),
                                  [100, 40, 330, 157])


@pytest.mark.parametrize("seed", range(5))
def test_chunk_plan_respects_route_table_and_codebook(seed):
    rng = np.random.default_rng(seed)
    route_ids = rng.integers(0, int(rng.integers(2, 60)), (4, 97))
    caps = {"route_depth": int(rng.integers(3, 40)), "codebook_depth": int(rng.integers(1, 12))}
    rows = range(4)
    chunks = RailNetPCIeDriver._plan_chunks(route_ids, rows, 97, caps)
    assert chunks[0][0] == 0 and chunks[-1][1] == 97
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
    for k0, k1 in chunks:
        assert 0 < k1 - k0 <= caps["route_depth"]
        assert all(len(set(route_ids[j, k0:k1])) <= caps["codebook_depth"] for j in rows)
