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
from railnet.kernel import CompiledTensor
from railnet.runtime.pcie import REG_CYCLE_COUNT, RailNetPCIeDriver


def _int8_tensor(rng, out_f, in_f, rails=8, routes=40, max_terms=3, dtype="int8"):
    lens = rng.integers(1, max_terms + 1, routes)
    route_rail = np.concatenate([rng.choice(rails, n, replace=False) for n in lens])
    rail_vals = rng.integers(-20, 21, rails)
    rail_vals[rail_vals == 0] = 7
    return CompiledTensor.from_parts(
        name="cosim_int8",
        dtype=dtype,
        rail_count=rails,
        max_terms=max_terms,
        rails=rail_vals if dtype == "int8" else np.full(rails, 0x3E80, dtype=np.uint16),
        route_keys=np.arange(routes),
        route_len=lens,
        route_rail=route_rail.astype(np.uint8),
        route_neg=rng.random(int(lens.sum())) < 0.5,
        route_ids=rng.integers(0, routes, (out_f, in_f)),
        shape=(out_f, in_f),
    )


def _exact(ct, x):
    """y_j = sum_i sum_t sign * x_i * rail, in Python integers."""
    rails = [int(v) for v in ct.rails_int32]
    y = []
    for j in range(ct.out_features):
        acc = 0
        for i, g in enumerate(np.asarray(ct.route_ids)[j]):
            for t in np.flatnonzero(ct.term_active[g]):
                acc += int(ct.term_sign[g, t]) * int(x[i]) * rails[int(ct.term_rail[g, t])]
        y.append(acc)
    return np.array(y, dtype=np.float64)


@pytest.fixture(scope="module")
def bridge():
    b = RtlSimBridge(num_tiles=4, rails=16, codebook_depth=32, route_depth=16)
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


def test_driver_refuses_a_chunk_that_overflows_the_codebook():
    small = RtlSimBridge(num_tiles=2, rails=16, codebook_depth=4, route_depth=16)
    try:
        rng = np.random.default_rng(5)
        ct = _int8_tensor(rng, out_f=2, in_f=16, routes=40)
        with pytest.raises(ValueError, match="codebook holds 4"):
            RailNetPCIeDriver(bridge=small).dispatch_linear(rng.integers(-5, 6, 16), ct)
    finally:
        small.close()
