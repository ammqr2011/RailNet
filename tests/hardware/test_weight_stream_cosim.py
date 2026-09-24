"""Weight streaming: route ids travel with the activations, not over CSR.

RailNetTop(weight_stream=True) has no per-tile route table; each s_axis beat is
{activation, route id for tile 0, ..., tile N-1}. RailNetPCIeDriver programs
rails and codebook once per dispatch and streams the rest, so the per-weight
AXI-Lite traffic measured in results/hw_codebook_pressure.json (~6 writes per
weight) disappears and the row length is no longer bounded by a route table.
Everything runs on the RTL through hardware.rtl.cosim.RtlSimBridge.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.rtl.cosim import RtlSimBridge
from railnet.compiler.int8 import compile_int8_tensor, int8_compiled_tensor, quantize_to_int8
from railnet.runtime.pcie import RailNetPCIeDriver
from tests.hardware.cosim_helpers import exact_product as _exact
from tests.hardware.cosim_helpers import int8_tensor as _int8_tensor


@pytest.fixture(scope="module")
def stream_bridge():
    b = RtlSimBridge(num_tiles=4, rails=32, codebook_depth=64, route_depth=16, weight_stream=True)
    yield b
    b.close()


def test_weight_stream_is_exact_in_one_pass_per_output_group(stream_bridge):
    rng = np.random.default_rng(7)
    ct = _int8_tensor(rng, out_f=6, in_f=40)  # 40 routes fit the 64-entry codebook
    x = rng.integers(-100, 101, ct.in_features)
    driver = RailNetPCIeDriver(bridge=stream_bridge)
    np.testing.assert_array_equal(driver.dispatch_linear(x, ct), _exact(ct, x))
    # The route table (16 entries) no longer splits the 40 inputs.
    assert driver.last_dispatch == {"passes": 2, "output_groups": 2, "codebook": "global"}


def test_weight_stream_rows_longer_than_any_route_table(stream_bridge):
    rng = np.random.default_rng(8)
    ct = _int8_tensor(rng, out_f=3, in_f=300, routes=50)
    x = rng.integers(-60, 61, ct.in_features)
    driver = RailNetPCIeDriver(bridge=stream_bridge)
    before = stream_bridge.csr_writes
    np.testing.assert_array_equal(driver.dispatch_linear(x, ct), _exact(ct, x))
    writes_per_weight = (stream_bridge.csr_writes - before) / ct.out_features / ct.in_features
    # rails + codebook + 4 control writes, amortized: far below the ~6 writes
    # per weight a route-table pass costs.
    assert writes_per_weight < 1.0, writes_per_weight


def test_weight_stream_falls_back_to_per_chunk_codebooks():
    small = RtlSimBridge(num_tiles=2, rails=16, codebook_depth=8, route_depth=16,
                         weight_stream=True)
    try:
        rng = np.random.default_rng(9)
        ct = _int8_tensor(rng, out_f=3, in_f=24, routes=40)  # 40 routes > 8 entries
        x = rng.integers(-20, 21, ct.in_features)
        driver = RailNetPCIeDriver(bridge=small)
        np.testing.assert_array_equal(driver.dispatch_linear(x, ct), _exact(ct, x))
        assert driver.last_dispatch["codebook"] == "per-chunk"
        assert driver.last_dispatch["passes"] > driver.last_dispatch["output_groups"]
    finally:
        small.close()


def test_weight_stream_runs_int8_compiler_output(stream_bridge):
    rng = np.random.default_rng(10)
    w = rng.normal(0, 0.02, (5, 64))
    int8_w, scale = quantize_to_int8(w)
    ct = int8_compiled_tensor(compile_int8_tensor(raw=int8_w, rails=32, max_terms=3,
                                                  name="w", scale=scale, shape=w.shape))
    x = rng.integers(-500, 501, 64)
    y = RailNetPCIeDriver(bridge=stream_bridge).dispatch_linear(x, ct)
    np.testing.assert_array_equal(np.rint(y / scale), int8_w.astype(np.int64) @ x)


def test_route_table_top_is_unchanged_by_default():
    from hardware.rtl.top import RailNetTop

    assert RailNetTop(num_tiles=4).stream_w == 32
    assert RailNetTop(num_tiles=4, weight_stream=True).stream_w == 80
