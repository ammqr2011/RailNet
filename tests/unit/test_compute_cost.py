"""Compute-cost model: multiplies drop, adds and total ops rise."""

from railnet.analysis import linear_compute


def test_multiply_reduction_is_one_minus_rails_over_in():
    c = linear_compute(out_f=1024, in_f=1152, rail_count=96, avg_terms=2.3)
    assert abs(c["mul_reduction"] - (1 - 96 / 1152)) < 1e-9
    assert c["mul_reduction"] > 0.9


def test_rail_does_more_adds_and_more_total_ops():
    c = linear_compute(out_f=1024, in_f=1152, rail_count=96, avg_terms=2.3)
    assert c["add_ratio"] > 2.0
    assert c["total_op_ratio"] > 1.0  # not a total-arithmetic win
    # Default route_bits_per_weight=16.0 (legacy/no measured width given):
    # route-id map == dense weight bytes.
    assert c["weight_bytes_ratio"] == 1.0


def test_weight_bytes_ratio_reflects_compact_route_bit_width():
    """The whole point of compact route indexing (railnet/artifacts/
    route_packing.py): a tensor that only needs e.g. 13 bits/weight instead
    of 16 should report that as real storage savings here too."""
    c = linear_compute(
        out_f=1024, in_f=1152, rail_count=96, avg_terms=2.3, route_bits_per_weight=13
    )
    assert c["weight_bytes_ratio"] == 13 / 16


def test_tokens_scale_linearly():
    a = linear_compute(64, 48, 16, 2.0, tokens=1)
    b = linear_compute(64, 48, 16, 2.0, tokens=10)
    assert b["rail_ops"] == 10 * a["rail_ops"]
    assert b["dense_ops"] == 10 * a["dense_ops"]
