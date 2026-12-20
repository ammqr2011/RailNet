"""The driver refuses a layer whose rail sums need wider accumulators than the card has."""

import numpy as np
import pytest

from railnet.compiler.acc_width import acc_bits_from_terms, stage_a_acc_bits
from railnet.runtime.pcie import RailNetPCIeDriver


class _Compiled:
    """The fields of a CompiledTensor the check reads."""

    def __init__(self, ids, term_rail, term_active, rails):
        self.route_ids = ids
        self.term_rail = term_rail
        self.term_active = term_active
        self.rail_count = rails
        self.out_features, self.in_features = ids.shape
        self.tensor_name = "model.layers.0.mlp.down_proj.weight"


def _driver():
    return object.__new__(RailNetPCIeDriver)  # the check needs no bridge


def _layer(per_rail: int):
    # route 0: rail 0 alone; every weight of row 0 uses it, so lane 0 of rail 0 sums per_rail
    term_rail = np.array([[0, -1, -1], [1, 2, -1]])
    term_active = term_rail >= 0
    ids = np.zeros((2, per_rail), dtype=np.int64)
    ids[1] = 1
    return _Compiled(ids, term_rail, term_active, rails=4)


def test_term_arrays_and_route_dicts_agree():
    rng = np.random.default_rng(5)
    routes = {
        k: [(int(r), 1) for r in rng.choice(16, size=rng.integers(1, 4), replace=False)]
        for k in range(40)
    }
    ids = rng.integers(0, 40, size=(8, 300))
    term_rail = np.full((40, 3), -1)
    for k, v in routes.items():
        for t, (r, _s) in enumerate(v):
            term_rail[k, t] = r
    a = stage_a_acc_bits(ids, routes, ids.shape, rails=16)
    b = acc_bits_from_terms(ids, term_rail, term_rail >= 0, ids.shape, rails=16)
    assert a == b


def test_merged_lanes_count_a_rails_terms_over_every_lane():
    term_rail = np.array([[3, 3, -1]])  # one route, both terms on rail 3
    ids = np.zeros((1, 10), dtype=np.int64)
    assert (
        acc_bits_from_terms(ids, term_rail, term_rail >= 0, ids.shape, rails=4)["max_terms"] == 10
    )
    assert (
        acc_bits_from_terms(ids, term_rail, term_rail >= 0, ids.shape, rails=4, merge_lanes=True)[
            "max_terms"
        ]
        == 20
    )


def test_a_layer_that_fits_loads_and_one_that_does_not_is_refused():
    caps = {"datapath": "bf16w", "lanes": 3, "acc_w": 40}
    _driver()._check_acc_width(_layer(256), caps)  # 32 + 8 = 40 bits: fits
    with pytest.raises(ValueError, match="41-bit Stage A accumulators; this card's tiles have 40"):
        _driver()._check_acc_width(_layer(257), caps)  # 257 terms on one rail: 41 bits


def test_a_card_that_does_not_report_its_width_is_taken_as_48_bits():
    caps = {"datapath": "bf16w", "lanes": 3}
    _driver()._check_acc_width(_layer(1 << 16), caps)  # 48 bits: fits
    with pytest.raises(ValueError, match="49-bit"):
        _driver()._check_acc_width(_layer((1 << 16) + 1), caps)
