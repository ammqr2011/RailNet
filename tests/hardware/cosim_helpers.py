"""Shared helpers for the driver <-> RTL co-simulation tests."""

from __future__ import annotations

import numpy as np

from railnet.kernel import CompiledTensor


def int8_tensor(rng, out_f, in_f, rails=8, routes=40, max_terms=3, dtype="int8"):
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


def exact_product(ct, x):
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
