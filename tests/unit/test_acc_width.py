"""The Stage A accumulator width a tensor needs, from its routes alone."""

import json

import numpy as np

from railnet.compiler.acc_width import stage_a_acc_bits
from railnet.compiler.model import compile_model
from tests.unit.test_rails_policy import source  # noqa: F401  (the fixture)


def test_counts_the_busiest_lane_rail_of_a_row():
    # route 0: rail 3 then rail 1; route 1: rail 3 alone; route 2: rail 1 then rail 3
    routes = {0: [(3, 1), (1, -1)], 1: [(3, 1)], 2: [(1, 1), (3, 1)]}
    ids = np.array([[0, 1, 1, 2], [2, 2, 0, 1]])
    # row 0, lane 0: rail 3 three times (0, 1, 1) -> n = 3 -> 32 + 2
    got = stage_a_acc_bits(ids, routes, ids.shape, rails=4)
    assert got == {"max_terms": 3, "acc_bits": 34}


def test_a_brute_force_sum_fits_the_width():
    rng = np.random.default_rng(3)
    routes = {
        k: [(int(r), 1) for r in rng.choice(8, size=rng.integers(1, 4), replace=False)]
        for k in range(20)
    }
    ids = rng.integers(0, 20, size=(6, 200))
    width = stage_a_acc_bits(ids, routes, ids.shape, rails=8)["acc_bits"]
    x = rng.integers(-(2**31), 2**31, size=200)
    worst = 0
    for row in ids:
        acc = np.zeros((3, 8), dtype=object)
        for j, k in enumerate(row):
            for t, (r, _s) in enumerate(routes[int(k)]):
                acc[t, r] += int(x[j])
        worst = max(worst, max(abs(int(v)) for v in acc.ravel()))
    assert worst < 2 ** (width - 1)  # a signed width-bit accumulator holds every sum


def test_the_compiler_records_it(source, tmp_path):  # noqa: F811
    out = tmp_path / "c"
    m = compile_model(str(source), out_dir=str(out), rails=256, verbose=False)
    entries = [e for e in m["tensors"].values() if e.get("status") == "PASS"]
    assert all("acc_bits" in e and 32 < e["acc_bits"] <= 48 for e in entries)
    assert m["acc_bits_max"] == max(e["acc_bits"] for e in entries)
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["acc_bits_max"] == m["acc_bits_max"]
