"""railnet/runtime/defer_plan.py: bubbles that keep the two-lane tile's FIFO from
overflowing and empty at the end of every pass."""

from __future__ import annotations

import numpy as np
import pytest

from railnet.runtime.defer_plan import check_plan, insert_bubbles, plan_bubbles, route_terms


@pytest.mark.parametrize("depth", [2, 4, 32])
def test_planned_bubbles_leave_no_overflow_and_an_empty_fifo(depth):
    rng = np.random.default_rng(depth)
    # Gemma3 1B's mix (13 % one term, 86 % two, 1.1 % three), and a three-heavy one
    for p in ([0.0, 0.13, 0.859, 0.011], [0.02, 0.3, 0.3, 0.38]):
        terms = rng.choice(4, size=(64, 1152), p=p).astype(np.int8)
        before = plan_bubbles(terms, depth)
        run = check_plan(terms, depth, before)
        assert run["overflows"] == 0 and run["left"] == 0 and run["peak"] <= depth
        assert np.all(np.diff(before) >= 0) and before.max(initial=0) <= terms.shape[1]


def test_without_three_term_weights_no_bubbles():
    terms = np.random.default_rng(0).choice([1, 2], size=(16, 300)).astype(np.int8)
    assert plan_bubbles(terms, 4).size == 0


def test_a_run_of_three_term_weights_gets_a_bubble_each_time_the_fifo_fills():
    terms = np.full((1, 10), 3, dtype=np.int8)  # never a free lane: the FIFO only fills
    before = plan_bubbles(terms, 4)
    # full after 4; each bubble takes 2, so one before inputs 4, 6, 8; 4 left -> 2 at the end
    assert before.tolist() == [4, 6, 8, 10, 10]
    assert check_plan(terms, 4, before) == {"peak": 4, "overflows": 0, "left": 0}
    assert check_plan(terms, 4, np.array([], dtype=np.int64))["overflows"] == 6


def test_bubbles_are_zero_activations_and_the_empty_route():
    x = np.arange(1, 6)
    ids = np.array([[7, 7, 7, 7, 7], [8, 8, 8, 8, 8]])
    x_b, ids_b = insert_bubbles(x, ids, np.array([2, 5, 5]), bubble_id=99)
    assert x_b.tolist() == [1, 2, 0, 3, 4, 5, 0, 0]
    assert ids_b.tolist() == [[7, 7, 99, 7, 7, 7, 99, 99], [8, 8, 99, 8, 8, 8, 99, 99]]


def test_route_terms_index_the_codebook():
    assert route_terms(np.array([1, 3, 0]), np.array([[1, 2, 0]])).tolist() == [[3, 0, 1]]
