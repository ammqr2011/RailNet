"""Bubbles for the two-lane exact tile: where its deferred route terms are added.

A tile built with two accumulator lanes for routes of up to three terms
(``RailNetBf16wTile(lanes=3, acc_lanes=2)``) adds a weight's first two terms at once
and puts the third in a FIFO of ``defer_depth`` entries; a later weight that leaves a
lane free takes it (lane 1 when the weight has at most one term, lane 0 too when it has
none). The sum is the same in any order, so the result is the three-lane tile's -- if
the FIFO never overflows and is empty when the pass ends. Whether it does depends only
on the route ids, which the driver knows before it runs a layer, so the driver makes
sure of it: it inserts **bubbles** -- an input whose activation is 0 and whose route id
names an empty codebook entry, so both lanes take FIFO entries -- before an input that
would find some row's FIFO full, and at the end of the pass until every row's FIFO is
empty. Every row of a layer shares the activation vector, so a bubble goes into all of
them.

Measured on Gemma3 1B (459,264 rows): the FIFO peaks at 38 entries in one row, 99.99 %
of rows stay at 12 or fewer; the most a row leaves at its end is 29 (``plan_bubbles``
puts ceil(29 / 2) = 15 bubbles at that layer's end).

``plan_bubbles`` follows the tile cycle for cycle (``hardware/rtl/bf16w_tile.py:
_deferred_feeds``); ``insert_bubbles`` applies a plan to activations and route ids.
"""

from __future__ import annotations

import numpy as np


def route_terms(codebook_terms: np.ndarray, route_ids: np.ndarray) -> np.ndarray:
    """Terms of every weight: ``codebook_terms[route id]``."""
    return np.asarray(codebook_terms, dtype=np.int8)[np.asarray(route_ids)]


def _step(count: np.ndarray, terms: np.ndarray) -> np.ndarray:
    """Every row's FIFO count after one input with ``terms`` terms (0-3)."""
    free = np.where(terms == 0, 2, np.where(terms == 1, 1, 0))
    after = np.maximum(count - free, 0)
    return after + (terms == 3)


def plan_bubbles(terms: np.ndarray, depth: int) -> np.ndarray:
    """Where a layer's bubbles go, for rows of route terms ``terms`` (rows x inputs):
    the sorted input indices a bubble is inserted before (an index ``inputs`` is at the
    end; an index can repeat). No row's FIFO then overflows and every row's is empty at
    the end."""
    terms = np.atleast_2d(np.asarray(terms, dtype=np.int8))
    if terms.size and (terms.min() < 0 or terms.max() > 3):
        raise ValueError("route terms must be 0-3")
    rows, inputs = terms.shape
    count = np.zeros(rows, dtype=np.int32)
    before = []
    for i in range(inputs):
        col = terms[:, i]
        # a third term finds a full FIFO only if nothing left it a lane this cycle
        if np.any((col == 3) & (count >= depth)):
            before.append(i)
            count = np.maximum(count - 2, 0)
        count = _step(count, col)
    tail = int(-(-int(count.max(initial=0)) // 2))
    return np.array(before + [inputs] * tail, dtype=np.int64)


def check_plan(terms: np.ndarray, depth: int, before: np.ndarray) -> dict:
    """Run every row through the FIFO with the bubbles: its peak, overflows, what is left."""
    terms = np.atleast_2d(np.asarray(terms, dtype=np.int8))
    rows, inputs = terms.shape
    count = np.zeros(rows, dtype=np.int32)
    peak = np.zeros(rows, dtype=np.int32)
    overflows = 0
    bubbles = list(np.sort(np.asarray(before, dtype=np.int64)))
    k = 0
    for i in range(inputs + 1):
        while k < len(bubbles) and bubbles[k] == i:
            count = np.maximum(count - 2, 0)
            k += 1
        if i == inputs:
            break
        col = terms[:, i]
        full = (col == 3) & (count >= depth)
        overflows += int(full.sum())
        count = np.where(full, count, _step(count, col))  # an overflowing term is dropped
        peak = np.maximum(peak, count)
    return {
        "peak": int(peak.max(initial=0)),
        "overflows": overflows,
        "left": int(count.max(initial=0)),
    }


def insert_bubbles(
    x: np.ndarray, route_ids: np.ndarray, before: np.ndarray, bubble_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Activations (..., inputs) and route ids (rows, inputs) with the plan's bubbles:
    activation 0 and route id ``bubble_id`` (an empty codebook entry) at each."""
    before = np.sort(np.asarray(before, dtype=np.int64))
    x = np.asarray(x)
    ids = np.atleast_2d(np.asarray(route_ids))
    x_out = np.insert(x, before, 0, axis=-1)
    ids_out = np.insert(ids, before, bubble_id, axis=-1)
    return x_out, ids_out
