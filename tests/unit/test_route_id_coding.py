"""research/route_id_coding.py's codes: a Huffman code and one no longer than a limit
(package-merge) are prefix codes (Kraft's sum exactly 1), the limited one within its
limit and never shorter on average than the unlimited one, which is optimal; the
conditional entropies are the textbook ones."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _mod():
    name = "route_id_coding"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "research" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_codes_are_complete_prefix_codes(seed):
    rc = _mod()
    rng = np.random.default_rng(seed)
    counts = rng.geometric(0.02, 400)  # skewed, like route ids
    free = rc.huffman_lengths(counts)
    capped = rc.limited_lengths(counts, 12)
    for lengths in (free, capped):
        assert (2.0 ** -lengths.astype(float)).sum() == pytest.approx(1.0)
    assert capped.max() <= 12
    avg = lambda ln: float((counts * ln).sum() / counts.sum())  # noqa: E731
    p = counts / counts.sum()
    entropy = float(-(p * np.log2(p)).sum())
    assert entropy <= avg(free) <= avg(capped) <= avg(free) + 0.1
    assert avg(free) < entropy + 1


def test_a_limit_that_binds_is_optimal_on_a_small_case():
    rc = _mod()
    counts = np.array([50, 20, 10, 5, 5, 4, 3, 2])
    capped = rc.limited_lengths(counts, 4)
    assert capped.max() == 4 and (2.0 ** -capped.astype(float)).sum() == 1.0
    # brute force over every complete code of lengths <= 4: none shorter on average
    best = min(
        (counts * (np.array(ln) + 1)).sum()
        for ln in np.ndindex(*(4,) * len(counts))
        if (2.0 ** -(np.array(ln) + 1.0)).sum() <= 1.0
    )
    assert (counts * capped).sum() == best


def test_the_conditional_entropy_of_a_copy_is_zero_and_of_noise_its_own():
    rc = _mod()
    rng = np.random.default_rng(3)
    x = rng.integers(0, 16, 100_000)
    assert rc.conditional_entropy(x, x) == pytest.approx(0.0, abs=1e-9)
    y = rng.integers(0, 16, 100_000)
    assert rc.conditional_entropy(x, y) == pytest.approx(4.0, abs=0.01)
