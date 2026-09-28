"""Linear compiler — tensor-level entrypoint."""

from __future__ import annotations

import numpy as np

from .compiler import DEFAULT_MAX_TERMS, DEFAULT_RAILS, RailNetCompiler

_default = RailNetCompiler()


def compile_linear(
    raw: np.ndarray,
    name: str = "",
    dtype: str = "bf16",
    rails: int = DEFAULT_RAILS,
    max_terms: int = DEFAULT_MAX_TERMS,
):
    return _default.compile_tensor(raw, dtype=dtype, rails=rails, max_terms=max_terms)
