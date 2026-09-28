"""Attention compiler — delegates per-projection compile."""

from .compiler import DEFAULT_MAX_TERMS, DEFAULT_RAILS
from .linear import compile_linear


def compile_attention_projections(
    proj_dict: dict, dtype="bf16", rails=DEFAULT_RAILS, max_terms=DEFAULT_MAX_TERMS
):
    return {
        k: compile_linear(v, name=k, dtype=dtype, rails=rails, max_terms=max_terms)
        for k, v in proj_dict.items()
    }
