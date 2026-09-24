"""Deterministic greedy generation (temperature 0) for a RailNetModel."""

from __future__ import annotations

import contextlib

import numpy as np


def _encode(model, prompt, tokenizer):
    if isinstance(prompt, str):
        tok = tokenizer or model.get_tokenizer()
        return list(tok.encode(prompt).ids), tok
    return [int(t) for t in prompt], tokenizer


def _warmup_kernel(model) -> None:
    """Fire a tiny dummy rail_linear call so the C++ OpenMP thread pool is
    initialised before the first timed token.  Without this the very first
    linear (q_proj on layer 0) pays a ~1 s one-time OS thread-spawn cost that
    is incorrectly attributed to TTFT.

    The warm-up also triggers lazy layer loading for all 26 layers so that the
    first real forward pass does not pay the per-layer unpack cost (~2-4 s/layer
    with lazy=True).  Calling preload() first ensures the linears are in memory
    before the dummy kernel call, which only needs a single weight row.
    """
    from railnet.runtime.linear import is_cpp_available, cpp_rail_linear

    # Eagerly load every layer into the lazy cache.
    model.preload()

    # Fire a dummy C++ kernel call (1 input, 1 output, 1 rail) to wake the
    # OpenMP thread pool before the first real token is processed.
    if is_cpp_available():
        from railnet.kernel import CompiledTensor
        import numpy as _np

        # Grab the first compiled tensor that exists and call the kernel with a
        # single-element slice so the cost is negligible (<1 ms).
        for layer in model._linears:
            for _name, c in layer.items():
                try:
                    x_tiny = _np.zeros(c.in_features, dtype=_np.float32)
                    cpp_rail_linear(x_tiny, c, precision="fp32")
                except Exception:
                    pass
                return  # one call is enough


def _step_logits(model, h, caches, pos_offset, backend):
    h, _ = model.run_layers(h, caches, pos_offset, backend=backend)
    return model.logits(h)


def generate(
    model, prompt, max_new_tokens: int = 32, tokenizer=None, backend: str = "rail"
) -> dict:
    """Greedy decode.  ``prompt`` may be text or a list of token ids.

    Returns ``{prompt, prompt_tokens, tokens, text?}`` (``text`` only when a
    tokenizer is available).

    On the first call with a lazy-loaded model this function transparently
    pre-loads all layers and warms up the C++ thread pool so that TTFT reflects
    only transformer computation, not OS-level thread-spawn or mmap unpack time.
    """
    # Pre-load all layers and warm up the C++ OpenMP thread pool so the first
    # timed forward pass is not dominated by one-time initialisation costs.
    _warmup_kernel(model)

    ids, tok = _encode(model, prompt, tokenizer)
    eos_ids = {int(x) for x in (model.config.get("eos_token_id") or [])}

    caches: list = [None] * model.n_layers
    logits = _step_logits(model, model.embed(ids), caches, 0, backend)
    next_tok = int(np.argmax(logits))

    out_tokens = [next_tok]
    pos = len(ids)
    while len(out_tokens) < max_new_tokens and next_tok not in eos_ids:
        logits = _step_logits(model, model.embed([next_tok]), caches, pos, backend)
        next_tok = int(np.argmax(logits))
        out_tokens.append(next_tok)
        pos += 1

    result = {"prompt": prompt, "prompt_tokens": ids, "tokens": out_tokens}
    if tok is not None:
        with contextlib.suppress(Exception):
            result["text"] = tok.decode(out_tokens)
    return result
