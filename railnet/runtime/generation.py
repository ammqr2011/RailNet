"""Generation for a RailNetModel: greedy (temperature 0), or sampled with a seed --
the same tokens on every machine either way (railnet/runtime/sampling.py)."""

from __future__ import annotations

import contextlib

import numpy as np


def eos_token_ids(config) -> frozenset:
    """The end-of-sequence ids a model's config names: ``eos_token_id`` is one id in some
    checkpoints (Qwen2.5's config.json), a list in others (Gemma3's), or absent."""
    eos = config.get("eos_token_id")
    if eos is None:
        return frozenset()
    if isinstance(eos, (int, np.integer)):
        return frozenset({int(eos)})
    return frozenset(int(x) for x in eos)


def _encode(model, prompt, tokenizer):
    if isinstance(prompt, str):
        tok = tokenizer or model.get_tokenizer()
        return list(tok.encode(prompt).ids), tok
    return [int(t) for t in prompt], tokenizer


def _warmup_kernel(model, backend: str) -> None:
    """Load every lazily-loaded layer and wake the linear kernel's thread pool.

    Not a speedup: the first forward pass would pay both one-time costs anyway
    (unpacking the bit-packed route ids, spawning the native kernel's threads).
    Paying them here keeps them out of the prefill step, so per-step timings
    measure the forward pass. Skipped for the dense reference path, which never
    touches the compiled layers.
    """
    if backend != "rail":
        return
    model.preload()
    from railnet.runtime.linear import rail_linear_dispatch

    for layer in model._linears:
        for c in layer.values():
            # Same backend and precision as the forward pass, so the kernel
            # that is warmed is the kernel that runs.
            rail_linear_dispatch(
                np.zeros(c.in_features), c, backend=model.backend, precision=model.precision
            )
            return


# A prompt longer than this runs in pieces of it: the attention's scores for a piece are
# (heads, piece, keys) -- a whole 32k-token prompt's would be 32 GB -- and a sliding window
# layer's cache drops what the next piece cannot see. The same bits as whole: the host's
# softmax adds nothing for the keys a row does not see (hostmath.softmax).
PREFILL_CHUNK = 512


def prefill_head(model, ids, caches, backend, chunk: int | None = None) -> int:
    """Run all of ``ids`` but its last piece (at most ``chunk`` tokens, PREFILL_CHUNK by
    default) into ``caches``; return where the last piece starts."""
    chunk = PREFILL_CHUNK if chunk is None else chunk
    pos = 0
    while len(ids) - pos > chunk:
        model.run_layers(model.embed(ids[pos : pos + chunk]), caches, pos, backend=backend)
        pos += chunk
    return pos


def _step_logits(model, h, caches, pos_offset, backend):
    h, _ = model.run_layers(h, caches, pos_offset, backend=backend)
    return model.logits(h)


def _step_token(model, h, caches, pos_offset, backend, sampler=None) -> int:
    """The token after a step: greedy, argmax(logits(h)), exactly -- from the LM head's int8
    copy and its error bound where the model has it (RailNetModel.next_token) -- or the
    sampler's."""
    h, _ = model.run_layers(h, caches, pos_offset, backend=backend)
    if sampler is not None:
        return sampler.next_token(model, h)
    nt = getattr(model, "next_token", None)
    return int(nt(h)) if nt is not None else int(np.argmax(model.logits(h)))


def generate(
    model,
    prompt,
    max_new_tokens: int = 32,
    tokenizer=None,
    backend: str = "rail",
    plans_ahead: bool = True,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed=None,
) -> dict:
    """Decode: greedy with ``temperature`` 0 (the default), else sampled with
    ``temperature``, ``top_k``, ``top_p`` from a generator seeded with ``seed``
    (railnet/runtime/sampling.py: the same tokens on every machine for a seed).
    ``prompt`` may be text or a list of token ids.

    Returns ``{prompt, prompt_tokens, tokens, text?}`` (``text`` only when a
    tokenizer is available), and ``sampling`` when sampled.

    With the rail backend, every lazily-loaded layer is loaded (and the kernel
    warmed) before the prefill step; see ``_warmup_kernel``. ``plans_ahead`` builds the
    exact kernel's v3 plans in a background thread meanwhile
    (``RailNetModel.build_plans_ahead``): the first tokens run the v2 kernel where a plan
    is not ready yet -- the same bits -- instead of waiting for every plan.
    """
    from railnet.runtime.sampling import make_sampler

    sampler = make_sampler(temperature, top_k, top_p, seed)
    if backend == "rail" and plans_ahead:
        # the v3 plans build in the background; until each is ready, v2 (same bits)
        model.build_plans_ahead()
    if tokenizer is None and isinstance(prompt, str) and hasattr(model, "prefetch_tokenizer"):
        model.prefetch_tokenizer()  # loads while the layers load
    _warmup_kernel(model, backend)

    ids, tok = _encode(model, prompt, tokenizer)
    eos_ids = eos_token_ids(model.config)

    caches: list = [None] * model.n_layers
    start = prefill_head(model, ids, caches, backend)
    next_tok = _step_token(model, model.embed(ids[start:]), caches, start, backend, sampler)

    out_tokens = [next_tok]
    pos = len(ids)
    while len(out_tokens) < max_new_tokens and next_tok not in eos_ids:
        next_tok = _step_token(model, model.embed([next_tok]), caches, pos, backend, sampler)
        out_tokens.append(next_tok)
        pos += 1

    result = {"prompt": prompt, "prompt_tokens": ids, "tokens": out_tokens}
    if sampler is not None:
        result["sampling"] = {"temperature": temperature, "top_k": top_k, "top_p": top_p}
        result["sampling"]["seed"] = seed
    if tok is not None:
        with contextlib.suppress(Exception):
            result["text"] = tok.decode(out_tokens)
    return result
