"""Greedy decoding that verifies drafted tokens in batches, token for token as ``generate``.

One sequence's decode offers a batched card (``ResidentWeightTop(batch=B)``) one token per
pass. Here each step guesses the next few tokens from the text so far -- the continuation of
the latest earlier occurrence of its last n tokens ("prompt lookup": no draft model) -- and
runs the last real token and the guesses through the model together, as one chunk: a card
pass for all of them. Row i's logits give the token after chunk token i; the guesses are
kept while they equal those tokens, and the first that does not is replaced by the model's
own. A step therefore adds between one and draft + 1 tokens, and the keys and values of
rejected guesses are dropped from the cache.

The output is ``generate``'s exactly. The chunk's attention gives each row the bits a
one-token step gives it -- the host's softmax adds nothing for the keys a row does not see
(hostmath.softmax; before, the chunk ran one query row at a time, ``TransformerContext.
row_exact``) -- and on the card, the emulator and the CPU exact path each row of a linear is
computed on its own, so every row's logits carry the bits a one-token step gives. (The ``dense`` reference backend
is a BLAS matrix product, whose rounding may depend on the row count: not supported.)
"""

from __future__ import annotations

import contextlib

import numpy as np


def propose(context: list, draft: int, ngram: int = 3) -> list:
    """Up to ``draft`` tokens: what followed the latest earlier occurrence of the context's
    last n tokens, for the longest n <= ``ngram`` that occurred before; [] if none did."""
    if draft <= 0:
        return []
    for n in range(min(ngram, len(context) - 1), 0, -1):
        tail = context[-n:]
        for start in range(len(context) - n - 1, -1, -1):
            if context[start : start + n] == tail:
                follow = context[start + n : start + n + draft]
                if follow:
                    return list(follow)
    return []


def _next_token(model, h) -> int:
    """argmax(logits(h)) -- exactly, from the int8 LM head where the model has it."""
    nt = getattr(model, "next_token", None)
    return int(nt(h)) if nt is not None else int(np.argmax(model.logits(h)))


def _row_tokens(model, h) -> np.ndarray:
    """The token after every row of ``h``."""
    rows = getattr(model, "argmax_rows", None)
    if rows is not None:
        return np.asarray(rows(h))
    if hasattr(model, "logits_rows"):
        return np.argmax(model.logits_rows(h), axis=1)
    return np.array([int(np.argmax(model.logits(h[i : i + 1]))) for i in range(len(h))])


def generate_speculative(
    model,
    prompt,
    max_new_tokens: int = 32,
    tokenizer=None,
    backend: str = "rail",
    draft: int = 3,
    ngram: int = 3,
) -> dict:
    """Greedy decode of ``prompt`` with drafted tokens verified in chunks of up to draft + 1.

    Returns ``generate``'s dict plus ``steps`` (forward passes after the prefill: one per
    chunk), ``drafted`` and ``accepted`` (guessed tokens, and those kept).
    """
    from railnet.runtime.generation import _encode, prefill_head
    from railnet.transformer import truncate_cache

    if backend == "dense":
        raise ValueError("the dense backend's matrix product may round by row count")
    if backend == "rail" and hasattr(model, "build_plans_ahead"):
        model.build_plans_ahead()  # as generate(): v3 plans in the background, same bits
    ids, tok = _encode(model, prompt, tokenizer)
    eos_ids = {int(x) for x in (model.config.get("eos_token_id") or [])}

    caches: list = [None] * model.n_layers
    start = prefill_head(model, ids, caches, backend)  # a long prompt in pieces: same bits
    h, _ = model.run_layers(model.embed(ids[start:]), caches, start, backend=backend)
    out = [_next_token(model, h)]
    pos = len(ids)  # positions in the cache
    steps = drafted = accepted = 0
    while len(out) < max_new_tokens and out[-1] not in eos_ids:
        room = max_new_tokens - len(out)  # a chunk may end with at most this many new tokens
        guess = propose(ids + out, min(draft, room - 1), ngram)
        chunk = [out[-1]] + guess
        h, _ = model.run_layers(model.embed(chunk), caches, pos, backend=backend)
        steps += 1
        drafted += len(guess)
        kept = 0  # chunk rows whose token was the right one: row 0 always
        # every row's token in one LM head pass (its table read once); row i's equals
        # argmax(logits(h[i : i + 1]))
        row_tokens = _row_tokens(model, h)
        for i in range(len(chunk)):
            t = int(row_tokens[i])
            out.append(t)
            kept = i + 1
            if t in eos_ids or len(out) >= max_new_tokens:
                break
            if i < len(guess) and t == guess[i]:
                accepted += 1
                continue
            break
        pos += kept
        caches = [truncate_cache(c, pos) for c in caches]

    result = {
        "prompt": prompt,
        "prompt_tokens": ids,
        "tokens": out,
        "steps": steps,
        "drafted": drafted,
        "accepted": accepted,
    }
    if tok is not None:
        with contextlib.suppress(Exception):
            result["text"] = tok.decode(out)
    return result


__all__ = ["generate_speculative", "propose"]
