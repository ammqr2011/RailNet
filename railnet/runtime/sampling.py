"""Sampled decoding that gives the same tokens on every machine for a seed.

The logits are exact and machine-independent (the linears, the LM head's order,
railnet/hostmath.py), so a sampling procedure defined step by step on them, drawing from
numpy's PCG64 generator (the same stream on every platform), picks the same tokens
everywhere. The procedure, for a step's logits:

1. candidates: every token, or with ``top_k`` the k largest logits (token id ascending on
   a tie) -- from the LM head's int8 copy and its error bound, the candidates computed
   exactly (RailNetModel.topk_rows);
2. z = logit / temperature; e = exp(z - max z) (hostmath.exp), in candidate order (logit
   descending, id ascending);
3. with ``top_p`` < 1: the shortest prefix whose running sum of e (left to right, as
   np.cumsum) reaches top_p times the whole sum;
4. u = the generator's next ``random()``; the token is the first candidate of the prefix
   whose running sum exceeds u times the prefix's sum.

``temperature`` 0 is greedy decoding (no draw); ``top_k`` 1 is too, with a draw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from railnet import hostmath


@dataclass
class Sampler:
    temperature: float = 1.0
    top_k: int = 0  # 0: every token
    top_p: float = 1.0
    seed: Optional[int] = None
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        if not self.temperature > 0:
            raise ValueError("a Sampler needs temperature > 0 (temperature 0 is greedy)")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        self.rng = np.random.default_rng(self.seed)

    def choose(self, ids: np.ndarray, logits: np.ndarray) -> int:
        """The token from candidates ``ids`` with ``logits``, sorted by logit descending and
        id ascending (steps 2-4 of the module's procedure)."""
        ids = np.asarray(ids, dtype=np.int64)
        z = np.asarray(logits, dtype=np.float64) / self.temperature
        if not np.isfinite(z).all():
            raise ValueError("the logits are not finite")
        e = hostmath.exp(z - z[0])  # z[0] is the largest
        run = np.cumsum(e)
        n = run.size
        if self.top_p < 1.0:
            n = int(np.searchsorted(run, self.top_p * run[-1], side="left")) + 1
            n = min(n, run.size)
        u = self.rng.random()
        pick = int(np.searchsorted(run[:n], u * run[n - 1], side="right"))
        return int(ids[min(pick, n - 1)])

    def next_token(self, model, h) -> int:
        """The token after ``h``'s last row (step 1, then ``choose``)."""
        from railnet.embedding import topk_exact

        topk_rows = getattr(model, "topk_rows", None)
        if self.top_k and topk_rows is not None:
            ids, vals = topk_rows(h[-1:], min(self.top_k, _vocab(model)))
            return self.choose(ids[0], vals[0])
        logits = model.logits(h)
        if self.top_k:
            ids, vals = topk_exact(logits, min(self.top_k, logits.size))
            return self.choose(ids, vals)
        ids, vals = topk_exact(logits, logits.size)
        return self.choose(ids, vals)


def next_tokens(model, hs, samplers: list) -> list:
    """The token after each row of ``hs`` (n, hidden) by its own sampler -- exactly what
    ``samplers[j].next_token(model, hs[j : j + 1])`` gives, each drawing from its own
    generator -- with the LM head's table read once for all of them: the top-k rows in one
    ``topk_rows`` call (the largest k asked; a sampler takes its own k first, the same
    entries in the same order), the others' logits in one ``logits_rows`` call."""
    from railnet.embedding import topk_exact

    hs = np.atleast_2d(np.asarray(hs, dtype=np.float64))
    out: list = [None] * len(samplers)
    topk_rows = getattr(model, "topk_rows", None)
    vocab = _vocab(model)
    with_k = [j for j, s in enumerate(samplers) if s.top_k and topk_rows is not None]
    if with_k and topk_rows is not None:
        k = max(min(samplers[j].top_k, vocab) for j in with_k)
        ids, vals = topk_rows(hs[with_k], k)
        for row, j in enumerate(with_k):
            kj = min(samplers[j].top_k, vocab)
            out[j] = samplers[j].choose(ids[row][:kj], vals[row][:kj])
    rest = [j for j in range(len(samplers)) if out[j] is None]
    if rest:
        rows = getattr(model, "logits_rows", None)
        if rows is not None:
            logits = rows(hs[rest])
        else:
            logits = np.stack([model.logits(hs[j : j + 1]) for j in rest])
        for row, j in enumerate(rest):
            s = samplers[j]
            n = min(s.top_k, logits[row].size) if s.top_k else logits[row].size
            ids_j, vals_j = topk_exact(logits[row], n)
            out[j] = s.choose(ids_j, vals_j)
    return [int(t) for t in out]


def _vocab(model) -> int:
    head = getattr(model, "_lm_head", None)
    return int(getattr(head, "vocab", 0)) or int(model.config.get("vocab_size", 0)) or 1 << 62


def make_sampler(
    temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, seed: Optional[int] = None
) -> Optional[Sampler]:
    """None for greedy decoding (temperature 0), else a Sampler."""
    if temperature == 0:
        if top_k or top_p != 1.0:
            raise ValueError("top_k / top_p need temperature > 0")
        return None
    return Sampler(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)


__all__ = ["Sampler", "make_sampler", "next_tokens"]
