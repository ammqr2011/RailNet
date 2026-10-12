"""The greedy token from the card's LM head, exactly the host's.

The host's greedy token is ``argmax(tied_logits(E, hn))`` -- the LM head's float64 logits in
its defined order, the first index on a tie (railnet/embedding.py, CLM-67) -- and costs the
host most of a decode step's own work (15.8 ms of 26.3 on Gemma3 1B). The card can run the
LM head as one more linear (Gemma3 1B's 262,144 x 1,152 table has 6,094 distinct values,
one codebook), but its logits are a different function: ``hn`` quantized to 32-bit block
fixed point, each logit's exact sum rounded once to float32. They are close, with a bound:

    |a_v - t_v| <= delta ||E[v]||_1 + 2^-23 |a_v| + slack

for the card's logit a_v and the host's t_v: delta is the activations' quantization step (a
whole step: rounding to nearest, and the clip at 2^31 - 1), the float32 rounding is within
half an ulp (an exact integer sum is never subnormal), and ``slack`` covers the host's own
float64 rounding with a wide margin (Cauchy-Schwarz, as Q8ArgmaxHead's). With ||E[v]||_1 at
most the table's largest, ``hi(a) = a + c + 2^-23 |a|`` and ``lo(a) = a - c - 2^-23 |a|``
(c = delta L1max + slack) are increasing in a and bracket t_v.

The card's top-k unit returns its k largest logits (``card_topk``). If hi(k-th) < lo(max),
no logit it did not return can be the host's maximum (t_u <= hi(a_u) <= hi(k-th) <
lo(max) <= t of the card's top); the host's token is among the returned rows with
hi(a_v) >= lo(max) -- every row that could tie the maximum included -- and those few are
computed exactly (``tied_logits``, a row's bits independent of the others) and the first
largest taken. Otherwise the step is not certified and the host computes its token as
before. Either way the token is the host's, bit for bit; only who does the work changes.
"""

from __future__ import annotations

import numpy as np

from railnet.embedding import _bits_to_f64, tied_logits, topk_exact
from railnet.runtime.bf16_tile_model import block_fixed

F32_REL = 2.0**-23  # |s - fl32(s)| <= 2^-24 |s| < 2^-23 |fl32(s)|
SLACK = 1e-9  # times (||E[v]||_2 + 1) ||hn||: the host's float64 sum against the exact one


def card_topk(z, k: int) -> tuple[np.ndarray, np.ndarray]:
    """What the card's top-k unit (hardware/rtl/topk.py) keeps of one row of logits ``z``
    arriving in row order: the ``k`` largest by value, +0.0 above -0.0, the earlier row on
    a tie -- ``(ids, values)``, largest first."""
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    k = min(int(k), z.size)
    order = np.lexsort((np.arange(z.size), np.signbit(z), -z))[:k]
    return order.astype(np.int64), z[order]


class CardArgmax:
    """The host's greedy token from the card's top-k logits (see the module docstring)."""

    def __init__(self, rows: np.ndarray, fmt: str = "bf16", k: int = 16, act_w: int = 32):
        self.rows, self.fmt, self.k, self.act_w = rows, fmt, int(k), act_w
        l1max = l2max = 0.0
        for r0 in range(0, rows.shape[0], 16384):
            e = _bits_to_f64(rows[r0 : r0 + 16384], fmt)
            l1max = max(l1max, float(np.abs(e).sum(axis=1).max(initial=0.0)))
            l2max = max(l2max, float(np.sqrt(np.einsum("ij,ij->i", e, e)).max(initial=0.0)))
        self.l1max = l1max * (1 + 1e-9)
        self.l2max = l2max * (1 + 1e-9)
        self.stats = {"calls": 0, "certified": 0, "candidates": 0, "max_candidates": 0}

    def margin(self, hn) -> float:
        """c of the module docstring for the card's input ``hn``."""
        hn = np.asarray(hn, dtype=np.float64)
        _, delta = block_fixed(hn, self.act_w)  # the quantization step
        norm = float(np.sqrt(np.dot(hn, hn))) * (1 + 1e-12)
        return delta * self.l1max + SLACK * (self.l2max + 1.0) * norm

    def token(self, hn, ids, vals) -> int | None:
        """The host's greedy token for ``hn`` from the card's top-k ``(ids, vals)``
        (``card_topk``'s order), or None when they do not certify it."""
        self.stats["calls"] += 1
        ids = np.asarray(ids, dtype=np.int64)
        vals = np.asarray(vals, dtype=np.float64)
        if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(hn)):
            return None
        c = self.margin(hn)
        top_lo = vals[0] - c - F32_REL * abs(vals[0])
        hi = vals + c + F32_REL * np.abs(vals)
        if ids.size < self.rows.shape[0] and hi[-1] >= top_lo:
            return None  # a row the card did not return may still be the largest
        cand = np.sort(ids[hi >= top_lo])
        exact = tied_logits(self.rows[cand], hn, fmt=self.fmt)
        self.stats["certified"] += 1
        self.stats["candidates"] += int(cand.size)
        self.stats["max_candidates"] = max(self.stats["max_candidates"], int(cand.size))
        local = int(topk_exact(exact, 1)[0][0])  # first largest: cand ascending
        return int(cand[local])


__all__ = ["CardArgmax", "card_topk"]
