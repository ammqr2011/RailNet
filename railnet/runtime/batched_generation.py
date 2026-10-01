"""Several sequences generated together, their linears sharing the card's passes.

A batched card (``ResidentWeightTop(batch=B)``, docs/CARD_INTERFACE.md section 5) reads each
weight word once for B tokens. One sequence's decode offers it one token per step, so the
other B - 1 slots of every pass go unused. Decoding B sequences in step offers it B: at each
step every sequence runs its own forward pass -- its own KV cache, attention and norms, on
the host -- and every linear they reach together goes to the card as one call with all
their rows, which the driver splits into passes of B tokens.

``generate_batch`` runs each sequence's forward pass in a thread of its own and gathers
their calls to ``card.linear`` at a barrier: a linear runs once every sequence still
generating has asked for it (they ask for the same linears in the same order: the same
model, one step each), and each gets its rows back. The card computes every token on its own
-- its own block-fixed scale, its own accumulators -- so each sequence's logits and tokens
are exactly what ``RailNetModel.generate`` gives it alone.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any

import numpy as np


class _Gather:
    """``linear(name, x)`` for N sequence threads: one card call per linear per step."""

    # the step's LM head, gathered like a linear: every sequence's last row in one pass
    LM_HEAD = "__lm_head__"

    def __init__(self, card: Any, sequences: int, lm_head=None):
        self.card = card
        self.lm_head = lm_head  # (n, hidden) -> (n,) greedy tokens, RailNetModel.argmax_rows
        self.active = sequences
        self.local = threading.local()
        self._cv = threading.Condition()
        self._pending: dict[int, tuple[str, np.ndarray]] = {}
        self._results: dict[int, Any] = {}
        self.card_calls = 0  # linears run on the card
        self.rows = 0  # activation vectors they carried
        self.lm_head_calls = 0  # LM head passes, each for every sequence still generating

    # the sequence a thread runs
    def bind(self, seq: int) -> None:
        self.local.seq = seq

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        seq = self.local.seq
        with self._cv:
            self._pending[seq] = (name, np.asarray(x))
            if len(self._pending) == self.active:
                self._run()
            while seq not in self._results:
                self._cv.wait()
            out = self._results.pop(seq)
        if isinstance(out, BaseException):
            raise out
        return out

    def leave(self) -> None:
        """A sequence is done: the others no longer wait for it."""
        with self._cv:
            self.active -= 1
            if self.active and len(self._pending) == self.active:
                self._run()

    def _run(self) -> None:  # holds the lock
        order = sorted(self._pending)
        names = {self._pending[s][0] for s in order}
        try:
            if len(names) != 1:
                raise RuntimeError(f"sequences out of step: {sorted(names)}")
            xs = [self._pending[s][1] for s in order]
            rows = [np.atleast_2d(x) for x in xs]
            name = names.pop()
            if name == self.LM_HEAD:  # on the host: the table read once for every sequence
                y = np.asarray(self.lm_head(np.vstack(rows)))
                self.lm_head_calls += 1
            else:
                y = np.asarray(self.card.linear(name, np.vstack(rows)))
                self.card_calls += 1
                self.rows += sum(len(r) for r in rows)
            pos = 0
            for s, x, r in zip(order, xs, rows):
                part = y[pos : pos + len(r)]
                self._results[s] = part[0] if np.ndim(x) == 1 else part
                pos += len(r)
        except BaseException as exc:  # every waiting sequence gets it
            for s in order:
                self._results[s] = exc
        self._pending.clear()
        self._cv.notify_all()


class _RailLinears:
    """The exact CPU path as a card: ``linear(name, x)`` runs the rail kernel on all of x's
    rows at once (its cost is nearly the same for one row as for eight), each row's
    result the same as alone."""

    def __init__(self, model):
        from railnet.runtime.transformer import _weight_name

        self._at = {
            _weight_name(b, role): (b, role)
            for b in range(model.n_layers)
            for role in model._linears[b]
        }
        self._model = model

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        b, role = self._at[name]
        return self._model._rail_backend(b)(role, x)


def generate_batch(
    model, prompts: list, max_new_tokens: int = 32, tokenizer=None, backend: str = "card"
) -> dict:
    """Greedy decode of several prompts together on ``model``'s card (``attach_card``), or
    (``backend="rail"``) on the exact CPU path, whose kernel also takes every sequence's
    row in one call.

    Returns ``{"results": [one generate() dict per prompt], "card_calls", "rows",
    "lm_head_calls"}`` (the LM head runs on the host once per step for every sequence
    still generating: its table is read once per step, not once per sequence):
    card_calls is the number of card linear calls (one per linear per step, shared by the
    sequences), rows the activation vectors they carried.
    """
    from railnet.runtime.generation import _encode

    card = getattr(model, "_card", None)
    if backend == "rail":
        if hasattr(model, "build_plans_ahead"):
            model.build_plans_ahead()  # the v3 plans in the background (v2 meanwhile: same bits)
        source = _RailLinears(model)
    elif backend == "card":
        if card is None:
            raise ValueError("generate_batch needs attach_card(...) first")
        source = card
    else:
        raise ValueError(f"generate_batch runs on backend 'card' or 'rail', not {backend!r}")
    model.preload()  # lazily loaded layers must not load in several threads at once
    encoded = [_encode(model, p, tokenizer) for p in prompts]
    eos_ids = {int(x) for x in (model.config.get("eos_token_id") or [])}
    tokens_of = getattr(model, "argmax_rows", None) or (
        lambda hs: np.argmax(model.logits_rows(hs), axis=1)
    )
    gather = _Gather(source, len(prompts), lm_head=tokens_of)
    results: list = [None] * len(prompts)
    errors: list = []

    def run(seq: int) -> None:
        gather.bind(seq)
        try:
            ids, tok = encoded[seq]
            caches: list = [None] * model.n_layers
            h, _ = model.run_layers(model.embed(ids), caches, 0, backend="card")
            # the LM head of every sequence's last row, gathered: argmax_rows gives each
            # row argmax(logits(h[-1:])) exactly
            out = [int(gather.linear(_Gather.LM_HEAD, h[-1:])[0])]
            pos = len(ids)
            while len(out) < max_new_tokens and out[-1] not in eos_ids:
                h, _ = model.run_layers(model.embed([out[-1]]), caches, pos, backend="card")
                out.append(int(gather.linear(_Gather.LM_HEAD, h[-1:])[0]))
                pos += 1
            res = {"prompt": prompts[seq], "prompt_tokens": ids, "tokens": out}
            if tok is not None:
                with contextlib.suppress(Exception):
                    res["text"] = tok.decode(out)
            results[seq] = res
        except BaseException as exc:
            errors.append(exc)
        finally:
            gather.leave()

    model._card = gather  # every sequence's linears through the gather
    try:
        threads = [
            threading.Thread(target=run, args=(s,), daemon=True) for s in range(len(prompts))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        model._card = card
    if errors:
        raise errors[0]
    return {
        "results": results,
        "card_calls": gather.card_calls,
        "rows": gather.rows,
        "lm_head_calls": gather.lm_head_calls,
    }


__all__ = ["generate_batch"]
