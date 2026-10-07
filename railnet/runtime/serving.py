"""Serving several requests at once: continuous batching, each request's tokens as alone.

Requests join and leave at step boundaries. In a step every active sequence runs one
forward pass -- a request that just joined its prompt (up to ``prefill_chunk`` tokens of
it a step), the others their last token -- stacked into one block of rows
(``RailNetModel.run_layers_multi``): every linear runs once with all their rows (on the
exact CPU path the kernel takes several rows for about the price of one, and a batched
card, ``ResidentWeightTop(batch=B)``, reads each weight word once for B of them), the
norms and activations too, and each sequence's attention runs over its own KV cache. The
kernel, the card and the host's math compute every row on its own, so a request's logits
-- and its tokens, greedy or sampled with its own seed (railnet/runtime/sampling.py) --
are exactly what ``RailNetModel.generate`` gives it alone, whatever else is being served
(tests/unit/test_serving.py).

    engine = Engine(model, max_batch=8)
    req = engine.generate([2, 651, 6037], max_tokens=32, temperature=0.8, seed=7)
    req.tokens, req.finish_reason

``railnet serve`` puts an OpenAI-style HTTP API in front of it (railnet/serve.py).
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from railnet.runtime.sampling import Sampler, make_sampler, next_tokens


@dataclass
class Request:
    """One generation: its prompt's token ids, how to pick tokens, when to stop."""

    prompt_ids: list
    max_tokens: int = 16
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: Optional[int] = None
    stop_ids: Optional[frozenset] = None  # None: the model's end-of-sequence ids
    on_token: Optional[Callable[["Request", int], None]] = None  # streaming
    # filled in by the engine
    id: int = 0
    tokens: list = field(default_factory=list)
    finish_reason: Optional[str] = None  # "stop", "length", "cancelled", "error"
    error: Optional[BaseException] = None
    submitted: float = 0.0
    first_token_at: Optional[float] = None
    finished_at: Optional[float] = None
    done: threading.Event = field(default_factory=threading.Event, repr=False)
    _cancel: bool = field(default=False, repr=False)

    def cancel(self) -> None:
        """Stop at the next step boundary (finish_reason "cancelled")."""
        self._cancel = True

    def wait(self, timeout: Optional[float] = None) -> "Request":
        self.done.wait(timeout)
        return self


class _Seq:
    def __init__(self, req: Request, n_layers: int, sampler: Optional[Sampler]):
        self.req = req
        self.caches: list = [None] * n_layers
        self.pos = 0
        self.prompt = list(req.prompt_ids)  # what is left of the prompt to run
        self.feed: list = []  # this step's input: a chunk of the prompt, then a token
        self.sampler = sampler


class Engine:
    """Step-synchronous continuous batching over ``model`` (a RailNetModel).

    ``backend="rail"``: the exact CPU path (the v3 kernel takes every sequence's rows in one
    call); ``"card"``: the card ``model.attach_card`` gave it. At most ``max_batch``
    sequences run together; the rest wait their turn in arrival order.
    """

    def __init__(
        self,
        model,
        backend: str = "rail",
        max_batch: int = 8,
        prefill_chunk: int = 256,
        max_step_tokens: int = 32,
    ):
        if max_batch < 1 or prefill_chunk < 1 or max_step_tokens < 1:
            raise ValueError("max_batch, prefill_chunk and max_step_tokens must be >= 1")
        self.model = model
        self.backend = backend
        self.max_batch = int(max_batch)
        # A prompt runs at most this many tokens a step, so a long one does not hold up the
        # other sequences' steps. Its rows get the bits a whole-prompt run gives them: the
        # host's softmax adds nothing for the keys a row does not see (hostmath.softmax).
        self.prefill_chunk = int(prefill_chunk)
        # Rows a step runs at most: every decoding sequence's token first, then the prompts'
        # pieces in arrival order with what is left (at least one row). A step's cost grows
        # with its rows past a few (the kernel's token blocks; the card's B), so this bounds
        # how long the sequences already generating wait for their next token while prompts
        # come in -- without changing anyone's tokens.
        self.max_step_tokens = int(max_step_tokens)
        if backend == "rail":
            if hasattr(model, "build_plans_ahead"):
                model.build_plans_ahead()  # v3 plans in the background (v2 meanwhile: same bits)
        elif backend == "card":
            if getattr(model, "_card", None) is None:
                raise ValueError("backend 'card' needs model.attach_card(...) first")
        else:
            raise ValueError(f"backend must be 'rail' or 'card', not {backend!r}")
        model.preload()  # every layer loaded now, not in a request's first step
        self._eos = frozenset(int(x) for x in (model.config.get("eos_token_id") or []))
        self._cv = threading.Condition()
        self._pending: list[_Seq] = []
        self._active: list[_Seq] = []
        self._ids = itertools.count(1)
        self._closed = False
        self.stats = {
            "steps": 0,
            "rows": 0,
            "tokens": 0,
            "requests": 0,
            "max_active": 0,
            "max_step_rows": 0,
            "busy_s": 0.0,
        }
        self._thread = threading.Thread(target=self._loop, name="railnet-serve", daemon=True)
        self._thread.start()

    # -- the API ------------------------------------------------------------

    def submit(self, req: Request) -> Request:
        """Queue ``req``; returns it (``req.wait()`` for the result)."""
        if not req.prompt_ids:
            raise ValueError("a request needs at least one prompt token")
        if req.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        sampler = make_sampler(req.temperature, req.top_k, req.top_p, req.seed)
        req.id = next(self._ids)
        req.submitted = time.perf_counter()
        if req.stop_ids is None:
            req.stop_ids = self._eos
        with self._cv:
            if self._closed:
                raise RuntimeError("the engine is closed")
            self._pending.append(_Seq(req, self.model.n_layers, sampler))
            self.stats["requests"] += 1
            self._cv.notify_all()
        return req

    def generate(self, prompt_ids, **kw) -> Request:
        """Submit a request and wait for it."""
        return self.submit(Request(list(prompt_ids), **kw)).wait()

    def close(self, timeout: float = 30.0) -> None:
        """Finish the requests in flight, then stop."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout)

    @property
    def load(self) -> dict:
        with self._cv:
            return {"active": len(self._active), "waiting": len(self._pending)}

    # -- the loop -----------------------------------------------------------

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._pending and not self._active:
                    if self._closed:
                        return
                    self._cv.wait()
                while self._pending and len(self._active) < self.max_batch:
                    self._active.append(self._pending.pop(0))
                batch = list(self._active)
                self.stats["max_active"] = max(self.stats["max_active"], len(batch))
            t0 = time.perf_counter()
            self._step(batch)
            self.stats["busy_s"] += time.perf_counter() - t0
            with self._cv:
                self._active = [s for s in self._active if s.req.finish_reason is None]

    def _step(self, batch: list) -> None:
        """One forward for every sequence in ``batch``, then each one's next token."""
        model = self.model
        live = []
        for s in batch:
            if s.req._cancel:
                self._finish(s, "cancelled")
            else:
                live.append(s)
        if not live:
            return
        # the decoding sequences' tokens first, then the prompts' next pieces in the budget
        budget = max(self.max_step_tokens - sum(1 for s in live if not s.prompt), 1)
        for s in live:
            if s.prompt:
                n = min(self.prefill_chunk, len(s.prompt), budget)
                s.feed, s.prompt = s.prompt[:n], s.prompt[n:]
                budget -= n
        live = [s for s in live if s.feed]  # a prompt left no room waits for the next step
        last: list = [None] * len(live)
        errors: list = [None] * len(live)
        rows, run = [], []
        for i, s in enumerate(live):
            try:  # a bad token id fails its own request, not the step
                rows.append(model.embed(s.feed))
                run.append(i)
            except BaseException as exc:  # noqa: BLE001
                errors[i] = exc
        if run:
            try:
                outs = model.run_layers_multi(
                    rows,
                    [live[i].caches for i in run],
                    [live[i].pos for i in run],
                    backend=self.backend,
                )
                for i, h in zip(run, outs):
                    last[i] = h[-1:]
            except BaseException as exc:  # noqa: BLE001 - these requests fail, not the engine
                for i in run:
                    errors[i] = exc
        self.stats["steps"] += 1
        step_rows = sum(len(s.feed) for s in live)
        self.stats["rows"] += step_rows
        self.stats["max_step_rows"] = max(self.stats["max_step_rows"], step_rows)

        # the next tokens: the greedy ones' LM head in one call (the table read once); a
        # sequence with more prompt to run has no token yet
        for i, s in enumerate(live):
            if errors[i] is None and s.prompt:
                s.pos += len(s.feed)
        nxt: list = [None] * len(live)
        ready = [errors[i] is not None or not s.prompt for i, s in enumerate(live)]
        greedy = [
            i for i, s in enumerate(live) if ready[i] and s.sampler is None and errors[i] is None
        ]
        if greedy:
            try:
                toks = model.argmax_rows(np.vstack([last[i] for i in greedy]))
                for i, t in zip(greedy, toks):
                    nxt[i] = int(t)
            except BaseException as exc:  # noqa: BLE001
                for i in greedy:
                    errors[i] = exc
        sampled = [
            i
            for i, s in enumerate(live)
            if ready[i] and s.sampler is not None and errors[i] is None
        ]
        if sampled:  # every sampled sequence's LM head in one call too
            try:
                toks = next_tokens(
                    model, np.vstack([last[i] for i in sampled]), [live[i].sampler for i in sampled]
                )
                for i, t in zip(sampled, toks):
                    nxt[i] = t
            except BaseException as exc:  # noqa: BLE001
                for i in sampled:
                    errors[i] = exc

        now = time.perf_counter()
        for i, s in enumerate(live):
            req = s.req
            if not ready[i]:
                continue
            if errors[i] is not None:
                req.error = errors[i]
                self._finish(s, "error")
                continue
            tok = nxt[i]
            s.pos += len(s.feed)
            s.feed = [tok]
            req.tokens.append(tok)
            self.stats["tokens"] += 1
            if req.first_token_at is None:
                req.first_token_at = now
            if req.on_token is not None:
                try:
                    req.on_token(req, tok)
                except BaseException:  # noqa: BLE001 - a broken listener cancels its request
                    req._cancel = True
            if tok in req.stop_ids:
                self._finish(s, "stop")
            elif len(req.tokens) >= req.max_tokens:
                self._finish(s, "length")
            elif req._cancel:
                self._finish(s, "cancelled")

    @staticmethod
    def _finish(s: _Seq, reason: str) -> None:
        s.req.finish_reason = reason
        s.req.finished_at = time.perf_counter()
        s.caches = []  # the KV cache goes now, not when the request object does
        s.req.done.set()


__all__ = ["Engine", "Request"]
