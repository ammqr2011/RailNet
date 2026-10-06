"""Serving several requests at once: continuous batching, each request's tokens as alone.

Requests join and leave at step boundaries. In a step every active sequence runs one
forward pass -- a request that just joined its prompt (up to ``prefill_chunk`` tokens of
it a step), the others their last token -- each in a thread of its own, and every linear they reach together runs once
with all their rows (``batched_generation._Gather``): on the exact CPU path the kernel
takes several rows for about the price of one, and a batched card (``ResidentWeightTop(
batch=B)``) reads each weight word once for B of them. The kernel and the card compute
every row on its own, and attention, norms and the LM head are per sequence, so a
request's logits -- and its tokens, greedy or sampled with its own seed
(railnet/runtime/sampling.py) -- are exactly what ``RailNetModel.generate`` gives it
alone, whatever else is being served (tests/unit/test_serving.py).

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

from railnet.runtime.batched_generation import _Gather, _RailLinears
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

    def __init__(self, model, backend: str = "rail", max_batch: int = 8, prefill_chunk: int = 256):
        if max_batch < 1 or prefill_chunk < 1:
            raise ValueError("max_batch and prefill_chunk must be >= 1")
        self.model = model
        self.backend = backend
        self.max_batch = int(max_batch)
        # A prompt runs at most this many tokens a step, so a long one does not hold up the
        # other sequences' steps. Its rows get the bits a whole-prompt run gives them: the
        # host's softmax adds nothing for the keys a row does not see (hostmath.softmax).
        self.prefill_chunk = int(prefill_chunk)
        if backend == "rail":
            if hasattr(model, "build_plans_ahead"):
                model.build_plans_ahead()  # v3 plans in the background (v2 meanwhile: same bits)
            self._source = _RailLinears(model)
        elif backend == "card":
            if getattr(model, "_card", None) is None:
                raise ValueError("backend 'card' needs model.attach_card(...) first")
            self._source = model._card
        else:
            raise ValueError(f"backend must be 'rail' or 'card', not {backend!r}")
        model.preload()  # lazily loaded layers must not load in several threads at once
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
        for s in live:
            if s.prompt:  # the next piece of the prompt
                s.feed, s.prompt = s.prompt[: self.prefill_chunk], s.prompt[self.prefill_chunk :]
        gather = _Gather(self._source, len(live))
        last: list = [None] * len(live)
        errors: list = [None] * len(live)

        def run(i: int, s: _Seq) -> None:
            gather.bind(i)
            try:
                h, _ = model.run_layers(model.embed(s.feed), s.caches, s.pos, backend="card")
                last[i] = h[-1:]
            except BaseException as exc:  # noqa: BLE001 - this request fails, not the engine
                errors[i] = exc
            finally:
                gather.leave()

        saved = getattr(model, "_card", None)
        model._card = gather  # every sequence's linears through the gather
        try:
            threads = [
                threading.Thread(target=run, args=(i, s), daemon=True) for i, s in enumerate(live)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            model._card = saved
        self.stats["steps"] += 1
        self.stats["rows"] += sum(len(s.feed) for s in live)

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
