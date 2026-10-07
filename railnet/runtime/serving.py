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

import hashlib
import itertools
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from railnet.runtime.generation import eos_token_ids
from railnet.runtime.sampling import Sampler, make_sampler, next_tokens
from railnet.transformer import KVCache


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
    # log probabilities (exact logits, hostmath.log_softmax): None: none; n: each generated
    # token's and the n most likely tokens' after each position
    logprobs: Optional[int] = None
    prompt_logprobs: bool = False  # the prompt's tokens' too (max_tokens may then be 0)
    # filled in by the engine
    id: int = 0
    tokens: list = field(default_factory=list)
    finish_reason: Optional[str] = None  # "stop", "length", "cancelled", "error"
    error: Optional[BaseException] = None
    cached_tokens: int = 0  # prompt tokens whose keys and values came from the prefix cache
    token_logprobs: list = field(default_factory=list)  # one per generated token
    top_logprobs: list = field(default_factory=list)  # [(id, logprob), ...] per token
    prompt_token_logprobs: list = field(default_factory=list)  # None, then one per token
    prompt_top_logprobs: list = field(default_factory=list)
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
        self.kv_need = 0  # the KV cache bytes reserved for it at admission


def _usable_from(caches: list) -> int:
    """The shortest prefix whose continuation these caches can serve: a windowed cache
    (KVCache.trim) has dropped its first keys, which a query at n < start + window - 1
    would still see."""
    return max(
        (c.start + c.window - 1 for c in caches if c.window is not None and c.start > 0),
        default=0,
    )


def _shared(toks: np.ndarray, p: np.ndarray, limit: int) -> int:
    """How many leading tokens ``toks`` and ``p`` share, at most ``limit``."""
    n = min(len(toks), limit)
    same = toks[:n] == p[:n]
    return n if same.all() else int(np.argmin(same))


class _DiskPrefixStore:
    """Finished prompts' KV caches on disk, for prompts that come back after the server
    restarted or after the memory budget let them go -- a long document asked about again
    costs its prefill once. One ``.npz`` per entry (each layer's held keys and values, its
    start and window) and a ``.json`` beside it (its tokens), within ``budget`` bytes (the
    least recently used deleted first). ``root`` is one directory per model, backend and
    host-math version (``Engine`` names it): keys and values computed any other way never
    load. Entries are written by a thread of their own, off the engine's steps."""

    def __init__(self, root, budget_bytes: int, min_tokens: int = 256):
        import queue

        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget = int(budget_bytes)
        self.min_tokens = int(min_tokens)
        self._lock = threading.Lock()
        self._index: dict[str, tuple] = {}  # name -> (tokens, usable_from, nbytes)
        for meta in self.root.glob("*.json"):
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                if (self.root / f"{meta.stem}.npz").exists():
                    toks = np.asarray(m["tokens"], dtype=np.int64)
                    self._index[meta.stem] = (toks, int(m["usable_from"]), int(m["nbytes"]))
            except (OSError, ValueError, KeyError):
                continue
        self._queue: queue.Queue = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, daemon=True)
        self._writer.start()

    def __len__(self) -> int:
        return len(self._index)

    def best(self, p: np.ndarray, above: int) -> tuple[int, Optional[str]]:
        """The longest prefix of ``p`` (all but its last token) longer than ``above``."""
        best, name = above, None
        with self._lock:
            entries = list(self._index.items())
        for key, (toks, usable, _n) in entries:
            m = _shared(toks, p, len(p) - 1)
            if m > best and m >= usable:
                best, name = m, key
        return (best, name) if name is not None else (0, None)

    def load(self, name: str) -> tuple[list, list]:
        """(tokens, caches) of an entry."""
        with self._lock:
            toks = list(self._index[name][0])
        with np.load(self.root / f"{name}.npz", allow_pickle=False) as z:
            starts, windows = z["starts"], z["windows"]
            caches = []
            for i in range(len(starts)):
                k, v = z[f"k{i}"], z[f"v{i}"]
                c = KVCache(
                    k.shape[0],
                    k.shape[2],
                    initial_capacity=max(256, 2 * k.shape[1]),
                    dtype=k.dtype,
                    window=None if windows[i] < 0 else int(windows[i]),
                )
                c.start = int(starts[i])
                c.update(k, v)
                caches.append(c)
        os.utime(self.root / f"{name}.json")  # recently used
        return toks, caches

    def forget(self, name: str) -> None:
        with self._lock:
            self._index.pop(name, None)

    def store(self, tokens: list, caches: list) -> None:
        if len(tokens) >= self.min_tokens:
            self._queue.put((np.asarray(tokens, dtype=np.int64), caches))

    def flush(self) -> None:
        """Wait until every entry handed to ``store`` is on disk."""
        self._queue.join()

    def _write_loop(self) -> None:
        while True:
            toks, caches = self._queue.get()
            try:
                self._write(toks, caches)
            except OSError:
                pass  # a full disk costs the entry, not the server
            finally:
                self._queue.task_done()

    def _write(self, toks: np.ndarray, caches: list) -> None:
        name = hashlib.sha256(toks.tobytes()).hexdigest()[:32]
        if name in self._index:
            return
        arrays = {"starts": np.array([c.start for c in caches], dtype=np.int64)}
        arrays["windows"] = np.array([-1 if c.window is None else c.window for c in caches])
        for i, c in enumerate(caches):
            arrays[f"k{i}"] = c.k[:, : c.len]
            arrays[f"v{i}"] = c.v[:, : c.len]
        nbytes = sum(a.nbytes for a in arrays.values())
        if nbytes > self.budget:
            return
        tmp = self.root / f".{name}.tmp.npz"
        np.savez(tmp, **arrays)  # type: ignore[arg-type]  # (numpy types allow_pickle)
        os.replace(tmp, self.root / f"{name}.npz")
        meta = {"tokens": toks.tolist(), "usable_from": _usable_from(caches), "nbytes": nbytes}
        (self.root / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
        with self._lock:
            self._index[name] = (toks, meta["usable_from"], nbytes)
            total = sum(e[2] for e in self._index.values())
            if total > self.budget:  # the least recently used go
                by_age = sorted(
                    self._index, key=lambda n: (self.root / f"{n}.json").stat().st_mtime
                )
                for old in by_age:
                    if total <= self.budget or old == name:
                        continue
                    total -= self._index.pop(old)[2]
                    for suffix in (".npz", ".json"):
                        (self.root / f"{old}{suffix}").unlink(missing_ok=True)


def _prefix_namespace(model, backend: str) -> str:
    """A name for the keys and values this model computes this way: its artifact's
    manifest, configuration and source checkpoint, the backend (the card rounds each linear
    to float32 once, the CPU path does not), the host math's version and the KV window."""
    from railnet.hostmath import HOST_MATH_VERSION
    from railnet.transformer import _KV_WINDOW

    ident = {
        "manifest": getattr(model, "manifest", None),
        "config": getattr(model, "config", None),
        "backend": backend,
        "host_math": HOST_MATH_VERSION,
        "kv_window": _KV_WINDOW,
    }
    src = getattr(model, "source_model", None)
    if src is not None and Path(src).exists():
        from railnet.runtime.plan_cache import file_digest

        ident["source"] = file_digest(src)
    blob = json.dumps(ident, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


class _PrefixCache:
    """Finished sequences' KV caches, by the tokens they hold, within ``budget`` bytes (the
    least recently used go first). A new prompt starts from the longest cached prefix of it,
    all but its last token (whose row gives the first logits): a token's keys and values
    depend only on the tokens up to it, and a prompt run in pieces gets a whole run's bits
    (hostmath.softmax), so the request's tokens are the ones it gets computing its whole
    prompt -- a multi-turn chat, which sends its history again each turn, runs only what is
    new. With ``disk`` (a _DiskPrefixStore) long prompts are kept on disk too, and a prefix
    found only there is loaded back."""

    def __init__(self, budget_bytes: int, disk: Optional[_DiskPrefixStore] = None):
        self.budget = int(budget_bytes)
        self.bytes = 0
        self._entries: OrderedDict = OrderedDict()  # key -> (tokens, caches, nbytes)
        self._keys = itertools.count()
        self.disk = disk

    def __len__(self) -> int:
        return len(self._entries) + (len(self.disk) if self.disk is not None else 0)

    def lookup(self, prompt: list) -> tuple[int, Optional[list]]:
        """(n, caches): copies of the caches of the longest cached prefix, n tokens long."""
        p = np.asarray(prompt, dtype=np.int64)
        best, best_key = 0, None
        for key, (toks, caches, _) in self._entries.items():
            if min(len(toks), len(p) - 1) <= best:
                continue
            m = _shared(toks, p, len(p) - 1)
            if m > best and m >= _usable_from(caches):
                best, best_key = m, key
        if self.disk is not None:
            n, name = self.disk.best(p, best)
            if name is not None:  # longer on disk: loaded, and kept in memory if it fits
                try:
                    toks, caches = self.disk.load(name)
                except (OSError, ValueError, KeyError):  # deleted or damaged meanwhile
                    self.disk.forget(name)
                else:
                    self._insert(toks, caches)
                    return n, [c.prefix(n) for c in caches]
        if best_key is None:
            return 0, None
        self._entries.move_to_end(best_key)
        return best, [c.prefix(best) for c in self._entries[best_key][1]]

    def store(self, tokens: list, caches: list) -> None:
        """Keep ``caches`` (now the cache's) as holding ``tokens``' keys and values."""
        if not tokens or not all(isinstance(c, KVCache) and c.end == len(tokens) for c in caches):
            return
        if self.disk is not None:
            self.disk.store(tokens, caches)
        self._insert(tokens, caches)

    def _insert(self, tokens: list, caches: list) -> None:
        nbytes = sum(c.k.nbytes + c.v.nbytes for c in caches)
        if nbytes > self.budget:
            return
        t = np.asarray(tokens, dtype=np.int64)
        for key in list(self._entries):  # an entry this one extends holds nothing more
            toks = self._entries[key][0]
            if len(toks) <= len(t) and np.array_equal(toks, t[: len(toks)]):
                self._drop(key)
        self._entries[next(self._keys)] = (t, caches, nbytes)
        self.bytes += nbytes
        while self.bytes > self.budget:
            self._drop(next(iter(self._entries)))

    def _drop(self, key) -> None:
        self.bytes -= self._entries.pop(key)[2]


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
        prefix_cache_mb: float = 1024,
        kv_cache_mb: float | None = None,
        prefix_cache_dir: str | None = None,
        prefix_cache_disk_mb: float = 8192,
        prefix_cache_min_tokens: int = 256,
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
        # The memory the active sequences' KV caches may reach (None: no bound): a request is
        # admitted when its cache at its longest -- prompt and max_tokens, a sliding window
        # layer's about a window -- fits beside the others'; else it waits its turn.
        self.kv_budget = None if kv_cache_mb is None else int(kv_cache_mb * 2**20)
        self.max_context = int(model.config.get("max_position_embeddings") or 0) or None
        self._kv_reserved = 0
        # finished sequences' keys and values, for prompts that start with their tokens; with
        # a directory, prompts of prefix_cache_min_tokens or more on disk too, kept across
        # restarts in a subdirectory for this model, backend and host math
        disk = None
        if prefix_cache_dir is not None and prefix_cache_mb > 0:
            disk = _DiskPrefixStore(
                Path(prefix_cache_dir) / _prefix_namespace(model, backend),
                int(prefix_cache_disk_mb * 2**20),
                prefix_cache_min_tokens,
            )
        self._prefix = (
            _PrefixCache(int(prefix_cache_mb * 2**20), disk) if prefix_cache_mb > 0 else None
        )
        if backend == "rail":
            if hasattr(model, "build_plans_ahead"):
                model.build_plans_ahead()  # v3 plans in the background (v2 meanwhile: same bits)
        elif backend == "card":
            if getattr(model, "_card", None) is None:
                raise ValueError("backend 'card' needs model.attach_card(...) first")
        else:
            raise ValueError(f"backend must be 'rail' or 'card', not {backend!r}")
        model.preload()  # every layer loaded now, not in a request's first step
        self._eos = eos_token_ids(model.config)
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
            "prefix_hit_tokens": 0,
            "kv_reserved_mb": 0.0,
            "kv_waits": 0,
            "busy_s": 0.0,
        }
        self._thread = threading.Thread(target=self._loop, name="railnet-serve", daemon=True)
        self._thread.start()

    # -- the API ------------------------------------------------------------

    def submit(self, req: Request) -> Request:
        """Queue ``req``; returns it (``req.wait()`` for the result)."""
        if not req.prompt_ids:
            raise ValueError("a request needs at least one prompt token")
        if req.max_tokens < (0 if req.prompt_logprobs else 1):
            raise ValueError("max_tokens must be >= 1 (>= 0 when scoring the prompt)")
        if req.logprobs is not None and req.logprobs < 0:
            raise ValueError("logprobs must be >= 0")
        longest = len(req.prompt_ids) + req.max_tokens
        if self.max_context is not None and longest > self.max_context:
            raise ValueError(
                f"{len(req.prompt_ids)} prompt tokens and max_tokens {req.max_tokens} exceed "
                f"the model's context of {self.max_context} tokens"
            )
        if self.kv_budget is not None and self.kv_bytes(longest) > self.kv_budget:
            raise ValueError(
                f"{longest} tokens need {self.kv_bytes(longest) / 2**20:.0f} MB of KV cache; "
                f"the budget is {self.kv_budget / 2**20:.0f} MB"
            )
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

    def kv_bytes(self, positions: int) -> int:
        """The KV cache of a sequence ``positions`` long, at most: every layer's keys and
        values (float64), a sliding window layer's about a window (KVCache.trim keeps
        under window + a quarter + a step's rows)."""
        from railnet import transformer

        ctx = self.model.ctx
        per = 2 * ctx.kv_heads * ctx.head_dim * 8
        total = 0
        for b in range(self.model.n_layers):
            w = ctx.attn_window(b) if transformer._KV_WINDOW else None
            held = positions if w is None else min(positions, w + w // 4 + self.prefill_chunk + 8)
            total += per * held
        return total

    def generate(self, prompt_ids, **kw) -> Request:
        """Submit a request and wait for it."""
        return self.submit(Request(list(prompt_ids), **kw)).wait()

    def close(self, timeout: float = 30.0) -> None:
        """Finish the requests in flight, then stop (the prefix cache's disk writes done)."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout)
        if self._prefix is not None and self._prefix.disk is not None:
            self._prefix.disk.flush()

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
                fresh: list[_Seq] = []
                while self._pending and len(self._active) + len(fresh) < self.max_batch:
                    s = self._pending[0]
                    need = self.kv_bytes(len(s.req.prompt_ids) + s.req.max_tokens)
                    if (
                        self.kv_budget is not None
                        and (self._active or fresh)
                        and self._kv_reserved + need > self.kv_budget
                    ):
                        self.stats["kv_waits"] += 1
                        break  # waits until a running request's cache is freed
                    s.kv_need = need
                    self._kv_reserved += need
                    fresh.append(self._pending.pop(0))
                self.stats["kv_reserved_mb"] = round(self._kv_reserved / 2**20, 1)
                self._active.extend(fresh)
                batch = list(self._active)
                self.stats["max_active"] = max(self.stats["max_active"], len(batch))
            for s in fresh:  # outside the lock: a cached prefix's keys and values are copied
                self._admit(s)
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
        full: list = [None] * len(live)  # every row, where the prompt's logprobs are wanted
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
                    if live[i].req.prompt_logprobs:
                        full[i] = h
            except BaseException as exc:  # noqa: BLE001 - these requests fail, not the engine
                for i in run:
                    errors[i] = exc
        self.stats["steps"] += 1
        step_rows = sum(len(s.feed) for s in live)
        self.stats["rows"] += step_rows
        self.stats["max_step_rows"] = max(self.stats["max_step_rows"], step_rows)

        for i, s in enumerate(live):  # row j of a prompt's piece gives its next token's
            if full[i] is not None and errors[i] is None:
                errors[i] = self._prompt_logprobs(s, full[i])

        # the next tokens: the greedy ones' LM head in one call (the table read once); a
        # sequence with more prompt to run has no token yet, a prompt scored with
        # max_tokens 0 none at all
        for i, s in enumerate(live):
            if errors[i] is None and s.prompt:
                s.pos += len(s.feed)
        nxt: list = [None] * len(live)
        ready = [errors[i] is not None or not s.prompt for i, s in enumerate(live)]
        wants = [
            ready[i] and errors[i] is None and s.req.max_tokens > 0 for i, s in enumerate(live)
        ]
        greedy = [i for i, s in enumerate(live) if wants[i] and s.sampler is None]
        if greedy:
            try:
                toks = model.argmax_rows(np.vstack([last[i] for i in greedy]))
                for i, t in zip(greedy, toks):
                    nxt[i] = int(t)
            except BaseException as exc:  # noqa: BLE001
                for i in greedy:
                    errors[i] = exc
        sampled = [i for i, s in enumerate(live) if wants[i] and s.sampler is not None]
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
        scored = [
            i
            for i, s in enumerate(live)
            if wants[i] and errors[i] is None and s.req.logprobs is not None
        ]
        if scored:  # the chosen tokens' log probabilities, in one LM head call
            try:
                top = max(live[i].req.logprobs for i in scored)
                lps, tids, tlps = model.logprob_rows(
                    np.vstack([last[i] for i in scored]), [nxt[i] for i in scored], top
                )
                for j, i in enumerate(scored):
                    k = live[i].req.logprobs
                    live[i].req.token_logprobs.append(float(lps[j]))
                    live[i].req.top_logprobs.append(
                        list(zip(tids[j, :k].tolist(), tlps[j, :k].tolist()))
                    )
            except BaseException as exc:  # noqa: BLE001
                for i in scored:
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
            if req.max_tokens == 0:  # the prompt scored, nothing generated
                s.pos += len(s.feed)
                self._finish(s, "length")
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

    def _prompt_logprobs(self, s: _Seq, h) -> Optional[BaseException]:
        """The log probabilities of the prompt tokens this piece's rows predict."""
        req = s.req
        start, n = s.pos, len(req.prompt_ids)
        k = min(len(h), n - 1 - start)  # rows followed by a prompt token
        if start >= n or k <= 0:
            return None
        try:
            lps, tids, tlps = self.model.logprob_rows(
                h[:k], req.prompt_ids[start + 1 : start + 1 + k], req.logprobs or 0
            )
        except BaseException as exc:  # noqa: BLE001
            return exc
        req.prompt_token_logprobs.extend(float(x) for x in lps)
        req.prompt_top_logprobs.extend(
            list(zip(tids[j].tolist(), tlps[j].tolist())) for j in range(k)
        )
        return None

    def _admit(self, s: _Seq) -> _Seq:
        """Start ``s`` from the longest cached prefix of its prompt, if any (not when its
        prompt is scored: every prompt row is needed then)."""
        if s.req.prompt_logprobs:
            s.req.prompt_token_logprobs = [None]  # the first token has no context
            s.req.prompt_top_logprobs = [None]
            return s
        if self._prefix is not None and len(self._prefix):
            n, caches = self._prefix.lookup(s.prompt)
            if n and caches is not None:
                s.caches, s.pos, s.prompt = caches, n, s.prompt[n:]
                s.req.cached_tokens = n
                self.stats["prefix_hit_tokens"] += n
        return s

    def _finish(self, s: _Seq, reason: str) -> None:
        s.req.finish_reason = reason
        s.req.finished_at = time.perf_counter()
        with self._cv:
            self._kv_reserved -= s.kv_need
            s.kv_need = 0
        if self._prefix is not None and reason != "error":
            # the tokens fed so far: the prompt and every generated token but the last
            fed = list(s.req.prompt_ids) + s.req.tokens[:-1]
            if s.pos == len(fed) and not s.prompt:
                self._prefix.store(fed, s.caches)
        s.caches = []  # the KV cache goes now (or to the prefix cache), not with the request
        s.req.done.set()


__all__ = ["Engine", "Request"]
