"""Transformer operations shared by the dense reference and the RailNet path.

Supports multiple model families:
  * Gemma3: sandwich norms, (1+w) centered RMSNorm, gelu_tanh, sliding window
  * Llama-3 / 3.2: standard RMSNorm (w), SwiGLU (silu(gate) * up), Llama-3 RoPE scaling
  * Qwen-2.5: standard RMSNorm (w), SwiGLU, QKV attention bias support

Only the linear backend differs between dense reference and RailNet; all non-linear
operations (RMSNorm, RoPE, attention, activations) are shared bit-exact. In float64 their
transcendentals and the attention's products are railnet/hostmath.py's, in a defined
order, so the host gives the same bits on every machine (numpy's own exp, tanh, power,
sin and cos and OpenBLAS's products depend on the CPU and the C library).
"""

from __future__ import annotations

import os

import numpy as np

from railnet import hostmath
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits


# ── KV Cache Buffer ─────────────────────────────────────────────────────────


class KVCache:
    """A layer's keys and values, preallocated, grown in place.

    ``start`` is the absolute position of the first key held (0 unless keys were
    dropped), ``end`` the position after the last. A cache with a ``window`` (a sliding
    window layer: its queries see only the last ``window`` keys) drops the keys no query
    can see any more (``trim``), always a multiple of LANES (8) positions at a time: a
    dropped key is masked in every row that would have held it, adding +0.0 to its lane of
    the softmax's sum and to the weighted sum's running total, and keeping the start a
    multiple of 8 keeps every other key in the lane it had -- the attention's bits are
    those of the whole cache (tests/unit/test_long_context.py). A Gemma3 1B token then
    costs 22 local layers a bounded window and only its 4 global layers grow.
    """

    def __init__(
        self,
        kv_heads: int,
        head_dim: int,
        initial_capacity: int = 256,
        dtype=np.float64,
        window: int | None = None,
    ):
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.capacity = max(initial_capacity, 16)
        self.len = 0
        self.start = 0
        self.window = window
        self.dtype = dtype
        self.k = np.empty((kv_heads, self.capacity, head_dim), dtype=dtype)
        self.v = np.empty((kv_heads, self.capacity, head_dim), dtype=dtype)

    @property
    def end(self) -> int:
        return self.start + self.len

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes

    def update(self, new_k: np.ndarray, new_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Insert new_k, new_v of shape (kv_heads, seq, head_dim) and return active views."""
        seq = new_k.shape[1]
        req = self.len + seq
        if req > self.capacity:
            # a quarter more, not double: a long context's cache is most of the memory
            self._resize(max(req + max(256, req // 4), self.capacity))

        self.k[:, self.len : req, :] = new_k
        self.v[:, self.len : req, :] = new_v
        self.len = req
        return self.k[:, :req, :], self.v[:, :req, :]

    def _resize(self, new_cap: int) -> None:
        new_k_buf = np.empty((self.kv_heads, new_cap, self.head_dim), dtype=self.dtype)
        new_v_buf = np.empty((self.kv_heads, new_cap, self.head_dim), dtype=self.dtype)
        if self.len > 0:
            new_k_buf[:, : self.len, :] = self.k[:, : self.len, :]
            new_v_buf[:, : self.len, :] = self.v[:, : self.len, :]
        self.k = new_k_buf
        self.v = new_v_buf
        self.capacity = new_cap

    def trim(self, first_query: int) -> None:
        """Drop the keys no query at ``first_query`` or later can see (a windowed cache):
        those before ``first_query - window + 1``, rounded down to a multiple of 8. They go
        a block at a time (when a quarter window or more can go), so the move is paid
        once per many tokens, and the buffer stays about a window long."""
        if self.window is None:
            return
        keep = max(0, first_query - self.window + 1) // LANES * LANES
        drop = keep - self.start
        if drop < max(LANES, self.window // 4):
            return
        n = self.len - drop
        self.k[:, :n] = self.k[:, drop : drop + n].copy()
        self.v[:, :n] = self.v[:, drop : drop + n].copy()
        self.start, self.len = keep, n
        if self.capacity > 2 * max(n, 256) + self.window:  # a long prompt's buffer, given back
            self._resize(max(n, 256) + self.window)

    def prefix(self, n: int) -> "KVCache":
        """A copy holding the positions before ``n`` (``start <= n <= end``)."""
        if not self.start <= n <= self.end:
            raise ValueError(f"positions {self.start}..{self.end} do not hold a prefix of {n}")
        out = KVCache(
            self.kv_heads,
            self.head_dim,
            initial_capacity=max(256, 2 * (n - self.start)),
            dtype=self.dtype,
            window=self.window,
        )
        out.start = self.start
        out.update(self.k[:, : n - self.start], self.v[:, : n - self.start])
        return out


LANES = 8  # hostmath's lane count: a windowed cache drops keys in multiples of it


def truncate_cache(cache, length: int):
    """The cache holding only its first ``length`` positions (speculative decoding drops the
    keys and values of draft tokens that were not accepted)."""
    if isinstance(cache, KVCache):
        if not cache.start <= length <= cache.end:
            raise ValueError(
                f"cannot truncate a cache of positions {cache.start}..{cache.end} to {length}"
            )
        cache.len = length - cache.start
        return cache
    if isinstance(cache, dict):
        return {"K": cache["K"][:, :length], "V": cache["V"][:, :length]}
    if cache is None and length == 0:
        return None
    raise TypeError(f"not a KV cache: {type(cache).__name__}")


def _ensure_kv_cache(
    cache, kh: np.ndarray, vh: np.ndarray, window: int | None = None, pos_offset: int = 0
) -> tuple[np.ndarray, np.ndarray, object]:
    """Helper to support either a KVCache instance, a dict {'K': ..., 'V': ...}, or None.
    A new cache gets ``window`` (a sliding window layer's: it drops the keys its queries
    can no longer see, KVCache.trim, before the queries at ``pos_offset`` run)."""
    if isinstance(cache, KVCache):
        cache.trim(pos_offset)
        k_active, v_active = cache.update(kh, vh)
        return k_active, v_active, cache

    if isinstance(cache, dict):
        kh_full = np.concatenate([cache["K"], kh], axis=1)
        vh_full = np.concatenate([cache["V"], vh], axis=1)
        return kh_full, vh_full, {"K": kh_full, "V": vh_full}

    # Initial token prefill when cache is requested
    c = KVCache(
        kh.shape[0],
        kh.shape[2],
        initial_capacity=max(256, kh.shape[1] * 2),
        window=window if _KV_WINDOW else None,
    )
    k_active, v_active = c.update(kh, vh)
    return k_active, v_active, c


# RAILNET_KV_WINDOW=0 keeps every key of every layer (the same bits, more memory and work)
_KV_WINDOW = os.environ.get("RAILNET_KV_WINDOW", "1") != "0"


# ── Mathematical Primitives ──────────────────────────────────────────────────


def rms_norm(x: np.ndarray, w: np.ndarray, ctx: TransformerContext) -> np.ndarray:
    """RMSNorm with support for standard (w) or centered (1+w) scaling."""
    # np.mean's own reduction and division, without its wrapper (the same bits)
    var = np.add.reduce(x * x, axis=-1, keepdims=True) / x.shape[-1]
    scale = (1.0 + w) if ctx.norm_offset != 0.0 else w
    return x * (1.0 / np.sqrt(var + ctx.eps)) * scale


def rotate_half(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return np.concatenate([-x2, x1], axis=-1)


def gelu_tanh(x: np.ndarray, mul: np.ndarray | None = None) -> np.ndarray:
    """0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), the cube as x * x * x, as
    PyTorch's tanh GELU computes it: numpy's x**3 is a pow() call per element, 40x slower
    (2.5 s of a 256-token prefill of Gemma3 1B; the bits differ by an ulp or so). Times
    ``mul`` (the up projection) when given. Float64: the host's (railnet/hostmath.py), in
    the expression's order, one native pass over the (tokens, 6912) gate."""
    if x.dtype != np.float64:  # the expression's own type promotion
        c = np.sqrt(2.0 / np.pi)
        out = 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x * x * x))))
        return out if mul is None else out * mul
    return hostmath.gelu_tanh(x, mul)


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU (Swish) activation: x * sigmoid(x)."""
    exp = hostmath.exp if x.dtype == np.float64 else np.exp
    return x / (1.0 + exp(-np.clip(x, -60.0, 60.0)))


def softmax_last(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.float64:  # the host's: its sum unchanged by keys masked at a row's end
        return hostmath.softmax(x)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def softcap(x: np.ndarray, cap: float | None) -> np.ndarray:
    """Gemma2/3 logit softcapping: cap * tanh(x / cap) (no-op when cap is falsy)."""
    if not cap:
        return x
    tanh = hostmath.tanh if np.asarray(x).dtype == np.float64 else np.tanh
    return cap * tanh(x / cap)


def causal_mask(
    scores,
    seq: int,
    kv_len: int,
    pos_offset: int,
    sliding_window: int | None = None,
    kv_start: int = 0,
):
    """Block each query's future keys and, with a window, the keys before it; the keys are
    positions ``kv_start`` .. ``kv_start + kv_len - 1`` (a windowed cache's held keys)."""
    # nothing to block -- every key at or before the first query, none out of the window
    # (a one-token decode step): the scores as they are, as np.where would give them
    if kv_start + kv_len - 1 <= pos_offset and (
        not sliding_window or pos_offset + seq - 1 - sliding_window < kv_start
    ):
        return scores
    qi = pos_offset + np.arange(seq)[:, None]
    kj = kv_start + np.arange(kv_len)[None, :]
    blocked = kj > qi
    if sliding_window:
        blocked |= kj <= qi - sliding_window
    return np.where(blocked, -np.inf, scores)


def rope_cos_sin(
    positions,
    ctx: TransformerContext,
    base: float | None = None,
    rope_scaling: dict | None = None,
):
    """Compute cos and sin rotary embeddings with optional Meta Llama 3 frequency scaling.

    The last few results are kept on ``ctx`` (read-only): every layer of a step asks for
    the same positions, with one of a model's one or two bases -- for each sequence of a
    serving step, at its own positions."""
    if base is None:
        base = ctx.rope_base(0)
    pos = np.atleast_1d(np.asarray(positions, dtype=np.float64))
    # the scaling of this base's table: the context's (a model with two bases may scale
    # one of them only -- Gemma3's global layers), unless given; a context without
    # rope_scaling_for (a bare one with head_dim and rope_base) has none
    scaling_for = getattr(ctx, "rope_scaling_for", None)
    scaling = rope_scaling or (scaling_for(float(base)) if scaling_for is not None else None)
    key = (float(base), ctx.head_dim, repr(scaling), pos.tobytes())
    cache = ctx.__dict__.setdefault("_rope_cache", {})
    hit = cache.get(key)
    if hit is not None:
        return hit
    if len(cache) >= 64:
        cache.clear()
    cos, sin = _rope_cos_sin(pos, ctx.head_dim, base, scaling)
    cos.setflags(write=False)
    sin.setflags(write=False)
    cache[key] = (cos, sin)
    return cos, sin


def _rope_cos_sin(pos: np.ndarray, head_dim: int, base: float, scaling):

    half = np.arange(0, head_dim, 2, dtype=np.float64)
    inv_freq = hostmath.power(base, -(half / head_dim))

    # linear scaling (Gemma3 4B's global layers): every frequency divided by the factor,
    # positions stretched by it
    if scaling and scaling.get("rope_type") == "linear":
        inv_freq = inv_freq / float(scaling["factor"])
    # Llama 3 RoPE frequency scaling if configured
    if scaling and scaling.get("rope_type") == "llama3":
        factor = float(scaling.get("factor", 32.0))
        low_freq_factor = float(scaling.get("low_freq_factor", 1.0))
        high_freq_factor = float(scaling.get("high_freq_factor", 4.0))
        old_context_len = float(scaling.get("original_max_position_embeddings", 8192))

        # wavelen = 2 * pi / freq
        wavelen = 2.0 * np.pi / inv_freq
        smooth = (old_context_len / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smooth = np.clip(smooth, 0.0, 1.0)
        inv_freq = (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq

    freqs = pos[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    sin, cos = hostmath.sincos(emb)
    return cos, sin


# ── Transformer Context Base & Implementations ───────────────────────────────


class Segments:
    """Several sequences' rows stacked into one block (continuous batching): sequence i's
    ``lengths[i]`` rows, the first at position ``offsets[i]``, with its own KV cache
    ``caches[i]``. Passed to ``forward_block`` as its cache, it runs every sequence's
    linears, norms and activations on all the rows at once -- each row on its own -- and
    each sequence's attention over its own cache, so every sequence's rows and cache come
    out as running it alone gives them, bit for bit (tests/unit/test_serving.py)."""

    __slots__ = ("lengths", "caches", "offsets")

    def __init__(self, lengths, caches, offsets):
        if not len(lengths) == len(caches) == len(offsets):
            raise ValueError("lengths, caches and offsets must have one entry per sequence")
        self.lengths = [int(n) for n in lengths]
        self.caches = list(caches)
        self.offsets = [int(p) for p in offsets]


class TransformerContext:
    """Base context specifying model architecture constants and forward wiring."""

    norm_offset: float = 0.0
    layer_norm_keys: tuple[str, ...] = ("input_layernorm", "post_attention_layernorm")
    bias_keys: tuple[str, ...] = ()
    embed_scale: float = 1.0

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.hidden = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg.get("num_key_value_heads", self.heads)
        self.head_dim = cfg.get("head_dim", self.hidden // self.heads)
        self.kv_groups = self.heads // self.kv_heads
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.q_scale = float(cfg.get("query_pre_attn_scalar", self.head_dim) ** -0.5)
        self.attn_softcap = cfg.get("attn_logit_softcapping")
        self.final_softcap = cfg.get("final_logit_softcapping")

    def rope_scaling_for(self, base: float) -> dict | None:
        """The rotary scaling of a table at ``base`` (one base: the model's ``rope_scaling``,
        e.g. Llama 3's)."""
        return getattr(self, "rope_scaling", None)

    def rope_base(self, layer_idx: int) -> float:
        return float(self.cfg.get("rope_theta", 10000.0))

    # With row_exact set, a chunk of new tokens attends one query row at a time, each row
    # against exactly the keys a one-token decode step at its position would see, in the
    # same shapes and memory layout: the chunk then gives the bits that feeding its tokens
    # one at a time gives (a whole-chunk matmul may round differently). Speculative
    # verification (railnet/runtime/speculative.py) sets it.
    row_exact: bool = False

    def attend(
        self,
        qh: np.ndarray,
        kh: np.ndarray,
        vh: np.ndarray,
        pos_offset: int,
        cap: float | None = None,
        sliding_window: int | None = None,
        kv_start: int = 0,
    ) -> np.ndarray:
        """Causal scaled dot-product attention of ``seq`` new queries (heads, seq, head_dim)
        over ``kv_len`` keys and values (kv_heads, kv_len, head_dim), the last ``seq`` of
        them the new tokens'. Query head h reads key/value head h // kv_groups: the
        kv_groups query heads of a key head go through one matrix product with it, so the
        cache is never copied per query head (np.repeat copied all of it every step)."""
        seq, kv_len = qh.shape[1], kh.shape[1]
        if self.row_exact and seq > 1:
            out = np.empty((qh.shape[0], seq, vh.shape[2]), dtype=np.result_type(qh, vh))
            for i in range(seq):
                n = kv_len - seq + i + 1  # the keys up to and including row i's token
                out[:, i : i + 1] = self.attend(
                    np.ascontiguousarray(qh[:, i : i + 1]),
                    np.ascontiguousarray(kh[:, :n]),
                    np.ascontiguousarray(vh[:, :n]),
                    pos_offset + i,
                    cap=cap,
                    sliding_window=sliding_window,
                    kv_start=kv_start,
                )
            return out
        heads, kvh = qh.shape[0], kh.shape[0]
        qg = np.ascontiguousarray(qh).reshape(kvh, (heads // kvh) * seq, qh.shape[2])
        exact = qg.dtype == kh.dtype == vh.dtype == np.float64  # else numpy's (BLAS) products
        if exact:
            scores = hostmath.attn_scores(qg, kh)
        else:
            scores = np.matmul(qg, kh.transpose(0, 2, 1))
        scores = scores.reshape(heads, seq, kv_len) * self.q_scale
        scores = softcap(scores, cap)
        scores = causal_mask(
            scores, seq, kv_len, pos_offset, sliding_window=sliding_window, kv_start=kv_start
        )
        probs = softmax_last(scores).reshape(kvh, (heads // kvh) * seq, kv_len)
        mixed = hostmath.attn_mix(probs, vh) if exact else np.matmul(probs, vh)
        return mixed.reshape(heads, seq, vh.shape[2])

    def attn_cap(self, layer_idx: int) -> float | None:
        """The attention logits' softcap at ``layer_idx`` (Gemma's; none by default)."""
        return None

    def attn_window(self, layer_idx: int) -> int | None:
        """The sliding window at ``layer_idx`` (Gemma's local layers; none by default)."""
        return None

    def qk_norm(self, qh: np.ndarray, kh: np.ndarray, norms: dict):
        """The per-head query and key norms (Gemma3's; none by default)."""
        return qh, kh

    def self_attention(self, q, k, v, norms: dict, cache, pos_offset: int, layer_idx: int):
        """A block's attention: its (seq, heads * head_dim) query, key and value rows ->
        (seq, heads * head_dim) and the cache that now holds this step's keys and values.
        With ``cache`` a ``Segments``, the rows are several sequences', each attending
        over its own cache at its own positions."""
        if isinstance(cache, Segments):
            outs, caches, start = [], [], 0
            for n, c, p in zip(cache.lengths, cache.caches, cache.offsets):
                rows = slice(start, start + n)
                o, c = self._attention_one(q[rows], k[rows], v[rows], norms, c, p, layer_idx)
                outs.append(o)
                caches.append(c)
                start += n
            if start != q.shape[0]:
                raise ValueError(f"segments of {start} rows for a block of {q.shape[0]}")
            return np.concatenate(outs), Segments(cache.lengths, caches, cache.offsets)
        return self._attention_one(q, k, v, norms, cache, pos_offset, layer_idx)

    def _attention_one(self, q, k, v, norms: dict, cache, pos_offset: int, layer_idx: int):
        seq = q.shape[0]
        qh = q.reshape(seq, self.heads, self.head_dim).transpose(1, 0, 2)
        kh = k.reshape(seq, self.kv_heads, self.head_dim).transpose(1, 0, 2)
        vh = v.reshape(seq, self.kv_heads, self.head_dim).transpose(1, 0, 2)
        qh, kh = self.qk_norm(qh, kh, norms)

        positions = pos_offset + np.arange(seq)
        cos, sin = rope_cos_sin(positions, self, base=self.rope_base(layer_idx))

        # Rotate at each token's own position before caching: a cached key must
        # keep the angle it was computed at. Rotating after the cache applied the
        # current step's angle to every past key. Rotation is elementwise, so in
        # a prefill this is bit-identical to rotating after np.repeat.
        qh = qh * cos[None] + rotate_half(qh) * sin[None]
        kh = kh * cos[None] + rotate_half(kh) * sin[None]

        # Always go through the cache: a None cache starts one here, so the
        # prefill's keys/values reach the decode steps. Guarding this with
        # `cache is not None` left every decode step attending to itself only.
        window = self.attn_window(layer_idx)
        kh, vh, cache = _ensure_kv_cache(cache, kh, vh, window=window, pos_offset=pos_offset)

        ctx_out = self.attend(
            qh,
            kh,
            vh,
            pos_offset,
            cap=self.attn_cap(layer_idx),
            sliding_window=window,
            kv_start=getattr(cache, "start", 0),
        )
        return ctx_out.transpose(1, 0, 2).reshape(seq, self.heads * self.head_dim), cache

    def forward_block(
        self,
        h: np.ndarray,
        norms: dict,
        lin,
        cache=None,
        pos_offset: int = 0,
        layer_idx: int = 0,
        biases: dict | None = None,
    ) -> tuple[np.ndarray, object]:
        raise NotImplementedError


class GemmaContext(TransformerContext):
    """Gemma3 transformer architecture specification."""

    norm_offset = 1.0
    layer_norm_keys = (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "q_norm",
        "k_norm",
    )

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.rope_local_base = float(cfg.get("rope_local_base_freq", 10000.0))
        self.rope_global_base = float(cfg.get("rope_theta", self.rope_local_base))
        self.rope_scaling = cfg.get("rope_scaling")  # the global layers' (linear on 4B)
        self.sliding_window = cfg.get("sliding_window")
        # Which layers attend globally: newer configs (Gemma3 270M, transformers >= 4.53) list
        # them in ``layer_types`` and keep the pattern only as ``_sliding_window_pattern``;
        # older ones (Gemma3 1B) give ``sliding_window_pattern``. Missing all three, every
        # layer is global.
        lt = cfg.get("layer_types")
        self.layer_types = [str(x) for x in lt] if isinstance(lt, list) and lt else None
        self.sliding_window_pattern = int(
            cfg.get("sliding_window_pattern") or cfg.get("_sliding_window_pattern") or 0
        )
        # Gemma3 casts the normalizer sqrt(hidden) to BF16
        self.embed_scale = float(
            bf16_array_to_float32(
                fp32_array_to_bf16_bits(np.array([self.hidden**0.5], dtype=np.float32))
            )[0]
        )

    def is_global_layer(self, layer_idx: int) -> bool:
        if self.layer_types is not None and 0 <= layer_idx < len(self.layer_types):
            return self.layer_types[layer_idx] != "sliding_attention"
        if not self.sliding_window_pattern:
            return True
        return (layer_idx + 1) % self.sliding_window_pattern == 0

    def rope_base(self, layer_idx: int) -> float:
        return self.rope_global_base if self.is_global_layer(layer_idx) else self.rope_local_base

    def attn_cap(self, layer_idx: int) -> float | None:
        return self.attn_softcap

    def rope_scaling_for(self, base: float) -> dict | None:
        """Gemma3 scales only its global layers' rotary (``rope_scaling``, e.g. linear x8 on
        Gemma3 4B); the local layers' base keeps its frequencies."""
        return self.rope_scaling if base == self.rope_global_base else None

    def attn_window(self, layer_idx: int) -> int | None:
        return None if self.is_global_layer(layer_idx) else self.sliding_window

    def qk_norm(self, qh: np.ndarray, kh: np.ndarray, norms: dict):
        return rms_norm(qh, norms["q_norm"], self), rms_norm(kh, norms["k_norm"], self)

    def forward_block(
        self,
        h: np.ndarray,
        norms: dict,
        lin,
        cache=None,
        pos_offset: int = 0,
        layer_idx: int = 0,
        biases: dict | None = None,
    ) -> tuple[np.ndarray, object]:
        residual = h

        hn = rms_norm(h, norms["input_layernorm"], self)
        q = lin("q_proj", hn)
        k = lin("k_proj", hn)
        v = lin("v_proj", hn)

        attn_out, cache = self.self_attention(q, k, v, norms, cache, pos_offset, layer_idx)
        o = lin("o_proj", attn_out)

        # Gemma sandwich norm
        o = rms_norm(o, norms["post_attention_layernorm"], self)
        h = residual + o
        residual = h

        hff = rms_norm(h, norms["pre_feedforward_layernorm"], self)
        g = lin("gate_proj", hff)
        u = lin("up_proj", hff)
        prod = gelu_tanh(g, u)  # gelu(g) * u
        d = lin("down_proj", prod)

        h = rms_norm(d, norms["post_feedforward_layernorm"], self)
        h = residual + h

        return h, cache


class LlamaContext(TransformerContext):
    """Llama-3 / Llama-3.2 transformer architecture specification."""

    norm_offset = 0.0
    layer_norm_keys = ("input_layernorm", "post_attention_layernorm")
    embed_scale = 1.0

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.rope_theta = float(cfg.get("rope_theta", 500000.0))
        self.rope_scaling = cfg.get("rope_scaling")

    def rope_base(self, layer_idx: int) -> float:
        return self.rope_theta

    def forward_block(
        self,
        h: np.ndarray,
        norms: dict,
        lin,
        cache=None,
        pos_offset: int = 0,
        layer_idx: int = 0,
        biases: dict | None = None,
    ) -> tuple[np.ndarray, object]:
        residual = h

        # 1. Pre-attention norm
        hn = rms_norm(h, norms["input_layernorm"], self)

        # 2. QKV projection
        q = lin("q_proj", hn)
        k = lin("k_proj", hn)
        v = lin("v_proj", hn)

        attn_out, cache = self.self_attention(q, k, v, norms, cache, pos_offset, layer_idx)
        o = lin("o_proj", attn_out)

        # Standard pre-norm residual connection
        h = residual + o
        residual = h

        # 3. MLP with SwiGLU: silu(gate) * up -> down
        hff = rms_norm(h, norms["post_attention_layernorm"], self)
        g = lin("gate_proj", hff)
        u = lin("up_proj", hff)
        prod = silu(g) * u
        d = lin("down_proj", prod)

        h = residual + d
        return h, cache


class QwenContext(TransformerContext):
    """Qwen-2 / Qwen-2.5 transformer architecture specification."""

    norm_offset = 0.0
    layer_norm_keys: tuple[str, ...] = ("input_layernorm", "post_attention_layernorm")
    bias_keys: tuple[str, ...] = ("q_proj", "k_proj", "v_proj")
    embed_scale = 1.0

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))

    def rope_base(self, layer_idx: int) -> float:
        return self.rope_theta

    def forward_block(
        self,
        h: np.ndarray,
        norms: dict,
        lin,
        cache=None,
        pos_offset: int = 0,
        layer_idx: int = 0,
        biases: dict | None = None,
    ) -> tuple[np.ndarray, object]:
        residual = h

        # 1. Pre-attention norm
        hn = rms_norm(h, norms["input_layernorm"], self)

        # 2. QKV projection with optional bias
        q = lin("q_proj", hn)
        k = lin("k_proj", hn)
        v = lin("v_proj", hn)

        if biases:
            if "q_proj" in biases:
                q = q + biases["q_proj"]
            if "k_proj" in biases:
                k = k + biases["k_proj"]
            if "v_proj" in biases:
                v = v + biases["v_proj"]

        attn_out, cache = self.self_attention(q, k, v, norms, cache, pos_offset, layer_idx)
        o = lin("o_proj", attn_out)

        # Standard residual connection
        h = residual + o
        residual = h

        # 3. MLP with SwiGLU
        hff = rms_norm(h, norms["post_attention_layernorm"], self)
        g = lin("gate_proj", hff)
        u = lin("up_proj", hff)
        prod = silu(g) * u
        d = lin("down_proj", prod)

        h = residual + d
        return h, cache


class Qwen3Context(QwenContext):
    """Qwen-3 (dense): Qwen-2's block without the q / k / v biases, and an RMSNorm over each
    query and key head (``q_norm`` / ``k_norm``: the weight times the normed head, no offset)
    before the rotary -- the order of Hugging Face's Qwen3Attention."""

    layer_norm_keys = ("input_layernorm", "post_attention_layernorm", "q_norm", "k_norm")
    bias_keys = ()

    def qk_norm(self, qh: np.ndarray, kh: np.ndarray, norms: dict):
        return rms_norm(qh, norms["q_norm"], self), rms_norm(kh, norms["k_norm"], self)


# ── Context Factory ─────────────────────────────────────────────────────────


def create_context(config: dict) -> TransformerContext:
    """Factory creating the appropriate TransformerContext based on model config."""
    model_type = str(config.get("model_type", "")).lower()

    if "gemma" in model_type:
        return GemmaContext(config)
    if "llama" in model_type or model_type == "mistral":  # Mistral: Llama's block
        if model_type == "mistral" and config.get("sliding_window"):
            raise NotImplementedError("a Mistral with a sliding window is not supported")
        return LlamaContext(config)
    if model_type.startswith("qwen3"):
        if "moe" in model_type:
            raise NotImplementedError("Qwen3 mixture-of-experts models are not supported")
        return Qwen3Context(config)
    if "qwen" in model_type:
        return QwenContext(config)

    # Heuristic architecture detection
    if "rope_local_base_freq" in config or "query_pre_attn_scalar" in config:
        return GemmaContext(config)
    if "rope_scaling" in config or float(config.get("rope_theta", 0)) == 500000.0:
        return LlamaContext(config)
    if float(config.get("rope_theta", 0)) == 1000000.0:
        return QwenContext(config)

    # Default to Llama-style decoder
    return LlamaContext(config)


def block_forward(
    h,
    norms,
    lin,
    ctx: TransformerContext,
    cache=None,
    pos_offset=0,
    layer_idx=0,
    biases=None,
):
    """Polymorphic layer forward function forwarding to ctx.forward_block."""
    return ctx.forward_block(
        h,
        norms,
        lin,
        cache=cache,
        pos_offset=pos_offset,
        layer_idx=layer_idx,
        biases=biases,
    )
