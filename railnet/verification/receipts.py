"""Verifiable inference: a receipt that a generation ran the model's exact arithmetic.

The exact card computes every linear layer's output as one rounding of an exact integer:

    S_j = sum_i W_ij q_i       (W_ij: the BF16 weight as an integer at the tensor's scale,
                                q_i: the block-fixed activation; |S_j| < 2^127)
    y_j = round_to_float32(S_j) * 2^(e0 - rail_scale_exp) * scale_x

A *prover* (``prove``) runs a greedy generation on the exact card emulator and records
every S it computed, in order: the *receipt*. A *verifier* (``verify``) replays the same
generation without doing any matrix product. At each linear it

1. quantizes its own copy of the activations x to q (the host's code, bit-defined:
   railnet/hostmath.py),
2. takes the next claimed S from the receipt and checks it with Freivalds' equality,
   per prime p and per token,

       sum_j u_j S_j  ==  sum_i w_i q_i   (mod p),     w_i = sum_j u_j W_ij  (mod p),

   plus a range check |S_j| < 2^(b-1), b from the tensor's weights (``LinearKey.s_bits``),
3. derives y from S (one rounding, as the card) and goes on with the host's own norms,
   attention and activations.

At the end its own greedy tokens must be the receipt's. Per token and linear that is
O((n + m) P) operations modulo 31-bit primes against the n m of the product, and the
verifier holds no weight matrix -- only ``w`` (n numbers per prime and tensor) and the seed
of ``u``.

Soundness. Let a receipt claim S' for a token where the true sum is S, e = S' - S != 0.
Both pass the range check, so |e_j| <= 2^b. For one prime p and u uniform in [1, p)^m, the
check passes with probability at most 1/(p - 1) unless every e_j is a multiple of p.
A nonzero e divisible by the product of a set A of primes needs that product <= 2^b, so at
most ``k = max |A|`` primes can be beaten that way, and the rest pass together with
probability at most (p_min - 1)^-(P - k) (independent u per prime). ``soundness_bits``
returns that exponent. A cheating receipt -- a wrong S anywhere, a weight that is not the
model's, a different rounding, a token the model did not choose -- is rejected except with
that probability.

Two ways to choose u:

- designated verifier: u from a secret seed; ``make_key`` computes w once from the weights
  (one pass), and the key (seed and w: both secret -- w alone can determine u) verifies any
  number of receipts. A prover that sees verdicts can learn about u from rejections:
  make a new key after a rejection.
- public (Fiat--Shamir): u from the SHA-256 commitment of the receipt
  (``Receipt.commitment``), so anyone with the weights can check, with one pass over them
  per receipt (``verify(..., key=None)``), instead of re-running every token. The prover can
  grind (try many receipts until one passes), so more primes: 6 by default (~2^-124 with
  Qwen2.5-0.5B's widths).

What the receipt does not cover: the verifier recomputes everything outside the linear
layers itself (and reads the norms, biases and the embedding rows of its tokens from the
model file), so a receipt proves "these tokens are this model's greedy output for this
prompt on the exact path", for the host math version both sides run.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from railnet.runtime.bf16_tile_model import block_fixed, rail_scale_exp
from railnet.runtime.bf16w_card_emulator import (
    _TABLES,
    BANDS,
    Bf16wCardEmulator,
    exact_linear_s128,
    exponent_range,
    s128_to_f32_bits,
)
from railnet.verification.checksums import is_prime

VERSION = 1
_MAGIC = b"RNRECEIPT1\0"


def primes_below(limit: int, count: int) -> tuple[int, ...]:
    """The ``count`` largest primes below ``limit``, largest first."""
    out: list[int] = []
    n = limit - 1
    while len(out) < count:
        if is_prime(n):
            out.append(n)
        n -= 1
    return tuple(out)


PRIME_POOL = primes_below(2**31, 8)
DESIGNATED_PRIMES = PRIME_POOL[:4]
PUBLIC_PRIMES = PRIME_POOL[:6]


class VerificationError(Exception):
    """The receipt does not check: the message says where."""


def model_digest(model_file: str) -> str:
    """SHA-256 of the model file (hex): which weights a receipt or key is for."""
    h = hashlib.sha256()
    with open(model_file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def linear_tensor_names(model_file: str) -> list[str]:
    """The 2-D 16-bit float tensors of a safetensors file: the linears (and the embedding,
    which is the tied LM head)."""
    from railnet.safetensors_reader import FLOAT16_FORMATS

    with open(model_file, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    names = []
    for name, meta in header.items():
        if name == "__metadata__" or len(meta.get("shape", ())) != 2:
            continue
        if meta.get("dtype") in FLOAT16_FORMATS:
            names.append(name)
    return sorted(names)


def challenge(seed: bytes, name: str, p: int, m: int) -> np.ndarray:
    """u for tensor ``name`` and prime p: m values in [1, p), SHAKE-256 of (seed, name, p)
    reduced from 64 bits (bias below 2^-32)."""
    raw = hashlib.shake_256(seed + b"\0" + name.encode() + b"\0" + str(p).encode()).digest(8 * m)
    v = np.frombuffer(raw, dtype="<u8")
    return (v % np.uint64(p - 1)).astype(np.int64) + 1


# ---------------------------------------------------------------------------------------
# keys


@dataclass
class LinearKey:
    """What the verifier holds for one weight tensor: w = u W (mod p) per prime, (P, n);
    the tensor's exponent base e0; and b, a bound |S| < 2^(b-1) of every exact sum."""

    name: str
    fmt: str
    e0: int
    out_f: int
    in_f: int
    s_bits: int
    w: np.ndarray


def _native_key_fn():
    import ctypes

    from railnet.runtime.bf16w_card_emulator import _native_symbol

    v, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    return _native_symbol(
        "railnet_freivalds_key", [v, i64, i64, i32, i32, i32, v, v, i32, v, v, i32]
    )


def _native_residues_fn():
    import ctypes

    from railnet.runtime.bf16w_card_emulator import _native_symbol

    v, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    return _native_symbol("railnet_receipt_sum_residues", [v, v, i64, i64, v, v, i32, v, i32])


def linear_key(
    name: str,
    bits: np.ndarray,
    fmt: str,
    seed: bytes,
    primes: tuple[int, ...],
    act_w: int = 32,
    native: bool | None = None,
) -> LinearKey:
    """``LinearKey`` of weight bits (out, in): one pass over the weights.

    Native (``railnet_freivalds_key``): every pattern's weight value modulo each prime from
    a table, products accumulated in 128 bits. Reference (``native=False``): the weights in
    bands of BANDS[fmt] binades as in exact_linear_f32 (a band's values below 2^23), u in
    16-bit halves; every band x half product is an exact float64 sum (rows in chunks of at
    most 8192: below 2^52), reduced modulo each prime and scaled by 2^(band - e0). Both
    give the same key (tests)."""
    sig_t, eeff_t, live_t = _TABLES[fmt][:3]
    bits = np.ascontiguousarray(bits, dtype=np.uint16)
    out_f, in_f = bits.shape
    P = len(primes)
    e0, e1 = exponent_range(bits, fmt)
    if e1 == 0:  # all zero: every S is 0
        return LinearKey(name, fmt, 0, out_f, in_f, 1, np.zeros((P, in_f), np.int64))
    U = np.stack([challenge(seed, name, p, out_f) for p in primes])  # (P, out)
    from railnet.runtime.bf16_tile_model import RAIL_FORMATS

    mant, expb, _ = RAIL_FORMATS[fmt]
    fn = _native_key_fn() if native is not False and e1 - e0 <= 62 - mant else None
    if native and fn is None:
        raise RuntimeError("the native key builder is not available for this tensor")
    if fn is not None:
        w = np.empty((P, in_f), dtype=np.int64)
        l1 = np.zeros(2, dtype=np.uint64)
        pr = np.ascontiguousarray(primes, dtype=np.int64)
        Uc = np.ascontiguousarray(U)
        status = fn(
            bits.ctypes.data, out_f, in_f, mant, expb, e0, Uc.ctypes.data, pr.ctypes.data, P,
            w.ctypes.data, l1.ctypes.data, 0,
        )  # fmt: skip
        if status != 0:
            raise RuntimeError(f"railnet_freivalds_key returned error code {status}")
        l1_max = int(l1[0]) + (int(l1[1]) << 64)
    else:
        w, l1_max = _linear_key_reference(bits, fmt, U, primes, e0, e1)
    # |S_j| <= sum_i |W_ij| |q_i| <= (largest row sum of |W|) * max |q|
    bound = l1_max * ((1 << (act_w - 1)) - 1)
    # a sum is at most 128 bits wide (the prover's kernel refuses wider ones)
    return LinearKey(name, fmt, e0, out_f, in_f, min(bound.bit_length() + 1, 128), w)


def _linear_key_reference(bits, fmt, U, primes, e0, e1) -> tuple[np.ndarray, int]:
    sig_t, eeff_t, live_t = _TABLES[fmt][:3]
    out_f, in_f = bits.shape
    P = len(primes)
    band = BANDS[fmt]
    pr = np.array(primes, dtype=np.int64)[:, None]
    luts = []
    for lo in range(e0, e1 + 1, band):
        in_band = live_t & (eeff_t >= lo) & (eeff_t < lo + band)
        lut = np.where(in_band, sig_t * np.exp2(np.where(in_band, eeff_t - lo, 0)), 0.0)
        scale = np.array([pow(2, lo - e0, int(p)) for p in primes], dtype=np.int64)[:, None]
        luts.append((lo, lut, scale))
    w = np.zeros((P, in_f), dtype=np.int64)
    c16 = np.array([(1 << 16) % int(p) for p in primes], dtype=np.int64)[:, None]
    l1_max = 0
    R = max(1, min(8192, (1 << 25) // max(in_f, 1)))
    for r0 in range(0, out_f, R):
        bc = bits[r0 : r0 + R]
        uc = U[:, r0 : r0 + R]
        us = np.concatenate([uc & 0xFFFF, uc >> 16]).astype(np.float64)  # (2P, rows)
        row_l1 = np.zeros(len(bc), dtype=object)
        for lo, lut, scale in luts:
            wb = lut.take(bc)  # (rows, in), |values| < 2^23
            part = (us @ wb).astype(np.int64)  # exact: |sum| < 2^16 * 2^23 * 2^13 = 2^52
            c = (part[:P] % pr + (part[P:] % pr) * c16) % pr
            w = (w + c * scale) % pr
            rows = np.abs(wb).sum(axis=1).astype(np.int64).astype(object)  # exact, < 2^36
            row_l1 = row_l1 + rows * (1 << (lo - e0))
        l1_max = max(l1_max, max(row_l1.flat, default=0))
    return w, int(l1_max)


@dataclass
class VerifierKey:
    """A verifier's key: the model it is for, the primes, the seed of u and every tensor's
    ``LinearKey``. In designated mode all of it is secret."""

    model: str
    act_w: int
    primes: tuple[int, ...]
    seed: bytes
    linears: dict = field(default_factory=dict)
    setup_seconds: float = 0.0

    def nbytes(self) -> int:
        return sum(k.w.nbytes for k in self.linears.values())

    def save(self, path) -> None:
        meta = {
            "version": VERSION,
            "model": self.model,
            "act_w": self.act_w,
            "primes": list(self.primes),
            "seed": self.seed.hex(),
            "linears": [
                [k.name, k.fmt, k.e0, k.out_f, k.in_f, k.s_bits] for k in self.linears.values()
            ],
        }
        arrays = {f"w{i}": k.w for i, k in enumerate(self.linears.values())}
        np.savez(path, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)

    @classmethod
    def load(cls, path) -> VerifierKey:
        z = np.load(path)
        meta = json.loads(bytes(z["meta"]).decode())
        if meta["version"] != VERSION:
            raise ValueError(f"key version {meta['version']}, expected {VERSION}")
        key = cls(meta["model"], meta["act_w"], tuple(meta["primes"]), bytes.fromhex(meta["seed"]))
        for i, (name, fmt, e0, out_f, in_f, s_bits) in enumerate(meta["linears"]):
            key.linears[name] = LinearKey(name, fmt, e0, out_f, in_f, s_bits, z[f"w{i}"])
        return key


def make_key(
    model_file: str,
    seed: bytes | None = None,
    primes: tuple[int, ...] = DESIGNATED_PRIMES,
    act_w: int = 32,
    names=None,
    digest: str | None = None,
) -> VerifierKey:
    """A verifier key for every linear tensor of ``model_file`` (one pass over the weights).
    ``seed``: None draws a secret one (designated verifier)."""
    from railnet.safetensors_reader import read_tensor_bits

    t0 = time.perf_counter()
    seed = secrets.token_bytes(32) if seed is None else seed
    key = VerifierKey(digest or model_digest(model_file), act_w, tuple(primes), seed)
    for name in names if names is not None else linear_tensor_names(model_file):
        raw, shape, fmt = read_tensor_bits(name, model_file=model_file)
        bits = np.asarray(raw, dtype=np.uint16).reshape(shape)
        key.linears[name] = linear_key(name, bits, fmt, seed, key.primes, act_w)
    key.setup_seconds = time.perf_counter() - t0
    return key


def soundness_bits(primes, s_bits: int) -> float:
    """-log2 of the bound on a wrong sum passing every prime's check (module docstring)."""
    ps = sorted(int(p) for p in primes)
    k, prod = 0, 1
    while k < len(ps) and prod * ps[k] <= 1 << s_bits:
        prod *= ps[k]
        k += 1
    free = len(ps) - k
    return free * float(np.log2(ps[0] - 1))


# ---------------------------------------------------------------------------------------
# receipts


@dataclass
class Receipt:
    """A greedy generation's claim: header (model, prompt, tokens, the linear calls in
    order) and every call's exact sums S = lo + hi * 2^64, (tokens, out) each."""

    header: dict
    s_lo: list = field(default_factory=list)
    s_hi: list = field(default_factory=list)

    def _header_bytes(self) -> bytes:
        return json.dumps(self.header, sort_keys=True, separators=(",", ":")).encode()

    def commitment(self) -> bytes:
        """SHA-256 over the header and every sum, in order."""
        h = hashlib.sha256(b"railnet-receipt-v1\0")
        hb = self._header_bytes()
        h.update(len(hb).to_bytes(8, "little") + hb)
        for lo, hi in zip(self.s_lo, self.s_hi, strict=True):
            h.update(np.ascontiguousarray(lo, dtype="<u8").tobytes())
            h.update(np.ascontiguousarray(hi, dtype="<i8").tobytes())
        return h.digest()

    def raw_nbytes(self) -> int:
        return sum(a.nbytes + b.nbytes for a, b in zip(self.s_lo, self.s_hi, strict=True))

    def to_bytes(self, level: int = 6) -> bytes:
        """The receipt as bytes: magic, header JSON, then every sum's low and high words
        concatenated in call order, each byte-shuffled (byte k of every word together) and
        zlib-compressed -- the high words are mostly sign bits."""
        hb = self._header_bytes()
        parts = [_MAGIC, len(hb).to_bytes(8, "little"), hb]
        for arrs, dt in ((self.s_lo, "<u8"), (self.s_hi, "<i8")):
            flat = np.concatenate([np.ascontiguousarray(a, dtype=dt).ravel() for a in arrs])
            z = zlib.compress(flat.view(np.uint8).reshape(-1, 8).T.tobytes(), level)
            parts += [len(z).to_bytes(8, "little"), z]
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> Receipt:
        """The receipt ``to_bytes`` wrote; ValueError for anything else."""
        try:
            return cls._decode(data)
        except ValueError:
            raise
        except Exception as e:  # zlib, JSON, shapes
            raise ValueError(f"malformed receipt: {e}") from e

    @classmethod
    def _decode(cls, data: bytes) -> Receipt:
        if not data.startswith(_MAGIC):
            raise ValueError("not a RailNet receipt")
        at = len(_MAGIC)
        n = int.from_bytes(data[at : at + 8], "little")
        header = json.loads(data[at + 8 : at + 8 + n].decode())
        at += 8 + n
        shapes = [(int(t), int(m)) for _name, t, m in header["calls"]]
        sizes = [t * m for t, m in shapes]
        out = []
        for dt in ("<u8", "<i8"):
            n = int.from_bytes(data[at : at + 8], "little")
            raw = np.frombuffer(zlib.decompress(data[at + 8 : at + 8 + n]), np.uint8)
            at += 8 + n
            if raw.size != 8 * sum(sizes):
                raise ValueError("the receipt's sums do not match its list of calls")
            flat = np.ascontiguousarray(raw.reshape(8, -1).T).view(dt).ravel()
            ends = np.cumsum(sizes)
            out.append(
                [flat[e - k : e].reshape(sh) for e, k, sh in zip(ends, sizes, shapes, strict=True)]
            )
        return cls(header, out[0], out[1])

    def save(self, path) -> None:
        with open(path, "wb") as f:
            f.write(self.to_bytes())

    @classmethod
    def load(cls, path) -> Receipt:
        with open(path, "rb") as f:
            return cls.from_bytes(f.read())


def public_seed(receipt: Receipt) -> bytes:
    """Fiat--Shamir: u's seed from the receipt's commitment."""
    return hashlib.sha256(b"railnet-receipt-v1/fiat-shamir\0" + receipt.commitment()).digest()


# ---------------------------------------------------------------------------------------
# the generation both sides run


def _block_fixed_rows(x: np.ndarray, act_w: int) -> tuple[np.ndarray, np.ndarray]:
    qs = [block_fixed(v, act_w) for v in x]
    return np.stack([a for a, _ in qs]), np.array([s for _, s in qs])[:, None]


def _card_values(f32: np.ndarray, e0: int, fmt: str, scales: np.ndarray) -> np.ndarray:
    """The card's float32 results as the host's float64 values (Bf16wCardEmulator.linear)."""
    return f32.astype(np.float64) * 2.0 ** (e0 - rail_scale_exp(fmt)) * scales


def lm_head_name(model) -> str:
    return model._lm_head.name


def greedy_tokens(model, card, prompt_ids, max_new_tokens: int, stop_ids=()) -> list[int]:
    """Greedy decoding with every linear, the LM head included, on ``card``: the token is
    the first index of the largest of the card's logits (after the model's softcap, if
    any). The prompt runs in one step."""
    from railnet.transformer import rms_norm, softcap

    model.attach_card(card)
    head = lm_head_name(model)
    caches: list = [None] * model.n_layers
    h, _ = model.run_layers(model.embed(list(prompt_ids)), caches, 0, backend="card")
    pos, out = len(prompt_ids), []
    for step in range(max_new_tokens):
        hn = rms_norm(h[-1:], model._final_norm, model.ctx)
        z = softcap(card.linear(head, hn), model.ctx.final_softcap)[0]
        t = int(np.argmax(z))
        out.append(t)
        if t in stop_ids or step == max_new_tokens - 1:
            break
        h, _ = model.run_layers(model.embed([t]), caches, pos, backend="card")
        pos += 1
    return out


# ---------------------------------------------------------------------------------------
# prover


class ProvingCard(Bf16wCardEmulator):
    """The exact card emulator, recording every linear call's exact sums."""

    def __init__(self, model_file: str, act_w: int = 32, cache: bool = True):
        super().__init__(model_file, act_w=act_w, cache=cache)
        self.calls: list = []

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        q, scales = _block_fixed_rows(x, self.act_w)
        w = self._weight_bits(name)
        fmt = "fp16" if w.dtype == np.float16 else "bf16"
        bits = w.view(np.uint16)
        if name not in self._e_range:
            self._e_range[name] = exponent_range(bits, fmt)
        f32, e0, lo, hi = exact_linear_s128(bits, q, fmt, e_range=self._e_range[name])
        self.calls.append((name, lo, hi))
        return _card_values(f32, e0, fmt, scales)


def prove(
    model,
    model_file: str,
    prompt_ids,
    max_new_tokens: int,
    stop_ids=(),
    act_w: int = 32,
    digest: str | None = None,
    card: ProvingCard | None = None,
) -> Receipt:
    """Run the greedy generation on the exact card emulator and return its receipt."""
    card = card or ProvingCard(model_file, act_w=act_w)
    card.calls = []
    tokens = greedy_tokens(model, card, prompt_ids, max_new_tokens, stop_ids)
    header = {
        "version": VERSION,
        "model": digest or model_digest(model_file),
        "act_w": act_w,
        "prompt": [int(t) for t in prompt_ids],
        "max_new_tokens": int(max_new_tokens),
        "stop_ids": sorted(int(t) for t in stop_ids),
        "tokens": tokens,
        "calls": [[name, int(lo.shape[0]), int(lo.shape[1])] for name, lo, _ in card.calls],
    }
    return Receipt(header, [lo for _, lo, _ in card.calls], [hi for _, _, hi in card.calls])


# ---------------------------------------------------------------------------------------
# verifier


def _check_range(lo: np.ndarray, hi: np.ndarray, b: int) -> np.ndarray:
    """Mask of sums S = lo + hi * 2^64 in [-2^(b-1), 2^(b-1))."""
    if b > 64:
        lim = 1 << (b - 65)
        return (hi >= -lim) & (hi < lim)
    slo = lo.view(np.int64)
    ok = hi == (slo >> 63)  # S fits in 64 bits
    if b < 64:
        ok &= (slo >= -(1 << (b - 1))) & (slo < 1 << (b - 1))
    return ok


def _halves(a: np.ndarray) -> np.ndarray:
    """int64 values below 2^31 in magnitude -> (low 16 bits, the rest), stacked first."""
    return np.stack([a & 0xFFFF, a >> 16])


def sum_residues(
    U: np.ndarray, lo: np.ndarray, hi: np.ndarray, b: int, primes, native: bool | None = None
) -> np.ndarray:
    """sum_j U[p, j] S[t, j] mod primes[p], (P, T), for sums S = lo + hi * 2^64 already
    checked to lie in [-2^(b-1), 2^(b-1)): S in n = ceil(b/16) 16-bit limbs (the top one signed) and U in
    16-bit halves, so every product is below 2^32 and one float64 matrix product sums them
    exactly (fewer than 2^20 outputs); only (P, T, n) numbers are then reduced modulo p."""
    T, m = lo.shape
    fn = _native_residues_fn() if native is not False else None
    if native and fn is None:
        raise RuntimeError("the native library has no railnet_receipt_sum_residues")
    if fn is not None:  # 128-bit accumulators: sum u * lo and sum u * hi, then mod p
        out = np.empty((len(primes), T), dtype=np.int64)
        lo_c = np.ascontiguousarray(lo, dtype=np.uint64)
        hi_c = np.ascontiguousarray(hi, dtype=np.int64)
        Uc = np.ascontiguousarray(U, dtype=np.int64)
        pr = np.ascontiguousarray(primes, dtype=np.int64)
        status = fn(
            lo_c.ctypes.data, hi_c.ctypes.data, T, m, Uc.ctypes.data, pr.ctypes.data,
            len(primes), out.ctypes.data, 0,
        )  # fmt: skip
        if status != 0:
            raise RuntimeError(f"railnet_receipt_sum_residues returned error code {status}")
        return out
    if m >= 1 << 20:
        raise ValueError("at most 2^20 outputs")
    n = max(1, -(-b // 16))
    slo = lo.view(np.int64)
    limbs = []
    for k in range(n):
        top = k == n - 1
        if k < 4:
            v = (slo >> (16 * k)) if top else ((lo >> np.uint64(16 * k)) & np.uint64(0xFFFF))
        else:
            v = (hi >> (16 * (k - 4))) if top else ((hi >> (16 * (k - 4))) & 0xFFFF)
        limbs.append(v.astype(np.float64).T)  # (m, T)
    L = np.stack(limbs, axis=2).reshape(m, T * n)  # (m, T * n)
    P = len(primes)
    A = (_halves(U).reshape(2 * P, m).astype(np.float64) @ L).astype(np.int64)  # exact
    A = A.reshape(2, P, T, n)
    pr = np.array(primes, dtype=np.int64)[:, None, None]
    c16 = np.array([(1 << 16) % int(p) for p in primes], dtype=np.int64)[:, None, None]
    r = (A[0] % pr + (A[1] % pr) * c16) % pr  # (P, T, n)
    pw = np.array([[pow(2, 16 * k, int(p)) for k in range(n)] for p in primes], np.int64)
    return ((r * pw[:, None, :]) % pr).sum(axis=2) % pr[:, :, 0]


def input_residues(w: np.ndarray, q: np.ndarray, primes) -> np.ndarray:
    """sum_i w[p, i] q[t, i] mod primes[p], (P, T): both in 16-bit halves (products below
    2^32, sums of at most 8192 below 2^45), one exact float64 matrix product."""
    P, n = w.shape
    if n > 8192:
        raise ValueError("at most 8192 inputs")
    B = _halves(w).reshape(2 * P, n).astype(np.float64) @ _halves(q).reshape(-1, n).T.astype(
        np.float64
    )  # (2P, 2T): exact
    T = q.shape[0]
    B = B.astype(np.int64).reshape(2, P, 2, T)
    pr = np.array(primes, dtype=np.int64)[:, None]
    pw = [np.array([pow(2, 16 * e, int(p)) for p in primes], np.int64)[:, None] for e in range(3)]
    out = np.zeros((P, T), dtype=np.int64)
    for a in range(2):
        for c in range(2):
            out = (out + (B[a, :, c] % pr) * pw[a + c]) % pr
    return out


def residues_reference(U, lo, hi, w, q, primes) -> tuple[np.ndarray, np.ndarray]:
    """Both sides of the check by Python integers (tests)."""
    from railnet.runtime.bf16w_card_emulator import join_s128

    S = join_s128(lo, hi)
    lhs = [
        [sum(int(u) * int(v) for u, v in zip(U[i], row, strict=True)) % p for row in S]
        for i, p in enumerate(primes)
    ]
    rhs = [
        [sum(int(a) * int(b) for a, b in zip(w[i], row, strict=True)) % p for row in q]
        for i, p in enumerate(primes)
    ]
    return np.array(lhs, np.int64), np.array(rhs, np.int64)


class VerifyingCard:
    """Answers the model's linear calls from a receipt, checking each one first."""

    def __init__(self, key: VerifierKey, receipt: Receipt):
        self.key, self.receipt = key, receipt
        self.k = 0
        self._u: dict = {}
        self.checked_sums = 0
        self.check_seconds = 0.0

    def _challenge(self, lk: LinearKey) -> np.ndarray:
        if lk.name not in self._u:
            self._u[lk.name] = np.stack(
                [challenge(self.key.seed, lk.name, p, lk.out_f) for p in self.key.primes]
            )  # (P, out)
        return self._u[lk.name]

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        calls = self.receipt.header["calls"]
        if self.k >= len(calls):
            raise VerificationError(f"the model calls {name} after the receipt's last call")
        rec_name = calls[self.k][0]
        if rec_name != name:
            raise VerificationError(f"call {self.k}: the receipt has {rec_name}, the model {name}")
        lk = self.key.linears.get(name)
        if lk is None:
            raise VerificationError(f"call {self.k}: no key for {name}")
        lo = np.asarray(self.receipt.s_lo[self.k], dtype=np.uint64)
        hi = np.asarray(self.receipt.s_hi[self.k], dtype=np.int64)
        T = x.shape[0]
        if lo.shape != (T, lk.out_f) or hi.shape != lo.shape:
            raise VerificationError(f"call {self.k} ({name}): sums of shape {lo.shape}")
        if x.shape[1] != lk.in_f:
            raise VerificationError(f"call {self.k} ({name}): {x.shape[1]} inputs")
        q, scales = _block_fixed_rows(x, self.key.act_w)
        bad = ~_check_range(lo, hi, lk.s_bits)
        if bad.any():
            t, j = map(int, np.argwhere(bad)[0])
            raise VerificationError(f"call {self.k} ({name}): sum [{t}, {j}] out of range")
        U = self._challenge(lk)
        lhs = sum_residues(U, lo, hi, lk.s_bits, self.key.primes)  # (P, T)
        rhs = input_residues(lk.w, q, self.key.primes)
        if not np.array_equal(lhs, rhs):
            p_i, t = map(int, np.argwhere(lhs != rhs)[0])
            raise VerificationError(
                f"call {self.k} ({name}): token {t} fails the check modulo {self.key.primes[p_i]}"
            )
        f32 = s128_to_f32_bits(lo, hi).view(np.float32)
        self.k += 1
        self.checked_sums += lo.size
        self.check_seconds += time.perf_counter() - t0
        return _card_values(f32, lk.e0, lk.fmt, scales)


def verify(
    model,
    receipt: Receipt,
    key: VerifierKey | None = None,
    model_file: str | None = None,
    primes: tuple[int, ...] = PUBLIC_PRIMES,
    digest: str | None = None,
) -> dict:
    """Check a receipt by replaying its generation; raises VerificationError if it does
    not check. ``key``: a designated verifier's key; None: public mode, the key made now
    from ``model_file`` with u from the receipt's commitment (one pass over the weights).
    Returns the tokens and the work done."""
    hdr = receipt.header
    if hdr.get("version") != VERSION:
        raise VerificationError(f"receipt version {hdr.get('version')}, expected {VERSION}")
    if len(receipt.s_lo) != len(hdr["calls"]) or len(receipt.s_hi) != len(hdr["calls"]):
        raise VerificationError("the receipt's sums do not match its list of calls")
    t0 = time.perf_counter()
    if key is None:
        if model_file is None:
            raise ValueError("public verification needs the model file")
        key = make_key(model_file, public_seed(receipt), primes, hdr["act_w"], digest=digest)
    setup = time.perf_counter() - t0
    if hdr["model"] != key.model:
        raise VerificationError("the receipt is for another model than the key")
    if hdr["act_w"] != key.act_w:
        raise VerificationError("the receipt's activation width is not the key's")
    card = VerifyingCard(key, receipt)
    t1 = time.perf_counter()
    tokens = greedy_tokens(model, card, hdr["prompt"], hdr["max_new_tokens"], hdr["stop_ids"])
    replay = time.perf_counter() - t1
    if card.k != len(hdr["calls"]):
        raise VerificationError(f"the receipt has {len(hdr['calls']) - card.k} calls too many")
    if tokens != hdr["tokens"]:
        raise VerificationError(f"the model's tokens are {tokens}, the receipt's {hdr['tokens']}")
    s_bits = max((k.s_bits for k in key.linears.values()), default=1)
    return {
        "tokens": tokens,
        "checked_sums": card.checked_sums,
        "setup_seconds": setup,
        "replay_seconds": replay,
        "check_seconds": card.check_seconds,
        "primes": len(key.primes),
        "max_s_bits": s_bits,
        "soundness_bits": soundness_bits(key.primes, s_bits),
    }


__all__ = [
    "DESIGNATED_PRIMES",
    "PUBLIC_PRIMES",
    "LinearKey",
    "ProvingCard",
    "Receipt",
    "VerificationError",
    "VerifierKey",
    "VerifyingCard",
    "greedy_tokens",
    "linear_key",
    "make_key",
    "model_digest",
    "primes_below",
    "prove",
    "public_seed",
    "soundness_bits",
    "verify",
]
