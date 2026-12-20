"""Exact checksums for a linear layer's integer sums (Freivalds' check, modular).

The exact tile computes, per output j, the integer S_j = sum_r G_jr * sig_r * 2^k_r, which
equals sum_i W_ij x_i exactly: W_ij is the weight as an integer at the layer's rail scale
(a signed sum of at most three rails) and x_i the block-fixed activation. Only then does it
round, once, to float32. Because S is exact, a random linear combination of the outputs can
be checked against the same combination of the inputs with *equality*, not a tolerance:

    sum_j u_j S_j  ==  sum_i w_i x_i   (mod p),   w_i = sum_j u_j W_ij   (precomputed)

per token: n + m multiply-adds modulo p, against Stage A's ~1.9 m n additions. A float
accelerator cannot do this: its outputs carry rounding, so its checks need thresholds.

Two checks run with different primes p (2^31 - 1, a Mersenne prime, and 2^31 - 19) and
independent random u in [1, p). Guarantees:

- an error in one output, e != 0 with |e| < p1 * p2 (~2^62), is always detected; a single
  bit flip anywhere in S or in one Stage A accumulator (e = +/-2^b * sig * 2^k) is always
  detected, whatever its size, since 2^b and sig < 2^8 share no factor with either prime;
- errors in several outputs escape a check only if sum_j u_j e_j = 0 mod p: probability at
  most 1/p over u per check (Freivalds), about 2^-62 for both.

What it covers: Stage A, Stage B's exact sum, route and rail reads, the activations as the
tiles received them (when the input side uses the broadcaster's copy). The final rounding to
float32 is checked apart, by rounding the checked S again (``rounding_mismatches``). Not
covered: the host's activation conversion (both sides use its output), and everything
outside the linear layers.
"""

from __future__ import annotations

import numpy as np

PRIMES = (2**31 - 1, 2**31 - 19)


def _rail_values_mod(rails_bits, fmt: str, exp_base: int | None, p: int) -> np.ndarray:
    from railnet.runtime.bf16_tile_model import rail_exp_base, rail_parts

    base = rail_exp_base(rails_bits, fmt) if exp_base is None else exp_base
    return np.array([(sig << k) % p for sig, k in rail_parts(rails_bits, base, fmt)], np.int64)


def _route_values_mod(routes, rail_mod: np.ndarray, p: int) -> np.ndarray:
    """Each route id's weight value (sum of +/- rail values) modulo p, indexed by id."""
    items = (
        [(int(k), v) for k, v in routes.items()] if isinstance(routes, dict) else enumerate(routes)
    )
    items = list(items)
    out = np.zeros(max(k for k, _ in items) + 1, np.int64)
    for k, terms in items:
        out[k] = sum(int(s) * int(rail_mod[r]) for r, s in terms) % p
    return out


class LayerChecksum:
    """Precomputed checksum vectors for one linear layer (route-id form)."""

    def __init__(
        self,
        route_ids,
        routes,
        rails_bits,
        fmt: str = "bf16",
        exp_base: int | None = None,
        primes=PRIMES,
        seed: int | None = None,
        row_chunk: int = 256,
    ):
        ids = np.asarray(route_ids)
        if ids.ndim != 2:
            raise ValueError("route_ids must be (outputs, inputs)")
        self.m, self.n = ids.shape
        self.primes = tuple(int(p) for p in primes)
        rng = np.random.default_rng(seed)
        self.u, self.w, self.rail_mod = [], [], []
        for p in self.primes:
            rail_mod = _rail_values_mod(rails_bits, fmt, exp_base, p)
            V = _route_values_mod(routes, rail_mod, p)
            u = np.asarray(rng.integers(1, p, size=self.m, dtype=np.int64))
            w = np.zeros(self.n, np.int64)
            for j0 in range(0, self.m, row_chunk):
                J = slice(j0, j0 + row_chunk)
                # products < 2^62; a chunk sums to < row_chunk * 2^31 < 2^63
                w = (w + ((u[J, None] * V[ids[J]]) % p).sum(axis=0)) % p
            self.u.append(u)
            self.w.append(w)
            self.rail_mod.append(rail_mod)

    def input_side(self, x_int) -> list[np.ndarray]:
        """sum_i w_i x_i mod p, per prime; x (n,) or (n, B) -> arrays of shape () or (B,)."""
        x = np.asarray(x_int, dtype=np.int64)
        if x.shape[0] != self.n:
            raise ValueError(f"expected {self.n} activations, got {x.shape[0]}")
        if np.abs(x).max(initial=0) >= 2**62:
            raise OverflowError("activations beyond the checker's range")
        out = []
        for p, w in zip(self.primes, self.w):
            xm = np.mod(x, p)
            prod = (w.reshape((-1,) + (1,) * (x.ndim - 1)) * xm) % p
            out.append(prod.sum(axis=0) % p)
        return out

    def output_side_from_S(self, S) -> list[np.ndarray]:
        """sum_j u_j S_j mod p from the exact integer sums (Python ints, any size); S is a
        sequence of m values, or of m sequences of B values."""
        out = []
        for p, u in zip(self.primes, self.u):
            Sm = np.array([[int(s) % p for s in np.atleast_1d(row)] for row in S], np.int64)
            out.append(((u[:, None] * Sm) % p).sum(axis=0) % p)
        return [o if np.ndim(S[0]) else o[0] for o in out]

    def output_side_from_G(self, G) -> list[np.ndarray]:
        """The same from Stage A's sums: G (m, rails) or (m, rails, B), int64."""
        G = np.asarray(G, dtype=np.int64)
        out = []
        for p, u, rm in zip(self.primes, self.u, self.rail_mod):
            Gm = np.mod(G, p)
            rmb = rm.reshape((1, -1) + (1,) * (G.ndim - 2))
            Sm = ((Gm * rmb) % p).sum(axis=1) % p  # (m,) or (m, B)
            ub = u.reshape((-1,) + (1,) * (G.ndim - 2))
            out.append(((ub * Sm) % p).sum(axis=0) % p)
        return out

    def verify_G(self, x_int, G) -> np.ndarray | bool:
        """True where every check holds (per token for a batch)."""
        a, b = self.input_side(x_int), self.output_side_from_G(G)
        ok = np.ones(np.shape(a[0]), bool)
        for ai, bi in zip(a, b):
            ok &= np.asarray(ai) == np.asarray(bi)
        return bool(ok) if ok.ndim == 0 else ok

    def verify_S(self, x_int, S) -> np.ndarray | bool:
        a, b = self.input_side(x_int), self.output_side_from_S(S)
        ok = np.ones(np.shape(a[0]), bool)
        for ai, bi in zip(a, b):
            ok &= np.asarray(ai) == np.asarray(bi)
        return bool(ok) if ok.ndim == 0 else ok


def exact_S(G, rails_bits, fmt: str = "bf16", exp_base: int | None = None) -> list[int]:
    """The exact integer sums S_j (Python ints) from G, as Stage B forms them."""
    from railnet.runtime.bf16_tile_model import rail_exp_base, rail_parts

    base = rail_exp_base(rails_bits, fmt) if exp_base is None else exp_base
    parts = rail_parts(rails_bits, base, fmt)
    out = []
    for row in np.asarray(G):
        out.append(sum(int(row[r]) * parts[r][0] << parts[r][1] for r in np.flatnonzero(row)))
    return out


def rounding_mismatches(S, y_bits) -> list[int]:
    """Outputs whose float32 bits are not S's one rounding (round to nearest even).

    The modular check vouches for the exact sums S; this vouches for what the tile hands on,
    y = RNE(S), by rounding again from the checked S (the RTL's ExactChecksumSerial with
    ``round_check``). Each S has one correct y, so any wrong y is found."""
    from railnet.runtime.bf16_tile_model import int_to_f32_bits

    y = np.asarray(y_bits, dtype=np.uint32).ravel()
    if len(y) != len(S):
        raise ValueError("one float32 result per exact sum")
    return [j for j, (s, b) in enumerate(zip(S, y)) if int_to_f32_bits(int(s)) != int(b)]


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for q in small:
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True
