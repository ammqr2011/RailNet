"""Shared activation sums: Stage A's additions, compiled.

In a RailNet linear layer Stage A has no weight multiplications left. Output j's partial sum
for rail r is G_jr = sum_i c_ijr x_i with every c_ijr in {-1, 0, +1} (a weight is a signed sum
of at most three rails), and the x_i are integers (block-fixed activations). Integer addition
is associative, so any grouping of that sum gives the same G_jr, bit for bit. A pair of terms
(x_a, s x_b) that occurs in many (row, rail) groups can therefore be added once per token, as
a *virtual input* v = x_a + s x_b, and v used in each of those groups in place of the two
terms. Pairs of virtual inputs pair again (levels). A float runtime cannot regroup its sums
like this: every regrouping changes its rounding.

Cost model, additions per token: one per virtual input, plus one per accumulator term (a group
of t terms counts t additions into a zeroed accumulator; with the first term loaded it is
t - 1, the same saving either way). Stage B -- one exact sum over the rails per output and one
rounding -- is unchanged, and so is every G_jr: the accumulators need no extra width, since
each still sums the same multiset of activations.

``compile_shared_sums`` builds a program from a tensor's routes; ``SharedSumProgram.stage_a``
evaluates it exactly (int64, with an overflow bound checked); ``stage_b`` rounds as the exact
tile does (``railnet.runtime.bf16_tile_model.exact_tile_row``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# |activation| < 2^31 (32-bit block-fixed activations); an item of level L is a signed sum of
# at most 2^L of them and a group's sum of at most max_group_terms: both stay below 2^62.
_INT64_SAFE = 1 << 62


def route_tables(routes) -> tuple[np.ndarray, np.ndarray]:
    """Routes ({id: [[rail, sign], ...]} as in a compiled artifact, or a list indexed by id)
    -> (rail, sign) tables of shape (lanes, ids); rail -1 marks an unused lane."""
    items = (
        [(int(k), v) for k, v in routes.items()] if isinstance(routes, dict) else enumerate(routes)
    )
    items = list(items)
    n_ids = max(k for k, _ in items) + 1
    lanes = max(1, max(len(v) for _, v in items))
    rail = np.full((lanes, n_ids), -1, np.int64)
    sign = np.zeros((lanes, n_ids), np.int64)
    for k, v in items:
        for t, (r, s) in enumerate(v):
            if s not in (1, -1):
                raise ValueError(f"route {k}: sign {s} is not +1 or -1")
            rail[t, k] = int(r)
            sign[t, k] = int(s)
    return rail, sign


def route_terms(route_ids, routes, rail_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every Stage A term of a tensor as (group, input, sign), sorted by group then input;
    group = row * rail_count + rail."""
    ids = np.asarray(route_ids).astype(np.int64)
    if ids.ndim != 2:
        raise ValueError("route_ids must be a 2-D (outputs, inputs) array")
    rail, sign = route_tables(routes)
    if ids.size and (ids.min() < 0 or ids.max() >= rail.shape[1]):
        raise ValueError("a route id has no route")
    if (rail >= rail_count).any():
        raise ValueError(f"a route names a rail beyond rail_count={rail_count}")
    m, n = ids.shape
    row = np.repeat(np.arange(m, dtype=np.int64), n)
    col = np.tile(np.arange(n, dtype=np.int64), m)
    flat = ids.ravel()
    groups, inputs, signs = [], [], []
    for t in range(rail.shape[0]):
        r = rail[t][flat]
        ok = r >= 0
        groups.append(row[ok] * rail_count + r[ok])
        inputs.append(col[ok])
        signs.append(sign[t][flat][ok])
    g, i, s = (np.concatenate(a) for a in (groups, inputs, signs))
    o = np.lexsort((i, g))
    return g[o], i[o], s[o]


def _pairs_in_groups(group, item, sign, n_items):
    """All pairs of terms within each group (terms sorted by group, then item):
    (first term, second term, key), key = ((a * n_items) + b) * 2 + (relative sign > 0)."""
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    sizes = np.diff(np.r_[starts, len(group)])
    A, B = [], []
    for size in np.unique(sizes):
        if size < 2:
            continue
        st = starts[sizes == size]
        a, b = np.triu_indices(int(size), 1)
        A.append((st[:, None] + a[None, :]).ravel())
        B.append((st[:, None] + b[None, :]).ravel())
    if not A:
        e = np.zeros(0, np.int64)
        return e, e, e
    A = np.concatenate(A)
    B = np.concatenate(B)
    keep = item[A] != item[B]  # one input on one rail twice (2 x rail) pairs with nothing
    A, B = A[keep], B[keep]
    rel = sign[A] * sign[B]
    key = (item[A] * n_items + item[B]) * 2 + (rel > 0)
    return A, B, key


def _match(A, B, w, n_terms, rounds=30):
    """A locally dominant matching of terms on pair weights w (pairs of weight 0 never
    chosen): each round, every free term proposes its heaviest free pair; mutual proposals
    are matched. Returns the chosen pair indices."""
    matched = np.full(n_terms, -1, np.int64)
    live = w > 0
    for _ in range(rounds):
        idx = np.flatnonzero(live & (matched[A] < 0) & (matched[B] < 0))
        if len(idx) == 0:
            break
        ends = np.concatenate([A[idx], B[idx]])
        pid = np.concatenate([idx, idx])
        o = np.lexsort((pid, -w[pid], ends))  # heaviest first, ties to the lower pair index
        ends, pid = ends[o], pid[o]
        first = np.r_[True, ends[1:] != ends[:-1]]
        best = np.full(n_terms, -1, np.int64)
        best[ends[first]] = pid[first]
        mutual = idx[(best[A[idx]] == idx) & (best[B[idx]] == idx)]
        if len(mutual) == 0:
            break
        matched[A[mutual]] = mutual
        matched[B[mutual]] = mutual
    return np.unique(matched[matched >= 0])


@dataclass(frozen=True)
class SharedSumProgram:
    """A tensor's Stage A as shared sums.

    ``pairs[k] = (a, b, s)`` defines item n + k = item a + s * item b (a, b < n + k; items
    below n are the inputs). Term t adds ``sign[t] * item[item[t]]`` into group ``group[t]``
    (= row * rail_count + rail); terms are sorted by group."""

    shape: tuple[int, int]
    rail_count: int
    pairs: np.ndarray
    pair_level: np.ndarray
    group: np.ndarray
    item: np.ndarray
    sign: np.ndarray
    terms_before: int
    max_group_terms: int

    @property
    def n_virtual(self) -> int:
        return int(len(self.pairs))

    @property
    def adds(self) -> int:
        """Additions per token: accumulator terms plus virtual inputs."""
        return int(len(self.group) + len(self.pairs))

    @property
    def levels(self) -> int:
        return int(self.pair_level.max()) if len(self.pair_level) else 0

    def stats(self) -> dict:
        m, n = self.shape
        return {
            "shape": [m, n],
            "rail_count": self.rail_count,
            "terms_before": self.terms_before,
            "adds_per_weight_before": round(self.terms_before / (m * n), 4),
            "virtual_inputs": self.n_virtual,
            "levels": self.levels,
            "accumulator_terms": int(len(self.group)),
            "adds": self.adds,
            "adds_per_weight": round(self.adds / (m * n), 4),
            "reduction": round(1 - self.adds / self.terms_before, 4) if self.terms_before else 0.0,
        }

    def encoded_bits(self) -> int:
        """Bits to store the program in a plain packed form: per non-empty group its rail and
        term count, per term its item index and sign, per virtual input two item indices and a
        sign. (A route-id map stores route_bit_width bits per weight plus a small codebook.)"""
        m, n = self.shape
        ib = max(1, int(np.ceil(np.log2(n + self.n_virtual))))
        rb = max(1, int(np.ceil(np.log2(self.rail_count))))
        cb = max(1, int(np.ceil(np.log2(self.max_group_terms + 1))))
        groups = int(len(np.unique(self.group)))
        return int(len(self.group) * (ib + 1) + groups * (rb + cb) + self.n_virtual * (2 * ib + 1))

    def items(self, x_int) -> np.ndarray:
        """The inputs followed by every virtual input, exactly (int64)."""
        m, n = self.shape
        x = np.asarray(x_int, dtype=np.int64)
        if x.shape != (n,):
            raise ValueError(f"expected {n} activations, got shape {x.shape}")
        top = int(np.abs(x).max(initial=0))
        if (
            top * (1 << max(self.levels, 0)) >= _INT64_SAFE
            or top * max(self.max_group_terms, 1) >= _INT64_SAFE
        ):
            raise OverflowError("activations too large for exact int64 Stage A")
        xe = np.empty(n + len(self.pairs), np.int64)
        xe[:n] = x
        lev = self.pair_level
        for L in range(1, self.levels + 1):
            sel = np.flatnonzero(lev == L)
            a, b, s = self.pairs[sel, 0], self.pairs[sel, 1], self.pairs[sel, 2]
            xe[n + sel] = xe[a] + s * xe[b]
        return xe

    def stage_a(self, x_int) -> np.ndarray:
        """G, shape (outputs, rail_count): every rail's exact integer sum per output."""
        m, _ = self.shape
        xe = self.items(x_int)
        G = np.zeros(m * self.rail_count, np.int64)
        if len(self.group):
            contrib = self.sign.astype(np.int64) * xe[self.item]
            starts = np.flatnonzero(np.r_[True, self.group[1:] != self.group[:-1]])
            G[self.group[starts]] = np.add.reduceat(contrib, starts)
        return G.reshape(m, self.rail_count)

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            shape=np.asarray(self.shape, np.int64),
            rail_count=np.int64(self.rail_count),
            pairs=self.pairs,
            pair_level=self.pair_level,
            group=self.group,
            item=self.item,
            sign=self.sign,
            terms_before=np.int64(self.terms_before),
            max_group_terms=np.int64(self.max_group_terms),
        )

    @classmethod
    def load(cls, path) -> SharedSumProgram:
        z = np.load(path)
        return cls(
            shape=(int(z["shape"][0]), int(z["shape"][1])),
            rail_count=int(z["rail_count"]),
            pairs=z["pairs"],
            pair_level=z["pair_level"],
            group=z["group"],
            item=z["item"],
            sign=z["sign"],
            terms_before=int(z["terms_before"]),
            max_group_terms=int(z["max_group_terms"]),
        )


def compile_shared_sums(
    route_ids,
    routes,
    rail_count: int,
    *,
    levels: int = 6,
    iters: int = 3,
    max_pairs: int | None = None,
    max_enumerated: int = 200_000_000,
) -> SharedSumProgram:
    """Find shared sums for one tensor (``levels=0``: the plain route terms, no sharing).

    Each level enumerates the pairs of terms within every (row, rail) group, weights a pair by
    how many groups could use it, matches terms greedily (each term in at most one pair), keeps
    the pairs used at least twice (a pair used once saves nothing), re-weights by actual use and
    matches again (``iters`` times). The kept pairs become virtual inputs, and their terms one
    term each. ``max_pairs`` caps the virtual inputs (the most-used first): a smaller program for
    a smaller saving. ``max_enumerated`` bounds the pairs a level may enumerate (memory)."""
    ids = np.asarray(route_ids)
    m, n = ids.shape
    group, item, sign = route_terms(ids, routes, rail_count)
    terms_before = int(len(group))
    max_group = int(np.bincount(group).max()) if len(group) else 0
    n_items = n
    budget = np.inf if max_pairs is None else int(max_pairs)
    pairs, plevel = [], []
    for lev in range(1, levels + 1):
        if budget <= 0:
            break
        o = np.lexsort((item, group))
        group, item, sign = group[o], item[o], sign[o]
        sizes = np.bincount(np.unique(group, return_inverse=True)[1])
        if int((sizes * (sizes - 1) // 2).sum()) > max_enumerated:
            raise MemoryError(
                f"level {lev} would enumerate more than {max_enumerated:,} pairs; "
                "compile the tensor in row blocks"
            )
        A, B, key = _pairs_in_groups(group, item, sign, n_items)
        if len(key) == 0:
            break
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        T = len(group)
        w = cnt[inv].astype(np.float64)
        w[w < 2] = 0
        for _ in range(iters):
            chosen = _match(A, B, w, T)
            use = np.bincount(inv[chosen], minlength=len(uk))
            w = use[inv].astype(np.float64)
            w[w < 2] = 0
        chosen = _match(A, B, w, T)
        use = np.bincount(inv[chosen], minlength=len(uk))
        chosen = chosen[use[inv[chosen]] >= 2]
        if len(chosen) == 0:
            break
        used_keys = np.unique(inv[chosen])
        if len(used_keys) > budget:
            top = used_keys[np.argsort(-use[used_keys], kind="stable")[: int(budget)]]
            keep_key = np.zeros(len(uk), bool)
            keep_key[top] = True
            chosen = chosen[keep_key[inv[chosen]]]
        pk, pinv = np.unique(inv[chosen], return_inverse=True)
        k = uk[pk]
        a, b = np.divmod(k >> 1, n_items)
        pairs.append(np.stack([a, b, np.where(k & 1, 1, -1)], axis=1).astype(np.int64))
        plevel.append(np.full(len(pk), lev, np.int16))
        keep = np.ones(T, bool)
        keep[A[chosen]] = False
        keep[B[chosen]] = False
        group = np.concatenate([group[keep], group[A[chosen]]])
        item = np.concatenate([item[keep], n_items + pinv])
        sign = np.concatenate([sign[keep], sign[A[chosen]]])
        n_items += len(pk)
        budget -= len(pk)
    o = np.lexsort((item, group))
    return SharedSumProgram(
        shape=(m, n),
        rail_count=int(rail_count),
        pairs=np.concatenate(pairs) if pairs else np.zeros((0, 3), np.int64),
        pair_level=np.concatenate(plevel) if plevel else np.zeros(0, np.int16),
        group=group[o],
        item=item[o],
        sign=sign[o].astype(np.int8),
        terms_before=terms_before,
        max_group_terms=max_group,
    )


def stage_b(G, rails_bits, fmt: str = "bf16", exp_base: int | None = None) -> np.ndarray:
    """Float32 bits of each output: one exact sum over the rails, one round to nearest even --
    the exact tile's Stage B (``exact_tile_row``), here from a whole G matrix."""
    from railnet.runtime.bf16_tile_model import int_to_f32_bits, rail_exp_base, rail_parts

    base = rail_exp_base(rails_bits, fmt) if exp_base is None else exp_base
    parts = rail_parts(rails_bits, base, fmt)
    out = np.zeros(len(G), np.uint32)
    for j, row in enumerate(np.asarray(G)):
        acc = 0
        for r in np.flatnonzero(row):
            sig, k = parts[r]
            acc += int(row[r]) * sig << k
        out[j] = int_to_f32_bits(acc)
    return out


def load_compiled_tensor(compiled_dir, name: str):
    """(route_ids, routes, rail_count, rails_bits) of one tensor of a compile_model() output."""
    from railnet.artifacts.route_packing import load_route_ids

    comp = Path(compiled_dir)
    entry = json.loads((comp / "manifest.json").read_text())["tensors"][name]
    art = json.loads((comp / entry["artifact"]).read_text())
    ids = np.asarray(load_route_ids(comp, entry))
    return ids, art["routes"], int(art["rail_count"]), np.asarray(art["rails"], np.int64)
