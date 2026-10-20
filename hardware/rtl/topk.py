"""The card's top-k unit: the k largest float32 results of a linear, kept as they stream out.

With the LM head on the card (docs/MAIN_DESIGN.md), the card returns its k largest logits
and their row ids instead of the vocabulary's 262,144 values; the host's exact token
follows from them and their error bound (railnet/runtime/card_lm_head.py). Results arrive
one a cycle (``value`` float32 bits, ``id``, ``valid``); ``clear`` empties the unit before a
row. The k entries stay sorted, largest first: a new value goes in front of the first entry
it is larger than, the entries behind it move one place down and the last falls out -- k
comparators, one insertion a cycle. Larger is the float order with +0.0 above -0.0 (the
bits as a sign-magnitude key); an equal value goes behind the entries already there, so
with ids arriving in increasing order a tie keeps the earlier row first --
``card_topk``'s order. The card's results are finite (an exact sum rounded once).
"""

from amaranth import Cat, Const, Module, Mux, Signal
from amaranth.lib import wiring
from amaranth.lib.wiring import In, Out


def f32_key(m: Module, bits, name: str):
    """An unsigned key in the float32 order of ``bits`` (+0.0 above -0.0)."""
    key = Signal(32, name=name)
    m.d.comb += key.eq(Mux(bits[31], ~bits, Cat(bits[0:31], 1)))
    return key


class TopK(wiring.Component):
    def __init__(self, k: int = 16, id_w: int = 18):
        self.k, self.id_w = k, id_w
        super().__init__(
            {
                "value": In(32),
                "id": In(id_w),
                "valid": In(1),
                "clear": In(1),
                "vals": Out(32 * k),
                "ids": Out(id_w * k),
                "filled": Out(k),
            }
        )

    def elaborate(self, platform):
        m = Module()
        k, id_w = self.k, self.id_w
        vals = [Signal(32, name=f"val{i}") for i in range(k)]
        ids = [Signal(id_w, name=f"id{i}") for i in range(k)]
        full = [Signal(name=f"full{i}") for i in range(k)]
        new_key = f32_key(m, self.value, "new_key")
        # gt[i]: the new value goes in at or before entry i (an empty entry is below all)
        gt = []
        for i in range(k):
            g = Signal(name=f"gt{i}")
            m.d.comb += g.eq(~full[i] | (new_key > f32_key(m, vals[i], f"key{i}")))
            gt.append(g)
        with m.If(self.clear):
            m.d.sync += [f.eq(0) for f in full]
        with m.Elif(self.valid):
            for i in range(k):
                here = gt[i] if i == 0 else gt[i] & ~gt[i - 1]
                with m.If(here):
                    m.d.sync += [vals[i].eq(self.value), ids[i].eq(self.id), full[i].eq(1)]
                if i:
                    with m.Elif(gt[i - 1]):  # moved down a place
                        m.d.sync += [
                            vals[i].eq(vals[i - 1]),
                            ids[i].eq(ids[i - 1]),
                            full[i].eq(full[i - 1]),
                        ]
        m.d.comb += [
            self.vals.eq(Cat(*vals)),
            self.ids.eq(Cat(*ids)),
            self.filled.eq(Cat(*full)),
        ]
        return m


class TopKLanes(wiring.Component):
    """``TopK`` for ``lanes`` = W results a cycle: a beat holds W consecutive rows (``value``
    word i is row ``id`` + i, kept where ``keep`` bit i is set), lane i a ``TopK`` of its own
    -- so each lane sees its rows in increasing order and keeps the earlier row on a tie. A
    ``merge`` pulse, once the row's last beat is in, merges the W lanes' sorted entries into
    the k largest, k cycles: each takes the largest of the lanes' heads, the lower row id on
    a tie -- ``card_topk``'s order again. ``merged`` holds from then until ``clear``, and
    ``vals`` / ``ids`` / ``filled`` are the merged entries (W = 1: the lane's own, at once)."""

    def __init__(self, k: int = 16, id_w: int = 18, lanes: int = 1):
        self.k, self.id_w, self.lanes = k, id_w, lanes
        super().__init__(
            {
                "value": In(32 * lanes),
                "id": In(id_w),
                "keep": In(lanes, init=(1 << lanes) - 1),
                "valid": In(1),
                "clear": In(1),
                "merge": In(1),
                "merged": Out(1),
                "vals": Out(32 * k),
                "ids": Out(id_w * k),
                "filled": Out(k),
            }
        )

    def elaborate(self, platform):
        m = Module()
        k, id_w, W = self.k, self.id_w, self.lanes
        units = []
        for i in range(W):
            u = TopK(k=k, id_w=id_w)
            m.submodules[f"lane{i}"] = u
            m.d.comb += [
                u.value.eq(self.value[32 * i : 32 * (i + 1)]),
                u.id.eq(self.id + i),
                u.valid.eq(self.valid & self.keep[i]),
                u.clear.eq(self.clear),
            ]
            units.append(u)
        if W == 1:
            u = units[0]
            m.d.comb += [self.vals.eq(u.vals), self.ids.eq(u.ids), self.filled.eq(u.filled),
                         self.merged.eq(1)]  # fmt: skip
            return m
        # the merge: lane i's head is its entry heads[i]; each cycle the best head goes to
        # out[n] and its lane moves on
        heads = [Signal(range(k + 1), name=f"head{i}") for i in range(W)]
        n = Signal(range(k + 1))
        running, done = Signal(), Signal()
        out_v = [Signal(32, name=f"mval{j}") for j in range(k)]
        out_i = [Signal(id_w, name=f"mid{j}") for j in range(k)]
        out_f = [Signal(name=f"mfull{j}") for j in range(k)]
        cand = []  # each lane's head: (present, key, id, value)
        for i, u in enumerate(units):
            v, d, f = Signal(32, name=f"hv{i}"), Signal(id_w, name=f"hd{i}"), Signal(name=f"hf{i}")
            with m.Switch(heads[i]):
                for e in range(k):
                    with m.Case(e):
                        m.d.comb += [
                            v.eq(u.vals[32 * e : 32 * (e + 1)]),
                            d.eq(u.ids[id_w * e : id_w * (e + 1)]),
                            f.eq(u.filled[e]),
                        ]
            cand.append((f, f32_key(m, v, f"hkey{i}"), d, v))
        # a tournament over the lanes: the larger key wins, the lower id on a tie, an empty
        # head never (lane order breaks nothing: equal keys and ids cannot both be present)
        level = [(f, key, d, v, Const(i, range(W))) for i, (f, key, d, v) in enumerate(cand)]
        t = 0
        while len(level) > 1:
            nxt = []
            for j in range(0, len(level), 2):
                if j + 1 == len(level):
                    nxt.append(level[j])
                    continue
                (fa, ka, da, va, la), (fb, kb, db, vb, lb) = level[j], level[j + 1]
                b_wins = Signal(name=f"bwin{t}")
                m.d.comb += b_wins.eq(fb & (~fa | (kb > ka) | ((kb == ka) & (db < da))))
                w = (Signal(name=f"wf{t}"), Signal(32, name=f"wk{t}"), Signal(id_w, name=f"wd{t}"),
                     Signal(32, name=f"wv{t}"), Signal(range(W), name=f"wl{t}"))  # fmt: skip
                m.d.comb += [
                    w[0].eq(Mux(b_wins, fb, fa)),
                    w[1].eq(Mux(b_wins, kb, ka)),
                    w[2].eq(Mux(b_wins, db, da)),
                    w[3].eq(Mux(b_wins, vb, va)),
                    w[4].eq(Mux(b_wins, lb, la)),
                ]
                nxt.append(w)
                t += 1
            level = nxt
        best_f, _, best_d, best_v, best_l = level[0]
        with m.If(self.clear):
            m.d.sync += [running.eq(0), done.eq(0)]
        with m.Elif(self.merge & ~running & ~done):
            m.d.sync += [running.eq(1), n.eq(0)] + [h.eq(0) for h in heads]
        with m.Elif(running):
            with m.Switch(n):
                for j in range(k):
                    with m.Case(j):
                        m.d.sync += [out_v[j].eq(best_v), out_i[j].eq(best_d), out_f[j].eq(best_f)]
            with m.Switch(best_l):
                for i in range(W):
                    with m.Case(i):
                        m.d.sync += heads[i].eq(heads[i] + 1)
            m.d.sync += n.eq(n + 1)
            with m.If(n == k - 1):
                m.d.sync += [running.eq(0), done.eq(1)]
        m.d.comb += [
            self.merged.eq(done),
            self.vals.eq(Cat(*out_v)),
            self.ids.eq(Cat(*out_i)),
            self.filled.eq(Cat(*out_f)),
        ]
        return m


__all__ = ["TopK", "TopKLanes", "f32_key"]
