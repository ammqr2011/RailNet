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

from amaranth import Cat, Module, Mux, Signal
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


__all__ = ["TopK", "f32_key"]
