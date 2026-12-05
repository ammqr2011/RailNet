"""One card-memory port for the weight fetch and the KV cache.

On the card the weights (``ResidentWeightTop(weight_port="external")``: route ids and, with
``prog_port="external"``, every layer's rails and codebook) and the KV cache the layer
sequencer keeps in card memory (``LayerSeq(kv_port=True)``: KVW's writes, the attention's
key and value reads) sit in the same DRAM or HBM behind one controller port. ``CardMemory``
puts the three on that port:

* **The port** (``m_*``): a request (address, read or write, a write's data and its mask of
  512-bit units) taken when ``m_req_ready``; read data back in request order
  (``m_rsp_*``, never refused), after any latency. The memory must keep the requests'
  order for an address -- a read after a write to it returns the write's data, as a DRAM
  controller's native port does -- so a key KVW wrote is there for the attention however
  soon it asks.
* **Words**: ``word_w`` = U x 512 bits (U a power of two, at most the attention's lanes D).
  A key beat -- D lanes' chunk of D consecutive keys -- is D / U words; a value beat -- D
  column groups of a key -- too; a KV write is one 512-bit unit of a word (its mask). A
  weight word is one word, its low bits.
* **Layout** (word addresses): the weights from 0, as the card addresses them; the keys from
  ``kv_base``, slot after slot, a slot's chunk c at (c x stride + key) units from its base,
  so a beat's keys are consecutive; the values after every slot's keys, a key's at
  (key x groups + group) units from its slot's, so a beat's groups are consecutive. With
  ``v32`` a value unit holds the 256 packed bits and, above them, the key's base (lane 0's
  gives the beat's).
* **Rings** (``windows``: a slot's sliding window, a local layer's): such a slot keeps only
  the keys a trimmed run (``AttnHead(trim=True)``) can read -- from the window's start
  rounded down to max(8, D) to its last round, under window + max(8, D) + a round of keys
  -- in a ring of the next power of two, key k at k mod ring: KVW's write of a new key
  takes the place of one no run reads any more. A Gemma3 1B local layer then holds 1,024
  keys at any context, where a global one holds the context.
* **Arbitration**: round robin over the weight read, the KV write, the key words and the
  value words, one request a cycle -- or, with ``kv_first``, the attention's key and value
  words before the others (round robin between the two): a run's reads are what the units
  wait for, while the weight fetch only fills its prefetch FIFO until the next linear, which
  starts once the attention is done (the two do not wait on each other). A read's owner (and whether it ends a beat) goes into a
  FIFO, which routes each in-order answer back: the weight's to ``w_resp_*``, a beat's words
  gathered and handed to ``k_rsp_*`` / ``v_rsp_*`` on its last. Reads wait while
  ``outstanding`` are in flight.

``kv_wr_pending`` is low: a write is on the port as soon as it is taken, ahead of any read
the attention makes after it.

Evidence tier: SIMULATED.
"""

from __future__ import annotations

from amaranth import Cat, Const, Module, Mux, Signal, signed
from amaranth.lib import wiring
from amaranth.lib.fifo import SyncFIFO
from amaranth.lib.wiring import In, Out

UNIT = 512  # a key's (or a value's) chunk: eight float64s
OWN_W, OWN_K, OWN_V = 0, 1, 2


class CardMemory(wiring.Component):
    """The weight fetch's read port, LayerSeq's KV ports and one memory port (module doc).

    ``attn`` is the attention unit whose cache this is (an ``AttnHead(kv_port=True)``, as
    LayerSeq builds it: its lanes, chunks, groups, keys, slots and ``v32``, and its request
    and answer ports' shapes); ``weight_w`` the card's weight word; ``windows`` each slot's
    sliding window (None: global), its keys then in a ring (``slot_windows`` gives them for
    LayerSeq's slots)."""

    def __init__(self, attn, *, weight_w: int = 64, word_w: int | None = None,
                 kv_base: int = 1 << 24, addr_w: int = 32, outstanding: int = 64,
                 windows=None, kv_first: bool = False):  # fmt: skip
        D, chunks, groups, n_max = attn.lanes, attn.chunks, attn.groups, attn.n_max  # noqa: N806
        slots, v32, step = attn.slots, attn.v32, attn.step
        word_w = word_w or UNIT * D
        U = word_w // UNIT  # noqa: N806
        if word_w % UNIT or U & (U - 1) or not 1 <= U <= D:
            raise ValueError("word_w must be 512 times a power of two, at most the lanes'")
        if weight_w > word_w:
            raise ValueError("a weight word must fit a memory word")
        self.lanes, self.chunks, self.groups, self.n_max = D, chunks, groups, n_max
        self.slots, self.v32, self.weight_w, self.word_w = slots, v32, weight_w, word_w
        self.units, self.beat_words = U, D // U
        self.kv_base, self.addr_w, self.outstanding = kv_base, addr_w, outstanding
        self.kv_first = kv_first
        # a slot's chunk: room for every key a request names (a round may run past n_max),
        # a whole number of beats
        self.n_pad = -(-(n_max + step) // D) * D
        if windows is not None and len(windows) != slots:
            raise ValueError("windows: one a slot (None for a global one)")
        if windows is not None and any(windows) and not attn.trim:
            raise ValueError("a ring needs the attention to walk only the window (trim)")
        self.rings = []
        for w in windows or [None] * slots:
            ring = None
            if w:  # the keys a trimmed run reads: under w + max(8, D) + a round
                ring = 1 << (w + attn.align + step - 1).bit_length()
            self.rings.append(ring if ring and ring < self.n_pad else None)
        self.strides = [r or self.n_pad for r in self.rings]
        self.k_bases = [chunks * sum(self.strides[:s]) for s in range(slots)]
        self.k_units = chunks * sum(self.strides)
        self.v_bases = [self.k_units + groups * sum(self.strides[:s]) for s in range(slots)]
        self.kv_units = self.k_units + groups * sum(self.strides)
        nslot = range(max(2, slots))
        # the attention's request and answer ports, the other way round
        through = {name: (Out if mem.flow == wiring.In else In)(mem.shape)
                   for name, mem in attn.signature.members.items()
                   if name.startswith(("k_req", "k_rsp", "v_req", "v_rsp"))}  # fmt: skip
        super().__init__(
            {
                # the memory
                "m_req_valid": Out(1),
                "m_req_ready": In(1),
                "m_req_addr": Out(addr_w),
                "m_req_we": Out(1),
                "m_req_mask": Out(U),
                "m_req_data": Out(word_w),
                "m_rsp_valid": In(1),
                "m_rsp_data": In(word_w),
                # the weight fetch (ResidentWeightTop's w_req_* / w_resp_*)
                "w_req_addr": In(32),
                "w_req_valid": In(1),
                "w_req_ready": Out(1),
                "w_resp_data": Out(weight_w),
                "w_resp_valid": Out(1),
                # LayerSeq's KV write
                "kv_wr_valid": In(1),
                "kv_wr_ready": Out(1),
                "kv_wr_value": In(1),
                "kv_wr_slot": In(nslot),
                "kv_wr_key": In(range(n_max)),
                "kv_wr_chunk": In(range(chunks)),
                "kv_wr_data": In(UNIT),
                **({"kv_wr_base": In(signed(13))} if v32 else {}),
                "kv_wr_pending": Out(1),
            }
            | through  # the attention's requests and answers (AttnHead(kv_port))
        )

    def key_unit(self, slot: int, key: int, chunk: int) -> int:
        """A key chunk's 512-bit unit, from ``kv_base``'s."""
        ring = self.rings[slot]
        return self.k_bases[slot] + chunk * self.strides[slot] + (key % ring if ring else key)

    def value_unit(self, slot: int, key: int, group: int) -> int:
        """A value chunk's unit, from ``kv_base``'s."""
        ring = self.rings[slot]
        return self.v_bases[slot] + (key % ring if ring else key) * self.groups + group

    def _unit(self, m: Module, name: str, slot, key, idx, value: bool) -> Signal:
        """``key_unit`` / ``value_unit`` of signals: a case a slot."""
        out = Signal(self.addr_w, name=name)
        with m.Switch(slot):
            for s in range(self.slots):
                with m.Case(s):
                    ring = self.rings[s]
                    k = key[: (ring - 1).bit_length()] if ring else key  # mod the ring
                    if value:
                        m.d.comb += out.eq(self.v_bases[s] + k * self.groups + idx)
                    else:
                        m.d.comb += out.eq(self.k_bases[s] + idx * self.strides[s] + k)
        return out

    def elaborate(self, platform):
        m = Module()
        U, BW, aw = self.units, self.beat_words, self.addr_w  # noqa: N806
        ush = (U - 1).bit_length()
        v_width = (32 if self.v32 else 64) * 8

        # ---- the requests: a word each, round robin ----
        # keys and values: a beat taken from the attention, its words issued one by one
        sides = {}
        for side in ("k", "v"):
            busy, addr, left = Signal(name=f"{side}_busy"), Signal(aw, name=f"{side}_addr"), (
                Signal(range(BW + 1), name=f"{side}_left"))  # fmt: skip
            sides[side] = (busy, addr, left)
        k_unit = self._unit(m, "k_unit", self.k_req_slot, self.k_req_key, self.k_req_chunk, False)
        v_unit = self._unit(m, "v_unit", self.v_req_slot, self.v_req_key, self.v_req_group, True)
        w_unit = self._unit(m, "w_unit", self.kv_wr_slot, self.kv_wr_key, self.kv_wr_chunk, False)
        wv_unit = self._unit(m, "wv_unit", self.kv_wr_slot, self.kv_wr_key, self.kv_wr_chunk, True)
        unit_wr = Signal(aw)
        m.d.comb += unit_wr.eq(Mux(self.kv_wr_value, wv_unit, w_unit))

        # first word through: an answer the cycle after its request finds its owner
        own_fifo = SyncFIFO(width=3, depth=self.outstanding)  # owner (2), last
        m.submodules.owners = own_fifo
        room = own_fifo.w_rdy
        # requesters: 0 weight read, 1 KV write, 2 key words, 3 value words
        req = Signal(4)
        m.d.comb += req.eq(Cat(self.w_req_valid & room, self.kv_wr_valid,
                               sides["k"][0] & room, sides["v"][0] & room))  # fmt: skip
        ptr = Signal(2)  # the requester first in line
        grant = Signal(4)
        # the first requesting one from ptr on (kv_first: the key and value words' first)
        with m.Switch(ptr):
            for p in range(4):
                with m.Case(p):
                    order = [(p + i) % 4 for i in range(4)]
                    if self.kv_first:
                        order = [r for r in order if r >= 2] + [r for r in order if r < 2]
                    for i, r in enumerate(order):
                        cond = req[r]
                        for earlier in order[:i]:
                            cond = cond & ~req[earlier]
                        m.d.comb += grant[r].eq(cond)
        fire = Signal()
        m.d.comb += fire.eq(grant.any() & self.m_req_ready)
        with m.If(fire):  # the one served goes last in line
            for r in range(4):
                with m.If(grant[r]):
                    m.d.sync += ptr.eq((r + 1) % 4)

        wr_word = Signal(UNIT * U)
        wr_unit = self.kv_wr_data
        if self.v32:  # a value unit: the packed bits, the key's base above them
            wr_unit = Mux(self.kv_wr_value, Cat(self.kv_wr_data[:256], self.kv_wr_base,
                                                Const(0, UNIT - 256 - 13)), self.kv_wr_data)  # fmt: skip
        m.d.comb += wr_word.eq(wr_unit.replicate(U) if U > 1 else wr_unit)
        sel = Signal(range(4))
        for r in range(4):
            with m.If(grant[r]):
                m.d.comb += sel.eq(r)
        m.d.comb += [
            self.m_req_valid.eq(grant.any()),
            self.m_req_we.eq(grant[1]),
            self.m_req_data.eq(wr_word),
            self.m_req_mask.eq(
                Mux(grant[1], (Const(1, U) << unit_wr[:ush]) if U > 1 else 1, 0)
            ),  # fmt: skip
        ]
        with m.Switch(sel):
            with m.Case(0):
                m.d.comb += self.m_req_addr.eq(self.w_req_addr)
            with m.Case(1):
                m.d.comb += self.m_req_addr.eq(self.kv_base + (unit_wr >> ush))
            with m.Case(2):
                m.d.comb += self.m_req_addr.eq(sides["k"][1])
            with m.Case(3):
                m.d.comb += self.m_req_addr.eq(sides["v"][1])
        m.d.comb += [
            self.w_req_ready.eq(grant[0] & self.m_req_ready),
            self.kv_wr_ready.eq(grant[1] & self.m_req_ready),
            self.kv_wr_pending.eq(0),
        ]
        # a beat's words: taken when the side is free or its last word goes now (so a beat a
        # word streams a beat a cycle), issued as granted
        for i, (side, unit) in enumerate((("k", k_unit), ("v", v_unit))):
            busy, addr, left = sides[side]
            r_valid, r_ready = (
                getattr(self, f"{side}_req_valid"),
                getattr(self, f"{side}_req_ready"),
            )
            issued = fire & grant[2 + i]
            m.d.comb += r_ready.eq(~busy | (issued & (left == 1)))
            with m.If(r_valid & r_ready):
                m.d.sync += [busy.eq(1), addr.eq(self.kv_base + (unit >> ush)), left.eq(BW)]
            with m.Elif(issued):
                m.d.sync += [addr.eq(addr + 1), left.eq(left - 1)]
                with m.If(left == 1):
                    m.d.sync += busy.eq(0)
        # each read's owner, and whether its word ends a beat
        k_last = sides["k"][2] == 1
        v_last = sides["v"][2] == 1
        m.d.comb += [
            own_fifo.w_en.eq(fire & ~grant[1]),
            own_fifo.w_data.eq(
                Mux(
                    grant[0],
                    Cat(Const(OWN_W, 2), 1),
                    Mux(grant[2], Cat(Const(OWN_K, 2), k_last), Cat(Const(OWN_V, 2), v_last)),
                )
            ),  # fmt: skip
            own_fifo.r_en.eq(self.m_rsp_valid),
        ]

        # ---- the answers, in order ----
        owner, last = own_fifo.r_data[:2], own_fifo.r_data[2]
        data = self.m_rsp_data
        m.d.comb += [
            self.w_resp_valid.eq(self.m_rsp_valid & (owner == OWN_W)),
            self.w_resp_data.eq(data[: self.weight_w]),
        ]
        for side, own, lane_w in (("k", OWN_K, UNIT), ("v", OWN_V, v_width)):
            mine = self.m_rsp_valid & (owner == own)
            # a word's U units, each lane's low lane_w bits (a v32 unit: its 256 packed)
            units = [data[UNIT * j : UNIT * j + lane_w] for j in range(U)]
            got = [Signal(lane_w * U, name=f"{side}_got{w}") for w in range(BW - 1)]
            n_got = Signal(range(BW + 1), name=f"{side}_n")
            if BW > 1:
                with m.If(mine):
                    m.d.sync += n_got.eq(Mux(last, 0, n_got + 1))
                    with m.Switch(n_got):
                        for w in range(BW - 1):
                            with m.Case(w):
                                m.d.sync += got[w].eq(Cat(*units))
            m.d.comb += [
                getattr(self, f"{side}_rsp_valid").eq(mine & last),
                getattr(self, f"{side}_rsp_data").eq(Cat(*got, *units)),
            ]
            if side == "v" and self.v32:  # the key's base: lane 0's, the beat's first word's
                base_now = data[256 : 256 + 13]
                if BW > 1:
                    base0 = Signal(signed(13))
                    with m.If(mine & (n_got == 0)):
                        m.d.sync += base0.eq(base_now)
                    m.d.comb += self.v_rsp_base.eq(base0)
                else:
                    m.d.comb += self.v_rsp_base.eq(base_now)
        return m


def slot_windows(windows, kv_heads: int, batch: int = 1) -> list:
    """LayerSeq's slots' windows: slot (sequence x layers + layer) x kv_heads + head takes its
    layer's (``windows``: a layer's sliding window, None for a global one)."""
    return [w for _ in range(batch) for w in windows for _ in range(kv_heads)]


__all__ = ["UNIT", "CardMemory", "slot_windows"]
