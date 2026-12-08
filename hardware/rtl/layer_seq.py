"""The layer unit's sequencer: a Gemma3 decoder layer's float64 math run on the card, in the
host's order, through the units of hardware/rtl/layer_unit.py -- the host's bits.

With thousands of tiles the host's own per-token work (norms, rotary, attention, GELU, the
residual adds: 10.5 ms of Gemma3 1B's 26.3) is the wall (docs/MAIN_DESIGN.md, step 2). The
units return the host's bits one operation at a time; this runs a whole layer through them
from a small program (``Op``), so the host only starts a token and the card goes through
every layer itself:

* a float64 vector memory (``vmem``) holds the layer's vectors -- the hidden state, its
  norms, q / k / v, the attention's output, the MLP's -- and the position's rotary tables;
* ``wmem`` holds every norm's scale, (1 + w) for Gemma (the host's own float64 add, once);
* each attention head's keys and values stay in ``AttnHead``'s cache, a slot per layer and
  key-value head, a key per position;
* a linear goes out of the ``lin_*`` port in the tile grid's own format and its results come
  back on ``res_*`` in theirs: the input vector as 32-bit block-fixed integers and one power
  of two (``lin_exp``; ``block_fixed``'s, computed here: the vector's largest magnitude, then
  each value shifted and rounded to nearest even), the results as the exact Stage B's
  float32 values, which become float64 times 2^(``lin_exp`` + the linear's exponent offset,
  ``ltab``) -- the driver's two powers of two, exact. The tile grid's job in between (the
  card's exact linear) is whatever is attached to the port.

The program (``gemma3_program``) is the host's ``GemmaContext.forward_block`` for one token:
RMSNorm, q / k / v, the per-head q and k norms, rotary, the key and value into the cache,
every head's attention (scores times the query scale, a sliding window's keys masked,
softmax, the mix), o, the sandwich norm and the residual add, the MLP's norm, gate and up,
GELU(gate) * up, down, its norm and the residual add. Operations run one after the other,
an element-wise one an element a cycle or two (the units are pipelined); speed comes later.
Evidence tier: SIMULATED.
"""

from __future__ import annotations

from dataclasses import dataclass

from amaranth import ClockDomain, ClockSignal, Cat, Const, Module, Mux, ResetSignal, Signal, signed
from amaranth.hdl import DomainRenamer, EnableInserter
from amaranth.lib import wiring
from amaranth.lib.fifo import SyncFIFOBuffered
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.fp64 import Fp64Add
from hardware.rtl.layer_unit import (
    LANES,
    AttnHead,
    GeluTanh,
    RmsNorm8,
    Rope,
    SiluMul,
    v32_pack,
)

# operations
END, NORM, LIN, ROPE, KVW, ATTN, GELU, ADD = range(8)
# an instruction word: op | a | b | c | n | m | w | aux | imm (64 bits: the query scale)
_FIELDS = {
    "op": (0, 4),
    "a": (4, 16),
    "b": (20, 16),
    "c": (36, 16),
    "n": (52, 16),
    "m": (68, 16),
    "w": (84, 24),  # wmem addresses: Gemma3 1B's norm scales take 134,272 words
    "aux": (108, 16),
    "imm": (124, 64),
}
INSTR_W = 188


@dataclass
class Op:
    """One instruction (unused fields 0):

    NORM  a: rows, c: their norms (may be a), n: 0 the hidden width / 1 the head width,
          m: rows, w: the scale's address in wmem
    LIN   a: input, n: its length, c: output, m: its length, w: the linear's id;
          aux 1: raw -- the m result words as they come (the top-k unit's ids and
          values), then at c + m the results' power of two (the scale's + the offset)
    ROPE  a: heads, c: rotated (not a), b: cos then sin (head width each), m: heads
    KVW   a: keys, b: values (key-value heads one after the other), w: first slot,
          m: key-value heads; the key is written at position ``pos``; n 1 (batched): the
          first sequence's slots for every sequence (a prompt's tokens prefilled together)
    ATTN  a: queries, c: output, w: first slot, m: heads, aux: sliding window (0: none),
          imm: the query scale (float64 bits); n 1: the first sequence's slots, as KVW
    GELU  a: gate, b: up, c: act(gate) * up, n: length -- the MLP's activation, the tanh GELU
          (Gemma) or SiLU (Llama, Qwen: ``LayerSeq(act="silu")``)
    ADD   a + b -> c, n: length; aux 1: b from wmem at w instead (a linear's bias)
    """

    op: int
    a: int = 0
    b: int = 0
    c: int = 0
    n: int = 0
    m: int = 0
    w: int = 0
    aux: int = 0
    imm: int = 0

    def word(self) -> int:
        out = 0
        for name, (lo, width) in _FIELDS.items():
            v = int(getattr(self, name))
            if not 0 <= v < 1 << width:
                raise ValueError(f"{name}={v} does not fit {width} bits")
            out |= v << lo
        return out


class LayerSeq(wiring.Component):
    """The sequencer and its units for a model of ``hidden`` / ``inter`` widths, ``heads``
    query and ``kv_heads`` key-value heads of ``head_dim``, ``layers`` layers and up to
    ``n_max`` positions (see the module docstring). The host writes vmem, wmem and the
    program (``host_*``, ``w_*``, ``p_*``), sets ``pos`` and pulses ``start``; ``done``
    pulses at the program's END. ``attn_lanes``: the attention's dot products and mixes a
    head (``AttnHead(lanes=)``, at most a head's chunks), its scores and mix that many times
    faster.

    ``batch`` = B > 1: B sequences decoded together -- each its own ``vdepth`` words of vmem
    (sequence s's from word s * vdepth: the host writes each one's vectors there), its own
    KV slots and position (``pos``: sequence s's at bits [16 s, 16 s + 16)). Every
    instruction but a linear runs once for each sequence in turn; a linear runs once for
    all of them: each one's largest magnitude and power of two, then the B inputs out of the
    port together, word i of every sequence in one beat (``lin_data``: sequence s's at bits
    [32 s, 32 s + 32) -- a batched card's wide activation port), read a row of each
    sequence at a time into a double buffer and sent eight beats a row; the results come
    back token by token (``res_user``: the beat's sequence) into each sequence's vector."""

    def __init__(self, hidden, inter, heads, kv_heads, head_dim, layers, n_max, vdepth=1024,
                 wdepth=1024, pdepth=256, ldepth=256, eps=1e-6, attn_lanes=1,
                 res_words=1, unit_clock="enable", batch=1, act="gelu",
                 kv_v32=False, kv_port=False, kv_fifo=16, k_split=1):  # fmt: skip
        if heads % kv_heads:
            raise ValueError("query heads must be a multiple of key-value heads")
        self.hidden, self.inter, self.heads, self.kv_heads = hidden, inter, heads, kv_heads
        self.head_dim, self.layers, self.n_max, self.eps = head_dim, layers, n_max, eps
        self.vdepth, self.wdepth, self.pdepth, self.ldepth = vdepth, wdepth, pdepth, ldepth
        self.d_pad = -(-head_dim // LANES) * LANES
        self.chunks = self.d_pad // LANES
        self.attn_lanes = attn_lanes
        # res_words = R: a linear's results come back R a beat (res_keep marks them, a prefix),
        # written into vmem the same cycle -- a pass of thousands of tiles' rows at R a cycle
        if res_words < 1 or res_words > LANES:
            raise ValueError(f"res_words must be 1 to {LANES}")
        self.res_words = res_words
        # unit_clock: how the units stop while the sequencer is idle or a linear runs --
        # "enable", a clock enable (what is synthesized), or "gated", a clock gated by it, the
        # enable sampled on the falling edge (the same behaviour, cycle for cycle). Gated, a
        # cycle-based simulator (Verilator) runs the units' logic only on the cycles their
        # clock ticks; the Amaranth simulator orders a derived clock's edge after the
        # registers it should see, so takes "enable" only. Gated, the units take the domain's
        # reset (their clock runs through it) but not a ResetInserter put around the
        # sequencer from outside -- the card puts none.
        if unit_clock not in ("enable", "gated"):
            raise ValueError("unit_clock must be 'enable' or 'gated'")
        self.unit_clock = unit_clock
        # kv_v32: the KV cache's values in 32 bits each, exactly (AttnHead(v32)): a value is
        # the card's v_proj output, a float32 times that linear's power of two -- the base
        # the sequencer hands the cache with them. Not for a model that adds to v before the
        # cache (Qwen2's bias): those bits are lost, and AttnHead flags it
        self.kv_v32 = kv_v32
        # kv_port: the KV cache in card memory, not in the attention unit (AttnHead(kv_port)):
        # KVW writes each chunk out on kv_wr_* (a key's or a value's chunk of a slot's key;
        # with kv_v32 the values packed to 32 bits and the key's base beside them), waiting
        # while the memory is not ready; the attention's requests and their answers pass
        # through (k_* / v_*); a run starts only once the memory has no write outstanding
        # (kv_wr_pending low), so it reads what KVW wrote
        self.kv_port, self.kv_fifo = kv_port, kv_fifo
        if act not in ("gelu", "silu"):
            raise ValueError("act must be 'gelu' (Gemma) or 'silu' (Llama, Qwen)")
        self.act = act
        if not 1 <= batch <= LANES:
            raise ValueError(f"batch must be 1 to {LANES} (a row of each sequence a beat-row)")
        self.batch = batch
        B = batch  # noqa: N806
        # k_split = S > 1 (a K-split card, RailNetTop k_split): a linear's input goes out as
        # S parts of L = 8 ceil(n / 8S) words, a beat carrying word k of each (lin_data: part
        # p's at bits [32 p, 32 p + 32)), on the one scale of the whole vector, 0 past n --
        # loaded a row of each part at a time into a double buffer, as a batch's sequences
        if k_split > 1 and (batch > 1 or k_split & (k_split - 1) or k_split > LANES):
            raise ValueError("K-split: one sequence, a power of two parts, at most eight")
        self.k_split = k_split
        super().__init__(
            {
                "host_we": In(1),
                "host_addr": In(range(vdepth * B)),
                "host_wdata": In(64),
                "host_rdata": Out(64),
                "w_we": In(1),
                "w_addr": In(range(wdepth)),
                "w_data": In(64),
                "p_we": In(1),
                "p_addr": In(range(pdepth)),
                "p_data": In(INSTR_W),
                "pos": In(16 * B),
                "start": In(1),
                "busy": Out(1),
                "done": Out(1),
                # each linear's exponent offset (its rails' base - rail_scale_exp)
                "l_we": In(1),
                "l_addr": In(range(ldepth)),
                "l_data": In(signed(16)),
                "lin_data": Out(32 * max(B, k_split)),
                "lin_exp": Out(signed(12)),
                "lin_valid": Out(1),
                "lin_ready": In(1),
                "lin_last": Out(1),
                "lin_id": Out(16),
                "lin_rows": Out(16),
                # the linear's results are raw (the top-k unit's words, a token's after
                # another's, without the beat's token): valid with lin_valid
                "lin_raw": Out(1),
                # a prefill ATTN (n = 1) waits at its start (attn_wait) until attn_go: several
                # layer units (LayerSeqArray) start it together, once every one has written
                # its tokens' keys; kv_shared: the KVW / ATTN running is a prefill one (its
                # slots the first sequence's, shared by every unit's tokens)
                "attn_go": In(1, init=1),
                "attn_wait": Out(1),
                "kv_shared": Out(1),
                "res_data": In(32 * res_words),
                "res_keep": In(res_words, init=(1 << res_words) - 1),
                "res_valid": In(1),
                "res_ready": Out(1),
                # batched: the result beat's sequence (a batched card's gather, token by token)
                **({"res_user": In(range(B))} if B > 1 else {}),
                # the last run's cycles, start to END, and of them those in LIN (the input's
                # largest magnitude, the input out, the results back)
                "perf_run": Out(48),
                "perf_lin": Out(48),
                "perf_pc": Out(16),  # the instruction being run
                **(self._kv_ports() if kv_port else {}),
            }
        )

    def attn_probe(self, batch: int | None = None) -> AttnHead:
        """An attention unit as this sequencer builds it with its cache in card memory: its
        ports' shapes, and what ``CardMemory`` (hardware/rtl/card_mem.py) lays out by
        (``batch``: the slots of that many sequences, not this sequencer's)."""
        slots = self.layers * self.kv_heads * (batch or self.batch)
        return AttnHead(self.d_pad, self.n_max, slots=slots,
                        heads=self.heads // self.kv_heads, lanes=self.attn_lanes, v32=self.kv_v32,
                        kv_port=True, kv_fifo=self.kv_fifo)  # fmt: skip

    def _kv_ports(self) -> dict:
        """kv_port: the cache's write port and AttnHead's request and answer ports."""
        slots = range(max(2, self.layers * self.kv_heads * self.batch))
        probe = self.attn_probe()
        through = {name: (In if mem.flow == wiring.In else Out)(mem.shape)
                   for name, mem in probe.signature.members.items()
                   if name.startswith(("k_req", "k_rsp", "v_req", "v_rsp"))}  # fmt: skip
        return {
            "kv_wr_valid": Out(1),
            "kv_wr_ready": In(1),
            "kv_wr_value": Out(1),  # 0: a key's chunk, 1: a value's
            "kv_wr_slot": Out(slots),
            "kv_wr_key": Out(range(self.n_max)),
            "kv_wr_chunk": Out(range(self.chunks)),
            "kv_wr_data": Out(64 * LANES),  # kv_v32 values: the 256 packed bits, low
            **({"kv_wr_base": Out(signed(13)), "kv_lost": Out(1)} if self.kv_v32 else {}),
            "kv_wr_pending": In(1),
        } | through

    def elaborate(self, platform):
        m = Module()
        hd, ch = self.head_dim, self.chunks
        group = self.heads // self.kv_heads
        W = LANES  # words a row of the banked memories; values a cycle in the units
        assert self.vdepth % W == 0 and self.wdepth % W == 0 and hd % W == 0
        half = hd // 2
        assert half % W == 0 or hd == W, "rotary partners a whole chunk apart, or in a chunk"
        vrows, wrows = self.vdepth // W, self.wdepth // W
        B = self.batch  # noqa: N806
        vrows_all = vrows * B  # every sequence's vmem, one after the other

        # ---- vmem and wmem: eight banks, word a in bank a % 8 at row a // 8 ----
        vbanks = [Memory(shape=64, depth=vrows_all, init=[]) for _ in range(W)]
        wbanks = [Memory(shape=64, depth=wrows, init=[]) for _ in range(W)]
        for k in range(W):
            m.submodules[f"vmem{k}"], m.submodules[f"wmem{k}"] = vbanks[k], wbanks[k]
        vwp = [b.write_port() for b in vbanks]
        rap = [b.read_port(domain="sync") for b in vbanks]
        rbp = [b.read_port(domain="sync") for b in vbanks]
        wwp = [b.write_port() for b in wbanks]
        wrp = [b.read_port(domain="sync") for b in wbanks]
        pmem = Memory(shape=INSTR_W, depth=self.pdepth, init=[])
        m.submodules.pmem = pmem
        pw, pr = pmem.write_port(), pmem.read_port(domain="sync")
        ltab = Memory(shape=signed(16), depth=self.ldepth, init=[])
        m.submodules.ltab = ltab
        lw, lr = ltab.write_port(), ltab.read_port(domain="sync")
        m.d.comb += [lw.en.eq(self.l_we), lw.addr.eq(self.l_addr), lw.data.eq(self.l_data)]

        # two row-wide read ports on vmem (A, B), one on wmem; a single word's read picks
        # its word from the row a cycle later
        ra_row, rb_row = Signal(range(vrows_all)), Signal(range(vrows_all))
        wr_row = Signal(range(wrows))
        ra_sel, rb_sel = Signal(3), Signal(3)
        ra_sel_d, rb_sel_d = Signal(3), Signal(3)
        m.d.sync += [ra_sel_d.eq(ra_sel), rb_sel_d.eq(rb_sel)]
        # batched: the sequence an instruction runs for (sq), and each port's row offset --
        # that sequence's vmem by default, a linear's states pick their own
        sq = Signal(range(max(2, B)))
        if B > 1:
            a_base, w_base = Signal(range(vrows_all)), Signal(range(vrows_all))
            m.d.comb += [a_base.eq(sq * vrows), w_base.eq(sq * vrows)]
            b_base = sq * vrows
        else:
            a_base = w_base = b_base = Const(0, 1)
        for k in range(W):
            m.d.comb += [
                rap[k].addr.eq(ra_row + a_base),
                rbp[k].addr.eq(rb_row + b_base),
                wrp[k].addr.eq(wr_row),
            ]
        ra_data = Cat(*[p.data for p in rap])
        rb_data = Cat(*[p.data for p in rbp])
        wr_data = Cat(*[p.data for p in wrp])
        ra_word = ra_data.word_select(ra_sel_d, 64)

        def lane(v, k):
            return v[64 * k : 64 * (k + 1)]

        def read_a(addr):  # a word: its row now, the word itself on ra_word next cycle
            m.d.comb += [ra_row.eq(addr >> 3), ra_sel.eq(addr[0:3])]

        # one writer of vmem at a time: the host when idle, else the state's own -- a word
        # (one bank) or a row (eight)
        w_en, w_row, w_mask = Signal(), Signal(range(vrows_all)), Signal(W)
        w_data, w_full, w_sel = Signal(64 * W), Signal(), Signal(3)
        # or up to eight consecutive words from any word on, across two rows (a linear's
        # results, R a beat): bank k takes word (k - base) mod 8 at its own row
        w_spread = Signal()
        w_rows = [Signal(range(vrows_all), name=f"w_row{k}") for k in range(W)]
        sp_first, sp_count, sp_mag = Signal(16), Signal(range(W + 1)), Signal(63)
        for k in range(W):
            m.d.comb += [
                vwp[k].en.eq(w_en & w_mask[k]),
                vwp[k].addr.eq(Mux(w_spread, w_rows[k], w_row) + w_base),
                vwp[k].data.eq(lane(w_data, k)),
            ]

        def write_spread(base, words, count):
            """words[i] (float64 bits) to word base + i, for i < count (<= 8)."""
            rot = base[0:3]
            for k in range(W):
                i = Signal(3, name=f"sp_i{k}")  # the word bank k takes
                m.d.comb += i.eq(k - rot)
                word = Signal(64, name=f"sp_w{k}")
                with m.Switch(i):
                    for n, wd in enumerate(words):
                        with m.Case(n):
                            m.d.comb += word.eq(wd)
                m.d.comb += [
                    w_rows[k].eq((base + i) >> 3),
                    w_mask[k].eq(i < count),
                    w_data[64 * k : 64 * (k + 1)].eq(word),
                ]
            mags = [Signal(63, name=f"sp_m{n}") for n in range(len(words))]
            for n, wd in enumerate(words):
                m.d.comb += mags[n].eq(Mux(n < count, wd[0:63], 0))
            m.d.comb += [
                w_en.eq(1),
                w_spread.eq(1),
                sp_first.eq(base),
                sp_count.eq(count),
                sp_mag.eq(max_mag_words(mags)),
            ]

        def write_word(addr, data):
            d64 = Signal(64, name="ww_data")  # data to 64 bits first (a signed value extended)
            m.d.comb += [
                d64.eq(data),
                w_en.eq(1),
                w_row.eq(addr >> 3),
                w_sel.eq(addr[0:3]),
                w_mask.eq(Const(1, W) << addr[0:3]),
                w_data.eq(d64.replicate(W)),
            ]

        def write_row(row, data):
            m.d.comb += [w_en.eq(1), w_full.eq(1), w_row.eq(row), w_mask.eq((1 << W) - 1),
                         w_data.eq(data)]  # fmt: skip

        for k in range(W):  # the host's scales, a word at a time
            m.d.comb += [
                wwp[k].en.eq(self.w_we & (self.w_addr[0:3] == k)),
                wwp[k].addr.eq(self.w_addr >> 3),
                wwp[k].data.eq(self.w_data),
            ]
        m.d.comb += [
            pw.en.eq(self.p_we),
            pw.addr.eq(self.p_addr),
            pw.data.eq(self.p_data),
            self.host_rdata.eq(ra_word),
        ]

        def max_mag_words(level):
            """The largest of 63-bit magnitudes."""
            level = list(level)
            while len(level) > 1:
                nxt = []
                for k in range(0, len(level), 2):
                    if k + 1 == len(level):
                        nxt.append(level[k])
                        continue
                    v = Signal(63)
                    m.d.comb += v.eq(Mux(level[k + 1] > level[k], level[k + 1], level[k]))
                    nxt.append(v)
                level = nxt
            return level[0]

        def max_mag(words):
            """The largest magnitude (float64 bits without the sign) of ``words``."""
            level = [w[0:63] for w in words]
            while len(level) > 1:
                nxt = []
                for k in range(0, len(level), 2):
                    v = Signal(63)
                    m.d.comb += v.eq(Mux(level[k + 1] > level[k], level[k + 1], level[k]))
                    nxt.append(v)
                level = nxt
            return level[0]

        # ---- the units, eight of each element-wise one ----
        norm_h, norm_d = RmsNorm8(self.hidden, self.eps), RmsNorm8(hd, self.eps)
        adds = [Fp64Add() for _ in range(W)]
        gelus = [(GeluTanh if self.act == "gelu" else SiluMul)() for _ in range(W)]
        ropes = [Rope() for _ in range(W)]
        # the query heads of a key-value head together, sharing its keys' and values' reads
        attn = AttnHead(self.d_pad, self.n_max, slots=self.layers * self.kv_heads * B,
                        heads=group, lanes=self.attn_lanes, v32=self.kv_v32,
                        kv_port=self.kv_port, kv_fifo=self.kv_fifo)  # fmt: skip
        if self.kv_port:  # the attention's requests out and their answers in, as they are
            for name, mem in attn.signature.members.items():
                if name.startswith(("k_req", "k_rsp", "v_req", "v_rsp")):
                    if mem.flow == wiring.In:
                        m.d.comb += getattr(attn, name).eq(getattr(self, name))
                    else:
                        m.d.comb += getattr(self, name).eq(getattr(attn, name))
        kv_lost = Signal()  # kv_port, kv_v32: a value KVW wrote had bits the 32 lose (sticky)
        if self.kv_port and self.kv_v32:
            m.d.comb += self.kv_lost.eq(kv_lost)
        last_k_now = Signal(signed(16))  # set below, once last_ks exist
        pos_now = self.pos.word_select(sq, 16) if B > 1 else self.pos
        # the units' clock enable: off while the sequencer is idle or a linear runs -- most of a
        # token on a card of few tiles. No unit holds work across those states (every
        # instruction waits for its units), so frozen they lose nothing; in silicon a gated
        # clock saves their power. A cycle-based simulator skips their registers' updates on an
        # enable, and their logic too on a gated clock (unit_clock="gated", below).
        units_on = Signal()
        if self.unit_clock == "gated":
            m.domains.units = units = ClockDomain("units", local=True)
            m.domains.units_en = cd_en = ClockDomain(
                "units_en", clk_edge="neg", reset_less=True, local=True
            )
            en_l = Signal()  # the enable, steady while the clock is high
            rst = ResetSignal(allow_reset_less=True)
            m.d.comb += cd_en.clk.eq(ClockSignal())
            m.d.units_en += en_l.eq(units_on | rst)  # running through a reset, which it takes
            m.d.comb += [units.clk.eq(ClockSignal() & en_l), units.rst.eq(rst)]
            on = DomainRenamer("units")
        else:
            on = EnableInserter(units_on)
        m.submodules.norm_h, m.submodules.norm_d = on(norm_h), on(norm_d)
        m.submodules.attn = on(attn)
        for u in (norm_h, norm_d):  # their row and scale reads, a cycle after the address
            m.d.comb += [u.x_data.eq(ra_data), u.w_data.eq(wr_data)]
        for k in range(W):
            m.submodules[f"add{k}"], m.submodules[f"gelu{k}"] = on(adds[k]), on(gelus[k])
            m.submodules[f"rope{k}"] = on(ropes[k])

        # the instruction being run
        f = {name: Signal(width, name=f"i_{name}") for name, (_, width) in _FIELDS.items()}
        # batched: each sequence its own KV slots -- or, a KVW / ATTN with n = 1 (a prompt's
        # tokens prefilled together), every one the first sequence's: token s at its own
        # position, each key written before any token attends, and a token reading only the
        # keys up to its position (n = pos + 1), so the cache and each token's attention are
        # what feeding the tokens one at a time gives
        sq_slot = Mux(f["n"][0], 0, sq * (self.layers * self.kv_heads)) if B > 1 else 0
        pc = Signal(range(self.pdepth))
        i = Signal(16)  # element / chunk index
        j = Signal(16)  # results written (rows, or words)
        r = Signal(16)  # row / head
        phase = Signal(4)
        qh = Signal(range(max(2, group)))  # query head within its key-value head's group
        # ATTN's outputs, written as they come while the next key-value head's queries load and
        # its run starts: the run (key-value head), the query head and the columns written
        r_o, qh_o, j_o = Signal(16), Signal(range(max(2, group))), Signal(16)
        v_iss = Signal()  # the read ports' data are an issued chunk's
        m.d.sync += v_iss.eq(0)

        # ---- ADD / GELU: eight elements a cycle ----
        # each unit takes an issue only of its own instruction: v_iss pulses for every
        # instruction that reads rows (ADD / GELU, ROPE, LIN's scan), and a unit fed another's
        # rows would hand its results to the next instruction that uses it (Qwen2's ROPE right
        # after the bias ADDs wrote the ADDs' rows into the rotated queries)
        is_add = f["op"] == ADD
        is_act = f["op"] == GELU
        add_w = is_add & f["aux"][0]  # an ADD whose b is in wmem (a bias)
        for k in range(W):
            m.d.comb += [
                adds[k].a.eq(lane(ra_data, k)),
                adds[k].b.eq(Mux(add_w, lane(wr_data, k), lane(rb_data, k))),
                adds[k].sub.eq(0),
                adds[k].valid_in.eq(v_iss & is_add),
                gelus[k].x.eq(lane(ra_data, k)),
                gelus[k].mul.eq(lane(rb_data, k)),
                gelus[k].valid_in.eq(v_iss & is_act),
            ]
        ew_v = Mux(is_add, adds[0].valid_out, gelus[0].valid_out)
        ew_y = Mux(is_add, Cat(*[a.y for a in adds]), Cat(*[g.y for g in gelus]))

        # ---- the rotary: (x, partner) chunks, then (cos, sin): eight values per two cycles ----
        rx, ro = Signal(64 * W), Signal(64 * W)
        r_first = Signal(W)
        for k in range(W):
            m.d.comb += [
                ropes[k].x.eq(lane(rx, k)),
                ropes[k].other.eq(lane(ro, k)),
                ropes[k].cos.eq(lane(ra_data, k)),
                ropes[k].sin.eq(lane(rb_data, k)),
                ropes[k].first_half.eq(r_first[k]),
                ropes[k].valid_in.eq(v_iss & (f["op"] == ROPE)),
            ]
        if hd == W:  # a head of eight: lane k's partner is lane k +- 4 of the same chunk
            partner = Cat(*[lane(rb_data, (k + half) % W) for k in range(W)])
            first_lanes = Const(sum(1 << k for k in range(half)), W)
        else:
            partner = rb_data

        # ---- the attention's output groups, buffered and written a row a cycle ----
        yq = SyncFIFOBuffered(width=64 * W * group + 8, depth=max(4, attn.groups + 1))
        m.submodules.yq = yq
        m.d.comb += [yq.w_data.eq(Cat(attn.y, attn.y_group)), yq.w_en.eq(attn.y_valid)]

        # ---- block-fixed integers (bf16_tile_model.block_fixed) and float32 results back ----
        l_off = Signal(signed(16))

        def block_fixed_of(x, mx, nm=""):
            """x (float64 bits) as the block-fixed integer of a vector whose largest
            magnitude is mx, and that vector's power of two."""
            em = Signal(signed(13), name=f"em{nm}")  # floor(log2 max |x|)
            m_ef, m_mt = mx[52:63], mx[0:52]
            msb = Signal(signed(13), name=f"msb{nm}")  # a subnormal maximum's leading one
            for b in range(52):
                with m.If(m_mt[b]):
                    m.d.comb += msb.eq(b)
            m.d.comb += em.eq(Mux(m_ef != 0, m_ef - 1023, msb - 1074))
            zero_vec = mx == 0
            le = Signal(signed(12), name=f"lin_e{nm}")  # em + 1 - 31 (0: all zero)
            m.d.comb += le.eq(Mux(zero_vec, 0, em - 30))
            x_ef, x_mt = x[52:63], x[0:52]
            x_m = Cat(x_mt, x_ef != 0)  # the 53-bit significand
            x_e = Signal(signed(13), name=f"x_e{nm}")
            m.d.comb += x_e.eq(Mux(x_ef != 0, x_ef - 1023, -1022))
            sh = Signal(signed(14), name=f"sh{nm}")  # x / 2^e = x_m * 2^-sh, sh >= 22
            m.d.comb += sh.eq(22 + em - x_e)
            shu = Signal(6, name=f"shu{nm}")
            m.d.comb += shu.eq(Mux(sh > 55, 55, sh))
            kept = Signal(33, name=f"kept{nm}")
            m.d.comb += kept.eq(x_m >> shu)
            guard = Signal(name=f"guard{nm}")
            sticky = Signal(name=f"sticky{nm}")
            shg = Signal(6, name=f"shg{nm}")  # the guard bit's position (sh >= 22)
            m.d.comb += [
                shg.eq(shu - 1),
                guard.eq((x_m >> shg)[0]),
                sticky.eq((x_m & ((Const(1, 64) << shg) - 1)) != 0),
            ]
            mag = Signal(33, name=f"mag{nm}")
            m.d.comb += mag.eq(kept + (guard & (sticky | kept[0])))
            mag_c = Signal(32, name=f"mag_c{nm}")
            m.d.comb += mag_c.eq(Mux(mag >= (1 << 31), (1 << 31) - 1, mag))
            q = Signal(32, name=f"q_word{nm}")
            m.d.comb += q.eq(Mux(zero_vec, 0, Mux(x[63], -mag_c, mag_c)))
            return q, le

        # each sequence's input's largest magnitude (float64 bits without the sign)
        mxs = [Signal(63, name=f"mx{t}" if B > 1 else "mx") for t in range(B)]
        # each sequence's last linear's power of two (v_proj's, when KVW stores v)
        last_ks = [Signal(signed(16), name=f"last_k{t}") for t in range(B)]
        if B == 1:
            m.d.comb += last_k_now.eq(last_ks[0])
        else:
            with m.Switch(sq):
                for t in range(B):
                    with m.Case(t):
                        m.d.comb += last_k_now.eq(last_ks[t])
        mx = mxs[0]
        S = self.k_split  # noqa: N806
        P = B if B > 1 else S  # noqa: N806 -- the inputs a beat carries a word of
        if B == 1:
            q_word, lin_e = block_fixed_of(ra_word, mx)
            lin_es = [lin_e]
        if B == 1 and S > 1:
            # K-split: a row of each part in a bank of the double buffer, a word of each a
            # beat (LIN_BSEND); every part on the vector's one scale, 0 past its length
            bufs = [[Signal(64 * W, name=f"xbuf{bk}_{t}") for t in range(S)] for bk in (0, 1)]
            full = [Signal(name=f"xfull{bk}") for bk in (0, 1)]
            ld_row, ld_t, ld_bank = Signal(16), Signal(range(S)), Signal()
            ld_v, ld_t_d, ld_bank_d = Signal(), Signal(range(S)), Signal()
            em_row, em_i, em_bank = Signal(16), Signal(range(W)), Signal()
            part_rows = Signal(16)  # L / 8: a part's rows
            q_words = []
            for t in range(S):
                row = Mux(em_bank, bufs[1][t], bufs[0][t])
                q, _ = block_fixed_of(row.word_select(em_i, 64), mx, f"s{t}")
                idx = Signal(17, name=f"split_idx{t}")  # the input this word is
                m.d.comb += idx.eq(((t * part_rows + em_row) << 3) + em_i)
                q_words.append(Mux(idx < f["n"], q, 0))
        elif B > 1:
            # the linear's inputs, a row of each sequence in a bank of the double buffer,
            # sent a word of each a beat (the loader and the emitter, in LIN_BSEND)
            bufs = [[Signal(64 * W, name=f"xbuf{bk}_{t}") for t in range(B)] for bk in (0, 1)]
            full = [Signal(name=f"xfull{bk}") for bk in (0, 1)]
            ld_row, ld_t, ld_bank = Signal(16), Signal(range(B)), Signal()
            ld_v, ld_t_d, ld_bank_d = Signal(), Signal(range(B)), Signal()
            em_row, em_i, em_bank = Signal(16), Signal(range(W)), Signal()
            em_words = []
            for t in range(B):
                row = Mux(em_bank, bufs[1][t], bufs[0][t])
                em_words.append(row.word_select(em_i, 64))
            conv = [block_fixed_of(em_words[t], mxs[t], str(t)) for t in range(B)]
            q_words = [q for q, _ in conv]
            lin_es = [le for _, le in conv]
            lin_e = lin_es[0]
            q_word = q_words[0]  # (LIN_SEND, a sequence at a time, is not used batched)
            js = [Signal(17, name=f"j{t}") for t in range(B)]  # each sequence's results in
            rt = Signal(range(B))  # raw results' sequence (they come token by token)
            o_maxs = [Signal(63, name=f"o_max{t}") for t in range(B)]
        # a float32 result times 2^(lin_e + l_off), as float64 (the card's are never subnormal);
        # R of them a beat
        R = self.res_words  # noqa: N806
        if B > 1:
            res_tok = Signal(range(B))  # the beat's sequence (raw results: by count)
            m.d.comb += res_tok.eq(Mux(f["aux"][0], rt, self.res_user))
            res_le = Signal(signed(12))
            with m.Switch(res_tok):
                for t in range(B):
                    with m.Case(t):
                        m.d.comb += res_le.eq(lin_es[t])
        else:
            res_le = lin_e
        res_f64, res_raw = [], []
        for n in range(R):
            rs = self.res_data[32 * n : 32 * (n + 1)]
            r_e8, r_m23 = rs[23:31], rs[0:23]
            r_e = Signal(signed(16), name=f"r_e{n}")
            m.d.comb += r_e.eq(r_e8 + (1023 - 127) + res_le + l_off)
            f64 = Signal(64, name=f"res_f64_{n}")
            m.d.comb += f64.eq(
                Mux(r_e8 == 0, Cat(Const(0, 63), rs[31]),
                    Cat(Const(0, 29), r_m23, r_e[0:11], rs[31]))
            )  # fmt: skip
            res_f64.append(f64)
            res_raw.append(Cat(rs, Const(0, 32)))
        res_count = Signal(range(R + 1))  # the beat's results (res_keep is a prefix)
        for n in range(R):
            with m.If(self.res_keep[n]):
                m.d.comb += res_count.eq(n + 1)

        # a linear whose input is the one before's (q, k, v; gate, up): the vector's largest
        # magnitude is already in mx -- nothing wrote it in between
        same_in, last_a, last_n = Signal(), Signal(16), Signal(16)
        # what the instruction running has written to vmem: o_cnt words, the lowest at o_lo,
        # the highest below o_hi, their largest magnitude o_max -- no instruction writes a
        # word twice, so o_hi - o_lo == o_cnt says they are every word of [o_lo, o_hi), in
        # whatever order (grouped attention writes its heads' rows interleaved). A linear on
        # exactly that vector (q on the norm's output, o on the attention's, down on GELU's)
        # takes its maximum instead of scanning its input again
        o_lo, o_hi, o_cnt = Signal(16), Signal(17), Signal(17)
        o_max, o_ok = Signal(63), Signal()

        def field(word, name):
            lo, width = _FIELDS[name]
            return word[lo : lo + width]

        # an instruction done: the next one, or (batched) the same one for the next sequence
        done_state = "FETCH" if B == 1 else "NEXT_SEQ"

        with m.FSM() as fsm:
            with m.State("IDLE"):
                with m.If(self.host_we):
                    write_word(self.host_addr, self.host_wdata)
                read_a(self.host_addr)
                with m.If(self.start):
                    m.d.sync += [pc.eq(0), same_in.eq(0), o_cnt.eq(0), o_ok.eq(0)]
                    m.next = "FETCH"
            with m.State("FETCH"):
                m.d.comb += [self.busy.eq(1), pr.addr.eq(pc)]
                m.next = "DECODE"
            with m.State("DECODE"):
                m.d.comb += self.busy.eq(1)
                for name, (lo, width) in _FIELDS.items():
                    m.d.sync += f[name].eq(pr.data[lo : lo + width])
                m.d.sync += [pc.eq(pc + 1), i.eq(0), j.eq(0), r.eq(0), phase.eq(0), qh.eq(0)]
                m.d.sync += [r_o.eq(0), qh_o.eq(0), j_o.eq(0)]
                m.d.sync += same_in.eq(0)  # any other instruction may write the vector
                m.d.sync += [o_cnt.eq(0), o_ok.eq(1)]  # this one's writes from here
                with m.Switch(pr.data[0:4]):
                    with m.Case(END):
                        m.d.comb += self.done.eq(1)
                        m.next = "IDLE"
                    with m.Case(NORM):
                        m.next = "NORM_X"
                    with m.Case(LIN):
                        d_a, d_n = field(pr.data, "a"), field(pr.data, "n")
                        d_c, d_m = field(pr.data, "c"), field(pr.data, "m")
                        # its results (and a raw one's power of two, at c + m) not on its input
                        m.d.sync += [
                            last_a.eq(d_a),
                            last_n.eq(d_n),
                            same_in.eq((d_c >= d_a + d_n) | (d_c + d_m < d_a)),
                        ]
                        with m.If(same_in & (d_a == last_a) & (d_n == last_n)):
                            m.next = "LIN_PRIME"
                        with m.Elif(
                            o_ok
                            & (o_cnt != 0)
                            & (d_a == o_lo)
                            & (d_n == o_cnt)
                            & (o_hi - o_lo == o_cnt)
                        ):
                            # the vector the last instruction wrote (each sequence's)
                            if B == 1:
                                m.d.sync += mx.eq(o_max)
                            else:
                                m.d.sync += [mxs[t].eq(o_maxs[t]) for t in range(B)]
                            m.next = "LIN_PRIME"
                        with m.Else():
                            m.d.sync += [x.eq(0) for x in mxs]
                            m.next = "LIN_MAX"
                    with m.Case(ROPE):
                        m.next = "ROPE"
                    with m.Case(KVW):
                        m.next = "GATHER"
                    with m.Case(ATTN):
                        with m.If(field(pr.data, "n")[0]):  # prefill: every unit's keys first
                            m.next = "ATTN_BARRIER"
                        with m.Else():
                            m.next = "GATHER"
                    with m.Case(GELU, ADD):
                        m.next = "EW"
            with m.State("ATTN_BARRIER"):
                m.d.comb += [self.busy.eq(1), self.attn_wait.eq(1)]
                with m.If(self.attn_go):
                    m.next = "GATHER"
            if B > 1:
                with m.State("NEXT_SEQ"):  # its maximum kept; the next sequence's run, or done
                    m.d.comb += self.busy.eq(1)
                    with m.Switch(sq):
                        for t in range(B):
                            with m.Case(t):
                                m.d.sync += o_maxs[t].eq(o_max)
                    with m.If(sq == B - 1):
                        m.d.sync += sq.eq(0)
                        m.next = "FETCH"
                    with m.Else():
                        m.d.sync += [sq.eq(sq + 1), i.eq(0), j.eq(0), r.eq(0), phase.eq(0),
                                     qh.eq(0), r_o.eq(0), qh_o.eq(0), j_o.eq(0), o_cnt.eq(0)]  # fmt: skip
                        with m.Switch(f["op"]):
                            with m.Case(NORM):
                                m.next = "NORM_X"
                            with m.Case(ROPE):
                                m.next = "ROPE"
                            with m.Case(KVW, ATTN):
                                m.next = "GATHER"
                            with m.Case(GELU, ADD):
                                m.next = "EW"

            # -- ADD / GELU: a row of each operand a cycle, a row of results a cycle --
            with m.State("EW"):
                m.d.comb += self.busy.eq(1)
                rows = f["n"] >> 3
                m.d.comb += [ra_row.eq((f["a"] >> 3) + i), rb_row.eq((f["b"] >> 3) + i),
                             wr_row.eq((f["w"] >> 3) + i)]  # fmt: skip
                with m.If(i < rows):
                    m.d.sync += [i.eq(i + 1), v_iss.eq(1)]
                with m.If(ew_v):
                    write_row((f["c"] >> 3) + j, ew_y)
                    m.d.sync += j.eq(j + 1)
                with m.If((j == rows) & (i == rows)):
                    m.next = done_state

            # -- ROPE: (x, partner), then (cos, sin), a chunk per two cycles --
            with m.State("ROPE"):
                m.d.comb += self.busy.eq(1)
                total = (f["m"] * hd) >> 3  # chunks over the heads
                e0 = Signal(16)  # the chunk's first element within its head
                h0 = Signal(16)  # its head's first word
                m.d.comb += [e0.eq((i << 3) % hd), h0.eq((i << 3) - e0)]
                with m.If(phase == 0):
                    with m.If(i < total):
                        m.d.comb += ra_row.eq((f["a"] >> 3) + i)
                        if hd == W:
                            m.d.comb += rb_row.eq((f["a"] >> 3) + i)
                        else:
                            part = Mux(e0 < half, e0 + half, e0 - half)
                            m.d.comb += rb_row.eq((f["a"] + h0 + part) >> 3)
                        m.d.sync += phase.eq(1)
                with m.Else():
                    m.d.comb += [ra_row.eq((f["b"] + e0) >> 3), rb_row.eq((f["b"] + hd + e0) >> 3)]
                    first = first_lanes if hd == W else Mux(e0 < half, (1 << W) - 1, 0)
                    m.d.sync += [rx.eq(ra_data), ro.eq(partner), r_first.eq(first), phase.eq(0),
                                 i.eq(i + 1), v_iss.eq(1)]  # fmt: skip
                with m.If(ropes[0].valid_out):
                    write_row((f["c"] >> 3) + j, Cat(*[u.y for u in ropes]))
                    m.d.sync += j.eq(j + 1)
                with m.If((j == total) & (i == total)):
                    m.next = done_state

            # -- NORM: each row through RmsNorm8, which reads its row and scale itself --
            with m.State("NORM_X"):  # the row's start, once the unit is free
                m.d.comb += self.busy.eq(1)
                with m.If(f["n"][0]):
                    with m.If(~norm_d.busy):
                        m.d.comb += norm_d.start.eq(1)
                        m.next = "NORM_RUN"
                with m.Else():
                    with m.If(~norm_h.busy):
                        m.d.comb += norm_h.start.eq(1)
                        m.next = "NORM_RUN"
            with m.State("NORM_RUN"):
                m.d.comb += self.busy.eq(1)
                head = f["n"][0]
                width = Mux(head, hd, self.hidden)
                base = r * width
                x_addr = Mux(head, norm_d.x_addr, norm_h.x_addr)
                s_addr = Mux(head, norm_d.w_addr, norm_h.w_addr)
                m.d.comb += [
                    ra_row.eq(((f["a"] + base) >> 3) + x_addr),
                    wr_row.eq((f["w"] >> 3) + s_addr),
                ]
                y_v = Mux(head, norm_d.y_valid, norm_h.y_valid)
                with m.If(y_v):
                    write_row(((f["c"] + base) >> 3) + Mux(head, norm_d.y_chunk, norm_h.y_chunk),
                              Mux(head, norm_d.y, norm_h.y))  # fmt: skip
                with m.If(Mux(head, norm_d.done, norm_h.done)):
                    m.d.sync += r.eq(r + 1)
                    with m.If(r + 1 == f["m"]):
                        m.next = done_state
                    with m.Else():
                        m.next = "NORM_X"

            # -- LIN: the input's largest magnitude, the input out of the port as block-fixed
            # integers, the float32 results back --
            with m.State("LIN_MAX"):  # a row of the input a cycle
                m.d.comb += [self.busy.eq(1), ra_row.eq((f["a"] >> 3) + i), lr.addr.eq(f["w"])]
                rows = f["n"] >> 3
                with m.If(i < rows):
                    m.d.sync += [i.eq(i + 1), v_iss.eq(1)]
                row_max = max_mag([lane(ra_data, k) for k in range(W)])
                if B == 1:
                    with m.If(v_iss & (row_max > mx)):
                        m.d.sync += mx.eq(row_max)
                else:
                    with m.Switch(sq):
                        for t in range(B):
                            with m.Case(t):
                                with m.If(v_iss & (row_max > mxs[t])):
                                    m.d.sync += mxs[t].eq(row_max)
                with m.If((i == rows) & ~v_iss):
                    m.d.sync += i.eq(0)
                    if B == 1:
                        m.next = "LIN_PRIME"
                    else:  # the next sequence's input, or every one's done
                        with m.If(sq == B - 1):
                            m.d.sync += sq.eq(0)
                            m.next = "LIN_PRIME"
                        with m.Else():
                            m.d.sync += sq.eq(sq + 1)
            with m.State("LIN_PRIME"):  # the first word's read, the linear's exponent offset's
                m.d.comb += [self.busy.eq(1), lr.addr.eq(f["w"])]
                if B == 1 and S > 1:
                    m.d.sync += [ld_row.eq(0), ld_t.eq(0), ld_bank.eq(0), ld_v.eq(0),
                                 em_row.eq(0), em_i.eq(0), em_bank.eq(0),
                                 part_rows.eq((f["n"] + 8 * S - 1) >> (8 * S - 1).bit_length())]  # fmt: skip
                    m.d.sync += [x.eq(0) for x in full]
                    m.next = "LIN_BSEND"
                elif B == 1:
                    read_a(f["a"])
                    m.next = "LIN_SEND"
                else:
                    m.d.sync += [ld_row.eq(0), ld_t.eq(0), ld_bank.eq(0), ld_v.eq(0),
                                 em_row.eq(0), em_i.eq(0), em_bank.eq(0), rt.eq(0)]  # fmt: skip
                    m.d.sync += [x.eq(0) for x in full] + [x.eq(0) for x in js]
                    m.next = "LIN_BSEND"
            if P > 1:
                with m.State("LIN_BSEND"):  # B inputs: a row of each loaded, 8 beats sent a row
                    # (K-split: the S parts of one input, L / 8 rows each)
                    rows_n = f["n"] >> 3 if B > 1 else part_rows
                    m.d.comb += [self.busy.eq(1), self.lin_id.eq(f["w"]),
                                 self.lin_rows.eq(f["m"]), self.lin_exp.eq(lin_e),
                                 lr.addr.eq(f["w"])]  # fmt: skip
                    m.d.sync += l_off.eq(lr.data)
                    # the loader: row ld_row of sequence ld_t into bank ld_bank, if it is free
                    ld_free = Mux(ld_bank, ~full[1], ~full[0])
                    with m.If((ld_row < rows_n) & ld_free):
                        if B > 1:
                            m.d.comb += [ra_row.eq((f["a"] >> 3) + ld_row), a_base.eq(ld_t * vrows)]
                        else:
                            m.d.comb += ra_row.eq((f["a"] >> 3) + ld_t * part_rows + ld_row)
                        m.d.sync += [ld_v.eq(1), ld_t_d.eq(ld_t), ld_bank_d.eq(ld_bank)]
                        with m.If(ld_t == P - 1):
                            m.d.sync += [ld_t.eq(0), ld_row.eq(ld_row + 1), ld_bank.eq(~ld_bank)]
                        with m.Else():
                            m.d.sync += ld_t.eq(ld_t + 1)
                    with m.Else():
                        m.d.sync += ld_v.eq(0)
                    with m.If(ld_v):  # the row read last cycle
                        for bk in (0, 1):
                            for t in range(P):
                                with m.If((ld_bank_d == bk) & (ld_t_d == t)):
                                    m.d.sync += bufs[bk][t].eq(ra_data)
                            with m.If((ld_bank_d == bk) & (ld_t_d == P - 1)):
                                m.d.sync += full[bk].eq(1)
                    # the emitter: word em_i of every sequence's row in bank em_bank, a beat
                    em_full = Mux(em_bank, full[1], full[0])
                    with m.If(em_full):
                        m.d.comb += [
                            self.lin_data.eq(Cat(*q_words)),
                            self.lin_valid.eq(1),
                            self.lin_last.eq((em_row == rows_n - 1) & (em_i == W - 1)),
                        ]
                        with m.If(self.lin_ready):
                            m.d.sync += em_i.eq(em_i + 1)
                            with m.If(em_i == W - 1):
                                m.d.sync += [em_i.eq(0), em_row.eq(em_row + 1),
                                             em_bank.eq(~em_bank)]  # fmt: skip
                                with m.If(em_bank):
                                    m.d.sync += full[1].eq(0)
                                with m.Else():
                                    m.d.sync += full[0].eq(0)
                                with m.If(em_row == rows_n - 1):
                                    m.next = "LIN_RECV"
            with m.State("LIN_SEND"):  # a word a cycle: word i on the port, the next one read
                m.d.comb += [self.busy.eq(1), self.lin_id.eq(f["w"]), self.lin_rows.eq(f["m"]),
                             self.lin_exp.eq(lin_e), lr.addr.eq(f["w"])]  # fmt: skip
                m.d.sync += l_off.eq(lr.data)
                m.d.comb += [
                    self.lin_data.eq(q_word),
                    self.lin_valid.eq(1),
                    self.lin_last.eq(i == f["n"] - 1),
                ]
                with m.If(self.lin_ready):
                    read_a(f["a"] + i + 1)
                    m.d.sync += i.eq(i + 1)
                    with m.If(i == f["n"] - 1):
                        m.next = "LIN_RECV"
                with m.Else():
                    read_a(f["a"] + i)
            with m.State("LIN_RECV"):
                m.d.comb += [self.busy.eq(1), self.res_ready.eq(1), self.lin_id.eq(f["w"]),
                             self.lin_rows.eq(f["m"]), self.lin_exp.eq(lin_e)]  # fmt: skip
                raw = f["aux"][0]
                if B == 1:
                    with m.If(self.res_valid):
                        words = [Mux(raw, res_raw[n], res_f64[n]) for n in range(R)]
                        write_spread(f["c"] + j, words, res_count)
                        m.d.sync += j.eq(j + res_count)
                    with m.If(j == f["m"]):
                        m.d.sync += last_ks[0].eq(lin_e + l_off)
                        with m.If(raw):
                            m.next = "LIN_EXP"
                        with m.Else():
                            m.next = "FETCH"
                else:
                    j_tok = Signal(17)
                    with m.Switch(res_tok):
                        for t in range(B):
                            with m.Case(t):
                                m.d.comb += j_tok.eq(js[t])
                    with m.If(self.res_valid):
                        words = [Mux(raw, res_raw[n], res_f64[n]) for n in range(R)]
                        m.d.comb += w_base.eq(res_tok * vrows)
                        write_spread(f["c"] + j_tok, words, res_count)
                        with m.Switch(res_tok):
                            for t in range(B):
                                with m.Case(t):
                                    m.d.sync += js[t].eq(js[t] + res_count)
                        with m.If(raw & (j_tok + res_count >= f["m"])):
                            m.d.sync += rt.eq(rt + 1)  # the next sequence's words
                    with m.If(Cat(*[x == f["m"] for x in js]).all()):
                        m.d.sync += [last_ks[t].eq(lin_es[t] + l_off) for t in range(B)]
                        with m.If(raw):
                            m.d.sync += sq.eq(0)
                            m.next = "LIN_EXP"
                        with m.Else():
                            m.next = "FETCH"
            with m.State("LIN_EXP"):  # raw: the results' power of two after them (lin_e is
                m.d.comb += self.busy.eq(1)  # the input's, mx kept until the next LIN_MAX)
                if B == 1:
                    write_word(f["c"] + f["m"], (lin_e + l_off).as_signed())
                    m.next = "FETCH"
                else:  # each sequence's, in its own vector
                    le_sq = Signal(signed(12))
                    with m.Switch(sq):
                        for t in range(B):
                            with m.Case(t):
                                m.d.comb += le_sq.eq(lin_es[t])
                    write_word(f["c"] + f["m"], (le_sq + l_off).as_signed())
                    with m.If(sq == B - 1):
                        m.d.sync += sq.eq(0)
                        m.next = "FETCH"
                    with m.Else():
                        m.d.sync += sq.eq(sq + 1)

            # -- KVW / ATTN: a head's chunks, a row a cycle --
            # KVW: for each key-value head r, its keys' chunks then its values' (phase 0 / 1);
            # ATTN: for each key-value head r, its query heads' chunks (head qh of the group,
            # the group's heads one after another in vmem), then its run started -- the next
            # head's queries loading under it (AttnHead's two runs in flight), the outputs
            # written as they come (the writer below)
            is_kv = f["op"] == KVW
            src = Mux(is_kv & phase[0], f["b"], f["a"])
            head_row = (src + Mux(is_kv, r * hd, r * (group * hd))) >> 3
            with m.State("GATHER"):  # the head's first chunk read (queries: into a free bank)
                m.d.comb += [self.busy.eq(1), ra_row.eq(head_row)]
                with m.If(is_kv | attn.q_ready):
                    m.next = "PUT"
            # kv_port: a chunk the memory does not take waits (and is read again)
            put_go = Signal()
            m.d.comb += put_go.eq(~is_kv | self.kv_wr_ready if self.kv_port else 1)
            with m.State("PUT"):  # chunk i on port A; chunk i + 1 read
                m.d.comb += [
                    self.busy.eq(1),
                    ra_row.eq(head_row + qh * ch + i + put_go),
                    attn.q_head.eq(qh),
                    attn.q_chunk.eq(i),
                    attn.q_data.eq(ra_data),
                    attn.q_we.eq(~is_kv),
                ]
                kv_slot, kv_value = f["w"] + r + sq_slot, phase[0]
                if self.kv_port:
                    m.d.comb += [
                        self.kv_wr_valid.eq(is_kv),
                        self.kv_wr_value.eq(kv_value),
                        self.kv_wr_slot.eq(kv_slot),
                        self.kv_wr_key.eq(pos_now),
                        self.kv_wr_chunk.eq(i),
                        self.kv_wr_data.eq(ra_data),
                    ]
                    if self.kv_v32:  # the values to 32 bits each, the key's base beside them
                        packed, lost = v32_pack(m, ra_data, 896 + last_k_now, "kvw_v32")
                        m.d.comb += [self.kv_wr_base.eq(896 + last_k_now)]
                        with m.If(kv_value):
                            m.d.comb += self.kv_wr_data.eq(packed)
                        with m.If(is_kv & kv_value & self.kv_wr_ready & lost):
                            m.d.sync += kv_lost.eq(1)
                else:
                    m.d.comb += [
                        attn.kv_slot.eq(kv_slot),
                        attn.kv_key.eq(pos_now),
                        *([attn.kv_vbase.eq(896 + last_k_now)] if self.kv_v32 else []),
                        attn.kv_chunk.eq(i),
                        attn.kv_data.eq(ra_data),
                        attn.kv_we.eq(Mux(is_kv, Mux(kv_value, 2, 1), 0)),
                    ]
                with m.If(put_go):
                    m.d.sync += i.eq(i + 1)
                with m.If(put_go & (i == ch - 1)):
                    m.d.sync += i.eq(0)
                    with m.If(~is_kv & (qh != group - 1)):
                        m.d.sync += qh.eq(qh + 1)  # the group's next query head
                    with m.Elif(is_kv):
                        with m.If(phase == 0):
                            m.d.sync += phase.eq(1)  # the values next
                            m.next = "GATHER"
                        with m.Else():
                            m.d.sync += [phase.eq(0), r.eq(r + 1)]
                            with m.If(r + 1 == f["m"]):
                                m.next = done_state
                            with m.Else():
                                m.next = "GATHER"
                    with m.Else():
                        m.d.sync += qh.eq(0)
                        m.next = "ATTN_GO"
            with m.State("ATTN_GO"):  # its run started once AttnHead takes one
                m.d.comb += self.busy.eq(1)
                n_keys = pos_now + 1
                window = f["aux"]
                m.d.comb += [
                    attn.n.eq(n_keys),
                    attn.lo.eq(Mux((window != 0) & (n_keys > window), n_keys - window, 0)),
                    attn.scale.eq(f["imm"]),
                    attn.slot.eq(f["w"] + r + sq_slot),
                ]
                with m.If(attn.ready & (~self.kv_wr_pending if self.kv_port else 1)):
                    m.d.comb += attn.start.eq(1)
                    m.d.sync += r.eq(r + 1)
                    with m.If((r + 1) * group == f["m"]):
                        m.next = "ATTN_WAIT"
                    with m.Else():
                        m.next = "GATHER"
            with m.State("ATTN_WAIT"):  # the last runs' outputs, their padding groups, done
                m.d.comb += self.busy.eq(1)
                with m.If((r_o * group == f["m"]) & ~attn.busy & ~yq.r_rdy):
                    m.next = done_state
        # ATTN's outputs, each group's rows a cycle (head qh_o's), into run r_o's heads
        attn_out = Signal()
        m.d.comb += attn_out.eq(
            (f["op"] == ATTN)
            & (
                fsm.ongoing("GATHER")
                | fsm.ongoing("PUT")
                | fsm.ongoing("ATTN_GO")
                | fsm.ongoing("ATTN_WAIT")
            )
        )
        y_o = yq.r_data[: 64 * W * group].word_select(qh_o, 64 * W)
        yg_o = yq.r_data[64 * W * group :]
        with m.If(attn_out & yq.r_rdy):
            with m.If(yg_o < ch):
                write_row(((f["c"] + r_o * (group * hd)) >> 3) + qh_o * ch + yg_o, y_o)
                with m.If(qh_o == group - 1):
                    m.d.comb += yq.r_en.eq(1)
                    m.d.sync += qh_o.eq(0)
                    with m.If(j_o + W == hd):  # the run's last group: the next run's from here
                        m.d.sync += [j_o.eq(0), r_o.eq(r_o + 1)]
                    with m.Else():
                        m.d.sync += j_o.eq(j_o + W)
                with m.Else():
                    m.d.sync += qh_o.eq(qh_o + 1)
            with m.Else():  # a padding group
                m.d.comb += yq.r_en.eq(1)
        # the running instruction's writes (the host's, while idle, are not an instruction's)
        w_first = Mux(w_spread, sp_first, Mux(w_full, w_row << 3, Cat(w_sel, w_row)))
        w_count = Mux(w_spread, sp_count, Mux(w_full, W, 1))
        w_mag = Mux(
            w_spread,
            sp_mag,
            Mux(w_full, max_mag([lane(w_data, k) for k in range(W)]), w_data[0:63]),
        )
        with m.If(w_en & ~fsm.ongoing("IDLE")):
            w_end = w_first + w_count
            with m.If(o_cnt == 0):
                m.d.sync += [o_lo.eq(w_first), o_hi.eq(w_end), o_cnt.eq(w_count),
                             o_max.eq(w_mag)]  # fmt: skip
            with m.Else():
                m.d.sync += o_cnt.eq(o_cnt + w_count)
                with m.If(w_first < o_lo):
                    m.d.sync += o_lo.eq(w_first)
                with m.If(w_end > o_hi):
                    m.d.sync += o_hi.eq(w_end)
                with m.If(w_mag > o_max):
                    m.d.sync += o_max.eq(w_mag)
        # performance counters: cleared when a run starts
        run_c, lin_c = Signal(48), Signal(48)
        m.d.comb += [self.perf_run.eq(run_c), self.perf_lin.eq(lin_c), self.perf_pc.eq(pc)]
        m.d.comb += self.lin_raw.eq(f["aux"][0])
        m.d.comb += self.kv_shared.eq(f["n"][0] & ((f["op"] == KVW) | (f["op"] == ATTN)))
        in_lin = (
            fsm.ongoing("LIN_MAX")
            | fsm.ongoing("LIN_PRIME")
            | (fsm.ongoing("LIN_BSEND") if P > 1 else Const(0, 1))
            | fsm.ongoing("LIN_SEND")
            | fsm.ongoing("LIN_RECV")
            | fsm.ongoing("LIN_EXP")
        )
        m.d.comb += units_on.eq(~fsm.ongoing("IDLE") & ~in_lin)
        with m.If(fsm.ongoing("IDLE")):
            with m.If(self.start):
                m.d.sync += [run_c.eq(0), lin_c.eq(0)]
        with m.Else():
            m.d.sync += run_c.eq(run_c + 1)
            with m.If(in_lin):
                m.d.sync += lin_c.eq(lin_c + 1)
        return m


@dataclass
class Gemma3Layout:
    """Where a Gemma3 model's vectors live in vmem and its norm scales in wmem."""

    hidden: int
    inter: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    topk: int = 0  # the LM head on the card: its top-k unit's k (0: no LM head)

    def __post_init__(self):
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        sizes = [
            ("h", self.hidden), ("hn", self.hidden), ("q", q), ("k", kv), ("v", kv),
            ("qr", q), ("kr", kv), ("att", q), ("o", self.hidden), ("g", self.inter),
            ("u", self.inter), ("p", self.inter), ("d", self.hidden),
            ("rope_local", 2 * self.head_dim), ("rope_global", 2 * self.head_dim),
            # the final norm's output and the LM head's top-k words and power of two
            ("hf", self.hidden), ("top", 2 * self.topk + 1),
        ]  # fmt: skip
        self.v, at = {}, 0
        for name, size in sizes:
            self.v[name] = at
            at += size
        self.vwords = at
        # the banked memories read a row of eight words: every vector starts on a row (the
        # LM head's top-k words, last, are written a word at a time)
        if any(size % LANES for name, size in sizes if name != "top"):
            raise ValueError(f"the layer unit's vectors are multiples of {LANES} words")
        self.norms = ("input_layernorm", "post_attention_layernorm",
                      "pre_feedforward_layernorm", "post_feedforward_layernorm")  # fmt: skip
        per = 4 * self.hidden + 2 * self.head_dim
        self.wwords = per * self.layers + self.hidden  # then the final norm's scale

    def w(self, layer: int | None, norm: str) -> int:
        """Where a norm's scale is: layer ``layer``'s, or (None, "final") the final norm's."""
        if layer is None:
            return self.layers * (4 * self.hidden + 2 * self.head_dim)
        base = layer * (4 * self.hidden + 2 * self.head_dim)
        if norm in self.norms:
            return base + self.norms.index(norm) * self.hidden
        return base + 4 * self.hidden + (0 if norm == "q_norm" else self.head_dim)


ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def linear_id(layer: int, role: str) -> int:
    return layer * len(ROLES) + ROLES.index(role)


def gemma3_program(
    lay: Gemma3Layout,
    q_scale: float,
    windows: list,
    head_id: int | None = None,
    prefill: bool = False,
) -> list[Op]:
    """Every layer of a Gemma3 decode step (``GemmaContext.forward_block``, one token), then
    END. ``windows[l]``: layer l's sliding window (None: a global layer, whose rotary is
    ``rope_global``). ``head_id``: then the final norm into ``hf`` and the LM head (linear
    ``head_id``) through the card's top-k unit, raw: its ``lay.topk`` (id, value) words and
    their power of two in ``top`` -- the host takes its token from them (CardArgmax)."""
    import struct

    v, hd = lay.v, lay.head_dim
    scale = struct.unpack("<Q", struct.pack("<d", q_scale))[0]
    q_n, kv_n = lay.heads * hd, lay.kv_heads * hd
    prog = []
    for layer in range(lay.layers):
        win = windows[layer]
        rope = v["rope_global"] if win is None else v["rope_local"]

        def lin(role, a, n, c, mm):
            prog.append(Op(LIN, a=a, n=n, c=c, m=mm, w=linear_id(layer, role)))  # noqa: B023

        prog.append(Op(NORM, a=v["h"], c=v["hn"], n=0, m=1, w=lay.w(layer, "input_layernorm")))
        lin("q_proj", v["hn"], lay.hidden, v["q"], q_n)
        lin("k_proj", v["hn"], lay.hidden, v["k"], kv_n)
        lin("v_proj", v["hn"], lay.hidden, v["v"], kv_n)
        prog.append(Op(NORM, a=v["q"], c=v["q"], n=1, m=lay.heads, w=lay.w(layer, "q_norm")))
        prog.append(Op(NORM, a=v["k"], c=v["k"], n=1, m=lay.kv_heads, w=lay.w(layer, "k_norm")))
        prog.append(Op(ROPE, a=v["q"], c=v["qr"], b=rope, m=lay.heads))
        prog.append(Op(ROPE, a=v["k"], c=v["kr"], b=rope, m=lay.kv_heads))
        prog.append(Op(KVW, a=v["kr"], b=v["v"], w=layer * lay.kv_heads, m=lay.kv_heads,
                       n=int(prefill)))  # fmt: skip
        prog.append(Op(ATTN, a=v["qr"], c=v["att"], w=layer * lay.kv_heads, m=lay.heads,
                       n=int(prefill), aux=win or 0, imm=scale))  # fmt: skip
        lin("o_proj", v["att"], q_n, v["o"], lay.hidden)
        prog.append(Op(NORM, a=v["o"], c=v["o"], n=0, m=1,
                       w=lay.w(layer, "post_attention_layernorm")))  # fmt: skip
        prog.append(Op(ADD, a=v["h"], b=v["o"], c=v["h"], n=lay.hidden))
        prog.append(Op(NORM, a=v["h"], c=v["hn"], n=0, m=1,
                       w=lay.w(layer, "pre_feedforward_layernorm")))  # fmt: skip
        lin("gate_proj", v["hn"], lay.hidden, v["g"], lay.inter)
        lin("up_proj", v["hn"], lay.hidden, v["u"], lay.inter)
        prog.append(Op(GELU, a=v["g"], b=v["u"], c=v["p"], n=lay.inter))
        lin("down_proj", v["p"], lay.inter, v["d"], lay.hidden)
        prog.append(Op(NORM, a=v["d"], c=v["d"], n=0, m=1,
                       w=lay.w(layer, "post_feedforward_layernorm")))  # fmt: skip
        prog.append(Op(ADD, a=v["h"], b=v["d"], c=v["h"], n=lay.hidden))
    if head_id is not None:
        if not lay.topk:
            raise ValueError("the LM head on the card needs the layout's topk")
        prog.append(Op(NORM, a=v["h"], c=v["hf"], n=0, m=1, w=lay.w(None, "final")))
        prog.append(Op(LIN, a=v["hf"], n=lay.hidden, c=v["top"], m=2 * lay.topk, w=head_id,
                       aux=1))  # fmt: skip
    prog.append(Op(END))
    return prog


@dataclass
class Qwen2Layout:
    """Where a Qwen2 (or Llama, or Qwen3) model's vectors live in vmem, and its norm scales
    and q / k / v biases in wmem: two norms a layer (input_layernorm,
    post_attention_layernorm), one rotary table, biases on q, k and v (Qwen2; none for Llama
    and Qwen3), and with ``qk_norms`` a scale for each query and key head's RMSNorm (Qwen3:
    q_norm, k_norm, head_dim wide, after the norms and biases)."""

    hidden: int
    inter: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    topk: int = 0
    biases: bool = True
    qk_norms: bool = False

    def __post_init__(self):
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        sizes = [
            ("h", self.hidden), ("hn", self.hidden), ("q", q), ("k", kv), ("v", kv),
            ("qr", q), ("kr", kv), ("att", q), ("o", self.hidden), ("g", self.inter),
            ("u", self.inter), ("p", self.inter), ("d", self.hidden),
            ("rope", 2 * self.head_dim), ("hf", self.hidden), ("top", 2 * self.topk + 1),
        ]  # fmt: skip
        self.v, at = {}, 0
        for name, size in sizes:
            self.v[name] = at
            at += size
        self.vwords = at
        if any(size % LANES for name, size in sizes if name != "top"):
            raise ValueError(f"the layer unit's vectors are multiples of {LANES} words")
        self.norms = ("input_layernorm", "post_attention_layernorm")
        if self.qk_norms:
            self.norms += ("q_norm", "k_norm")
        self.bias_roles = ("q_proj", "k_proj", "v_proj") if self.biases else ()
        self.per = (2 * self.hidden + (q + 2 * kv if self.biases else 0)
                    + (2 * self.head_dim if self.qk_norms else 0))  # fmt: skip
        self.wwords = self.per * self.layers + self.hidden  # then the final norm's scale

    def w(self, layer: int | None, name: str) -> int:
        """Where a norm's scale or a bias is in wmem (None, "final": the final norm's)."""
        if layer is None:
            return self.layers * self.per
        base = layer * self.per
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        if name in ("q_norm", "k_norm"):  # after the two norms and the biases
            at = base + 2 * self.hidden + (q + 2 * kv if self.biases else 0)
            return at + (self.head_dim if name == "k_norm" else 0)
        if name in self.norms:
            return base + self.norms.index(name) * self.hidden
        return base + 2 * self.hidden + {"q_proj": 0, "k_proj": q, "v_proj": q + kv}[name]


def qwen2_program(
    lay: Qwen2Layout, q_scale: float, head_id: int | None = None, prefill: bool = False
) -> list[Op]:
    """Every layer of a Qwen2 (or Llama, or Qwen3) decode step (``QwenContext.forward_block``,
    one token), then END: the input norm, q / k / v and their biases (wmem; Qwen3: each query
    and key head's RMSNorm instead, ``lay.qk_norms``), rotary, the KV cache,
    the attention, o and the residual add, the post-attention norm, gate and up, SiLU(gate) *
    up (a ``LayerSeq(act="silu")``), down and the residual add. ``head_id``: the final norm
    and the LM head through the top-k unit, as ``gemma3_program``'s."""
    import struct

    v, hd = lay.v, lay.head_dim
    scale = struct.unpack("<Q", struct.pack("<d", q_scale))[0]
    q_n, kv_n = lay.heads * hd, lay.kv_heads * hd
    prog = []
    for layer in range(lay.layers):

        def lin(role, a, n, c, mm):
            prog.append(Op(LIN, a=a, n=n, c=c, m=mm, w=linear_id(layer, role)))  # noqa: B023

        prog.append(Op(NORM, a=v["h"], c=v["hn"], n=0, m=1, w=lay.w(layer, "input_layernorm")))
        for role, vec, size in (("q_proj", "q", q_n), ("k_proj", "k", kv_n), ("v_proj", "v", kv_n)):
            lin(role, v["hn"], lay.hidden, v[vec], size)
        for role, vec, size in (("q_proj", "q", q_n), ("k_proj", "k", kv_n), ("v_proj", "v", kv_n)):
            if role in lay.bias_roles:  # q = q + b, in the host's order
                prog.append(Op(ADD, a=v[vec], c=v[vec], n=size, w=lay.w(layer, role), aux=1))
        if lay.qk_norms:  # Qwen3: each query and key head normed, before the rotary
            prog.append(Op(NORM, a=v["q"], c=v["q"], n=1, m=lay.heads, w=lay.w(layer, "q_norm")))
            prog.append(Op(NORM, a=v["k"], c=v["k"], n=1, m=lay.kv_heads,
                           w=lay.w(layer, "k_norm")))  # fmt: skip
        prog.append(Op(ROPE, a=v["q"], c=v["qr"], b=v["rope"], m=lay.heads))
        prog.append(Op(ROPE, a=v["k"], c=v["kr"], b=v["rope"], m=lay.kv_heads))
        prog.append(Op(KVW, a=v["kr"], b=v["v"], w=layer * lay.kv_heads, m=lay.kv_heads,
                       n=int(prefill)))  # fmt: skip
        prog.append(Op(ATTN, a=v["qr"], c=v["att"], w=layer * lay.kv_heads, m=lay.heads,
                       n=int(prefill), imm=scale))  # fmt: skip
        lin("o_proj", v["att"], q_n, v["o"], lay.hidden)
        prog.append(Op(ADD, a=v["h"], b=v["o"], c=v["h"], n=lay.hidden))
        prog.append(Op(NORM, a=v["h"], c=v["hn"], n=0, m=1,
                       w=lay.w(layer, "post_attention_layernorm")))  # fmt: skip
        lin("gate_proj", v["hn"], lay.hidden, v["g"], lay.inter)
        lin("up_proj", v["hn"], lay.hidden, v["u"], lay.inter)
        prog.append(Op(GELU, a=v["g"], b=v["u"], c=v["p"], n=lay.inter))
        lin("down_proj", v["p"], lay.inter, v["d"], lay.hidden)
        prog.append(Op(ADD, a=v["h"], b=v["d"], c=v["h"], n=lay.hidden))
    if head_id is not None:
        if not lay.topk:
            raise ValueError("the LM head on the card needs the layout's topk")
        prog.append(Op(NORM, a=v["h"], c=v["hf"], n=0, m=1, w=lay.w(None, "final")))
        prog.append(Op(LIN, a=v["hf"], n=lay.hidden, c=v["top"], m=2 * lay.topk, w=head_id,
                       aux=1))  # fmt: skip
    prog.append(Op(END))
    return prog


__all__ = [
    "ADD", "ATTN", "END", "GELU", "INSTR_W", "KVW", "LIN", "NORM", "ROLES", "ROPE",
    "Gemma3Layout", "LayerSeq", "Op", "Qwen2Layout", "gemma3_program", "linear_id",
    "qwen2_program",
]  # fmt: skip
