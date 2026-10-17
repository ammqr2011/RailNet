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

from amaranth import Cat, Const, Module, Mux, Signal, signed
from amaranth.lib import wiring
from amaranth.lib.fifo import SyncFIFOBuffered
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.fp64 import Fp64Add
from hardware.rtl.layer_unit import LANES, AttnHead, GeluTanh, RmsNorm, Rope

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
          m: key-value heads; the key is written at position ``pos``
    ATTN  a: queries, c: output, w: first slot, m: heads, aux: sliding window (0: none),
          imm: the query scale (float64 bits)
    GELU  a: gate, b: up, c: gelu(gate) * up, n: length
    ADD   a + b -> c, n: length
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
    pulses at the program's END."""

    def __init__(self, hidden, inter, heads, kv_heads, head_dim, layers, n_max, vdepth=1024,
                 wdepth=1024, pdepth=256, ldepth=256, eps=1e-6):  # fmt: skip
        if heads % kv_heads:
            raise ValueError("query heads must be a multiple of key-value heads")
        self.hidden, self.inter, self.heads, self.kv_heads = hidden, inter, heads, kv_heads
        self.head_dim, self.layers, self.n_max, self.eps = head_dim, layers, n_max, eps
        self.vdepth, self.wdepth, self.pdepth, self.ldepth = vdepth, wdepth, pdepth, ldepth
        self.d_pad = -(-head_dim // LANES) * LANES
        self.chunks = self.d_pad // LANES
        super().__init__(
            {
                "host_we": In(1),
                "host_addr": In(range(vdepth)),
                "host_wdata": In(64),
                "host_rdata": Out(64),
                "w_we": In(1),
                "w_addr": In(range(wdepth)),
                "w_data": In(64),
                "p_we": In(1),
                "p_addr": In(range(pdepth)),
                "p_data": In(INSTR_W),
                "pos": In(16),
                "start": In(1),
                "busy": Out(1),
                "done": Out(1),
                # each linear's exponent offset (its rails' base - rail_scale_exp)
                "l_we": In(1),
                "l_addr": In(range(ldepth)),
                "l_data": In(signed(16)),
                "lin_data": Out(32),
                "lin_exp": Out(signed(12)),
                "lin_valid": Out(1),
                "lin_ready": In(1),
                "lin_last": Out(1),
                "lin_id": Out(16),
                "lin_rows": Out(16),
                "res_data": In(32),
                "res_valid": In(1),
                "res_ready": Out(1),
                # the last run's cycles, start to END, and of them those in LIN (the input's
                # largest magnitude, the input out, the results back)
                "perf_run": Out(48),
                "perf_lin": Out(48),
                "perf_pc": Out(16),  # the instruction being run
            }
        )

    def elaborate(self, platform):
        m = Module()
        hd, ch = self.head_dim, self.chunks
        group = self.heads // self.kv_heads
        vmem = Memory(shape=64, depth=self.vdepth, init=[])
        wmem = Memory(shape=64, depth=self.wdepth, init=[])
        pmem = Memory(shape=INSTR_W, depth=self.pdepth, init=[])
        m.submodules.vmem, m.submodules.wmem, m.submodules.pmem = vmem, wmem, pmem
        vw = vmem.write_port()
        ra, rb = vmem.read_port(domain="sync"), vmem.read_port(domain="sync")
        ww, wr = wmem.write_port(), wmem.read_port(domain="sync")
        pw, pr = pmem.write_port(), pmem.read_port(domain="sync")
        ltab = Memory(shape=signed(16), depth=self.ldepth, init=[])
        m.submodules.ltab = ltab
        lw, lr = ltab.write_port(), ltab.read_port(domain="sync")
        m.d.comb += [lw.en.eq(self.l_we), lw.addr.eq(self.l_addr), lw.data.eq(self.l_data)]
        # the norms read their scales from wmem as they need them (no copy before a row)
        norm_h = RmsNorm(self.hidden, self.eps, external_scale=True)
        norm_d = RmsNorm(hd, self.eps, external_scale=True)
        rope, gelu, add = Rope(), GeluTanh(), Fp64Add()
        attn = AttnHead(self.d_pad, self.n_max, slots=self.layers * self.kv_heads)
        for name, u in (("norm_h", norm_h), ("norm_d", norm_d), ("rope", rope),
                        ("gelu", gelu), ("add", add), ("attn", attn)):  # fmt: skip
            m.submodules[name] = u
        m.d.comb += [
            ww.en.eq(self.w_we),
            ww.addr.eq(self.w_addr),
            ww.data.eq(self.w_data),
            pw.en.eq(self.p_we),
            pw.addr.eq(self.p_addr),
            pw.data.eq(self.p_data),
            self.host_rdata.eq(ra.data),
        ]

        # the instruction being run
        f = {name: Signal(width, name=f"i_{name}") for name, (_, width) in _FIELDS.items()}
        pc = Signal(range(self.pdepth))
        i = Signal(16)  # element / word index
        j = Signal(16)  # results written
        r = Signal(16)  # row / head
        phase = Signal(4)
        v_iss = Signal()  # the read ports' data are an issued element's
        m.d.sync += v_iss.eq(0)

        # one writer of vmem at a time: the host when idle, else the state's own
        w_en, w_addr, w_data = Signal(), Signal(16), Signal(64)
        m.d.comb += [vw.en.eq(w_en), vw.addr.eq(w_addr), vw.data.eq(w_data)]

        # ---- element-wise units: results in order, to c + j ----
        def take_results(valid, data):
            with m.If(valid):
                m.d.comb += [w_en.eq(1), w_addr.eq(f["c"] + j), w_data.eq(data)]
                m.d.sync += j.eq(j + 1)

        # ---- the rotary's operands: (x, partner), then (cos, sin) ----
        rx, ro = Signal(64), Signal(64)
        rope_first = Signal()
        m.d.comb += [
            rope.x.eq(rx),
            rope.other.eq(ro),
            rope.cos.eq(ra.data),
            rope.sin.eq(rb.data),
            rope.first_half.eq(rope_first),
        ]

        # ---- gathering a head's eight-wide chunk (keys, values, queries) ----
        chunk = Signal(64 * LANES)
        gat_l = Signal(4)  # word of the chunk the data now on port A is

        # ---- the attention's output groups, buffered and written a word a cycle ----
        yq = SyncFIFOBuffered(width=64 * LANES + 8, depth=max(4, attn.groups + 1))
        m.submodules.yq = yq
        m.d.comb += [
            yq.w_data.eq(Cat(attn.y, attn.y_group)),
            yq.w_en.eq(attn.y_valid),
        ]
        y_word = Signal(4)

        # ---- block-fixed integers (bf16_tile_model.block_fixed) and float32 results back ----
        mx = Signal(63)  # the input's largest magnitude (float64 bits without the sign)
        l_off = Signal(signed(16))
        em = Signal(signed(13))  # floor(log2 max |x|)
        m_ef, m_mt = mx[52:63], mx[0:52]
        msb = Signal(signed(13))  # a subnormal maximum's leading one
        for b in range(52):
            with m.If(m_mt[b]):
                m.d.comb += msb.eq(b)
        m.d.comb += em.eq(Mux(m_ef != 0, m_ef - 1023, msb - 1074))
        zero_vec = mx == 0
        lin_e = Signal(signed(12))  # the scale's power of two: em + 1 - 31 (0: all zero)
        m.d.comb += lin_e.eq(Mux(zero_vec, 0, em - 30))
        x = ra.data
        x_ef, x_mt = x[52:63], x[0:52]
        x_m = Cat(x_mt, x_ef != 0)  # the 53-bit significand
        x_e = Signal(signed(13))
        m.d.comb += x_e.eq(Mux(x_ef != 0, x_ef - 1023, -1022))
        sh = Signal(signed(14))  # x / 2^e = x_m * 2^-sh, sh >= 22
        m.d.comb += sh.eq(22 + em - x_e)
        shu = Signal(6)
        m.d.comb += shu.eq(Mux(sh > 55, 55, sh))
        kept = Signal(33)
        m.d.comb += kept.eq(x_m >> shu)
        guard = Signal()
        sticky = Signal()
        shg = Signal(6)  # the guard bit's position (sh >= 22)
        m.d.comb += [
            shg.eq(shu - 1),
            guard.eq((x_m >> shg)[0]),
            sticky.eq((x_m & ((Const(1, 64) << shg) - 1)) != 0),
        ]
        mag = Signal(33)
        m.d.comb += mag.eq(kept + (guard & (sticky | kept[0])))
        mag_c = Signal(32)
        m.d.comb += mag_c.eq(Mux(mag >= (1 << 31), (1 << 31) - 1, mag))
        q_word = Signal(32)
        m.d.comb += q_word.eq(Mux(zero_vec, 0, Mux(x[63], -mag_c, mag_c)))
        # a float32 result times 2^(lin_e + l_off), as float64 (the card's are never subnormal)
        rs = self.res_data
        r_e8, r_m23 = rs[23:31], rs[0:23]
        r_e = Signal(signed(16))
        m.d.comb += r_e.eq(r_e8 + (1023 - 127) + lin_e + l_off)
        res_f64 = Signal(64)
        m.d.comb += res_f64.eq(
            Mux(r_e8 == 0, Cat(Const(0, 63), rs[31]),
                Cat(Const(0, 29), r_m23, r_e[0:11], rs[31]))
        )  # fmt: skip

        # a linear whose input is the one before's (q, k, v; gate, up): the vector's largest
        # magnitude is already in mx -- nothing wrote it in between
        same_in, last_a, last_n = Signal(), Signal(16), Signal(16)
        # what the instruction running has written to vmem: from o_lo, o_cnt words one after
        # another (o_ok while they are), their largest magnitude o_max -- a linear on exactly
        # that vector (q on the norm's output, o on the attention's, down on GELU's) takes it
        # instead of scanning its input again
        o_lo, o_cnt = Signal(16), Signal(17)
        o_max, o_ok = Signal(63), Signal()

        def field(word, name):
            lo, width = _FIELDS[name]
            return word[lo : lo + width]

        with m.FSM() as fsm:
            with m.State("IDLE"):
                m.d.comb += [
                    w_en.eq(self.host_we),
                    w_addr.eq(self.host_addr),
                    w_data.eq(self.host_wdata),
                    ra.addr.eq(self.host_addr),
                ]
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
                m.d.sync += [pc.eq(pc + 1), i.eq(0), j.eq(0), r.eq(0), phase.eq(0)]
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
                        with m.Elif(o_ok & (o_cnt != 0) & (d_a == o_lo) & (d_n == o_cnt)):
                            m.d.sync += mx.eq(o_max)  # the vector the last instruction wrote
                            m.next = "LIN_PRIME"
                        with m.Else():
                            m.d.sync += mx.eq(0)
                            m.next = "LIN_MAX"
                    with m.Case(ROPE):
                        m.next = "ROPE"
                    with m.Case(KVW):
                        m.next = "GATHER"
                    with m.Case(ATTN):
                        m.next = "GATHER"
                    with m.Case(GELU, ADD):
                        m.next = "EW"

            # -- ADD / GELU: an element a cycle --
            with m.State("EW"):
                m.d.comb += [self.busy.eq(1), ra.addr.eq(f["a"] + i), rb.addr.eq(f["b"] + i)]
                with m.If(i < f["n"]):
                    m.d.sync += [i.eq(i + 1), v_iss.eq(1)]
                is_add = f["op"] == ADD
                m.d.comb += [
                    add.a.eq(ra.data),
                    add.b.eq(rb.data),
                    add.sub.eq(0),
                    add.valid_in.eq(v_iss & is_add),
                    gelu.x.eq(ra.data),
                    gelu.mul.eq(rb.data),
                    gelu.valid_in.eq(v_iss & ~is_add),
                ]
                take_results(Mux(is_add, add.valid_out, gelu.valid_out),
                             Mux(is_add, add.y, gelu.y))  # fmt: skip
                with m.If((j == f["n"]) & (i == f["n"])):
                    m.next = "FETCH"

            # -- ROPE: (x, partner) then (cos, sin), an element every two cycles --
            with m.State("ROPE"):
                m.d.comb += self.busy.eq(1)
                total = f["m"] * hd
                e = Signal(16)  # the element within its head
                h0 = Signal(16)  # its head's first word
                m.d.comb += [e.eq(i % hd), h0.eq(i - e)]
                with m.If(phase == 0):
                    with m.If(i < total):
                        half = hd // 2
                        m.d.comb += [
                            ra.addr.eq(f["a"] + i),
                            rb.addr.eq(f["a"] + h0 + Mux(e < half, e + half, e - half)),
                        ]
                        m.d.sync += [phase.eq(1), rope_first.eq(e < half)]
                with m.Else():
                    m.d.comb += [ra.addr.eq(f["b"] + e), rb.addr.eq(f["b"] + hd + e)]
                    m.d.sync += [rx.eq(ra.data), ro.eq(rb.data), phase.eq(0), i.eq(i + 1),
                                 v_iss.eq(1)]  # fmt: skip
                m.d.comb += rope.valid_in.eq(v_iss)  # cos / sin on the ports now
                take_results(rope.valid_out, rope.y)
                with m.If((j == total) & (i == total)):
                    m.next = "FETCH"

            # -- NORM: each row through the unit, its scale read from wmem as it goes --
            with m.State("NORM_X"):
                m.d.comb += self.busy.eq(1)
                width = Mux(f["n"][0], hd, self.hidden)
                m.d.comb += [
                    wr.addr.eq(f["w"] + Mux(f["n"][0], norm_d.w_raddr, norm_h.w_raddr)),
                    norm_h.w_rdata.eq(wr.data),
                    norm_d.w_rdata.eq(wr.data),
                ]
                base = r * width
                m.d.comb += ra.addr.eq(f["a"] + base + i)
                ready = Mux(f["n"][0], norm_d.ready, norm_h.ready)
                with m.If((i < width) & ready):
                    m.d.sync += [i.eq(i + 1), v_iss.eq(1)]
                last_in = Signal()
                m.d.sync += last_in.eq(i == width - 1)
                for u, sel in ((norm_h, ~f["n"][0]), (norm_d, f["n"][0])):
                    m.d.comb += [
                        u.x.eq(ra.data),
                        u.valid_in.eq(v_iss & sel),
                        u.last.eq(last_in),
                    ]
                y_v = Mux(f["n"][0], norm_d.valid_out, norm_h.valid_out)
                y_d = Mux(f["n"][0], norm_d.y, norm_h.y)
                y_last = Mux(f["n"][0], norm_d.last_out, norm_h.last_out)
                with m.If(y_v):
                    m.d.comb += [w_en.eq(1), w_addr.eq(f["c"] + base + j), w_data.eq(y_d)]
                    m.d.sync += j.eq(j + 1)
                with m.If(y_last):
                    m.d.sync += [r.eq(r + 1), i.eq(0), j.eq(0)]
                    with m.If(r + 1 == f["m"]):
                        m.next = "FETCH"

            # -- LIN: the input's largest magnitude, the input out of the port as block-fixed
            # integers, the float32 results back --
            with m.State("LIN_MAX"):
                m.d.comb += [self.busy.eq(1), ra.addr.eq(f["a"] + i), lr.addr.eq(f["w"])]
                with m.If(i < f["n"]):
                    m.d.sync += [i.eq(i + 1), v_iss.eq(1)]
                with m.If(v_iss & (ra.data[0:63] > mx)):
                    m.d.sync += mx.eq(ra.data[0:63])
                with m.If((i == f["n"]) & ~v_iss):
                    m.d.sync += i.eq(0)
                    m.next = "LIN_PRIME"
            with m.State("LIN_PRIME"):  # the first word's read, the linear's exponent offset's
                m.d.comb += [self.busy.eq(1), ra.addr.eq(f["a"]), lr.addr.eq(f["w"])]
                m.next = "LIN_SEND"
            with m.State("LIN_SEND"):  # a word a cycle: word i on the port, the next one read
                m.d.comb += [self.busy.eq(1), self.lin_id.eq(f["w"]), self.lin_rows.eq(f["m"]),
                             self.lin_exp.eq(lin_e), lr.addr.eq(f["w"])]  # fmt: skip
                m.d.sync += l_off.eq(lr.data)
                m.d.comb += [
                    ra.addr.eq(f["a"] + i),
                    self.lin_data.eq(q_word),
                    self.lin_valid.eq(1),
                    self.lin_last.eq(i == f["n"] - 1),
                ]
                with m.If(self.lin_ready):
                    m.d.comb += ra.addr.eq(f["a"] + i + 1)
                    m.d.sync += i.eq(i + 1)
                    with m.If(i == f["n"] - 1):
                        m.next = "LIN_RECV"
            with m.State("LIN_RECV"):
                m.d.comb += [self.busy.eq(1), self.res_ready.eq(1), self.lin_id.eq(f["w"]),
                             self.lin_rows.eq(f["m"]), self.lin_exp.eq(lin_e)]  # fmt: skip
                raw = f["aux"][0]
                take_results(self.res_valid, Mux(raw, Cat(self.res_data, Const(0, 32)), res_f64))
                with m.If(j == f["m"]):
                    with m.If(raw):
                        m.next = "LIN_EXP"
                    with m.Else():
                        m.next = "FETCH"
            with m.State("LIN_EXP"):  # raw: the results' power of two after them (lin_e is
                m.d.comb += [  # the input's, mx kept until the next input's LIN_MAX)
                    self.busy.eq(1),
                    w_en.eq(1),
                    w_addr.eq(f["c"] + f["m"]),
                    w_data.eq(lin_e + l_off),  # sign-extended
                ]
                m.next = "FETCH"

            # -- KVW / ATTN: a head's chunks of eight words gathered from vmem --
            # KVW: for each key-value head r, its keys' chunks then its values' (phase 0 / 1);
            # ATTN: head r's query chunks, then the head run and its output written
            with m.State("GATHER"):
                m.d.comb += self.busy.eq(1)
                is_kv = f["op"] == KVW
                src = Mux(is_kv & phase[0], f["b"], f["a"])
                word = i * LANES + gat_l  # the chunk's word being read
                m.d.comb += ra.addr.eq(src + r * hd + word)
                gl_d, gz_d = Signal(4), Signal()
                m.d.sync += [gl_d.eq(gat_l), gz_d.eq(word >= hd), v_iss.eq(gat_l < LANES)]
                with m.If(gat_l < LANES):
                    m.d.sync += gat_l.eq(gat_l + 1)
                with m.If(v_iss):
                    for lane in range(LANES):
                        with m.If(gl_d == lane):
                            m.d.sync += chunk[64 * lane : 64 * (lane + 1)].eq(Mux(gz_d, 0, ra.data))
                with m.If((gat_l == LANES) & ~v_iss):  # the chunk is whole
                    m.next = "PUT"
            with m.State("PUT"):
                m.d.comb += self.busy.eq(1)
                is_kv = f["op"] == KVW
                m.d.comb += [
                    attn.kv_slot.eq(f["w"] + r),
                    attn.kv_key.eq(self.pos),
                    attn.kv_chunk.eq(i),
                    attn.kv_data.eq(chunk),
                    attn.kv_we.eq(Mux(is_kv, Mux(phase[0], 2, 1), 0)),
                    attn.q_chunk.eq(i),
                    attn.q_data.eq(chunk),
                    attn.q_we.eq(~is_kv),
                ]
                m.d.sync += [gat_l.eq(0), i.eq(i + 1)]
                m.next = "GATHER"
                with m.If(i == ch - 1):
                    m.d.sync += i.eq(0)
                    with m.If(is_kv):
                        with m.If(phase == 0):
                            m.d.sync += phase.eq(1)  # the values next
                        with m.Else():
                            m.d.sync += [phase.eq(0), r.eq(r + 1)]
                            with m.If(r + 1 == f["m"]):
                                m.next = "FETCH"
                    with m.Else():
                        m.next = "ATTN_GO"
            with m.State("ATTN_GO"):  # once the previous head's run is over
                m.d.comb += self.busy.eq(1)
                n_keys = self.pos + 1
                window = f["aux"]
                m.d.comb += [
                    attn.n.eq(n_keys),
                    attn.lo.eq(Mux((window != 0) & (n_keys > window), n_keys - window, 0)),
                    attn.scale.eq(f["imm"]),
                    attn.slot.eq(f["w"] + r // group),
                ]
                with m.If(~attn.busy & ~yq.r_rdy):
                    m.d.comb += attn.start.eq(1)
                    m.d.sync += [y_word.eq(0), j.eq(0)]
                    m.next = "ATTN_RUN"
                with m.Elif(yq.r_rdy):  # the previous head's padding groups
                    m.d.comb += yq.r_en.eq(1)
            with m.State("ATTN_RUN"):
                m.d.comb += self.busy.eq(1)
                # write the buffered groups' words that are inside the head
                y = yq.r_data[: 64 * LANES]
                yg = yq.r_data[64 * LANES :]
                col = yg * LANES + y_word
                with m.If(yq.r_rdy):
                    with m.If(col < hd):
                        m.d.comb += [
                            w_en.eq(1),
                            w_addr.eq(f["c"] + r * hd + col),
                            w_data.eq(y.word_select(y_word, 64)),
                        ]
                        m.d.sync += j.eq(j + 1)
                    m.d.sync += y_word.eq(y_word + 1)
                    with m.If(y_word == LANES - 1):
                        m.d.comb += yq.r_en.eq(1)
                        m.d.sync += y_word.eq(0)
                with m.If(j == hd):
                    m.d.sync += [r.eq(r + 1), i.eq(0), gat_l.eq(0), j.eq(0)]
                    with m.If(r + 1 == f["m"]):
                        m.next = "ATTN_DRAIN"
                    with m.Else():
                        m.next = "GATHER"
            with m.State("ATTN_DRAIN"):  # the head's padding groups, if any, and its done
                m.d.comb += [self.busy.eq(1), yq.r_en.eq(1)]
                with m.If(~attn.busy & ~yq.r_rdy):
                    m.next = "FETCH"
        # the running instruction's writes (the host's, while idle, are not an instruction's)
        with m.If(w_en & ~fsm.ongoing("IDLE")):
            with m.If(o_cnt == 0):
                m.d.sync += [o_lo.eq(w_addr), o_cnt.eq(1), o_max.eq(w_data[0:63])]
            with m.Elif(w_addr == o_lo + o_cnt):
                m.d.sync += o_cnt.eq(o_cnt + 1)
                with m.If(w_data[0:63] > o_max):
                    m.d.sync += o_max.eq(w_data[0:63])
            with m.Else():
                m.d.sync += o_ok.eq(0)
        # performance counters: cleared when a run starts
        run_c, lin_c = Signal(48), Signal(48)
        m.d.comb += [self.perf_run.eq(run_c), self.perf_lin.eq(lin_c), self.perf_pc.eq(pc)]
        in_lin = (
            fsm.ongoing("LIN_MAX")
            | fsm.ongoing("LIN_PRIME")
            | fsm.ongoing("LIN_SEND")
            | fsm.ongoing("LIN_RECV")
            | fsm.ongoing("LIN_EXP")
        )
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
    lay: Gemma3Layout, q_scale: float, windows: list, head_id: int | None = None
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
        prog.append(Op(KVW, a=v["kr"], b=v["v"], w=layer * lay.kv_heads, m=lay.kv_heads))
        prog.append(Op(ATTN, a=v["qr"], c=v["att"], w=layer * lay.kv_heads, m=lay.heads,
                       aux=win or 0, imm=scale))  # fmt: skip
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


__all__ = [
    "ADD", "ATTN", "END", "GELU", "INSTR_W", "KVW", "LIN", "NORM", "ROLES", "ROPE",
    "Gemma3Layout", "LayerSeq", "Op", "gemma3_program", "linear_id",
]  # fmt: skip
