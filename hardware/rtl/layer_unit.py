"""The card's layer unit, first part: attention scores with the host's bits.

The host computes a layer's attention scores q . k in float64 in a fixed order
(railnet/hostmath.py, ``attn_scores_reference``): each dot product in eight lanes -- lane j
takes the products whose index is j mod 8, in increasing index, each lane from +0.0, a
product rounded and then added (no fused multiply-add) -- combined as
((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)). ``AttnDot8`` is that order in hardware:
eight IEEE binary64 multipliers and eight adders (hardware/rtl/fp64.py), so every score is
the host's bit for bit, and so is everything built from such units in the host's order.

One chunk of eight products a cycle. A lane's adder takes three cycles, so the unit runs
``INTERLEAVE`` (three) dot products at once, a chunk of each in turn: an adder's result
comes back as the same dot product's next chunk arrives, and the lanes' running sums live
in the adders' pipelines, nowhere else. The caller sends, for each of three keys in turn,
the chunks of q and k (``first`` on a key's first chunk, ``last`` on its last); the lanes of
a finished dot product go through a pipelined tree of seven adders, and its score comes out
with ``valid_out``, in the order the dot products finished.

Rows shorter than a multiple of eight are padded with +0.0 by the caller, as the host pads
them (``_pad_lanes``: a padded product is +0.0 and leaves a lane as it was).
"""

from amaranth import Array, Cat, Const, EnableInserter, Module, Mux, Signal, signed
from amaranth.lib import wiring
from amaranth.lib.fifo import SyncFIFOBuffered
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.fp64 import EXP_MAX, FRAC_W, Fp64Add, Fp64Div, Fp64Mul
from railnet import hostmath

LANES = 8
INTERLEAVE = 3  # Fp64Add's latency: dot products in flight in the lanes' adders
MUL_LAT = 3
ADD_LAT = 3


class AttnDot8(wiring.Component):
    """Dot products of float64 vectors in the host's eight-lane order, eight products a
    cycle, three dot products interleaved (see the module docstring)."""

    q: In(64 * LANES)
    k: In(64 * LANES)
    first: In(1)
    last: In(1)
    valid_in: In(1)
    y: Out(64)
    valid_out: Out(1)

    def elaborate(self, platform):
        m = Module()
        # the products, MUL_LAT cycles later; first / last / valid travel alongside
        muls = []
        for j in range(LANES):
            mul = Fp64Mul()
            m.submodules[f"mul{j}"] = mul
            m.d.comb += [
                mul.a.eq(self.q[64 * j : 64 * (j + 1)]),
                mul.b.eq(self.k[64 * j : 64 * (j + 1)]),
                mul.valid_in.eq(self.valid_in),
            ]
            muls.append(mul)
        tag = Cat(self.first, self.last)
        tags = [tag]
        for i in range(MUL_LAT):
            t = Signal(2, name=f"tag_m{i}")
            m.d.sync += t.eq(tags[-1])
            tags.append(t)
        p_first, p_last = tags[-1][0], tags[-1][1]
        p_valid = muls[0].valid_out
        # the lanes: each adds its product to the same dot product's running sum, which
        # leaves its adder as that dot product's next chunk arrives (INTERLEAVE apart)
        adds = []
        for j in range(LANES):
            add = Fp64Add()
            m.submodules[f"add{j}"] = add
            m.d.comb += [
                add.a.eq(Mux(p_first, 0, add.y)),  # a lane starts from +0.0
                add.b.eq(muls[j].y),
                add.sub.eq(0),
                add.valid_in.eq(p_valid),
            ]
            adds.append(add)
        last_tags = [p_last & p_valid]
        for i in range(ADD_LAT):
            t = Signal(name=f"last_a{i}")
            m.d.sync += t.eq(last_tags[-1])
            last_tags.append(t)
        done = last_tags[-1]  # the lanes now hold a finished dot product's sums
        # ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
        level = [a.y for a in adds]
        valid = done
        n = 0
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level), 2):
                add = Fp64Add()
                m.submodules[f"tree{n}"] = add
                n += 1
                m.d.comb += [
                    add.a.eq(level[i]),
                    add.b.eq(level[i + 1]),
                    add.sub.eq(0),
                    add.valid_in.eq(valid),
                ]
                nxt.append(add)
            valid = nxt[0].valid_out
            level = [a.y for a in nxt]
        m.d.comb += [self.y.eq(level[0]), self.valid_out.eq(valid)]
        return m


def _bits(v: float) -> int:
    import struct

    return struct.unpack("<Q", struct.pack("<d", float(v)))[0]


def _delay(m: Module, sig, n: int, name: str):
    """``sig`` ``n`` cycles later (a shift register)."""
    for i in range(n):
        q = Signal.like(sig, name=f"{name}_d{i}")
        m.d.sync += q.eq(sig)
        sig = q
    return sig


def _gt(m: Module, a, b, name: str):
    """a > b for float64 bit patterns that are not NaN (+0 and -0 equal)."""
    out = Signal(name=name)
    a_neg, b_neg = a[63], b[63]
    a_mag, b_mag = a[0:63], b[0:63]
    with m.If((a_mag == 0) & (b_mag == 0)):
        m.d.comb += out.eq(0)
    with m.Elif(a_neg != b_neg):
        m.d.comb += out.eq(b_neg)
    with m.Elif(a_neg):
        m.d.comb += out.eq(a_mag < b_mag)
    with m.Else():
        m.d.comb += out.eq(a_mag > b_mag)
    return out


class Fp64Rint(wiring.Component):
    """``numpy.rint``: float64 rounded to an integral value, ties to even, the sign kept
    (rint(-0.3) is -0.0); infinities and NaN unchanged. One cycle."""

    a: In(64)
    y: Out(64)

    def elaborate(self, platform):
        m = Module()
        e = self.a[FRAC_W:63]
        sig = Cat(self.a[0:FRAC_W], e != 0)  # 53 bits
        sh = Signal(range(54))  # fraction bits below the units: 1075 - e, at most 53
        m.d.comb += sh.eq(Mux(e < 1022, 53, 1075 - e))
        low = Signal(54)
        m.d.comb += low.eq(sig & ((Const(1, 55) << sh) - 1))
        half = Signal(54)
        m.d.comb += half.eq(Const(1, 55) << sh >> 1)
        odd = Signal()
        m.d.comb += odd.eq((sig >> sh)[0])
        up = Signal()
        m.d.comb += up.eq((low > half) | ((low == half) & odd))
        r = Signal(55)
        m.d.comb += r.eq((sig - low) + Mux(up, Const(1, 55) << sh, 0))
        y = Signal(64)
        with m.If((e >= 1075) | (e == EXP_MAX)):  # already integral, or inf / NaN
            m.d.comb += y.eq(self.a)
        with m.Elif((e < 1022) | (r == 0)):  # |a| < 1/2, or rounds to 0
            m.d.comb += y.eq(Cat(Const(0, 63), self.a[63]))
        with m.Elif(r[53]):  # carried past the significand: the next power of two
            m.d.comb += y.eq(Cat(Const(0, FRAC_W), (e + 1)[:11], self.a[63]))
        with m.Else():
            m.d.comb += y.eq(Cat(r[0:FRAC_W], e, self.a[63]))
        m.d.sync += self.y.eq(y)
        return m


def _int_of(m: Module, k, name: str):
    """The integer value (signed, 12 bits) of an integral float64 ``k`` with |k| <= 2047."""
    e = k[FRAC_W:63]
    sig = Cat(k[0:FRAC_W], e != 0)
    mag = Signal(12, name=f"{name}_mag")
    shamt = Signal(6, name=f"{name}_sh")  # 1075 - e: 52 down to 0 for |k| >= 1
    m.d.comb += [shamt.eq(1075 - e), mag.eq(Mux(e < 1023, 0, sig >> shamt))]
    v = Signal(signed(13), name=name)
    m.d.comb += v.eq(Mux(k[63], -mag, mag))
    return v


def _pow2(m: Module, n, name: str):
    """2^n as float64 for an integer n in [-1022, 1023]."""
    out = Signal(64, name=name)
    m.d.comb += out.eq(Cat(Const(0, FRAC_W), (n + 1023)[:11], Const(0, 1)))
    return out


class Fp64Exp(wiring.Component):
    """``hostmath.exp_reference`` in hardware, its bits: x clamped to [_EXP_LO, _EXP_HI];
    k = rint(x / ln 2) (x times _INV_LN2), r = (x - k ln2_hi) - k ln2_lo; the degree-13
    Taylor polynomial in Horner's order (h = h * r, then h = h + c); scaled by 2^k in one
    exact multiply and, outside the normal range, one more; inf above _EXP_HI, +0 below
    _EXP_LO, NaN as given. Fully pipelined: one result a cycle, ``LATENCY`` cycles after its
    operand, from 17 multipliers and 15 adders."""

    LATENCY = 99

    a: In(64)
    valid_in: In(1)
    y: Out(64)
    valid_out: Out(1)

    def elaborate(self, platform):
        m = Module()
        h = hostmath
        c_lo, c_hi = _bits(h._EXP_LO), _bits(h._EXP_HI)
        x = self.a
        is_nan = (x[FRAC_W:63] == EXP_MAX) & (x[0:FRAC_W] != 0)
        above = _gt(m, x, Const(c_hi, 64), "above")
        below = _gt(m, Const(c_lo, 64), x, "below")
        # stage 0: the clamped operand (NaN as 0, its result replaced at the end)
        xc = Signal(64)
        m.d.sync += xc.eq(Mux(is_nan, 0, Mux(above, c_hi, Mux(below, c_lo, x))))
        flags = Signal(3)
        m.d.sync += flags.eq(Cat(is_nan, above & ~is_nan, below & ~is_nan))
        x0 = Signal(64)
        m.d.sync += x0.eq(x)
        valid0 = Signal()
        m.d.sync += valid0.eq(self.valid_in)
        t = 1  # the cycle the next unit takes its operands

        def mul(a, b, name):
            u = Fp64Mul()
            m.submodules[name] = u
            m.d.comb += [u.a.eq(a), u.b.eq(b), u.valid_in.eq(1)]
            return u.y

        def add(a, b, name, sub=0):
            u = Fp64Add()
            m.submodules[name] = u
            m.d.comb += [u.a.eq(a), u.b.eq(b), u.sub.eq(sub), u.valid_in.eq(1)]
            return u.y

        tq = mul(xc, Const(_bits(h._INV_LN2), 64), "m_t")  # t + 3
        rint = Fp64Rint()
        m.submodules.rint = rint
        m.d.comb += rint.a.eq(tq)
        k = rint.y  # t + 4
        t += 4
        a1 = mul(k, Const(_bits(h._LN2_HI), 64), "m_khi")
        a2 = mul(k, Const(_bits(h._LN2_LO), 64), "m_klo")
        t += 3
        d1 = add(_delay(m, xc, t - 1, "xc"), a1, "a_r1", sub=1)
        t += 3
        r = add(d1, _delay(m, a2, 3, "a2"), "a_r2", sub=1)
        t += 3
        hval = Const(_bits(h._INV_FACT[-1]), 64)
        r_at = r
        for i, c in enumerate(h._INV_FACT[-2::-1]):
            prod = mul(hval, r_at, f"m_h{i}")
            hval = add(prod, Const(_bits(c), 64), f"a_h{i}")
            r_at = _delay(m, r_at, 6, f"r{i}")
            t += 6
        # 2^k: k' brought into the normal range, then 2^1023 or 2^-1022 for the rest
        kd = _delay(m, k, t - 5, "k")
        kn = _int_of(m, kd, "kn")
        hi, lo = kn > 1023, kn < -1022
        kp = Signal(signed(13))
        m.d.comb += kp.eq(Mux(hi, kn - 1023, Mux(lo, kn + 1022, kn)))
        p1 = mul(hval, _pow2(m, kp, "pow2k"), "m_s1")
        fac = Signal(64)
        m.d.comb += fac.eq(Mux(hi, _bits(2.0**1023), Mux(lo, _bits(2.0**-1022), _bits(1.0))))
        p2 = mul(p1, _delay(m, fac, 3, "fac"), "m_s2")
        t += 6
        fl = _delay(m, flags, t - 1, "flags")
        xo = _delay(m, x0, t - 1, "x0")
        vo = _delay(m, valid0, t - 1, "v")
        y = Signal(64)
        with m.If(fl[0]):
            m.d.comb += y.eq(xo)
        with m.Elif(fl[1]):
            m.d.comb += y.eq(Cat(Const(0, FRAC_W), Const(EXP_MAX, 11), Const(0, 1)))
        with m.Elif(fl[2]):
            m.d.comb += y.eq(0)
        with m.Else():
            m.d.comb += y.eq(p2)
        m.d.sync += [self.y.eq(y), self.valid_out.eq(vo)]
        assert t + 1 == self.LATENCY, t
        return m


NEG_INF = 0xFFF0000000000000


class Softmax(wiring.Component):
    """``hostmath.softmax_reference`` over one row at a time, its bits: the row's maximum,
    e_i = exp(x_i - max) (``Fp64Exp``), their sum in the eight-lane order (lane j: the
    entries whose index is j mod 8, in increasing index, each lane from +0.0, then
    ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))), and e_i / sum (``Fp64Div``).

    A row of up to ``n_max`` values streams in (``x``, ``valid_in``; ``last`` on its last
    value, ``ready`` while a row is taken); its probabilities stream out in order
    (``y``, ``valid_out``, ``last_out``). One lane adder serves all eight lanes: an entry
    meets its lane's sum eight entries after the one before it, the adder takes three
    cycles. A masked entry (-inf) gives e = +0.0, which leaves its lane as it was."""

    def __init__(self, n_max: int = 1024):
        self.n_max = n_max
        super().__init__(
            {
                "x": In(64),
                "valid_in": In(1),
                "last": In(1),
                "ready": Out(1),
                "y": Out(64),
                "valid_out": Out(1),
                "last_out": Out(1),
            }
        )

    def elaborate(self, platform):
        m = Module()
        n_max = self.n_max
        xbuf = Memory(shape=64, depth=n_max, init=[])
        ebuf = Memory(shape=64, depth=n_max, init=[])
        m.submodules.xbuf, m.submodules.ebuf = xbuf, ebuf
        xw, xr = xbuf.write_port(), xbuf.read_port(domain="sync")
        ew, er = ebuf.write_port(), ebuf.read_port(domain="sync")
        sub, ex, lane_add, div = Fp64Add(), Fp64Exp(), Fp64Add(), Fp64Div()
        m.submodules.sub, m.submodules.exp = sub, ex
        m.submodules.lane_add, m.submodules.div = lane_add, div

        n = Signal(range(n_max + 1))
        mx = Signal(64, init=NEG_INF)
        i = Signal(range(n_max + 1))  # issue index
        k = Signal(range(n_max + 1))  # exp results taken
        lanes = Array(Signal(64, name=f"lane{j}") for j in range(LANES))
        total = Signal(64)
        # the max: numpy's (x > max takes x; -inf compares below every finite value)
        m.d.comb += [xw.addr.eq(n), xw.data.eq(self.x)]
        # phase 2: x_i - max, then exp; reads issued at i, their data a cycle later
        issue_v = Signal()
        m.d.comb += [
            xr.addr.eq(i),
            sub.a.eq(xr.data),
            sub.b.eq(mx),
            sub.sub.eq(1),
            sub.valid_in.eq(issue_v),
            ex.a.eq(sub.y),
            ex.valid_in.eq(sub.valid_out),
        ]
        # each e: stored, and added to its lane (k mod 8); the sum returns 3 cycles later
        lane_tag = [k[:3]]
        for t in range(3):
            q = Signal(3, name=f"lane_tag{t}")
            m.d.sync += q.eq(lane_tag[-1])
            lane_tag.append(q)
        m.d.comb += [
            ew.addr.eq(k),
            ew.data.eq(ex.y),
            ew.en.eq(ex.valid_out),
            lane_add.a.eq(lanes[k[:3]]),
            lane_add.b.eq(ex.y),
            lane_add.sub.eq(0),
            lane_add.valid_in.eq(ex.valid_out),
        ]
        added = Signal(range(n_max + 1))  # lane sums written back
        with m.If(lane_add.valid_out):
            m.d.sync += [lanes[lane_tag[-1]].eq(lane_add.y), added.eq(added + 1)]
        with m.If(ex.valid_out):
            m.d.sync += k.eq(k + 1)
        # the combine tree, fed once the lanes are final
        tree_v = Signal()
        level = list(lanes)
        valid = tree_v
        nt = 0
        while len(level) > 1:
            nxt = []
            for j in range(0, len(level), 2):
                a = Fp64Add()
                m.submodules[f"tree{nt}"] = a
                nt += 1
                m.d.comb += [
                    a.a.eq(level[j]),
                    a.b.eq(level[j + 1]),
                    a.sub.eq(0),
                    a.valid_in.eq(valid),
                ]
                nxt.append(a)
            valid = nxt[0].valid_out
            level = [a.y for a in nxt]
        # phase 4: e_i / total, streamed out
        div_v = Signal()
        div_last = Signal()
        m.d.comb += [er.addr.eq(i), div.a.eq(er.data), div.b.eq(total), div.valid_in.eq(div_v)]
        last_line = [div_last]
        for t in range(Fp64Div.LATENCY):
            q = Signal(name=f"div_last{t}")
            m.d.sync += q.eq(last_line[-1])
            last_line.append(q)
        m.d.comb += [
            self.y.eq(div.y),
            self.valid_out.eq(div.valid_out),
            self.last_out.eq(last_line[-1] & div.valid_out),
        ]
        m.d.sync += [issue_v.eq(0), tree_v.eq(0), div_v.eq(0), div_last.eq(0)]
        with m.FSM():
            with m.State("LOAD"):
                m.d.comb += [self.ready.eq(1), xw.en.eq(self.valid_in)]
                with m.If(self.valid_in):
                    m.d.sync += n.eq(n + 1)
                    with m.If(_gt(m, self.x, mx, "gt_max")):
                        m.d.sync += mx.eq(self.x)
                    with m.If(self.last):
                        m.d.sync += [i.eq(0), k.eq(0), added.eq(0)]
                        m.d.sync += [lanes[j].eq(0) for j in range(LANES)]
                        m.next = "EXP"
            with m.State("EXP"):
                with m.If(i < n):
                    m.d.sync += [i.eq(i + 1), issue_v.eq(1)]
                with m.Elif(added == n):  # every lane final
                    m.d.sync += tree_v.eq(1)
                    m.next = "SUM"
            with m.State("SUM"):
                with m.If(valid):
                    m.d.sync += [total.eq(level[0]), i.eq(0)]
                    m.next = "DIV"
            with m.State("DIV"):
                with m.If(i < n):
                    m.d.sync += [i.eq(i + 1), div_v.eq(1), div_last.eq(i == n - 1)]
                with m.Elif(last_line[-1] & div.valid_out):
                    m.d.sync += [n.eq(0), mx.eq(NEG_INF)]
                    m.next = "LOAD"
        return m


def pairwise_leaves(n: int) -> int:
    """numpy's pairwise sum of n values (``add.reduce`` over a contiguous axis): above 128
    values it splits at n/2 rounded down to a multiple of 8 and adds the two halves' sums;
    from 8 to 128 it sums in eight lanes (each started from its first value) combined as
    ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), then any rest one by one. For an n
    that halves evenly into blocks of 8-128 values that is a balanced binary tree of equal
    leaves -- what ``RmsNorm`` builds -- and this returns the leaf size (Gemma3's 1,152: 72;
    256: 128); otherwise it raises."""
    size = n
    while size > 128:
        half = size // 2
        if half % 8 or half * 2 != size:
            raise ValueError(f"{n} values do not halve into equal leaves of a multiple of 8")
        size = half
    if size % 8:
        raise ValueError(f"leaves of {size} values are not a multiple of 8")
    return size


class RmsNorm(wiring.Component):
    """The host's RMSNorm of one row of ``n`` values, its bits (railnet/transformer.py
    ``rms_norm``): var = numpy's pairwise sum of x * x (``pairwise_leaves``) / n,
    y = (x * (1.0 / sqrt(var + eps))) * scale, the scale ((1 + w) for Gemma) written once
    through ``w_en`` / ``w_addr`` / ``w_data``. The row streams in (``x``, ``valid_in``,
    ``last``, ``ready``), its normed values stream out (``y``, ``valid_out``,
    ``last_out``). The sum of squares accumulates as the row arrives (eight lanes, two
    banks: a leaf's lanes are combined by their own adder while the next leaf fills the
    other bank); the leaves' tree and the scalar steps then run one operation at a time --
    about n + 200 cycles in and n out a row.

    ``external_scale``: no scale memory of its own -- the unit reads element ``w_raddr``'s
    scale from the caller's memory, its data on ``w_rdata`` a cycle later (a synchronous
    read port's timing), so a caller that keeps every norm's scale (the layer sequencer's
    wmem) does not copy one in before each row."""

    def __init__(self, n: int = 1152, eps: float = 1e-6, external_scale: bool = False):
        self.n, self.eps, self.external_scale = n, eps, external_scale
        self.leaf = pairwise_leaves(n)
        self.leaves = n // self.leaf
        scale_ports = (
            {"w_raddr": Out(range(n)), "w_rdata": In(64)}
            if external_scale
            else {"w_en": In(1), "w_addr": In(range(n)), "w_data": In(64)}
        )
        super().__init__(
            {
                "x": In(64),
                "valid_in": In(1),
                "last": In(1),
                "ready": Out(1),
                "y": Out(64),
                "valid_out": Out(1),
                "last_out": Out(1),
                **scale_ports,
            }
        )

    def elaborate(self, platform):
        m = Module()
        n, leaf, n_leaves = self.n, self.leaf, self.leaves
        xbuf = Memory(shape=64, depth=n, init=[])
        m.submodules.xbuf = xbuf
        xw, xr = xbuf.write_port(), xbuf.read_port(domain="sync")
        w_addr, w_data = Signal(range(n)), Signal(64)  # the scale read: address, then data
        if self.external_scale:
            m.d.comb += [self.w_raddr.eq(w_addr), w_data.eq(self.w_rdata)]
        else:
            wbuf = Memory(shape=64, depth=n, init=[])
            m.submodules.wbuf = wbuf
            ww, wr = wbuf.write_port(), wbuf.read_port(domain="sync")
            m.d.comb += [ww.en.eq(self.w_en), ww.addr.eq(self.w_addr), ww.data.eq(self.w_data)]
            m.d.comb += [wr.addr.eq(w_addr), w_data.eq(wr.data)]
        sq, lane_add, cadd = Fp64Mul(), Fp64Add(), Fp64Add()
        sadd, smul, sdiv = Fp64Add(), Fp64Mul(), Fp64Div()
        from hardware.rtl.fp64 import Fp64Sqrt

        ssqrt = Fp64Sqrt()
        out1, out2 = Fp64Mul(), Fp64Mul()
        for name, u in (("sq", sq), ("lane_add", lane_add), ("cadd", cadd), ("sadd", sadd),
                        ("smul", smul), ("sdiv", sdiv), ("ssqrt", ssqrt), ("out1", out1),
                        ("out2", out2)):  # fmt: skip
            m.submodules[name] = u
        cnt = Signal(range(n + 1))
        # load: x stored and squared
        m.d.comb += [xw.addr.eq(cnt), xw.data.eq(self.x), sq.a.eq(self.x), sq.b.eq(self.x),
                     sq.valid_in.eq(0)]  # fmt: skip

        # The sum of squares as the row arrives: element e of leaf b into lane e % 8 of bank
        # b % 2 (each lane started from its first value), in element order -- numpy's lanes.
        # A leaf whole, its eight lanes are copied out and combined by their own adder while
        # the next leaf fills the other bank (a leaf's 8+ cycles a lane >> the add's 3).
        lanes = Array(Signal(64, name=f"lane{j}") for j in range(2 * LANES))
        leaves = Array(Signal(64, name=f"leaf{j}") for j in range(n_leaves))
        tmp = [Signal(64, name=f"t{j}") for j in range(3)]
        inv = Signal(64)
        e_in = Signal(range(max(2, leaf)))  # the arriving square's element in its leaf
        b_in = Signal(range(n_leaves + 1))  # and its leaf
        sel = Signal(4)  # bank * 8 + lane
        first, at_end = Signal(), Signal()
        m.d.comb += [sel.eq(Cat(e_in[:3], b_in[0])), first.eq(e_in < LANES),
                     at_end.eq(e_in == leaf - 1)]  # fmt: skip
        m.d.comb += [
            lane_add.a.eq(lanes[sel]),
            lane_add.b.eq(sq.y),
            lane_add.sub.eq(0),
            lane_add.valid_in.eq(sq.valid_out & ~first),
        ]
        tag = _delay(m, Cat(sel, at_end, b_in), ADD_LAT, "lane_tag")
        t_sel, t_end, t_leaf = tag[0:4], tag[4], tag[5:]
        with m.If(sq.valid_out):
            with m.If(first):
                m.d.sync += lanes[sel].eq(sq.y)
            with m.If(at_end):
                m.d.sync += [e_in.eq(0), b_in.eq(b_in + 1)]
            with m.Else():
                m.d.sync += e_in.eq(e_in + 1)
        with m.If(lane_add.valid_out):
            m.d.sync += lanes[t_sel].eq(lane_add.y)
        # a leaf is whole when its last value lands (a first one when leaves are 8 long)
        c_req, c_bank = Signal(), Signal()
        c_leaf = Signal(range(n_leaves + 1))
        from_add = lane_add.valid_out & t_end
        m.d.sync += [
            c_req.eq(from_add | (sq.valid_out & first & at_end)),
            c_bank.eq(Mux(from_add, t_sel[3], sel[3])),
            c_leaf.eq(Mux(from_add, t_leaf, b_in)),
        ]
        cl = [Signal(64, name=f"cl{j}") for j in range(LANES)]
        ct = [Signal(64, name=f"ct{j}") for j in range(6)]
        c_idx = Signal(range(n_leaves + 1))
        c_a, c_b, c_go = Signal(64), Signal(64), Signal()
        leaves_done = Signal(range(n_leaves + 1))
        m.d.comb += [cadd.a.eq(c_a), cadd.b.eq(c_b), cadd.sub.eq(0), cadd.valid_in.eq(c_go)]
        m.d.sync += c_go.eq(0)
        cops = [(ct[0], cl[0], cl[1]), (ct[1], cl[2], cl[3]), (ct[2], cl[4], cl[5]),
                (ct[3], cl[6], cl[7]), (ct[4], ct[0], ct[1]), (ct[5], ct[2], ct[3]),
                (leaves[c_idx], ct[4], ct[5])]  # fmt: skip
        with m.FSM(name="combine"):
            with m.State("IDLE"):
                with m.If(c_req):
                    m.d.sync += [cl[j].eq(lanes[c_bank * LANES + j]) for j in range(LANES)]
                    m.d.sync += c_idx.eq(c_leaf)
                    m.next = "C0"
            for idx, (dst, a, bb) in enumerate(cops):
                with m.State(f"C{idx}"):
                    m.d.sync += [c_a.eq(a), c_b.eq(bb), c_go.eq(1)]
                    m.next = f"C{idx}_w"
                with m.State(f"C{idx}_w"):
                    with m.If(cadd.valid_out):
                        m.d.sync += dst.eq(cadd.y)
                        if idx + 1 < len(cops):
                            m.next = f"C{idx + 1}"
                        else:
                            m.d.sync += leaves_done.eq(leaves_done + 1)
                            m.next = "IDLE"

        # the scalar unit: one operation at a time, a fixed wait for its result
        op_a, op_b = Signal(64), Signal(64)
        go = Signal(4)  # one-hot-ish: 1 add, 2 mul, 4 div, 8 sqrt
        m.d.comb += [
            sadd.a.eq(op_a), sadd.b.eq(op_b), sadd.sub.eq(0), sadd.valid_in.eq(go[0]),
            smul.a.eq(op_a), smul.b.eq(op_b), smul.valid_in.eq(go[1]),
            sdiv.a.eq(op_a), sdiv.b.eq(op_b), sdiv.valid_in.eq(go[2]),
            ssqrt.a.eq(op_a), ssqrt.valid_in.eq(go[3]),
        ]  # fmt: skip
        m.d.sync += go.eq(0)
        result = Signal(64)
        res_v = Signal()
        m.d.comb += [
            res_v.eq(sadd.valid_out | smul.valid_out | sdiv.valid_out | ssqrt.valid_out),
            result.eq(
                Mux(
                    sadd.valid_out,
                    sadd.y,
                    Mux(smul.valid_out, smul.y, Mux(sdiv.valid_out, sdiv.y, ssqrt.y)),
                )  # fmt: skip
            ),
        ]
        # output: (x * inv) * scale
        o_v, o_last = Signal(), Signal()
        m.d.comb += [
            xr.addr.eq(cnt),
            w_addr.eq(cnt),
            out1.a.eq(xr.data),
            out1.b.eq(inv),
            out1.valid_in.eq(o_v),
            out2.a.eq(out1.y),
            out2.b.eq(_delay(m, w_data, 3, "w")),
            out2.valid_in.eq(out1.valid_out),
            self.y.eq(out2.y),
            self.valid_out.eq(out2.valid_out),
            self.last_out.eq(out2.valid_out & _delay(m, o_last, 6, "olast")),
        ]
        m.d.sync += [o_v.eq(0), o_last.eq(0)]
        codes = {"add": 1, "mul": 2, "div": 4, "sqrt": 8}

        def run(ops, then, prefix):
            """FSM states issuing ``ops`` one at a time, then going to state ``then``."""
            for idx, (op, dst, a, bb) in enumerate(ops):
                name = f"{prefix}{idx}"
                nxt = f"{prefix}{idx + 1}" if idx + 1 < len(ops) else then
                with m.State(name):
                    m.d.sync += [op_a.eq(a), op_b.eq(bb), go.eq(codes[op])]
                    m.next = f"{name}_w"
                with m.State(f"{name}_w"):
                    with m.If(res_v):
                        m.d.sync += dst.eq(result)
                        m.next = nxt

        with m.FSM():
            with m.State("LOAD"):
                m.d.comb += [self.ready.eq(1), xw.en.eq(self.valid_in),
                             sq.valid_in.eq(self.valid_in)]  # fmt: skip
                with m.If(self.valid_in):
                    m.d.sync += cnt.eq(cnt + 1)
                    with m.If(self.last):
                        m.next = "LEAVES"
            with m.State("LEAVES"):  # the last squares in and the last leaf combined
                with m.If(leaves_done == n_leaves):
                    m.d.sync += [leaves_done.eq(0), b_in.eq(0), e_in.eq(0)]
                    m.next = "T0"
            # the leaves' balanced tree, level by level: leaf[i] = leaf[2i] + leaf[2i+1]
            tree = []
            width = n_leaves
            while width > 1:
                for i in range(width // 2):
                    tree.append(("add", leaves[i], leaves[2 * i], leaves[2 * i + 1]))
                width //= 2
            scalar = [
                ("div", tmp[0], leaves[0], Const(_bits(float(n)), 64)),  # var
                ("add", tmp[1], tmp[0], Const(_bits(self.eps), 64)),
                ("sqrt", tmp[2], tmp[1], Const(0, 64)),
                ("div", inv, Const(_bits(1.0), 64), tmp[2]),
            ]
            run(tree + scalar, "OUT", "T")
            with m.State("OUT"):
                m.d.sync += cnt.eq(0)
                m.next = "OUT_RUN"
            with m.State("OUT_RUN"):
                with m.If(cnt < n):
                    m.d.sync += [cnt.eq(cnt + 1), o_v.eq(1), o_last.eq(cnt == n - 1)]
                with m.Elif(self.last_out):
                    m.d.sync += cnt.eq(0)
                    m.next = "LOAD"
        return m


class RmsNorm8(wiring.Component):
    """``RmsNorm`` eight values a cycle, the same bits. The unit reads its row itself through
    a port of eight-value chunks (``x_en`` / ``x_addr``, the chunk on ``x_data`` a cycle
    later -- a synchronous read of the caller's banked vector memory), and the scale the same
    way (``w_addr`` / ``w_data``), and writes the normed row a chunk at a time (``y``,
    ``y_chunk``, ``y_valid``); ``start`` begins a row, ``done`` pulses with its last chunk.

    The sum of squares is numpy's: each leaf's eight lanes, a lane's values in element order,
    then ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)), then the leaves' balanced tree.
    A lane's adds depend on each other (three cycles apart), so the row is read three leaves
    at a time, a chunk of each in turn -- every cycle a chunk of eight values into the
    lanes, the leaves finishing into their own pipelined combining tree (``AttnDot8``'s three
    interleaved dot products, for squares). Then var = sum / n, + eps, sqrt, 1 / s (one
    operation at a time), and the row read again: (x * inv) * scale, eight a cycle. A row of
    n: about n / 8 cycles in, n / 8 out and ~130 between."""

    def __init__(self, n: int = 1152, eps: float = 1e-6):
        assert n % LANES == 0
        self.n, self.eps = n, eps
        self.leaf = pairwise_leaves(n)
        self.leaves = n // self.leaf
        self.chunks = n // LANES
        super().__init__(
            {
                "start": In(1),
                "busy": Out(1),
                "done": Out(1),
                "x_en": Out(1),
                "x_addr": Out(range(max(2, self.chunks))),
                "x_data": In(64 * LANES),
                "w_addr": Out(range(max(2, self.chunks))),
                "w_data": In(64 * LANES),
                "y": Out(64 * LANES),
                "y_chunk": Out(range(max(2, self.chunks))),
                "y_valid": Out(1),
            }
        )

    def elaborate(self, platform):
        assert ADD_LAT == INTERLEAVE  # a lane's next add finds its last sum leaving the adder
        m = Module()
        n, n_leaves, cpl = self.n, self.leaves, self.leaf // LANES
        triples = -(-n_leaves // INTERLEAVE)

        def lane(v, j):
            return v[64 * j : 64 * (j + 1)]

        # ---- the sum of squares: chunk c of leaves 3t, 3t + 1, 3t + 2 in turn ----
        tri = Signal(range(triples + 1))
        c = Signal(range(cpl + 1))
        s = Signal(range(INTERLEAVE))
        leaf = Signal(range(n_leaves + INTERLEAVE + 1))
        m.d.comb += leaf.eq(tri * INTERLEAVE + s)
        issue = Signal()  # this cycle reads a chunk for the sum
        tag = Cat(issue & (leaf < n_leaves), c == 0, c == cpl - 1, leaf)
        rd_tag = _delay(m, tag, 1, "rd_tag")  # with the chunk's data
        sqs = []
        for j in range(LANES):
            mul = Fp64Mul()
            m.submodules[f"sq{j}"] = mul
            x_j = lane(self.x_data, j)
            m.d.comb += [mul.a.eq(x_j), mul.b.eq(x_j), mul.valid_in.eq(rd_tag[0])]
            sqs.append(mul)
        sq_tag = _delay(m, rd_tag, MUL_LAT, "sq_tag")
        sq_v, sq_first, sq_last = sq_tag[0], sq_tag[1], sq_tag[2]
        adds = []
        for j in range(LANES):
            add = Fp64Add()
            m.submodules[f"lane{j}"] = add
            m.d.comb += [
                # a lane starts from +0.0 (+0.0 + a square is the square: squares are >= +0)
                add.a.eq(Mux(sq_first, 0, add.y)),
                add.b.eq(sqs[j].y),
                add.sub.eq(0),
                add.valid_in.eq(sq_v),
            ]
            adds.append(add)
        add_tag = _delay(m, Cat(sq_v & sq_last, sq_tag[3:]), ADD_LAT, "add_tag")
        # a leaf's lanes, finished: ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
        level, valid, nt = [a.y for a in adds], add_tag[0], 0
        while len(level) > 1:
            nxt = []
            for k in range(0, len(level), 2):
                a = Fp64Add()
                m.submodules[f"comb{nt}"] = a
                nt += 1
                m.d.comb += [a.a.eq(level[k]), a.b.eq(level[k + 1]), a.sub.eq(0),
                             a.valid_in.eq(valid)]  # fmt: skip
                nxt.append(a)
            valid, level = nxt[0].valid_out, [a.y for a in nxt]
        comb_leaf = _delay(m, add_tag[1:], 3 * ADD_LAT, "comb_leaf")
        leaves = Array(Signal(64, name=f"leaf{k}") for k in range(n_leaves))
        leaves_done = Signal(range(n_leaves + 1))
        with m.If(valid):
            m.d.sync += [leaves[comb_leaf].eq(level[0]), leaves_done.eq(leaves_done + 1)]

        # ---- the leaves' tree and the scalars: one operation at a time ----
        sadd, sdiv = Fp64Add(), Fp64Div()
        from hardware.rtl.fp64 import Fp64Sqrt

        ssqrt = Fp64Sqrt()
        m.submodules.sadd, m.submodules.sdiv, m.submodules.ssqrt = sadd, sdiv, ssqrt
        op_a, op_b, go = Signal(64), Signal(64), Signal(3)
        m.d.comb += [
            sadd.a.eq(op_a), sadd.b.eq(op_b), sadd.sub.eq(0), sadd.valid_in.eq(go[0]),
            sdiv.a.eq(op_a), sdiv.b.eq(op_b), sdiv.valid_in.eq(go[1]),
            ssqrt.a.eq(op_a), ssqrt.valid_in.eq(go[2]),
        ]  # fmt: skip
        m.d.sync += go.eq(0)
        res_v = sadd.valid_out | sdiv.valid_out | ssqrt.valid_out
        result = Mux(sadd.valid_out, sadd.y, Mux(sdiv.valid_out, sdiv.y, ssqrt.y))
        tmp = [Signal(64, name=f"t{k}") for k in range(3)]
        inv = Signal(64)
        codes = {"add": 1, "div": 2, "sqrt": 4}
        # the tree: this level's adds issued and back, and how many it has
        t_iss, t_back = Signal(range(n_leaves + 1)), Signal(range(n_leaves + 1))
        t_half = Signal(range(n_leaves + 1))
        in_tree = Signal()
        with m.If(in_tree & sadd.valid_out):
            m.d.sync += [leaves[t_back].eq(sadd.y), t_back.eq(t_back + 1)]

        # ---- the output: (x * inv) * scale, a chunk a cycle ----
        k_out = Signal(range(self.chunks + 1))
        out_iss = Signal()
        o_tag = _delay(m, Cat(out_iss, k_out), 1, "o_tag")  # with the chunk's x and scale
        m1, m2 = [], []
        w_d = _delay(m, self.w_data, MUL_LAT, "w_d")  # the scale beside x * inv
        for j in range(LANES):
            a, b = Fp64Mul(), Fp64Mul()
            m.submodules[f"out1_{j}"], m.submodules[f"out2_{j}"] = a, b
            m.d.comb += [
                a.a.eq(lane(self.x_data, j)),
                a.b.eq(inv),
                a.valid_in.eq(o_tag[0]),
                b.a.eq(a.y),
                b.b.eq(lane(w_d, j)),
                b.valid_in.eq(a.valid_out),
            ]
            m1.append(a)
            m2.append(b)
        y_tag = _delay(m, o_tag[1:], 2 * MUL_LAT, "y_tag")
        m.d.comb += [
            self.y.eq(Cat(*[b.y for b in m2])),
            self.y_valid.eq(m2[0].valid_out),
            self.y_chunk.eq(y_tag),
            self.done.eq(m2[0].valid_out & (y_tag == self.chunks - 1)),
        ]

        with m.FSM():
            with m.State("IDLE"):
                with m.If(self.start):
                    m.d.sync += [tri.eq(0), c.eq(0), s.eq(0), leaves_done.eq(0), t_iss.eq(0),
                                 t_back.eq(0), t_half.eq(n_leaves // 2)]  # fmt: skip
                    m.next = "SUM"
            with m.State("SUM"):
                m.d.comb += [self.busy.eq(1), issue.eq(1),
                             self.x_en.eq(leaf < n_leaves),
                             self.x_addr.eq(leaf * cpl + c)]  # fmt: skip
                m.d.sync += s.eq(s + 1)
                with m.If(s == INTERLEAVE - 1):
                    m.d.sync += [s.eq(0), c.eq(c + 1)]
                    with m.If(c == cpl - 1):
                        m.d.sync += [c.eq(0), tri.eq(tri + 1)]
                        with m.If(tri == triples - 1):
                            m.next = "LEAVES"
            with m.State("LEAVES"):  # the last leaves through the lanes and their tree
                m.d.comb += self.busy.eq(1)
                with m.If(leaves_done == n_leaves):
                    m.next = "TREE" if n_leaves > 2 else "T0"
            if n_leaves > 2:
                # the leaves' balanced tree a level at a time, each level's adds one a cycle
                # into the pipelined adder (leaf k := leaf 2k + leaf 2k + 1: a level reads
                # its pairs before its results land on the lower ones), the next level once
                # its results are back
                with m.State("TREE"):
                    m.d.comb += [self.busy.eq(1), in_tree.eq(1)]
                    with m.If(t_iss < t_half):
                        m.d.sync += [op_a.eq(leaves[2 * t_iss]), op_b.eq(leaves[2 * t_iss + 1]),
                                     go.eq(codes["add"]), t_iss.eq(t_iss + 1)]  # fmt: skip
                    with m.If((t_back == t_half) & (t_iss == t_half)):
                        m.d.sync += [t_iss.eq(0), t_back.eq(0), t_half.eq(t_half >> 1)]
                        with m.If(t_half == 1):
                            m.next = "T0"
            scalar = [
                ("div", tmp[0], leaves[0], Const(_bits(float(n)), 64)),  # var
                ("add", tmp[1], tmp[0], Const(_bits(self.eps), 64)),
                ("sqrt", tmp[2], tmp[1], Const(0, 64)),
                ("div", inv, Const(_bits(1.0), 64), tmp[2]),
            ]
            # two leaves: their one add, as a scalar step (the tree's states cost a cycle more)
            ops = ([("add", leaves[0], leaves[0], leaves[1])] if n_leaves == 2 else []) + scalar
            for idx, (op, dst, a, bb) in enumerate(ops):
                name = f"T{idx}"
                nxt = f"T{idx + 1}" if idx + 1 < len(ops) else "OUT"
                with m.State(name):
                    m.d.comb += self.busy.eq(1)
                    m.d.sync += [op_a.eq(a), op_b.eq(bb), go.eq(codes[op])]
                    m.next = f"{name}_w"
                with m.State(f"{name}_w"):
                    m.d.comb += self.busy.eq(1)
                    with m.If(res_v):
                        m.d.sync += dst.eq(result)
                        m.next = nxt
                        if nxt == "OUT":
                            m.d.sync += k_out.eq(0)
            with m.State("OUT"):
                m.d.comb += [self.busy.eq(1), self.x_en.eq(k_out < self.chunks),
                             self.x_addr.eq(k_out), self.w_addr.eq(k_out),
                             out_iss.eq(k_out < self.chunks)]  # fmt: skip
                with m.If(k_out < self.chunks):
                    m.d.sync += k_out.eq(k_out + 1)
                with m.If(self.done):
                    m.next = "IDLE"
        return m


class AttnMix8(wiring.Component):
    """The attention's weighted sum of values, ``hostmath.attn_mix_reference``'s bits:
    out[d] = sum_t p[t] v[t, d], each column from +0.0 in increasing t (a product rounded,
    then added). Eight columns a cycle: eight multipliers take p[t] and v[t, d..d+8), eight
    lane adders keep the columns' sums -- ``interleave`` groups of eight columns interleaved
    (three, the adders' latency, or more: a sum then waits a cycle or two on its way back),
    so a group's sums return to the adders as its next key's products arrive (as AttnDot8's
    dot products). The caller sends, for each key t in turn, the groups' columns (``first``
    at t = 0, ``last`` at the last key); a group's eight finished sums leave together (``y``,
    8 x 64 bits) in the order the groups finished."""

    p: In(64)
    v: In(64 * LANES)
    first: In(1)
    last: In(1)
    valid_in: In(1)
    y: Out(64 * LANES)
    valid_out: Out(1)

    def __init__(self, interleave: int = INTERLEAVE):
        if interleave < ADD_LAT:
            raise ValueError(f"a mix interleaves {ADD_LAT} groups at least")
        self.interleave = interleave
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        tags = [Cat(self.first, self.last)]
        for i in range(MUL_LAT):
            t = Signal(2, name=f"mtag{i}")
            m.d.sync += t.eq(tags[-1])
            tags.append(t)
        p_first, p_last = tags[-1][0], tags[-1][1]
        outs = []
        valid = None
        for j in range(LANES):
            mul, add = Fp64Mul(), Fp64Add()
            m.submodules[f"mul{j}"], m.submodules[f"add{j}"] = mul, add
            m.d.comb += [
                mul.a.eq(self.p),
                mul.b.eq(self.v[64 * j : 64 * (j + 1)]),
                mul.valid_in.eq(self.valid_in),
                # a column starts from +0.0; its sum back after ``interleave`` cycles
                add.a.eq(Mux(p_first, 0, _delay(m, add.y, self.interleave - ADD_LAT, f"fb{j}"))),
                add.b.eq(mul.y),
                add.sub.eq(0),
                add.valid_in.eq(mul.valid_out),
            ]
            outs.append(add.y)
            valid = mul.valid_out
        done = _delay(m, p_last & valid, ADD_LAT, "mix_last")
        m.d.comb += [self.y.eq(Cat(*outs)), self.valid_out.eq(done)]
        return m


class _Pipe:
    """A fixed pipeline built operation by operation: every value carries the cycle it is
    ready (constants: always), and an operation takes its operands delayed to the later of
    their cycles -- so a chain of fully pipelined units is aligned by construction."""

    LAT = {"add": 3, "sub": 3, "mul": 3, "div": None, "rint": 1, "exp": None}

    def __init__(self, m: Module):
        self.m, self.n = m, 0

    def at(self, v, t: int):
        sig, tv = v
        if tv is None:
            return sig
        assert t >= tv, (t, tv)
        self.n += 1
        return _delay(self.m, sig, t - tv, f"p{self.n}")

    @staticmethod
    def const(x: float):
        return (Const(_bits(x), 64), None)

    def _t(self, *vals) -> int:
        return max((tv for _, tv in vals if tv is not None), default=0)

    def op(self, kind: str, a, b=None):
        self.n += 1
        t = self._t(a, b) if b is not None else self._t(a)
        if kind in ("add", "sub"):
            u = Fp64Add()
            self.m.d.comb += u.sub.eq(kind == "sub")
        elif kind == "mul":
            u = Fp64Mul()
        elif kind == "div":
            u = Fp64Div()
        elif kind == "exp":
            u = Fp64Exp()
        else:
            u = Fp64Rint()
        self.m.submodules[f"{kind}{self.n}"] = u
        self.m.d.comb += u.a.eq(self.at(a, t))
        if b is not None:
            self.m.d.comb += u.b.eq(self.at(b, t))
        if hasattr(u, "valid_in"):
            self.m.d.comb += u.valid_in.eq(1)
        lat = {"div": Fp64Div.LATENCY, "exp": Fp64Exp.LATENCY}.get(kind) or self.LAT[kind]
        return (u.y, t + lat)

    def comb(self, fn, *vals, width: int = 64):
        t = self._t(*vals)
        out = Signal(width, name=f"c{self.n}")
        self.n += 1
        self.m.d.comb += out.eq(fn(*(self.at(v, t) for v in vals)))
        return (out, t)


class GeluTanh(wiring.Component):
    """``hostmath.gelu_tanh_reference(x, mul)`` in hardware, its bits, one a cycle: the
    tanh GELU's steps in PyTorch's order -- t = x * x * x * 0.044715 + x, times
    sqrt(2 / pi); tanh(t) = em / (em + 2), em = expm1(2 min(|t|, 22)) (ln 2 reduction, the
    degree-13 Horner polynomial, 2^k em(r) + (2^k - 1)), 1 above 22, t's sign; then
    0.5 x (tanh + 1), times ``mul`` (the up projection; 1.0 for none). A fixed pipeline of
    ``LATENCY`` cycles (``_Pipe``). Finite inputs (the host never feeds a NaN)."""

    def __init__(self):
        super().__init__(
            {"x": In(64), "mul": In(64), "valid_in": In(1), "y": Out(64), "valid_out": Out(1)}
        )
        self.LATENCY = None

    def elaborate(self, platform):
        m = Module()
        h = hostmath
        p = _Pipe(m)
        c = p.const
        x, mul = (self.x, 0), (self.mul, 0)
        t = p.op("mul", x, x)
        t = p.op("mul", t, x)
        t = p.op("mul", t, c(0.044715))
        t = p.op("add", t, x)
        u = p.op("mul", t, c(h._GELU_C))
        # tanh(u)
        a = p.comb(lambda v: Cat(v[0:63], Const(0, 1)), u)
        big = p.comb(lambda v: _gt(m, v, Const(_bits(h._TANH_ONE), 64), "tanh_big"), a, width=1)
        ac = p.comb(lambda v, g: Mux(g, _bits(h._TANH_ONE), v), a, big)
        y = p.op("mul", ac, c(2.0))
        k = p.op("rint", p.op("mul", y, c(h._INV_LN2)))
        a1 = p.op("mul", k, c(h._LN2_HI))
        a2 = p.op("mul", k, c(h._LN2_LO))
        r = p.op("sub", p.op("sub", y, a1), a2)
        coeffs = h._INV_FACT[1:]
        q = c(coeffs[-1])
        for co in coeffs[-2::-1]:
            q = p.op("add", p.op("mul", q, r), c(co))
        q = p.op("mul", q, r)
        s = p.comb(lambda kk: _pow2(m, _int_of(m, kk, "tanh_k"), "tanh_s"), k)
        em = p.op("add", p.op("mul", s, q), p.op("sub", s, c(1.0)))
        th = p.op("div", em, p.op("add", em, c(2.0)))
        th = p.comb(lambda v, g: Mux(g, _bits(1.0), v), th, big)
        th = p.comb(lambda v, uu: Cat(v[0:63], uu[63]), th, u)  # copysign(t, u)
        th1 = p.op("add", th, c(1.0))
        out = p.op("mul", p.op("mul", c(0.5), x), th1)
        out = p.op("mul", out, mul)
        lat = out[1]
        self.LATENCY = lat + 1
        m.d.sync += [self.y.eq(out[0]), self.valid_out.eq(_delay(m, self.valid_in, lat, "gv"))]
        return m


class SiluMul(wiring.Component):
    """``silu(x) * mul`` in hardware, the host's bits (railnet/transformer.py: SwiGLU's
    ``silu(gate) * up`` for Llama and Qwen): x clipped to [-60, 60] (np.clip: x's sign
    kept), negated (exact), e = ``hostmath.exp`` of that (``Fp64Exp``), d = 1.0 + e,
    s = x / d, then s * mul -- each one IEEE operation in the host's order. One a cycle,
    ``LATENCY`` cycles to its result. Finite inputs (the host never feeds a NaN)."""

    def __init__(self):
        super().__init__(
            {"x": In(64), "mul": In(64), "valid_in": In(1), "y": Out(64), "valid_out": Out(1)}
        )
        self.LATENCY = None

    def elaborate(self, platform):
        m = Module()
        p = _Pipe(m)
        c = p.const
        x, mul = (self.x, 0), (self.mul, 0)
        big = p.comb(lambda v: _gt(m, Cat(v[0:63], Const(0, 1)), Const(_bits(60.0), 64),
                                   "silu_big"), x, width=1)  # fmt: skip
        # -clip(x, -60, 60): |x| > 60 -> 60 with x's sign; then the sign flipped
        neg = p.comb(lambda v, g: Cat(Mux(g, Const(_bits(60.0), 64)[0:63], v[0:63]), ~v[63]),
                     x, big)  # fmt: skip
        e = p.op("exp", neg)
        d = p.op("add", c(1.0), e)
        sv = p.op("div", x, d)
        out = p.op("mul", sv, mul)
        lat = out[1]
        self.LATENCY = lat + 1
        m.d.sync += [self.y.eq(out[0]), self.valid_out.eq(_delay(m, self.valid_in, lat, "sv"))]
        return m


class Rope(wiring.Component):
    """The rotary embedding of one element, the host's bits:
    ``qh * cos + rotate_half(qh) * sin`` (railnet/transformer.py), rotate_half(x)[i] =
    -x[i + D/2] in the first half and x[i - D/2] in the second -- the negation exact, two
    rounded products and a rounded sum, as numpy evaluates the expression. The caller sends
    the element, its partner (``other``), ``first_half`` and the position's cos and sin
    (rope_cos_sin's, a table the host fills: they depend on the position only); one a cycle,
    ``LATENCY`` cycles to its result."""

    LATENCY = MUL_LAT + ADD_LAT + 1

    x: In(64)
    other: In(64)
    first_half: In(1)
    cos: In(64)
    sin: In(64)
    valid_in: In(1)
    y: Out(64)
    valid_out: Out(1)

    def elaborate(self, platform):
        m = Module()
        p = _Pipe(m)
        rot = p.comb(lambda o, f: Cat(o[0:63], o[63] ^ f), (self.other, 0), (self.first_half, 0))
        a = p.op("mul", (self.x, 0), (self.cos, 0))
        b = p.op("mul", rot, (self.sin, 0))
        out = p.op("add", a, b)
        assert out[1] + 1 == self.LATENCY
        m.d.sync += [
            self.y.eq(out[0]),
            self.valid_out.eq(_delay(m, self.valid_in, out[1], "rope_v")),
        ]
        return m


def v32_pack(m: Module, data, vbase, name: str = "v32"):
    """A chunk of eight float64 values (``data``) in 32 bits each, as ``AttnHead(v32)`` keeps
    them: the sign, the exponent less ``vbase`` (1..254; 0: a zero) and the 23 fraction bits
    a float32 has. Returns (the 256 packed bits, whether any value had bits they lose)."""
    packed, lost = [], []
    for j in range(LANES):
        v = data[64 * j : 64 * (j + 1)]
        e = Signal(signed(13), name=f"{name}_e{j}")
        m.d.comb += e.eq(v[52:63] - vbase)
        zero = v[52:63] == 0
        packed.append(Cat(v[29:52], Mux(zero, 0, e[0:8]), v[63]))
        lost.append(Mux(zero, v[0:52] != 0, (e < 1) | (e > 254) | (v[0:29] != 0)))
    return Cat(*packed), Cat(*lost).any()


def _mix_round(chunks: int, lanes: int) -> int:
    """A mix round's column groups a lane: INTERLEAVE (the adders' latency) or more, whichever
    pads a head of ``chunks`` on ``lanes`` lanes to the fewest groups (the smaller round, on
    a tie)."""
    return min(
        range(INTERLEAVE, 2 * INTERLEAVE),
        key=lambda r: (-(-chunks // (r * lanes)) * r * lanes, r),
    )


class AttnHead(wiring.Component):
    """The attention of ``heads`` query heads over one key-value head's cached keys and
    values -- the host's ``attend`` for a decode step, each head bit for bit: scores = q . k
    (``AttnDot8``) times ``scale``, keys before ``lo`` masked (-inf: a sliding window's),
    ``Softmax``, the weighted sum of the values (``AttnMix8``).

    The caller writes the keys and values (``kv_we`` bit 0 / bit 1, a key's ``kv_chunk`` of
    eight dimensions at a time), each head's query (``q_we``, ``q_head``), then pulses
    ``start`` with ``n`` keys, ``lo`` and ``scale``. Scores take three keys at a time, a chunk
    of each in turn; the mix ``mix_round`` column groups at a time (three, or four or five
    where that pads the head's groups less: a 256-wide head's 32 chunks on eight lanes are
    32 groups in rounds of four, not 48 in rounds of three), a key's chunks in turn --
    eight multiply-adds a cycle in both, for every head at once: the heads of a key-value
    head (grouped-query attention) share each key and value read, each with its own dot
    product, softmax and mix, so ``heads`` of them cost the time of one.

    ``lanes`` = D > 1 (a power of two, at most a head's chunks): D dot products and D mixes
    a head, the keys and the value columns split between them -- key k is lane k mod D's,
    column group g lane g mod D's, each lane reading its own bank of the cache -- so the
    scores and the mix take 1/D of the cycles. A dot product's three keys are D apart, so
    the D lanes' scores of a cycle are D consecutive keys; they reach the softmax in key
    order, one a cycle, through a small FIFO (D <= chunks keeps up with it). The mixes'
    groups leave the same way, one a cycle.

    The output leaves a column group at a time, every head's (``y``: head h's eight values
    at bits [512 h, 512 (h + 1)), ``y_group``, ``y_valid``); ``done`` pulses after the last
    (padding groups, past the head's width, count but are not valid). Head widths are
    multiples of eight (the host pads with +0.0; so would the caller).

    ``banks`` = 2: two runs in flight -- one key-value head's scores and softmax while the
    one before mixes (the dot products and the mixes are separate units, idle half the time
    one run at a time). The queries and the probabilities have two banks; a run's queries
    go into the bank the next start takes (``q_ready`` while it is not being read), a start
    is taken while ``ready`` (the scores free and a probability bank too), and the runs' mixes
    and outputs follow in order. ``busy`` while any run is in flight. A model with several
    key-value heads a layer then takes about max(scores + softmax, mix) a key a head instead
    of their sum; with one (Gemma3 1B) nothing changes.

    ``kv_port``: the cache is not here but in card memory, behind a port that answers in
    order, after any latency. The unit asks for what its scores and mix read, in the order
    they read it -- a key beat (``k_req_*``: ``slot``, ``key``, ``chunk``: lane u's chunk of
    key ``key + u``) and a value beat (``v_req_*``: ``slot``, ``key``, ``group``: lane u's
    column group ``group + u`` of the key; with ``v32`` the 32-bit values and the key's base)
    -- no more than ``kv_fifo`` beats ahead of what it has used, so the answers (``k_rsp_*``,
    ``v_rsp_*``, never refused) always find room. A run's keys are asked for from its start,
    its values as soon as the run before has asked for its own: the values are mostly in
    before the mix needs them. When a beat the scores (or the mix) need has not come, that
    side stops: its dot products (mixes), their inputs and its counters keep their state, so
    the run resumes as if no cycle had passed -- the same bits, the latency the only cost.

    ``trim`` (the default): a run with a window (``lo`` > 0) walks only the keys a query can
    see, not the whole cache with those before ``lo`` masked. The scores start at ``lo``
    rounded down to a multiple of max(8, D) -- the softmax's sum takes key k in lane k mod 8,
    as the host's does, and a lane's keys stay in its bank -- the few keys before ``lo`` still
    masked (+0.0 to their lanes, as the host's trimmed cache keeps them); the mix starts at
    ``lo`` itself (each column's sum from +0.0 in key order, to which a masked key adds
    +0.0). The bits are the whole cache's; a local layer's attention costs its window, not
    the context."""

    def __init__(self, d: int, n_max: int, slots: int = 1, heads: int = 1, lanes: int = 1,
                 banks: int = 2, v32: bool = False, kv_port: bool = False,
                 kv_fifo: int = 16, trim: bool = True):  # fmt: skip
        assert d % LANES == 0
        if banks not in (1, 2):
            raise ValueError("banks must be 1 or 2")
        self.banks = banks
        # v32: the cached values in 32 bits each, exactly -- a value vector the card's linear
        # output, a float32 (Stage B's one rounding of an integer) times the vector's power
        # of two: the value's sign, 23 fraction bits and its exponent less ``kv_vbase``
        # (896 + that power of two: the caller's), the base kept once a key; read back as
        # the float64 it was. A value those bits cannot hold sets ``v_lost`` (sticky)
        self.v32 = v32
        self.d, self.n_max, self.slots, self.heads = d, n_max, slots, heads
        self.chunks = d // LANES
        if lanes < 1 or lanes & (lanes - 1) or (lanes > 1 and lanes > self.chunks):
            raise ValueError("lanes must be a power of two, at most the head's chunks")
        self.lanes = lanes
        self.step = INTERLEAVE * lanes  # keys a scores round
        self.mix_round = _mix_round(self.chunks, lanes)  # a lane's column groups a mix round
        self.mix_step = self.mix_round * lanes
        self.groups = -(-self.chunks // self.mix_step) * self.mix_step  # whole mix rounds
        self.kv_port, self.kv_fifo = kv_port, kv_fifo
        self.trim = trim
        # a trimmed run's scores start at lo rounded down to a multiple of this
        self.align = max(LANES, lanes)
        nslot = range(max(2, slots))
        v_width = 32 * LANES if v32 else 64 * LANES
        if kv_port:
            cache = {
                "k_req_valid": Out(1),
                "k_req_ready": In(1),
                "k_req_slot": Out(nslot),
                "k_req_key": Out(range(n_max + self.step + 1)),
                "k_req_chunk": Out(range(self.chunks)),
                "k_rsp_valid": In(1),
                "k_rsp_data": In(64 * LANES * lanes),
                "v_req_valid": Out(1),
                "v_req_ready": In(1),
                "v_req_slot": Out(nslot),
                "v_req_key": Out(range(n_max)),
                "v_req_group": Out(range(self.groups + self.mix_step + 1)),
                "v_rsp_valid": In(1),
                "v_rsp_data": In(v_width * lanes),
                **({"v_rsp_base": In(signed(13))} if v32 else {}),
            }
        else:
            cache = {
                # slots: caches of several layers / key-value heads; kv_slot is the one
                # written, slot the one a start reads
                "kv_slot": In(nslot),
                "kv_we": In(2),
                "kv_key": In(range(n_max)),
                "kv_chunk": In(range(self.chunks)),
                "kv_data": In(64 * LANES),
                **({"kv_vbase": In(signed(13)), "v_lost": Out(1)} if v32 else {}),
            }
        super().__init__(
            cache
            | {
                "slot": In(nslot),
                "q_we": In(1),
                "q_head": In(range(max(2, heads))),
                "q_chunk": In(range(self.chunks)),
                "q_data": In(64 * LANES),
                "scale": In(64),
                "n": In(range(n_max + 1)),
                "lo": In(range(n_max + 1)),
                "start": In(1),
                "ready": Out(1),
                "q_ready": Out(1),
                "busy": Out(1),
                "y": Out(64 * LANES * heads),
                "y_group": Out(range(self.groups)),
                "y_valid": Out(1),
                "done": Out(1),
            }
        )

    def _kv_port(self, m: Module, s_en, m_en, v_width: int):
        """The cache's answers (kv_port): a FIFO a lane each for key and value beats (lane 0's
        value FIFO with the key's base, v32), taken by the scores (the mix) as they issue; a
        side waits -- ``s_en`` / ``m_en`` low -- while it issues and its FIFOs are empty.
        Returns the registered key beat, value beat and (v32) base, a cycle after their
        issue, as the on-chip memories' reads."""
        D, F = self.lanes, self.kv_fifo  # noqa: N806
        width = 64 * LANES
        k_rd, v_rd = Signal(width * D), Signal(v_width * D)
        v_base = Signal(signed(13)) if self.v32 else None
        k_rdy, v_rdy = Signal(), Signal()
        self._k_pop = self._in_scores & k_rdy
        self._v_pop = self._in_mix & v_rdy
        for u in range(D):
            kq = SyncFIFOBuffered(width=width, depth=F)
            extra = 13 if self.v32 and u == 0 else 0
            vq = SyncFIFOBuffered(width=v_width + extra, depth=F)
            m.submodules[f"k_rsp_q{u}"], m.submodules[f"v_rsp_q{u}"] = kq, vq
            v_in = self.v_rsp_data[v_width * u : v_width * (u + 1)]
            m.d.comb += [
                kq.w_data.eq(self.k_rsp_data[width * u : width * (u + 1)]),
                kq.w_en.eq(self.k_rsp_valid),
                vq.w_data.eq(Cat(v_in, self.v_rsp_base) if extra else v_in),
                vq.w_en.eq(self.v_rsp_valid),
                kq.r_en.eq(self._in_scores),
                vq.r_en.eq(self._in_mix),
            ]
            if u == 0:  # every lane's FIFO holds as many beats as lane 0's
                m.d.comb += [k_rdy.eq(kq.r_rdy), v_rdy.eq(vq.r_rdy)]
            with m.If(self._k_pop):
                m.d.sync += k_rd[width * u : width * (u + 1)].eq(kq.r_data)
            with m.If(self._v_pop):
                m.d.sync += v_rd[v_width * u : v_width * (u + 1)].eq(vq.r_data[:v_width])
                if extra:
                    m.d.sync += v_base.eq(vq.r_data[v_width:])
        m.d.comb += [
            s_en.eq(~self._in_scores | k_rdy),
            m_en.eq(~self._in_mix | v_rdy),
        ]
        return k_rd, v_rd, v_base

    def _kv_requests(self, m: Module, take, s0, m0):
        """The beats a run's scores and mix will read, asked for in their order: the keys
        from the run's start, the values once the run before has asked for its own; neither
        more than ``kv_fifo`` beats ahead of what its side has taken. A run's keys from
        ``s0``, its values from ``m0`` (both 0 untrimmed)."""
        ch, n_max, groups, D, F = self.chunks, self.n_max, self.groups, self.lanes, self.kv_fifo
        R, RM, MR = self.step, self.mix_step, self.mix_round  # noqa: N806
        nslot = range(max(2, self.slots))
        owed = []
        for side, pop in (("k", self._k_pop), ("v", self._v_pop)):
            cnt = Signal(range(F + 1), name=f"{side}_owed")  # asked for, not yet taken
            fire = getattr(self, f"{side}_req_valid") & getattr(self, f"{side}_req_ready")
            m.d.sync += cnt.eq(cnt + fire - pop)
            owed.append(cnt)
        # keys: the scores' loop -- rounds of R keys, a chunk of each, INTERLEAVE in turn
        k_on, k_n, k_slot = Signal(), Signal(range(n_max + 1)), Signal(nslot)
        k_base, k_sub, k_step = (
            Signal(range(n_max + R + 1)),
            Signal(range(INTERLEAVE)),
            Signal(range(ch + 1)),
        )
        m.d.comb += [
            self.k_req_valid.eq(k_on & (owed[0] < F)),
            self.k_req_slot.eq(k_slot),
            self.k_req_key.eq(k_base + D * k_sub),
            self.k_req_chunk.eq(k_step),
        ]
        with m.If(take):
            m.d.sync += [k_on.eq(1), k_n.eq(self.n), k_slot.eq(self.slot), k_base.eq(s0),
                         k_sub.eq(0), k_step.eq(0)]  # fmt: skip
        with m.Elif(self.k_req_valid & self.k_req_ready):
            m.d.sync += k_sub.eq(k_sub + 1)
            with m.If(k_sub == INTERLEAVE - 1):
                m.d.sync += [k_sub.eq(0), k_step.eq(k_step + 1)]
                with m.If(k_step == ch - 1):
                    m.d.sync += [k_step.eq(0), k_base.eq(k_base + R)]
                    with m.If(k_base + R >= k_n):
                        m.d.sync += k_on.eq(0)
        # values: the mix's loop, run after run -- the runs taken wait in a queue of two
        qn = [Signal(range(n_max + 1), name=f"vq_n{i}") for i in range(2)]
        qs = [Signal(nslot, name=f"vq_slot{i}") for i in range(2)]
        ql = [Signal(range(n_max + 1), name=f"vq_lo{i}") for i in range(2)]
        q_cnt = Signal(range(3))
        v_on, v_n, v_slot = Signal(), Signal(range(n_max + 1)), Signal(nslot)
        v_lo = Signal(range(n_max + 1))
        v_base, v_sub, v_step = (
            Signal(range(groups + RM + 1)),
            Signal(range(MR)),
            Signal(range(n_max + 1)),
        )
        v_last = Signal()  # this request is the run's last
        m.d.comb += [
            self.v_req_valid.eq(v_on & (owed[1] < F)),
            self.v_req_slot.eq(v_slot),
            self.v_req_key.eq(v_step),
            self.v_req_group.eq(v_base + D * v_sub),
            v_last.eq((v_sub == MR - 1) & (v_step == v_n - 1) & (v_base + RM >= groups)),
        ]
        v_fire = self.v_req_valid & self.v_req_ready
        v_done = v_fire & v_last
        load = Signal()  # the generator takes the queue's head
        m.d.comb += load.eq((~v_on | v_done) & (q_cnt != 0))
        # the queue: push at a run's start, pop as the generator takes it
        with m.If(take):
            with m.If(load):  # one in, one out: the second entry (or the new run) moves up
                m.d.sync += [qn[0].eq(Mux(q_cnt == 2, qn[1], self.n)),
                             qs[0].eq(Mux(q_cnt == 2, qs[1], self.slot)),
                             ql[0].eq(Mux(q_cnt == 2, ql[1], m0))]  # fmt: skip
                with m.If(q_cnt == 2):
                    m.d.sync += [qn[1].eq(self.n), qs[1].eq(self.slot), ql[1].eq(m0)]
            with m.Else():
                with m.If(q_cnt == 0):
                    m.d.sync += [qn[0].eq(self.n), qs[0].eq(self.slot), ql[0].eq(m0)]
                with m.Else():
                    m.d.sync += [qn[1].eq(self.n), qs[1].eq(self.slot), ql[1].eq(m0)]
                m.d.sync += q_cnt.eq(q_cnt + 1)
        with m.Elif(load):
            m.d.sync += [qn[0].eq(qn[1]), qs[0].eq(qs[1]), ql[0].eq(ql[1]), q_cnt.eq(q_cnt - 1)]
        with m.If(load):
            m.d.sync += [v_on.eq(1), v_n.eq(qn[0]), v_slot.eq(qs[0]), v_lo.eq(ql[0]),
                         v_base.eq(0), v_sub.eq(0), v_step.eq(ql[0])]  # fmt: skip
        with m.Elif(v_fire):
            m.d.sync += v_sub.eq(v_sub + 1)
            with m.If(v_sub == MR - 1):
                m.d.sync += [v_sub.eq(0), v_step.eq(v_step + 1)]
                with m.If(v_step == v_n - 1):
                    m.d.sync += [v_step.eq(v_lo), v_base.eq(v_base + RM)]
                    with m.If(v_base + RM >= groups):
                        m.d.sync += v_on.eq(0)

    def elaborate(self, platform):
        m = Module()
        ch, n_max, groups, P, D = self.chunks, self.n_max, self.groups, self.heads, self.lanes
        R, RM = self.step, self.mix_step  # noqa: N806
        self._in_scores, self._in_mix = Signal(), Signal()
        sh = (D - 1).bit_length()
        width = 64 * LANES
        nl = -(-n_max // D)  # a lane's keys
        chl = groups // D  # a lane's column groups
        kr, vr = [], []
        v_width = 32 * LANES if self.v32 else width
        # s_en / m_en: the scores' (the mix's) side runs this cycle -- with the cache behind
        # the port, not while it waits for a beat; on-chip, always
        s_en, m_en = Signal(init=1), Signal(init=1)
        if self.kv_port:
            k_rd, v_rd, v_base_rd = self._kv_port(m, s_en, m_en, v_width)
        # lane u's banks: keys k = u (mod D) at k // D, value chunks c = u (mod D) at c // D
        kv_slot_key = self.kv_slot * nl + (self.kv_key >> sh) if not self.kv_port else 0
        kv_vrow = ((self.kv_slot * n_max + self.kv_key) * chl + (self.kv_chunk >> sh)
                   if not self.kv_port else 0)  # fmt: skip
        v_data = self.kv_data if not self.kv_port else 0
        if self.v32 and not self.kv_port:  # each value to 32 bits: sign, exp - base, fraction
            v_data, lost_any = v32_pack(m, self.kv_data, self.kv_vbase)
            v_lost = Signal()
            with m.If(self.kv_we[1] & lost_any):
                m.d.sync += v_lost.eq(1)
            m.d.comb += self.v_lost.eq(v_lost)
            vexp = Memory(shape=signed(13), depth=self.slots * n_max, init=[])  # a key's base
            m.submodules.vexp = vexp
            xw = vexp.write_port()
            m.d.comb += [xw.addr.eq(self.kv_slot * n_max + self.kv_key),
                         xw.data.eq(self.kv_vbase), xw.en.eq(self.kv_we[1])]  # fmt: skip
            xr = vexp.read_port(domain="sync")
        for u in range(D if not self.kv_port else 0):
            sfx = "" if D == 1 else str(u)
            kmem = Memory(shape=width, depth=self.slots * nl * ch, init=[])
            vmem = Memory(shape=v_width, depth=self.slots * n_max * chl, init=[])
            m.submodules[f"kmem{sfx}"], m.submodules[f"vmem{sfx}"] = kmem, vmem
            kw, vw = kmem.write_port(), vmem.write_port()
            k_mine = (self.kv_key % D == u) if D > 1 else 1
            v_mine = (self.kv_chunk % D == u) if D > 1 else 1
            m.d.comb += [
                kw.addr.eq(kv_slot_key * ch + self.kv_chunk),
                kw.data.eq(self.kv_data),
                kw.en.eq(self.kv_we[0] & k_mine),
                vw.addr.eq(kv_vrow),
                vw.data.eq(v_data),
                vw.en.eq(self.kv_we[1] & v_mine),
            ]
            kr.append(kmem.read_port(domain="sync"))
            vr.append(vmem.read_port(domain="sync"))
        B = self.banks  # noqa: N806
        # the bank the next start's queries and probabilities take (toggled by each start
        # with two), and the scores' run's (qb_s, pb_s) and the mix's (pb_m)
        qb_next, pb_next, qb_s, pb_s, pb_m = (Signal(name=x) for x in
                                              ("qb_next", "pb_next", "qb_s", "pb_s", "pb_m"))  # fmt: skip
        qr, pr, dots, sms, mixes, muls = [], [], [], [], [], []
        for h in range(P):  # a query, its probabilities, its dot products, softmax and mixes
            qmem = Memory(shape=width, depth=B * ch, init=[])
            pmem = Memory(shape=64, depth=B * n_max, init=[])
            m.submodules[f"qmem{h}"], m.submodules[f"pmem{h}"] = qmem, pmem
            qw = qmem.write_port()
            m.d.comb += [qw.addr.eq(qb_next * ch + self.q_chunk), qw.data.eq(self.q_data),
                         qw.en.eq(self.q_we & (self.q_head == h))]  # fmt: skip
            qr.append(qmem.read_port(domain="sync"))
            pw = pmem.write_port()
            pr.append((pmem.read_port(domain="sync"), pw))
            # a stopped side's reads keep their data (the units behind them are stopped too)
            m.d.comb += [qr[h].en.eq(s_en), pr[h][0].en.eq(m_en)]
            sm, mul = Softmax(n_max), Fp64Mul()
            hs = "" if P == 1 else str(h)
            m.submodules[f"softmax{hs}"], m.submodules[f"scale_mul{hs}"] = sm, mul
            sms.append(sm)
            muls.append(mul)
            dots.append([])
            mixes.append([])
            for u in range(D):
                dot, mix = AttnDot8(), AttnMix8(self.mix_round)
                us = hs if D == 1 else f"{hs}_{u}"
                if self.kv_port:  # each side's units stop with it
                    m.submodules[f"dot{us}"] = EnableInserter(s_en)(dot)
                    m.submodules[f"mix{us}"] = EnableInserter(m_en)(mix)
                else:
                    m.submodules[f"dot{us}"], m.submodules[f"mix{us}"] = dot, mix
                dots[h].append(dot)
                mixes[h].append(mix)

        nslot = range(max(2, self.slots))
        # the scores' run (n_s keys, lo, scale, slot_s) and the mix's (n_m keys, slot_m)
        n_s, n_m = Signal(range(n_max + 1)), Signal(range(n_max + 1))
        lo = Signal(range(n_max + 1))
        scale = Signal(64)
        slot_s, slot_m = Signal(nslot), Signal(nslot)
        # a round's first key (scores, a multiple of R) / column group (mix, of RM): as many
        # groups as a head's columns need, whatever n_max (a 256-wide head has 32 groups, and
        # a cache may hold 2 keys); lane u's key / group in the round: base + u + D sub
        base_s, base_m = Signal(range(n_max + R + 1)), Signal(range(groups + RM + 1))
        sub_s, sub_m = Signal(range(INTERLEAVE)), Signal(range(self.mix_round))
        step_s = Signal(range(ch + 1))  # the chunk a dot product takes
        step_m = Signal(range(n_max + 1))  # the key the mix takes
        # what the memories read this cycle is for: their data arrive next cycle
        s_valid, s_first, s_last = Signal(), Signal(), Signal()
        m_valid, m_first, m_last = Signal(), Signal(), Signal()
        s_zero, m_zero = Signal(D), Signal(D)  # a lane's key past n / group past the width
        with m.If(s_en):
            m.d.sync += s_valid.eq(0)
        with m.If(m_en):
            m.d.sync += m_valid.eq(0)

        def k_read(u):  # lane u's key chunk
            return kr[u].data if not self.kv_port else k_rd[width * u : width * (u + 1)]

        def v_read(u):  # lane u's value chunk as float64s (v32: rebuilt with the key's base)
            raw = vr[u].data if not self.kv_port else v_rd[v_width * u : v_width * (u + 1)]
            if not self.v32:
                return raw
            base = xr.data if not self.kv_port else v_base_rd
            out = []
            for j in range(LANES):
                w = raw[32 * j : 32 * (j + 1)]
                e = Signal(signed(13), name=f"v64_e{u}_{j}")
                m.d.comb += e.eq(w[23:31] + base)
                out.append(Mux(w[23:31] == 0, Cat(Const(0, 63), w[31]),
                               Cat(Const(0, 29), w[0:23], e[0:11], w[31])))  # fmt: skip
            return Cat(*out)

        for h in range(P):
            for u in range(D):
                m.d.comb += [
                    dots[h][u].q.eq(qr[h].data),
                    dots[h][u].k.eq(Mux(s_zero[u], 0, k_read(u))),
                    dots[h][u].first.eq(s_first),
                    dots[h][u].last.eq(s_last),
                    dots[h][u].valid_in.eq(s_valid),
                    mixes[h][u].p.eq(pr[h][0].data),
                    mixes[h][u].v.eq(Mux(m_zero[u], 0, v_read(u))),
                    mixes[h][u].first.eq(m_first),
                    mixes[h][u].last.eq(m_last),
                    mixes[h][u].valid_in.eq(m_valid),
                ]

        # the scores, in key order, one a cycle: lane u's score of a cycle is key
        # base + u + D sub, so a cycle's D lanes are D consecutive keys
        sc_valid = Signal()
        sc = [Signal(64, name=f"score{h}") for h in range(P)]
        if D == 1:  # (a stopped dot product's result is taken once, when it runs)
            m.d.comb += sc_valid.eq(dots[0][0].valid_out & s_en)
            m.d.comb += [sc[h].eq(dots[h][0].y) for h in range(P)]
        else:
            sd = Signal(range(D))  # the lane whose score leaves next
            sqs = []
            for u in range(D):  # lane u's scores, every head's
                sq = SyncFIFOBuffered(width=64 * P, depth=8)
                m.submodules[f"score_q{u}"] = sq
                m.d.comb += [
                    sq.w_data.eq(Cat(*[dots[h][u].y for h in range(P)])),
                    sq.w_en.eq(dots[0][u].valid_out & s_en),
                    sq.r_en.eq(sd == u),
                ]
                sqs.append(sq)
            with m.Switch(sd):
                for u, sq in enumerate(sqs):
                    with m.Case(u):
                        m.d.comb += sc_valid.eq(sq.r_rdy)
                        m.d.comb += [sc[h].eq(sq.r_data[64 * h : 64 * (h + 1)]) for h in range(P)]
            with m.If(sc_valid):
                m.d.sync += sd.eq(sd + 1)
        # scale, mask, softmax
        j = Signal(range(n_max + R + 1))
        keep = Signal()
        m.d.comb += keep.eq(sc_valid & (j < n_s))
        with m.If(sc_valid):
            m.d.sync += j.eq(j + 1)
        tag = _delay(m, Cat(j < lo, j == n_s - 1), MUL_LAT, "score_tag")
        pi = Signal(range(n_max + 1))
        for h in range(P):
            m.d.comb += [
                muls[h].a.eq(sc[h]),
                muls[h].b.eq(scale),
                muls[h].valid_in.eq(keep),
                sms[h].x.eq(Mux(tag[0], NEG_INF, muls[h].y)),
                sms[h].last.eq(tag[1]),
                sms[h].valid_in.eq(muls[h].valid_out),
            ]
            # the probabilities, in key order, kept for the mix
            pw = pr[h][1]
            m.d.comb += [pw.addr.eq(pb_s * n_max + pi), pw.data.eq(sms[h].y),
                         pw.en.eq(sms[h].valid_out)]  # fmt: skip
        with m.If(sms[0].valid_out):
            m.d.sync += pi.eq(pi + 1)

        # the mixes' column groups, one a cycle in group order (every head's together)
        yo = Signal(range(groups + 1))
        out_valid = Signal()
        if D == 1:
            m.d.comb += [
                out_valid.eq(mixes[0][0].valid_out & m_en),
                self.y.eq(Cat(*[mixes[h][0].y for h in range(P)])),
            ]
        else:
            md = Signal(range(D))  # the lane whose group leaves next
            yqs = []
            for u in range(D):  # lane u's groups (few keys: the mix outpaces one a cycle)
                yq = SyncFIFOBuffered(width=width * P, depth=chl + 1)
                m.submodules[f"mix_q{u}"] = yq
                m.d.comb += [
                    yq.w_data.eq(Cat(*[mixes[h][u].y for h in range(P)])),
                    yq.w_en.eq(mixes[0][u].valid_out & m_en),
                    yq.r_en.eq(md == u),
                ]
                yqs.append(yq)
            with m.Switch(md):
                for u, yq in enumerate(yqs):
                    with m.Case(u):
                        m.d.comb += [out_valid.eq(yq.r_rdy), self.y.eq(yq.r_data)]
            with m.If(out_valid):
                m.d.sync += md.eq(md + 1)
        m.d.comb += [self.y_group.eq(yo), self.y_valid.eq(out_valid & (yo < ch))]
        with m.If(out_valid):
            m.d.sync += yo.eq(yo + 1)

        rnd_s = (base_s >> sh) + sub_s  # a lane's key within its bank
        rnd_m = (base_m >> sh) + sub_m  # a lane's column group within its bank
        for u in range(D if not self.kv_port else 0):
            m.d.comb += [
                kr[u].addr.eq((slot_s * nl + rnd_s) * ch + step_s),
                vr[u].addr.eq((slot_m * n_max + step_m) * chl + rnd_m),
            ]
        for h in range(P):
            m.d.comb += [qr[h].addr.eq(qb_s * ch + step_s), pr[h][0].addr.eq(pb_m * n_max + step_m)]
        if self.v32 and not self.kv_port:  # the base of the key the mix reads, beside its values
            m.d.comb += xr.addr.eq(slot_m * n_max + step_m)
        item_s = [base_s + u + D * sub_s for u in range(D)]
        item_m = [base_m + u + D * sub_m for u in range(D)]

        # runs in flight: started and not yet mixed; a start's scores need the scores idle and
        # a probability bank whose run has mixed
        held = Signal(range(B + 1))
        s_idle, s_done, m_done = Signal(), Signal(), Signal()
        take = Signal()  # a start taken
        m.d.comb += [
            self.ready.eq(s_idle & (held < B)),
            self.q_ready.eq(~(~s_idle & (qb_s == qb_next))),
            self.busy.eq(held != 0),
            take.eq(self.start & self.ready),
            self.done.eq(m_done),
        ]
        with m.If(take & ~m_done):
            m.d.sync += held.eq(held + 1)
        with m.Elif(m_done & ~take):
            m.d.sync += held.eq(held - 1)
        # a start's first key scored (s0) and mixed (m0): its window's, trimmed
        s0, m0 = Signal(range(n_max + 1)), Signal(range(n_max + 1))
        if self.trim:
            ab = (self.align - 1).bit_length()
            m.d.comb += [s0.eq(self.lo >> ab << ab), m0.eq(self.lo)]
        if self.kv_port:
            self._kv_requests(m, take, s0, m0)
        with m.FSM(name="scores"):
            with m.State("IDLE"):
                m.d.comb += s_idle.eq(1)
                with m.If(take):
                    m.d.sync += [
                        n_s.eq(self.n),
                        lo.eq(self.lo),
                        scale.eq(self.scale),
                        slot_s.eq(self.slot),
                        qb_s.eq(qb_next),
                        pb_s.eq(pb_next),
                        base_s.eq(s0),
                        sub_s.eq(0),
                        step_s.eq(0),
                        j.eq(s0),
                        pi.eq(s0),
                    ]
                    if B == 2:
                        m.d.sync += [qb_next.eq(~qb_next), pb_next.eq(~pb_next)]
                    m.next = "SCORES"
            with m.State("SCORES"):
                m.d.comb += self._in_scores.eq(1)
                with m.If(s_en):
                    m.d.sync += [
                        s_valid.eq(1),
                        s_first.eq(step_s == 0),
                        s_last.eq(step_s == ch - 1),
                        s_zero.eq(Cat(*[k >= n_s for k in item_s])),
                        sub_s.eq(sub_s + 1),
                    ]
                    with m.If(sub_s == INTERLEAVE - 1):
                        m.d.sync += [sub_s.eq(0), step_s.eq(step_s + 1)]
                        with m.If(step_s == ch - 1):
                            m.d.sync += [step_s.eq(0), base_s.eq(base_s + R)]
                            with m.If(base_s + R >= n_s):
                                m.next = "SOFTMAX"
            with m.State("SOFTMAX"):
                with m.If(sms[0].last_out):
                    m.d.comb += s_done.eq(1)
                    m.next = "IDLE"

        # a scored run the mix has not taken yet (at most one with two banks)
        pend = Signal()
        pend_n, pend_slot, pend_pb = Signal.like(n_s), Signal.like(slot_s), Signal()
        m_lo, pend_lo = Signal.like(n_s), Signal.like(n_s)  # the mix's first key (trimmed: lo)
        lo_m = lo if self.trim else 0
        m_idle = Signal()
        with m.If(s_done & ~(m_idle & ~pend)):
            m.d.sync += [pend.eq(1), pend_n.eq(n_s), pend_slot.eq(slot_s), pend_pb.eq(pb_s),
                         pend_lo.eq(lo_m)]  # fmt: skip
        with m.Elif(m_idle & pend):
            m.d.sync += pend.eq(0)
        with m.FSM(name="mix"):
            with m.State("IDLE"):
                m.d.comb += m_idle.eq(1)
                with m.If(pend | s_done):
                    m.d.sync += [
                        n_m.eq(Mux(pend, pend_n, n_s)),
                        slot_m.eq(Mux(pend, pend_slot, slot_s)),
                        pb_m.eq(Mux(pend, pend_pb, pb_s)),
                        m_lo.eq(Mux(pend, pend_lo, lo_m)),
                        base_m.eq(0),
                        sub_m.eq(0),
                        step_m.eq(Mux(pend, pend_lo, lo_m)),
                        yo.eq(0),
                    ]
                    m.next = "MIX"
            with m.State("MIX"):
                m.d.comb += self._in_mix.eq(1)
                with m.If(m_en):
                    m.d.sync += [
                        m_valid.eq(1),
                        m_first.eq(step_m == m_lo),
                        m_last.eq(step_m == n_m - 1),
                        m_zero.eq(Cat(*[g >= ch for g in item_m])),
                        sub_m.eq(sub_m + 1),
                    ]
                    with m.If(sub_m == self.mix_round - 1):
                        m.d.sync += [sub_m.eq(0), step_m.eq(step_m + 1)]
                        with m.If(step_m == n_m - 1):
                            m.d.sync += [step_m.eq(m_lo), base_m.eq(base_m + RM)]
                            with m.If(base_m + RM >= groups):
                                m.next = "DRAIN"
            with m.State("DRAIN"):
                with m.If(out_valid & (yo == groups - 1)):
                    m.d.comb += m_done.eq(1)
                    m.next = "IDLE"
        return m


__all__ = [
    "INTERLEAVE",
    "LANES",
    "AttnDot8",
    "AttnHead",
    "AttnMix8",
    "Fp64Exp",
    "Fp64Rint",
    "GeluTanh",
    "RmsNorm",
    "RmsNorm8",
    "Rope",
    "SiluMul",
    "Softmax",
    "v32_pack",
]
