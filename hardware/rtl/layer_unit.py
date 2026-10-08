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

from amaranth import Array, Cat, Const, Module, Mux, Signal, signed
from amaranth.lib import wiring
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


__all__ = ["INTERLEAVE", "LANES", "AttnDot8", "Fp64Exp", "Fp64Rint", "Softmax"]
