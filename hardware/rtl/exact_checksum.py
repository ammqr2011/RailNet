"""Exact layer checksum unit: acc = sum_j u_j * v_j mod p, one value a cycle.

The hardware side of railnet/verification/checksums.py. On the output side v_j is a tile's
exact sum S_j (two's complement, ``v_width`` bits, before Stage B's rounding) and u_j the
layer's random multiplier; on the input side (one unit per card, at the activation
broadcaster) v_i is the activation x_i and u_i the precomputed w_i. The host compares the two
accumulators per prime after the layer; a mismatch means re-run.

Primes are pseudo-Mersenne, p = 2^31 - c (c = 1 and 19 by default), so reduction is folding
(x = hi * 2^31 + lo == hi * c + lo), shifts and adds, no divider. Per prime: one 31 x 31
multiplier and the folding adders.
"""

from __future__ import annotations

from amaranth.hdl import Module, Mux, Signal
from amaranth.lib import wiring
from amaranth.lib.wiring import In, Out

from hardware.rtl.bf16w_tile import IntToFp32

P_BITS = 31


def _reduce(m: Module, x, width: int, c: int, name: str):
    """x (unsigned, ``width`` bits) mod p, p = 2^31 - c, as a 31-bit value in [0, p)."""
    p = (1 << P_BITS) - c
    k = 0
    while width > P_BITS + 1:
        hi_w = width - P_BITS
        new_w = max(P_BITS, hi_w + c.bit_length()) + 1
        nx = Signal(new_w, name=f"{name}_f{k}")
        m.d.comb += nx.eq(x[:P_BITS] + x[P_BITS:width] * c)
        x, width, k = nx, new_w, k + 1
    # now x < 2^32 < 3p (c < 2^29): at most two subtractions
    for t in range(2):
        nx = Signal(P_BITS + 1, name=f"{name}_s{t}")
        m.d.comb += nx.eq(Mux(x >= p, x - p, x))
        x = nx
    out = Signal(P_BITS, name=f"{name}_r")
    m.d.comb += out.eq(x)
    return out


class ExactChecksum(wiring.Component):
    """Ports: ``v`` (two's complement, v_width bits), ``u0``, ``u1``, ... (one 31-bit
    multiplier per prime), ``valid``, ``clear`` (synchronous, takes priority); ``acc0``,
    ``acc1``, ... (one 31-bit residue per prime). ``u`` and ``acc`` list them."""

    def __init__(self, v_width: int = 113, cs=(1, 19)):
        self.v_width = v_width
        self.cs = tuple(cs)
        members = {"v": In(v_width), "valid": In(1), "clear": In(1)}
        for i in range(len(self.cs)):
            members[f"u{i}"] = In(P_BITS)
            members[f"acc{i}"] = Out(P_BITS)
        super().__init__(members)
        self.u = [getattr(self, f"u{i}") for i in range(len(self.cs))]
        self.acc = [getattr(self, f"acc{i}") for i in range(len(self.cs))]

    def elaborate(self, platform):
        m = Module()
        W = self.v_width
        sign = self.v[W - 1]
        for i, c in enumerate(self.cs):
            p = (1 << P_BITS) - c
            r = _reduce(m, self.v, W, c, f"v{i}")
            # two's complement: value = unsigned - 2^W * sign
            k = pow(2, W, p)
            fix = Signal(P_BITS + 1, name=f"fix{i}")
            m.d.comb += fix.eq(Mux(sign, r + (p - k), r))
            rv = Signal(P_BITS, name=f"rv{i}")
            m.d.comb += rv.eq(Mux(fix >= p, fix - p, fix))
            prod = Signal(2 * P_BITS, name=f"prod{i}")
            m.d.comb += prod.eq(rv * self.u[i])
            pr = _reduce(m, prod, 2 * P_BITS, c, f"p{i}")
            s = Signal(P_BITS + 1, name=f"sum{i}")
            m.d.comb += s.eq(self.acc[i] + pr)
            nxt = Signal(P_BITS, name=f"nxt{i}")
            m.d.comb += nxt.eq(Mux(s >= p, s - p, s))
            with m.If(self.clear):
                m.d.sync += self.acc[i].eq(0)
            with m.Elif(self.valid):
                m.d.sync += self.acc[i].eq(nxt)
        return m


def _sub_p(m: Module, x, p: int, times: int, name: str):
    """x mod p for x < (times + 1) p: ``times`` conditional subtractions."""
    for t in range(times):
        nx = Signal(len(x), name=f"{name}_s{t}")
        m.d.comb += nx.eq(Mux(x >= p, x - p, x))
        x = nx
    out = Signal(P_BITS, name=f"{name}_r")
    m.d.comb += out.eq(x)
    return out


class ExactChecksumSerial(wiring.Component):
    """The same sums as ``ExactChecksum``, one value every ``cycles_per_value`` cycles.

    An exact tile yields one S_j per Stage B walk (rails / rate cycles a token: at least 128
    at rate 1), so a checker that takes one value a cycle idles almost always. This one
    reduces v modulo p over ceil(v_width / 31) cycles (Horner on 31-bit chunks, MSB first:
    r = r * c + chunk mod p, since 2^31 == c), then multiplies by u ``digit`` bits a cycle
    (t = t * 2^digit + u_digit * r mod p), then accumulates: no 31 x 31 multiplier.

    Ports as ``ExactChecksum`` plus ``ready``: a value is taken when ``valid`` and ``ready``,
    with its ``u``; both are latched, so they may change after. ``acc`` holds the sum of
    every value taken once ``ready`` is back. ``clear`` takes priority and drops a value in
    flight.

    ``round_check=True`` also checks the tile's one rounding: ``y`` (the float32 bits the
    tile produced from v) is latched with v, the unit rounds its own copy of v
    (``IntToFp32``, round to nearest even, unpipelined) and sets ``round_err`` (sticky until
    ``clear``) when the two differ. The modular sum then vouches for S and this for y = RNE(S),
    so every result the tile hands on is checked. The converter's input and y stay put from
    the latch to the compare (``cycles_per_value`` - 1 cycles): a multicycle path, so it keeps
    its slack at a clock the tile's own pipelined converter would fail (not timed here)."""

    def __init__(self, v_width: int = 113, cs=(1, 19), digit: int = 1, round_check: bool = False):
        if not 1 <= digit <= P_BITS:
            raise ValueError("digit must be 1 to 31 bits")
        self.v_width = v_width
        self.cs = tuple(cs)
        self.digit = digit
        self.chunks = -(-v_width // P_BITS)
        self.mult_steps = -(-P_BITS // digit)
        self.cycles_per_value = self.cycles(v_width, digit)
        self.round_check = round_check
        members = {"v": In(v_width), "valid": In(1), "clear": In(1), "ready": Out(1)}
        if round_check:
            members["y"] = In(32)
            members["round_err"] = Out(1)
        for i in range(len(self.cs)):
            members[f"u{i}"] = In(P_BITS)
            members[f"acc{i}"] = Out(P_BITS)
        super().__init__(members)
        self.u = [getattr(self, f"u{i}") for i in range(len(self.cs))]
        self.acc = [getattr(self, f"acc{i}") for i in range(len(self.cs))]

    @staticmethod
    def cycles(v_width: int, digit: int) -> int:
        """Cycles from taking one value to taking the next: accept, the chunks, the sign
        fix, the multiply steps, the accumulate."""
        return 1 + -(-v_width // P_BITS) + 1 + -(-P_BITS // digit) + 1

    def elaborate(self, platform):
        m = Module()
        W, D = self.v_width, self.digit
        pad = self.chunks * P_BITS
        ubits = self.mult_steps * D
        vreg = Signal(pad)
        sign = Signal()
        cnt = Signal(range(max(self.chunks, self.mult_steps) + 1))
        n = len(self.cs)
        r = [Signal(P_BITS, name=f"r{i}") for i in range(n)]
        t = [Signal(P_BITS, name=f"t{i}") for i in range(n)]
        ureg = [Signal(ubits, name=f"ureg{i}") for i in range(n)]
        # chunk cnt, MSB first; vreg holds v unshifted for the rounding check
        chunk = Signal(P_BITS)
        with m.Switch(cnt):
            for k in range(self.chunks):
                with m.Case(k):
                    m.d.comb += chunk.eq(vreg[pad - P_BITS * (k + 1) : pad - P_BITS * k])
        nxt_r, fix_r, nxt_t, nxt_acc = [], [], [], []
        for i, c in enumerate(self.cs):
            p = (1 << P_BITS) - c
            # chunk step: r * c + chunk < 2^(31 + bits(c)) + 2^31
            xw = P_BITS + c.bit_length() + 1
            x = Signal(xw, name=f"hx{i}")
            m.d.comb += x.eq(r[i] * c + chunk)
            nxt_r.append(_reduce(m, x, xw, c, f"h{i}"))
            # sign fix: value = unsigned - 2^W * sign
            k = (p - pow(2, W, p)) % p
            f = Signal(P_BITS + 1, name=f"fx{i}")
            m.d.comb += f.eq(r[i] + Mux(sign, k, 0))
            fix_r.append(_sub_p(m, f, p, 1, f"fx{i}"))
            # multiply step: t * 2^D + digit * r < 2^(31 + D) + 2^(31 + D)
            dg = ureg[i][ubits - D : ubits]
            yw = P_BITS + D + 1
            y = Signal(yw, name=f"my{i}")
            m.d.comb += y.eq((t[i] << D) + dg * r[i])
            nxt_t.append(_reduce(m, y, yw, c, f"m{i}"))
            a = Signal(P_BITS + 1, name=f"ax{i}")
            m.d.comb += a.eq(self.acc[i] + t[i])
            nxt_acc.append(_sub_p(m, a, p, 1, f"ax{i}"))

        IDLE, CHUNK, FIX, MULT, ACC = range(5)  # noqa: N806
        state = Signal(range(5))
        m.d.comb += self.ready.eq(state == IDLE)
        if self.round_check:
            m.submodules.reround = conv = IntToFp32(W)
            yreg = Signal(32)
            m.d.comb += conv.i.eq(vreg[:W])
            with m.If(~self.clear & (state == IDLE) & self.valid):
                m.d.sync += yreg.eq(self.y)
            with m.If(self.clear):
                m.d.sync += self.round_err.eq(0)
            with m.Elif((state == ACC) & (conv.f != yreg)):
                m.d.sync += self.round_err.eq(1)
        with m.If(self.clear):
            m.d.sync += [a.eq(0) for a in self.acc]
            m.d.sync += state.eq(IDLE)
        with m.Elif(state == IDLE):
            with m.If(self.valid):
                m.d.sync += [vreg.eq(self.v), sign.eq(self.v[W - 1]), cnt.eq(0), state.eq(CHUNK)]
                for i in range(n):
                    m.d.sync += [r[i].eq(0), ureg[i].eq(self.u[i])]
        with m.Elif(state == CHUNK):
            m.d.sync += cnt.eq(cnt + 1)
            m.d.sync += [r[i].eq(nxt_r[i]) for i in range(n)]
            with m.If(cnt == self.chunks - 1):
                m.d.sync += state.eq(FIX)
        with m.Elif(state == FIX):
            m.d.sync += [cnt.eq(0), state.eq(MULT)]
            m.d.sync += [r[i].eq(fix_r[i]) for i in range(n)]
            m.d.sync += [t[i].eq(0) for i in range(n)]
        with m.Elif(state == MULT):
            m.d.sync += cnt.eq(cnt + 1)
            for i in range(n):
                m.d.sync += [t[i].eq(nxt_t[i]), ureg[i].eq(ureg[i] << D)]
            with m.If(cnt == self.mult_steps - 1):
                m.d.sync += state.eq(ACC)
        with m.Else():  # ACC
            m.d.sync += [self.acc[i].eq(nxt_acc[i]) for i in range(n)]
            m.d.sync += state.eq(IDLE)
        return m
