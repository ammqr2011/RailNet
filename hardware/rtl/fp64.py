"""IEEE-754 binary64 add and multiply for the card's layer unit, the host's bits.

The host's float64 math (railnet/hostmath.py) is defined by elementwise IEEE-754 operations
-- add, subtract, multiply, divide, compare -- each rounded to nearest even, in a fixed order
(``HOST_MATH_VERSION``), so that every machine gives the same bits. Hardware that performs
the same operations in the same order gives them too: the attention scores, softmax, GELU
and norms of a layer can move onto the card (docs/MAIN_DESIGN.md, step 7) without changing
a bit of the host's results. These are the two operations everything else is built from:

* ``Fp64Add``: a + b (b's sign flipped by ``sub``), round to nearest even;
* ``Fp64Mul``: a * b, round to nearest even;
* ``Fp64Div``: a / b, round to nearest even (restoring long division, a quotient bit a
  step, ``DIV_BITS_PER_STAGE`` steps a pipeline stage);
* ``Fp64Sqrt``: sqrt(a), round to nearest even (the bit-by-bit integer square root);

each fully IEEE: subnormal inputs and results, signed zeros (x - x = +0), infinities, and
NaN (any NaN operand, inf - inf, 0 * inf) returned as the canonical quiet NaN
0x7FF8000000000000 -- numpy's result for a NaN-producing operation on x86; a NaN operand's
payload is not propagated (the host's math never sees one: hostmath raises on non-finite
input). Three pipeline stages each (unpack and align / add or multiply and normalize /
round and pack): a result three cycles after its operands, one a cycle.
``hardware/rtl/test_fp64.py`` checks them against numpy on random, subnormal, cancelling and
special operands.
"""

from amaranth import Cat, Const, Module, Mux, Signal, signed
from amaranth.lib import wiring
from amaranth.lib.wiring import In, Out

EXP_W, FRAC_W = 11, 52
SIG_W = FRAC_W + 1  # with the hidden bit
QNAN = 0x7FF8000000000000
EXP_MAX = (1 << EXP_W) - 1


def _lzc(m: Module, value, width: int, name: str):
    """Leading zeros of ``value`` (``width`` bits) as a log-depth tree; ``width`` if zero."""
    size = 1
    while size < width:
        size *= 2
    padded = Signal(size, name=f"{name}_pad")
    m.d.comb += padded.eq(Cat(Const(0, size - width), value) if size > width else value)

    def count(bits, n):
        if n == 1:
            return ~bits[0], Const(0, 1)
        half = n // 2
        z_hi, c_hi = count(bits[half:n], half)
        z_lo, c_lo = count(bits[0:half], half)
        c = Signal(range(n))
        m.d.comb += c.eq(Mux(z_hi, half + c_lo, c_hi))
        z = Signal()
        m.d.comb += z.eq(z_hi & z_lo)
        return z, c

    zero, c = count(padded, size)
    lz = Signal(range(width + 1), name=name)
    m.d.comb += lz.eq(Mux(zero, width, c))
    return lz


def _unpack(m: Module, x, name: str) -> dict:
    """Sign, biased exponent field, effective exponent (1 for subnormals), significand with
    its hidden bit, and the class of a binary64 bit pattern."""
    f = {
        "sign": x[63],
        "exp": x[FRAC_W:63],
        "frac": x[0:FRAC_W],
    }
    eeff = Signal(EXP_W, name=f"{name}_eeff")
    sig = Signal(SIG_W, name=f"{name}_sig")
    m.d.comb += [
        eeff.eq(Mux(f["exp"] == 0, 1, f["exp"])),
        sig.eq(Cat(f["frac"], f["exp"] != 0)),
    ]
    f |= {
        "eeff": eeff,
        "sig": sig,
        "inf": (f["exp"] == EXP_MAX) & (f["frac"] == 0),
        "nan": (f["exp"] == EXP_MAX) & (f["frac"] != 0),
        "zero": x[0:63] == 0,
    }
    return f


def _round_pack(m: Module, sign, exp, norm, width: int, name: str):
    """Round to nearest even and pack a binary64 result: ``norm`` a ``width``-bit significand
    with its leading one at bit width-1 (or zero), the result's value norm x 2^(exp - 1023 -
    (width - 1)), ``exp`` signed (<= 0: a subnormal result; the significand is shifted right
    first, the bits shifted out kept as sticky). Overflow rounds to infinity."""
    sh = Signal(range(width + 2), name=f"{name}_sh")  # subnormal: 1 - exp, at most width + 1
    m.d.comb += sh.eq(Mux(exp > 0, 0, Mux(exp < -width, width + 1, 1 - exp)))
    shifted = Signal(width, name=f"{name}_shifted")
    lost = Signal(name=f"{name}_lost")
    wide = Signal(2 * width + 2, name=f"{name}_wide")
    m.d.comb += [
        wide.eq(Cat(Const(0, width + 2), norm) >> sh),
        shifted.eq(wide[width + 2 :]),
        lost.eq(wide[: width + 2] != 0),
    ]
    kept = shifted[width - SIG_W :]
    guard = shifted[width - SIG_W - 1]
    sticky = (shifted[: width - SIG_W - 1] != 0) | lost
    rounded = Signal(SIG_W + 1, name=f"{name}_rounded")
    m.d.comb += rounded.eq(kept + (guard & (sticky | kept[0])))
    exp_field = Signal(signed(14), name=f"{name}_expf")
    frac = Signal(FRAC_W, name=f"{name}_frac")
    with m.If(exp > 0):
        # normal: a carry out of the significand bumps the exponent
        m.d.comb += [
            exp_field.eq(exp + rounded[SIG_W]),
            frac.eq(Mux(rounded[SIG_W], rounded[1:SIG_W], rounded[0:FRAC_W])),
        ]
    with m.Else():
        # subnormal: rounding up to 2^52 makes the smallest normal (exponent field 1)
        m.d.comb += [exp_field.eq(rounded[FRAC_W]), frac.eq(rounded[0:FRAC_W])]
    out = Signal(64, name=f"{name}_out")
    with m.If(exp_field >= EXP_MAX):
        m.d.comb += out.eq(Cat(Const(0, FRAC_W), Const(EXP_MAX, EXP_W), sign))
    with m.Else():
        m.d.comb += out.eq(Cat(frac, exp_field[:EXP_W], sign))
    return out


class Fp64Add(wiring.Component):
    """a + b (or a - b with ``sub``), IEEE binary64, round to nearest even; 3 cycles."""

    a: In(64)
    b: In(64)
    sub: In(1)
    valid_in: In(1)
    y: Out(64)
    valid_out: Out(1)

    def elaborate(self, platform):
        m = Module()
        A = _unpack(m, self.a, "a")  # noqa: N806
        bx = Signal(64)
        m.d.comb += bx.eq(Cat(self.b[0:63], self.b[63] ^ self.sub))
        B = _unpack(m, bx, "b")  # noqa: N806
        # stage 1: specials, the larger magnitude first, the smaller aligned to it (three
        # extra bits: guard, round and a sticky OR of everything shifted out)
        swap = self.a[0:63] < bx[0:63]
        big_s, sml_s = Mux(swap, B["sign"], A["sign"]), Mux(swap, A["sign"], B["sign"])
        big_e, sml_e = Mux(swap, B["eeff"], A["eeff"]), Mux(swap, A["eeff"], B["eeff"])
        big_m, sml_m = Mux(swap, B["sig"], A["sig"]), Mux(swap, A["sig"], B["sig"])
        d = Signal(EXP_W)
        m.d.comb += d.eq(big_e - sml_e)
        ext_w = SIG_W + 3
        dd = Signal(range(ext_w + 1))
        m.d.comb += dd.eq(Mux(d > ext_w, ext_w, d))
        shifted = Signal(2 * ext_w)
        m.d.comb += shifted.eq(Cat(Const(0, ext_w), Const(0, 3), sml_m) >> dd)
        sml_al = Signal(ext_w)
        m.d.comb += sml_al.eq(Cat(shifted[ext_w] | (shifted[:ext_w] != 0), shifted[ext_w + 1 :]))
        nan = A["nan"] | B["nan"] | (A["inf"] & B["inf"] & (A["sign"] != B["sign"]))
        inf = A["inf"] | B["inf"]
        s1 = {
            "v": Signal(name="s1_v"),
            "nan": Signal(name="s1_nan"),
            "inf": Signal(name="s1_inf"),
            "inf_s": Signal(name="s1_inf_s"),
            "s": Signal(name="s1_s"),
            "sub": Signal(name="s1_sub"),
            "zero_s": Signal(name="s1_zero_s"),
            "e": Signal(EXP_W, name="s1_e"),
            "big": Signal(ext_w, name="s1_big"),
            "sml": Signal(ext_w, name="s1_sml"),
        }
        m.d.sync += [
            s1["v"].eq(self.valid_in),
            s1["nan"].eq(nan),
            s1["inf"].eq(inf),
            s1["inf_s"].eq(Mux(A["inf"], A["sign"], B["sign"])),
            s1["s"].eq(big_s),
            s1["sub"].eq(big_s ^ sml_s),
            s1["zero_s"].eq(A["sign"] & B["sign"]),  # the sign of an exact zero sum of zeros
            s1["e"].eq(big_e),
            s1["big"].eq(Cat(Const(0, 3), big_m)),
            s1["sml"].eq(sml_al),
        ]
        # stage 2: add or subtract, normalize (leading one to the top)
        total = Signal(ext_w + 1)
        m.d.comb += total.eq(Mux(s1["sub"], s1["big"] - s1["sml"], s1["big"] + s1["sml"]))
        carry = total[ext_w]
        lz = _lzc(m, total[:ext_w], ext_w, "add_lz")
        norm = Signal(ext_w)
        exp2 = Signal(signed(14))
        with m.If(carry):  # one bit right, the bit shifted out kept as sticky
            m.d.comb += [
                norm.eq(Cat(total[0] | total[1], total[2 : ext_w + 1])),
                exp2.eq(s1["e"] + 1),
            ]
        with m.Else():
            m.d.comb += [norm.eq(total[:ext_w] << lz), exp2.eq(s1["e"] - lz)]
        s2 = {
            "v": Signal(name="s2_v"),
            "nan": Signal(name="s2_nan"),
            "inf": Signal(name="s2_inf"),
            "inf_s": Signal(name="s2_inf_s"),
            "s": Signal(name="s2_s"),
            "zero": Signal(name="s2_zero"),
            "zero_s": Signal(name="s2_zero_s"),
            "e": Signal(signed(14), name="s2_e"),
            "norm": Signal(ext_w, name="s2_norm"),
        }
        m.d.sync += [
            s2["v"].eq(s1["v"]),
            s2["nan"].eq(s1["nan"]),
            s2["inf"].eq(s1["inf"]),
            s2["inf_s"].eq(s1["inf_s"]),
            s2["s"].eq(s1["s"]),
            s2["zero"].eq(total == 0),
            # an exact zero: +0 from a subtraction (round to nearest), else the operands'
            s2["zero_s"].eq(~s1["sub"] & s1["zero_s"]),
            s2["e"].eq(exp2),
            s2["norm"].eq(norm),
        ]
        # stage 3: round and pack
        packed = _round_pack(m, s2["s"], s2["e"], s2["norm"], ext_w, "add")
        y = Signal(64)
        with m.If(s2["nan"]):
            m.d.comb += y.eq(QNAN)
        with m.Elif(s2["inf"]):
            m.d.comb += y.eq(Cat(Const(0, FRAC_W), Const(EXP_MAX, EXP_W), s2["inf_s"]))
        with m.Elif(s2["zero"]):
            m.d.comb += y.eq(Cat(Const(0, 63), s2["zero_s"]))
        with m.Else():
            m.d.comb += y.eq(packed)
        m.d.sync += [self.y.eq(y), self.valid_out.eq(s2["v"])]
        return m


class Fp64Mul(wiring.Component):
    """a * b, IEEE binary64, round to nearest even; 3 cycles."""

    a: In(64)
    b: In(64)
    valid_in: In(1)
    y: Out(64)
    valid_out: Out(1)

    def elaborate(self, platform):
        m = Module()
        A = _unpack(m, self.a, "a")  # noqa: N806
        B = _unpack(m, self.b, "b")  # noqa: N806
        # stage 1: the 106-bit product of the significands, the exponents' sum, specials
        sign = A["sign"] ^ B["sign"]
        nan = A["nan"] | B["nan"] | (A["inf"] & B["zero"]) | (A["zero"] & B["inf"])
        inf = A["inf"] | B["inf"]
        zero = A["zero"] | B["zero"]
        prod_w = 2 * SIG_W
        s1 = {
            "v": Signal(name="m1_v"),
            "s": Signal(name="m1_s"),
            "nan": Signal(name="m1_nan"),
            "inf": Signal(name="m1_inf"),
            "zero": Signal(name="m1_zero"),
            "e": Signal(signed(14), name="m1_e"),
            "p": Signal(prod_w, name="m1_p"),
        }
        m.d.sync += [
            s1["v"].eq(self.valid_in),
            s1["s"].eq(sign),
            s1["nan"].eq(nan),
            s1["inf"].eq(inf),
            s1["zero"].eq(zero),
            # value = p x 2^(ea + eb - 2150); with the leading one at bit 105 - lz the
            # biased exponent is ea + eb - 1022 - lz
            s1["e"].eq(A["eeff"] + B["eeff"] - 1022),
            s1["p"].eq(A["sig"] * B["sig"]),
        ]
        # stage 2: normalize
        lz = _lzc(m, s1["p"], prod_w, "mul_lz")
        s2 = {
            "v": Signal(name="m2_v"),
            "s": Signal(name="m2_s"),
            "nan": Signal(name="m2_nan"),
            "inf": Signal(name="m2_inf"),
            "zero": Signal(name="m2_zero"),
            "e": Signal(signed(14), name="m2_e"),
            "norm": Signal(prod_w, name="m2_norm"),
        }
        m.d.sync += [
            s2["v"].eq(s1["v"]),
            s2["s"].eq(s1["s"]),
            s2["nan"].eq(s1["nan"]),
            s2["inf"].eq(s1["inf"]),
            s2["zero"].eq(s1["zero"]),
            s2["e"].eq(s1["e"] - lz),
            s2["norm"].eq(s1["p"] << lz),
        ]
        # stage 3: round and pack
        packed = _round_pack(m, s2["s"], s2["e"], s2["norm"], prod_w, "mul")
        y = Signal(64)
        with m.If(s2["nan"]):
            m.d.comb += y.eq(QNAN)
        with m.Elif(s2["inf"]):
            m.d.comb += y.eq(Cat(Const(0, FRAC_W), Const(EXP_MAX, EXP_W), s2["s"]))
        with m.Elif(s2["zero"]):
            m.d.comb += y.eq(Cat(Const(0, 63), s2["s"]))
        with m.Else():
            m.d.comb += y.eq(packed)
        m.d.sync += [self.y.eq(y), self.valid_out.eq(s2["v"])]
        return m


DIV_BITS_PER_STAGE = 5
DIV_Q_BITS = SIG_W + 2  # 55: the significand, a guard bit and one more (the remainder: sticky)


def _normalized(m: Module, f: dict, name: str):
    """A finite operand's significand with its leading one at bit 52 and its exponent
    adjusted to match (subnormals shifted up)."""
    lz = _lzc(m, f["sig"], SIG_W, f"{name}_lz")
    sig = Signal(SIG_W, name=f"{name}_nsig")
    e = Signal(signed(14), name=f"{name}_ne")
    m.d.comb += [sig.eq(f["sig"] << lz), e.eq(f["eeff"] - lz)]
    return sig, e


class Fp64Div(wiring.Component):
    """a / b, IEEE binary64, round to nearest even: x / 0 is a signed infinity, 0 / 0 and
    inf / inf NaN. One result a cycle, ``LATENCY`` cycles after its operands."""

    STAGES = -(-DIV_Q_BITS // DIV_BITS_PER_STAGE)
    LATENCY = STAGES + 2  # the operands registered, a register a stage, the result

    a: In(64)
    b: In(64)
    valid_in: In(1)
    y: Out(64)
    valid_out: Out(1)

    def elaborate(self, platform):
        m = Module()
        A = _unpack(m, self.a, "a")  # noqa: N806
        B = _unpack(m, self.b, "b")  # noqa: N806
        ma, ea = _normalized(m, A, "a")
        mb, eb = _normalized(m, B, "b")
        nan = A["nan"] | B["nan"] | (A["inf"] & B["inf"]) | (A["zero"] & B["zero"])
        inf = (A["inf"] | B["zero"]) & ~nan
        zero = (A["zero"] | B["inf"]) & ~nan
        # stage 1: a's significand doubled when below b's, so the quotient is in [1, 2)
        small = ma < mb
        regs = {
            "v": Signal(name="d_v"),
            "s": Signal(name="d_s"),
            "nan": Signal(name="d_nan"),
            "inf": Signal(name="d_inf"),
            "zero": Signal(name="d_zero"),
            "e": Signal(signed(14), name="d_e"),
            "rem": Signal(SIG_W + 2, name="d_rem"),
            "div": Signal(SIG_W, name="d_div"),
            "q": Signal(DIV_Q_BITS, name="d_q"),
        }
        m.d.sync += [
            regs["v"].eq(self.valid_in),
            regs["s"].eq(A["sign"] ^ B["sign"]),
            regs["nan"].eq(nan),
            regs["inf"].eq(inf),
            regs["zero"].eq(zero),
            # value = Q 2^-54 2^(ea - eb), the leading one of norm = 2Q + sticky at bit 55
            regs["e"].eq(ea - eb + 1023 - small),
            regs["rem"].eq(Mux(small, ma << 1, ma)),
            regs["div"].eq(mb),
            regs["q"].eq(0),
        ]
        # the quotient, DIV_BITS_PER_STAGE bits a stage: bit = rem >= div; rem = (rem - bit
        # div) << 1
        done = 0
        stage = 0
        while done < DIV_Q_BITS:
            n = min(DIV_BITS_PER_STAGE, DIV_Q_BITS - done)
            rem, q = regs["rem"], regs["q"]
            for i in range(n):
                bit = rem >= regs["div"]
                nrem = Signal(SIG_W + 2, name=f"d{stage}_r{i}")
                m.d.comb += nrem.eq((rem - Mux(bit, regs["div"], 0)) << 1)
                nq = Signal(DIV_Q_BITS, name=f"d{stage}_q{i}")
                m.d.comb += nq.eq(Cat(bit, q))
                rem, q = nrem, nq
            nxt = {k: Signal.like(v, name=f"d{stage}_{k}") for k, v in regs.items()}
            m.d.sync += [nxt[k].eq(regs[k]) for k in regs if k not in ("rem", "q")]
            m.d.sync += [nxt["rem"].eq(rem), nxt["q"].eq(q)]
            regs = nxt
            done += n
            stage += 1
        # round and pack: norm = Q followed by a sticky bit (any remainder left)
        norm = Signal(DIV_Q_BITS + 1)
        m.d.comb += norm.eq(Cat(regs["rem"] != 0, regs["q"]))
        packed = _round_pack(m, regs["s"], regs["e"], norm, DIV_Q_BITS + 1, "div")
        y = Signal(64)
        with m.If(regs["nan"]):
            m.d.comb += y.eq(QNAN)
        with m.Elif(regs["inf"]):
            m.d.comb += y.eq(Cat(Const(0, FRAC_W), Const(EXP_MAX, EXP_W), regs["s"]))
        with m.Elif(regs["zero"]):
            m.d.comb += y.eq(Cat(Const(0, 63), regs["s"]))
        with m.Else():
            m.d.comb += y.eq(packed)
        m.d.sync += [self.y.eq(y), self.valid_out.eq(regs["v"])]
        return m


class Fp64Sqrt(wiring.Component):
    """sqrt(a), IEEE binary64, round to nearest even: sqrt(-0) is -0, of a negative number
    NaN, of +inf +inf. One result a cycle, ``LATENCY`` cycles after its operand. (A square
    root is never exactly halfway between two doubles: a guard bit and a sticky bit
    round it.)"""

    STAGES = -(-DIV_Q_BITS // DIV_BITS_PER_STAGE)
    LATENCY = STAGES + 2  # the operands registered, a register a stage, the result

    a: In(64)
    valid_in: In(1)
    y: Out(64)
    valid_out: Out(1)

    def elaborate(self, platform):
        m = Module()
        A = _unpack(m, self.a, "a")  # noqa: N806
        ma, ea = _normalized(m, A, "a")
        nan = A["nan"] | (A["sign"] & ~A["zero"])
        unbiased = Signal(signed(14))
        m.d.comb += unbiased.eq(ea - 1023)
        odd = unbiased[0]
        # radicand N = m' 2^56, m' = m (or 2m with the exponent made even): its root Q in
        # [2^54, 2^55); value = Q 2^(E'/2 - 54)
        rad = Signal(2 * DIV_Q_BITS)
        m.d.comb += rad.eq(Cat(Const(0, 56), Mux(odd, ma << 1, ma)))
        half = Signal(signed(14))
        m.d.comb += half.eq((unbiased - odd) >> 1)
        rem_w = DIV_Q_BITS + 3
        regs = {
            "v": Signal(name="r_v"),
            "s": Signal(name="r_s"),
            "nan": Signal(name="r_nan"),
            "inf": Signal(name="r_inf"),
            "zero": Signal(name="r_zero"),
            "e": Signal(signed(14), name="r_e"),
            "rad": Signal(2 * DIV_Q_BITS, name="r_rad"),
            "rem": Signal(rem_w, name="r_rem"),
            "q": Signal(DIV_Q_BITS, name="r_q"),
        }
        m.d.sync += [
            regs["v"].eq(self.valid_in),
            regs["s"].eq(A["sign"]),
            regs["nan"].eq(nan),
            regs["inf"].eq(A["inf"] & ~A["sign"]),
            regs["zero"].eq(A["zero"]),
            regs["e"].eq(half + 1023),
            regs["rad"].eq(rad),
            regs["rem"].eq(0),
            regs["q"].eq(0),
        ]
        # rem = rem << 2 | the radicand's next two bits; trial = q << 2 | 1; take it when
        # rem >= trial
        done = 0
        stage = 0
        while done < DIV_Q_BITS:
            n = min(DIV_BITS_PER_STAGE, DIV_Q_BITS - done)
            rem, q, rad_s = regs["rem"], regs["q"], regs["rad"]
            for i in range(n):
                cur = Signal(rem_w, name=f"r{stage}_c{i}")
                m.d.comb += cur.eq(Cat(rad_s[-2:], rem))
                trial = Signal(rem_w, name=f"r{stage}_t{i}")
                m.d.comb += trial.eq(Cat(Const(1, 2), q))
                bit = cur >= trial
                nrem = Signal(rem_w, name=f"r{stage}_r{i}")
                m.d.comb += nrem.eq(Mux(bit, cur - trial, cur))
                nq = Signal(DIV_Q_BITS, name=f"r{stage}_q{i}")
                m.d.comb += nq.eq(Cat(bit, q))
                nrad = Signal(2 * DIV_Q_BITS, name=f"r{stage}_a{i}")
                m.d.comb += nrad.eq(rad_s << 2)
                rem, q, rad_s = nrem, nq, nrad
            nxt = {k: Signal.like(v, name=f"r{stage}_{k}") for k, v in regs.items()}
            m.d.sync += [nxt[k].eq(regs[k]) for k in regs if k not in ("rem", "q", "rad")]
            m.d.sync += [nxt["rem"].eq(rem), nxt["q"].eq(q), nxt["rad"].eq(rad_s)]
            regs = nxt
            done += n
            stage += 1
        norm = Signal(DIV_Q_BITS + 1)
        m.d.comb += norm.eq(Cat(regs["rem"] != 0, regs["q"]))
        packed = _round_pack(m, 0, regs["e"], norm, DIV_Q_BITS + 1, "sqrt")
        y = Signal(64)
        with m.If(regs["nan"]):
            m.d.comb += y.eq(QNAN)
        with m.Elif(regs["inf"]):
            m.d.comb += y.eq(Cat(Const(0, FRAC_W), Const(EXP_MAX, EXP_W), 0))
        with m.Elif(regs["zero"]):
            m.d.comb += y.eq(Cat(Const(0, 63), regs["s"]))
        with m.Else():
            m.d.comb += y.eq(packed)
        m.d.sync += [self.y.eq(y), self.valid_out.eq(regs["v"])]
        return m


__all__ = ["QNAN", "Fp64Add", "Fp64Div", "Fp64Mul", "Fp64Sqrt"]
