"""BF16-weight RailNet tile: exact BF16 rails, fixed-point activations.

The INT8 tile's structure with the rails left as the model's own BF16 values:

- Stage A is the INT8 tile's integer lane (StageAInt8Bram), widened: activations
  arrive as ``act_w``-bit (default 32) signed integers of one block-fixed-point vector (one
  power-of-two scale per vector, applied by the host), and each rail's G is an
  exact ``acc_w``-bit integer sum. No float adder sits in the per-input loop, and
  integer addition is exact, so the lanes need no ordering contract.
- Stage B walks the rails once per output: s = G0 + G1 + G2 (exact), converted to
  float32 (round to nearest even), times the rail (the float32 multiplier), added
  into a float32 accumulator that starts at +0.0, in rail order. The output is the
  accumulator's float32 bits.

``railnet/runtime/bf16_tile_model.py`` (``fixed_tile_row``) is the golden model.
Why this datapath: research/bf16_datapath_study.py measured on Gemma3 1B (317,952
outputs of 21 real layers) how many outputs land on different BF16 bits than the
exact CPU result: BF16 activations 39% (any BF16-input accelerator, dense ones
included), 24-bit block-fixed activations 0.11%, 32-bit 0.018% -- as close as
float32 activations with a float32 Stage B (0.020%). Hence the 32-bit default.
"""

from amaranth import Cat, Module, Mux, Signal, signed, unsigned
from amaranth.lib import wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.fp32 import Bf16ToFp32, CombFp32Adder, Fp32Multiplier
from hardware.rtl.int8_tile import CODEBOOK_DEPTH, RouteDecoderInt8, StageAInt8Bram

RAILS_DEFAULT = 96
ACT_W = 32
ACC_W = 48  # 32-bit activations summed over up to 2^15 inputs, with margin


class IntToFp32(wiring.Component):
    """Signed integer -> float32 bits, round to nearest even (combinational).

    The magnitude is normalized with a leading-zero count and a left shift; the
    top 24 bits are kept and rounded with the next bit and the OR of the rest.
    """

    def __init__(self, width: int):
        self.width = width
        super().__init__({"i": In(signed(width)), "f": Out(unsigned(32))})

    def elaborate(self, platform):
        m = Module()
        w = self.width
        neg = self.i[w - 1]
        mag = Signal(w)
        m.d.comb += mag.eq(Mux(neg, -self.i, self.i))

        # Leading zeros of mag (w when mag == 0): the last assignment wins, so
        # scanning from bit 0 up leaves the count for the highest set bit.
        lz = Signal(range(w + 1))
        m.d.comb += lz.eq(w)
        for b in range(w):
            with m.If(mag[b]):
                m.d.comb += lz.eq(w - 1 - b)

        norm = Signal(w)  # leading one at bit w-1
        m.d.comb += norm.eq(mag << lz)

        if w > 24:
            kept = norm[w - 24 : w]
            guard = norm[w - 25]
            sticky = norm[0 : w - 25].any() if w > 25 else 0
        else:  # narrow inputs convert exactly
            kept = norm if w == 24 else (norm << (24 - w))[0:24]
            guard = 0
            sticky = 0
        rounded = Signal(25)
        m.d.comb += rounded.eq(kept + (guard & (sticky | kept[0])))
        exp = Signal(9)
        m.d.comb += exp.eq(127 + (w - 1) - lz + rounded[24])

        with m.If(mag == 0):
            m.d.comb += self.f.eq(0)
        with m.Else():
            m.d.comb += self.f.eq(Cat(Mux(rounded[24], 0, rounded[0:23]), exp[0:8], neg))
        return m


class StageBBf16w(wiring.Component):
    """Stage B for BF16 rails: acc = acc + fp32(G0 + G1 + G2) * rail, rail by rail.

    Pipeline (one rail issued per cycle):
      T    issue rail index (G lanes and rail memory read synchronously)
      T+1  s = G0 + G1 + G2 (exact integer), registered
      T+2  s -> float32 (RNE), registered with the rail as float32
      T+3  multiplier stage 1, T+4 product; accumulate on valid_out
    """

    def __init__(self, rails: int = RAILS_DEFAULT, acc_w: int = ACC_W):
        self.rails = rails
        self.acc_w = acc_w
        self.ridx_w = max(1, (rails - 1).bit_length())
        super().__init__(
            {
                "start": In(1),
                "busy": Out(1),
                "done": Out(1),
                "g_addr": Out(self.ridx_w),
                "g0_data": In(signed(acc_w)),
                "g1_data": In(signed(acc_w)),
                "g2_data": In(signed(acc_w)),
                "rail_prog_en": In(1),
                "rail_prog_addr": In(self.ridx_w),
                "rail_prog_data": In(unsigned(16)),
                "active_bank": In(1, init=0),
                "prog_bank": In(1, init=0),
                "y_out": Out(unsigned(32)),
            }
        )

    def elaborate(self, platform):
        m = Module()
        sum_w = self.acc_w + 2

        rail_mem = Memory(shape=unsigned(16), depth=2 * self.rails, init=[0] * (2 * self.rails))
        m.submodules.rail_mem = rail_mem
        r_rd = rail_mem.read_port(domain="sync")
        r_wr = rail_mem.write_port()
        m.d.comb += [
            r_wr.en.eq(self.rail_prog_en),
            r_wr.addr.eq(Cat(self.rail_prog_addr[: self.ridx_w], self.prog_bank)),
            r_wr.data.eq(self.rail_prog_data),
        ]

        m.submodules.to_f = to_f = IntToFp32(sum_w)
        m.submodules.rail_f = rail_f = Bf16ToFp32()
        m.submodules.mult = mult = Fp32Multiplier()
        m.submodules.acc_add = acc_add = CombFp32Adder()

        issue_idx = Signal(range(self.rails))
        issuing = Signal()
        # Stage 1: integer sum
        s1_valid, s1_last = Signal(), Signal()
        s1_sum = Signal(signed(sum_w))
        s1_rail = Signal(16)
        # Stage 2: float32 operands
        s2_valid, s2_last = Signal(), Signal()
        s2_f, s2_rail = Signal(32), Signal(32)
        # Multiplier latency: last flag rides along
        m_last0, m_last1 = Signal(), Signal()
        acc = Signal(32)
        done_sig = Signal()
        pending = Signal()  # an issued rail has not been accumulated yet

        last_issue = Signal()
        m.d.comb += [
            self.g_addr.eq(issue_idx[: self.ridx_w]),
            r_rd.addr.eq(Cat(issue_idx[: self.ridx_w], self.active_bank)),
            last_issue.eq(issue_idx == self.rails - 1),
            self.busy.eq(issuing | pending | done_sig),
            self.done.eq(done_sig),
            self.y_out.eq(acc),
        ]

        m.d.sync += done_sig.eq(0)
        with m.If(self.start & ~self.busy):
            m.d.sync += [issuing.eq(1), issue_idx.eq(0), acc.eq(0), pending.eq(1)]
        with m.Elif(issuing):
            with m.If(last_issue):
                m.d.sync += [issuing.eq(0), issue_idx.eq(0)]
            with m.Else():
                m.d.sync += issue_idx.eq(issue_idx + 1)

        # The synchronous reads return the data for the index issued last cycle.
        issued_valid = Signal()
        issued_last = Signal()
        m.d.sync += [issued_valid.eq(issuing), issued_last.eq(issuing & last_issue)]

        m.d.sync += [
            s1_valid.eq(issued_valid),
            s1_last.eq(issued_last),
            s1_sum.eq(self.g0_data + self.g1_data + self.g2_data),
            s1_rail.eq(r_rd.data),
        ]
        m.d.comb += [to_f.i.eq(s1_sum), rail_f.bf16.eq(s1_rail)]
        m.d.sync += [
            s2_valid.eq(s1_valid),
            s2_last.eq(s1_valid & s1_last),
            s2_f.eq(to_f.f),
            s2_rail.eq(rail_f.fp32),
        ]
        m.d.comb += [mult.a.eq(s2_f), mult.b.eq(s2_rail), mult.valid_in.eq(s2_valid)]
        m.d.sync += [m_last0.eq(s2_valid & s2_last), m_last1.eq(m_last0)]

        m.d.comb += [acc_add.a.eq(acc), acc_add.b.eq(mult.res), acc_add.sub.eq(0)]
        with m.If(mult.valid_out & ~(self.start & ~self.busy)):
            m.d.sync += acc.eq(acc_add.res)
            with m.If(m_last1):
                m.d.sync += [done_sig.eq(1), pending.eq(0)]
        return m


class RailNetBf16wTile(wiring.Component):
    """BF16-weight tile with the INT8 tile's ports, widened: ``x`` is an
    ``act_w``-bit block-fixed activation, rails are BF16 bits, ``y`` is the
    float32 result's bits (before the host applies the vector's scale)."""

    def __init__(self, rails: int = RAILS_DEFAULT, codebook_depth: int = CODEBOOK_DEPTH,
                 act_w: int = ACT_W, acc_w: int = ACC_W):
        self.rails = rails
        self.codebook_depth = codebook_depth
        self.act_w = act_w
        self.acc_w = acc_w
        super().__init__(
            {
                "x": In(signed(act_w)),
                "route_id": In(16),
                "valid_in": In(1),
                "flush": In(1),
                "flushing": Out(1),
                "start_reduction": In(1),
                "busy": Out(1),
                "done": Out(1),
                "y": Out(unsigned(32)),
                "prog_cb_en": In(1),
                "prog_cb_addr": In(16),
                "prog_cb_data": In(27),
                "prog_rail_en": In(1),
                "prog_rail_addr": In(max(1, (rails - 1).bit_length())),
                "prog_rail_data": In(unsigned(16)),
                "active_bank": In(1, init=0),
                "prog_bank": In(1, init=0),
            }
        )

    def elaborate(self, platform):
        m = Module()
        dec = RouteDecoderInt8(rails=self.rails, depth=self.codebook_depth)
        m.submodules.dec = dec
        m.d.comb += [
            dec.route_id.eq(self.route_id),
            dec.valid_in.eq(self.valid_in),
            dec.prog_en.eq(self.prog_cb_en),
            dec.prog_addr.eq(self.prog_cb_addr),
            dec.prog_data.eq(self.prog_cb_data),
            dec.active_bank.eq(self.active_bank),
            dec.prog_bank.eq(self.prog_bank),
        ]

        lanes = [StageAInt8Bram(rails=self.rails, act_w=self.act_w, acc_w=self.acc_w) for _ in range(3)]
        for k, lane in enumerate(lanes):
            setattr(m.submodules, f"lane{k}", lane)

        # x waits one cycle for the route decoder's registered codebook read.
        x_d = Signal(signed(self.act_w))
        m.d.sync += x_d.eq(self.x)
        terms = [(dec.t0_rail, dec.t0_sign, dec.t0_valid), (dec.t1_rail, dec.t1_sign, dec.t1_valid),
                 (dec.t2_rail, dec.t2_sign, dec.t2_valid)]
        for lane, (rail, sign, valid) in zip(lanes, terms):
            m.d.comb += [lane.x.eq(x_d), lane.rail.eq(rail), lane.sign.eq(sign), lane.valid.eq(valid),
                         lane.flush.eq(self.flush)]
        m.d.comb += self.flushing.eq(lanes[0].flushing | lanes[1].flushing | lanes[2].flushing)

        stg_b = StageBBf16w(rails=self.rails, acc_w=self.acc_w)
        m.submodules.stg_b = stg_b
        m.d.comb += [
            stg_b.start.eq(self.start_reduction),
            stg_b.g0_data.eq(lanes[0].g_data),
            stg_b.g1_data.eq(lanes[1].g_data),
            stg_b.g2_data.eq(lanes[2].g_data),
            stg_b.rail_prog_en.eq(self.prog_rail_en),
            stg_b.rail_prog_addr.eq(self.prog_rail_addr),
            stg_b.rail_prog_data.eq(self.prog_rail_data),
            stg_b.active_bank.eq(self.active_bank),
            stg_b.prog_bank.eq(self.prog_bank),
            self.busy.eq(stg_b.busy),
            self.done.eq(stg_b.done),
            self.y.eq(stg_b.y_out),
        ]
        for lane in lanes:
            m.d.comb += lane.g_addr.eq(stg_b.g_addr)
        return m


__all__ = ["ACC_W", "ACT_W", "IntToFp32", "RailNetBf16wTile", "StageBBf16w"]
