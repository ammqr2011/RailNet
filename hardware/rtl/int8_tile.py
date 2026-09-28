"""INT8 RailNet Accelerator Tile Architecture.

Implements high-frequency, low-area integer inference in Amaranth 0.5:
- RouteDecoderInt8: Decodes 16-bit route IDs into parallel (rail, sign, valid) terms.
- StageAInt8Bram: 32-deep 32-bit integer BRAM accumulator with zero-bubble
  single-cycle forwarding and zero DSP multipliers (simple integer add/sub).
- StageBInt8: Integer reduction engine (G[r] * R[r] with 8-bit signed rails).
- RailNetInt8Tile: Top-level integrated INT8 hardware karo with control FSM.
"""

from amaranth import Cat, Module, Mux, Signal, signed, unsigned
from amaranth.lib import wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

RAILS_DEFAULT = 32
CODEBOOK_DEPTH = 2048
ACT_W = 16
ACC_W = 32
RAIL_W = 8


class RouteDecoderInt8(wiring.Component):
    """Decodes a 16-bit route ID into up to 3 parallel terms for INT8 Stage-A lanes.

    One cycle of latency: the codebook is read through a registered port, so it
    maps to block RAM (EBR) instead of being built from LUTs -- a 256-entry
    codebook read combinationally cost ~3,600 LUT4 per tile on ECP5. The terms
    for the route id presented in cycle t appear in cycle t+1, gated by
    valid_in from cycle t.

    Codebook entry format (27 bits, three 9-bit term fields; this is what
    elaborate() decodes and what RailNetPCIeDriver.program_layer writes):
      [0:7]   term 0 rail (only the low ceil(log2(rails)) bits are used)
      [7]     term 0 sign (0: +, 1: -)
      [8]     term 0 active (1: active)
      [9:16]  term 1 rail
      [16]    term 1 sign
      [17]    term 1 active
      [18:25] term 2 rail
      [25]    term 2 sign
      [26]    term 2 active
    """

    def __init__(self, rails: int = RAILS_DEFAULT, depth: int = CODEBOOK_DEPTH):
        self.rails = rails
        self.depth = depth
        self.ridx_w = max(1, (rails - 1).bit_length())

        super().__init__(
            {
                "route_id": In(16),
                "valid_in": In(1),
                "prog_en": In(1),
                "prog_addr": In(16),
                "prog_data": In(27),
                "active_bank": In(1),
                "prog_bank": In(1),
                "t0_rail": Out(self.ridx_w),
                "t0_sign": Out(1),
                "t0_valid": Out(1),
                "t1_rail": Out(self.ridx_w),
                "t1_sign": Out(1),
                "t1_valid": Out(1),
                "t2_rail": Out(self.ridx_w),
                "t2_sign": Out(1),
                "t2_valid": Out(1),
            }
        )

    def elaborate(self, platform):
        m = Module()
        cb_addr_w = max(1, (self.depth - 1).bit_length())
        # Bank bit above the address bits: a power-of-two depth per bank, so bank 1 of a
        # non-power-of-two codebook does not run past the end of the memory.
        cb = Memory(shape=unsigned(27), depth=2 << cb_addr_w, init=[0] * (2 << cb_addr_w))
        m.submodules.cb = cb

        rd = cb.read_port(domain="sync")
        wr = cb.write_port()

        m.d.comb += [
            wr.en.eq(self.prog_en),
            wr.addr.eq(Cat(self.prog_addr[:cb_addr_w], self.prog_bank)),
            wr.data.eq(self.prog_data),
            rd.addr.eq(Cat(self.route_id[:cb_addr_w], self.active_bank)),
        ]

        entry = rd.data
        v_in = Signal()  # valid_in delayed to line up with the registered read
        m.d.sync += v_in.eq(self.valid_in)

        m.d.comb += [
            self.t0_rail.eq(entry[0 : self.ridx_w]),
            self.t0_sign.eq(entry[7]),
            self.t0_valid.eq(entry[8] & v_in),
            self.t1_rail.eq(entry[9 : 9 + self.ridx_w]),
            self.t1_sign.eq(entry[16]),
            self.t1_valid.eq(entry[17] & v_in),
            self.t2_rail.eq(entry[18 : 18 + self.ridx_w]),
            self.t2_sign.eq(entry[25]),
            self.t2_valid.eq(entry[26] & v_in),
        ]
        return m


class StageAInt8Bram(wiring.Component):
    """Zero-DSP Integer Stage-A accumulator with pipelined 1R1W BRAM.

    Performs indexed read-modify-write:
        G[rail] += (sign ? -x : x)
    Uses single-cycle bypass forwarding so back-to-back writes to the same rail
    execute with zero pipeline bubbles.
    """

    def __init__(
        self,
        rails: int = RAILS_DEFAULT,
        act_w: int = ACT_W,
        acc_w: int = ACC_W,
        shared_read_port: bool = False,
        banks: int = 1,
    ):
        if banks not in (1, 2):
            raise ValueError("banks must be 1 or 2")
        if banks == 2 and not shared_read_port:
            raise ValueError("two accumulator banks share each bank's read port")
        self.rails = rails
        self.ridx_w = max(1, (rails - 1).bit_length())
        # Widths are parameters so the BF16-weight tile (bf16w_tile.py) can reuse
        # this lane with wider fixed-point activations and accumulators.
        self.act_w = act_w
        self.acc_w = acc_w
        # shared_read_port: Stage B's readout uses the accumulate path's read port
        # whenever no term is in flight, instead of a second port. A memory with two
        # read ports is built as two copies, so this halves the block RAM of wide
        # accumulators. Safe because Stage B reads only after Stage A has drained.
        self.shared_read_port = shared_read_port
        # banks=2: two accumulator memories, so Stage B can read (and clear) one while
        # the next pass's Stage A accumulates into the other. a_bank picks Stage A's
        # bank (terms and flush), b_bank Stage B's (g_addr, g_data, clear); equal, they
        # share one memory exactly as banks=1 does. Each is a 1R1W memory: Stage A's
        # read-modify-write and Stage B's read-and-clear each need a read and a write
        # port every cycle, more than one dual-port block RAM has.
        self.banks = banks

        super().__init__(
            ({"a_bank": In(1), "b_bank": In(1)} if banks == 2 else {})
            | {
                "x": In(signed(act_w)),
                "rail": In(self.ridx_w),
                "sign": In(1),
                "valid": In(1),
                "flush": In(1),
                "flushing": Out(1),
                "g_addr": In(self.ridx_w),
                "g_data": Out(signed(acc_w)),
                # Read-and-clear: while Stage B reads G[g_addr], write 0 there (the read
                # port is not transparent, so the read still returns the old value).
                # A pass that clears leaves every G at 0, so the next needs no flush.
                "clear": In(1),
            }
        )

    def elaborate(self, platform):
        if self.banks == 2:
            return self._elaborate_banked()
        m = Module()
        ACT_W, ACC_W = self.act_w, self.acc_w  # noqa: N806 -- shadow the module defaults

        mem = Memory(shape=signed(ACC_W), depth=self.rails, init=[0] * self.rails)
        m.submodules.mem = mem

        rd_sync = mem.read_port(domain="sync")
        wr = mem.write_port()
        if not self.shared_read_port:
            rd_b_sync = mem.read_port(domain="sync")
            m.d.comb += [
                rd_b_sync.addr.eq(self.g_addr),
                self.g_data.eq(rd_b_sync.data),
            ]
        else:
            m.d.comb += self.g_data.eq(rd_sync.data)

        # Multi-cycle flush logic
        fcnt = Signal(range(self.rails + 1))
        flushing_sig = Signal()
        m.d.comb += self.flushing.eq(flushing_sig)

        with m.If(self.flush):
            m.d.sync += [flushing_sig.eq(1), fcnt.eq(0)]
        with m.Elif(flushing_sig):
            m.d.sync += fcnt.eq(fcnt + 1)
            with m.If(fcnt == self.rails - 1):
                m.d.sync += flushing_sig.eq(0)

        # Pipeline stage 1: issue read
        r1_rail = Signal(self.ridx_w)
        r1_sign = Signal()
        r1_x = Signal(signed(ACT_W))
        r1_valid = Signal()
        r1_valid_any = Signal()  # a term in stage 1, flush or not
        m.d.sync += r1_valid_any.eq(self.valid)

        if self.shared_read_port:
            # A term being issued or in the RMW stage owns the port; otherwise Stage B does.
            m.d.comb += rd_sync.addr.eq(Mux(self.valid | r1_valid_any, self.rail, self.g_addr))
        else:
            m.d.comb += rd_sync.addr.eq(self.rail)
        m.d.sync += [
            r1_rail.eq(self.rail),
            r1_sign.eq(self.sign),
            r1_x.eq(self.x),
            r1_valid.eq(self.valid & ~flushing_sig & ~self.flush),
        ]

        # Pipeline stage 2: bypass / forward and write back
        r2_written_rail = Signal(self.ridx_w)
        r2_written_data = Signal(signed(ACC_W))
        r2_written_valid = Signal()

        bram_val = rd_sync.data
        forward_hit = r2_written_valid & (r2_written_rail == r1_rail)
        effective_old = Signal(signed(ACC_W))
        m.d.comb += effective_old.eq(Mux(forward_hit, r2_written_data, bram_val))

        delta = Signal(signed(ACC_W))
        m.d.comb += delta.eq(Mux(r1_sign, -r1_x, r1_x))
        new_val = Signal(signed(ACC_W))
        m.d.comb += new_val.eq(effective_old + delta)

        with m.If(flushing_sig):
            m.d.comb += [
                wr.en.eq(1),
                wr.addr.eq(fcnt),
                wr.data.eq(0),
            ]
            m.d.sync += r2_written_valid.eq(0)
        with m.Elif(r1_valid):
            m.d.comb += [
                wr.en.eq(1),
                wr.addr.eq(r1_rail),
                wr.data.eq(new_val),
            ]
            m.d.sync += [
                r2_written_rail.eq(r1_rail),
                r2_written_data.eq(new_val),
                r2_written_valid.eq(1),
            ]
        with m.Elif(self.clear):
            # Stage B's readout: no term is in flight, so the write port is free
            m.d.comb += [
                wr.en.eq(1),
                wr.addr.eq(self.g_addr),
                wr.data.eq(0),
            ]
            m.d.sync += r2_written_valid.eq(0)
        with m.Else():
            m.d.comb += wr.en.eq(0)
            m.d.sync += r2_written_valid.eq(0)

        return m

    def _elaborate_banked(self):
        """Two accumulator banks (see __init__). Stage A's pipeline, forwarding and flush
        are the single-bank lane's, on bank a_bank; Stage B reads and clears b_bank.
        a_bank changes only between passes, when no term is in flight."""
        m = Module()
        ACT_W, ACC_W = self.act_w, self.acc_w  # noqa: N806 -- shadow the module defaults
        mems = [
            Memory(shape=signed(ACC_W), depth=self.rails, init=[0] * self.rails) for _ in range(2)
        ]
        rds, wrs = [], []
        for k, mem in enumerate(mems):
            setattr(m.submodules, f"mem{k}", mem)
            rds.append(mem.read_port(domain="sync"))
            wrs.append(mem.write_port())

        fcnt = Signal(range(self.rails + 1))
        flushing_sig = Signal()
        m.d.comb += self.flushing.eq(flushing_sig)
        with m.If(self.flush):
            m.d.sync += [flushing_sig.eq(1), fcnt.eq(0)]
        with m.Elif(flushing_sig):
            m.d.sync += fcnt.eq(fcnt + 1)
            with m.If(fcnt == self.rails - 1):
                m.d.sync += flushing_sig.eq(0)

        r1_rail = Signal(self.ridx_w)
        r1_sign = Signal()
        r1_x = Signal(signed(ACT_W))
        r1_valid = Signal()
        r1_valid_any = Signal()
        m.d.sync += [
            r1_valid_any.eq(self.valid),
            r1_rail.eq(self.rail),
            r1_sign.eq(self.sign),
            r1_x.eq(self.x),
            r1_valid.eq(self.valid & ~flushing_sig & ~self.flush),
        ]

        r2_written_rail = Signal(self.ridx_w)
        r2_written_data = Signal(signed(ACC_W))
        r2_written_valid = Signal()
        bram_val = Mux(self.a_bank, rds[1].data, rds[0].data)
        forward_hit = r2_written_valid & (r2_written_rail == r1_rail)
        effective_old = Signal(signed(ACC_W))
        m.d.comb += effective_old.eq(Mux(forward_hit, r2_written_data, bram_val))
        delta = Signal(signed(ACC_W))
        m.d.comb += delta.eq(Mux(r1_sign, -r1_x, r1_x))
        new_val = Signal(signed(ACC_W))
        m.d.comb += new_val.eq(effective_old + delta)
        m.d.comb += self.g_data.eq(Mux(self.b_bank, rds[1].data, rds[0].data))

        with m.If(r1_valid & ~flushing_sig):
            m.d.sync += [
                r2_written_rail.eq(r1_rail),
                r2_written_data.eq(new_val),
                r2_written_valid.eq(1),
            ]
        with m.Else():
            m.d.sync += r2_written_valid.eq(0)

        for k in range(2):
            a_owns = self.a_bank == k
            b_owns = self.b_bank == k
            # Stage A's term owns a shared bank's read port while it is issued or in the
            # read-modify-write stage; Stage B reads it otherwise (as banks=1).
            m.d.comb += rds[k].addr.eq(
                Mux(a_owns & (~b_owns | self.valid | r1_valid_any), self.rail, self.g_addr)
            )
            with m.If(a_owns & flushing_sig):
                m.d.comb += [wrs[k].en.eq(1), wrs[k].addr.eq(fcnt), wrs[k].data.eq(0)]
            with m.Elif(a_owns & r1_valid):
                m.d.comb += [wrs[k].en.eq(1), wrs[k].addr.eq(r1_rail), wrs[k].data.eq(new_val)]
            with m.Elif(b_owns & self.clear):
                m.d.comb += [wrs[k].en.eq(1), wrs[k].addr.eq(self.g_addr), wrs[k].data.eq(0)]
        return m


class StageBInt8(wiring.Component):
    """Stage-B Integer Reduction Engine with Pipelined Synchronous SRAM.

    Reads 3 Stage-A accumulator lanes and local rail memory via synchronous read
    ports, computing:
        Y[j] = sum_{r=0}^{rails-1} (G0[r] + G1[r] + G2[r]) * R[r]
    using a 2-stage pipelined reduction tree:
      Stage 1 (cycle T+1): Memory read output registered -> G-sum + product_reg.
      Stage 2 (cycle T+2): Multiply product accumulated into 48-bit accumulator.
    Achieves high-frequency timing closure (>200 MHz in SkyWater 130nm) with 0 asynchronous ports.
    """

    def __init__(self, rails: int = RAILS_DEFAULT):
        self.rails = rails
        self.ridx_w = max(1, (rails - 1).bit_length())

        super().__init__(
            {
                "start": In(1),
                "busy": Out(1),
                "done": Out(1),
                "g_addr": Out(self.ridx_w),
                "g0_data": In(signed(ACC_W)),
                "g1_data": In(signed(ACC_W)),
                "g2_data": In(signed(ACC_W)),
                "rail_prog_en": In(1),
                "rail_prog_addr": In(self.ridx_w),
                "rail_prog_data": In(signed(RAIL_W)),
                "active_bank": In(1, init=0),
                "prog_bank": In(1, init=0),
                "y_out": Out(signed(ACC_W)),
            }
        )

    def elaborate(self, platform):
        m = Module()

        # Synchronous rail memory (OpenRAM / BRAM compatible)
        rail_mem = Memory(
            shape=signed(RAIL_W),
            depth=2 * self.rails,
            init=[0] * (2 * self.rails),
        )
        m.submodules.rail_mem = rail_mem

        r_rd = rail_mem.read_port(domain="sync")
        r_wr = rail_mem.write_port()

        m.d.comb += [
            r_wr.en.eq(self.rail_prog_en),
            r_wr.addr.eq(Cat(self.rail_prog_addr[: self.ridx_w], self.prog_bank)),
            r_wr.data.eq(self.rail_prog_data),
        ]

        # Scan FSM with 2-stage pipelining
        issue_idx = Signal(range(self.rails), reset=0)
        issuing = Signal(reset=0)
        p1_valid = Signal(reset=0)
        p1_last = Signal(reset=0)
        p2_valid = Signal(reset=0)
        p2_last = Signal(reset=0)

        # Pipeline register for Stage 1 product
        product_reg = Signal(signed(ACC_W + RAIL_W + 2), reset=0)
        accum = Signal(signed(48), reset=0)
        done_sig = Signal(reset=0)

        # Symmetric 32-bit Saturation Clamp to protect against sign-inversion overflow
        saturated_y = Signal(signed(ACC_W))
        with m.If(accum > 0x7FFFFFFF):
            m.d.comb += saturated_y.eq(0x7FFFFFFF)
        with m.Elif(accum < -0x80000000):
            m.d.comb += saturated_y.eq(-0x80000000)
        with m.Else():
            m.d.comb += saturated_y.eq(accum[0:ACC_W])

        m.d.comb += [
            self.g_addr.eq(issue_idx[: self.ridx_w]),
            r_rd.addr.eq(Cat(issue_idx[: self.ridx_w], self.active_bank)),
            self.busy.eq(issuing | p1_valid | p2_valid | done_sig),
            self.done.eq(done_sig),
            self.y_out.eq(saturated_y),
        ]

        m.d.sync += done_sig.eq(0)

        # Stage 1 arithmetic: 3-operand G sum + integer multiply
        g_sum = Signal(signed(ACC_W + 2))
        m.d.comb += g_sum.eq(self.g0_data + self.g1_data + self.g2_data)

        product_comb = Signal(signed(ACC_W + RAIL_W + 2))
        m.d.comb += product_comb.eq(g_sum * r_rd.data)

        # Control & Pipeline Sequencing
        with m.If(self.start & ~self.busy):
            m.d.sync += [
                accum.eq(0),
                p2_valid.eq(0),
                p2_last.eq(0),
                p1_valid.eq(1),
            ]
            if self.rails == 1:
                m.d.sync += [
                    issuing.eq(0),
                    issue_idx.eq(0),
                    p1_last.eq(1),
                ]
            else:
                m.d.sync += [
                    issuing.eq(1),
                    issue_idx.eq(1),
                    p1_last.eq(0),
                ]
        with m.Elif(issuing):
            with m.If(issue_idx + 1 == self.rails):
                m.d.sync += [
                    issuing.eq(0),
                    issue_idx.eq(0),
                    p1_valid.eq(1),
                    p1_last.eq(1),
                ]
            with m.Else():
                m.d.sync += [
                    issue_idx.eq(issue_idx + 1),
                    p1_valid.eq(1),
                    p1_last.eq(0),
                ]
        with m.Else():
            m.d.sync += [
                p1_valid.eq(0),
                p1_last.eq(0),
            ]

        # Pipeline Stage 1 -> Stage 2 register
        with m.If(p1_valid):
            m.d.sync += [
                product_reg.eq(product_comb),
                p2_valid.eq(1),
                p2_last.eq(p1_last),
            ]
        with m.Else():
            m.d.sync += [
                p2_valid.eq(0),
                p2_last.eq(0),
            ]

        # Pipeline Stage 2: Accumulator
        with m.If(p2_valid):
            m.d.sync += accum.eq(accum + product_reg)
            with m.If(p2_last):
                m.d.sync += done_sig.eq(1)

        return m


class RailNetInt8Tile(wiring.Component):
    """Top-Level INT8 RailNet Tile.

    Contains:
    - RouteDecoderInt8
    - 3 parallel StageAInt8Bram lanes
    - StageBInt8 Reduction Engine
    """

    def __init__(self, rails: int = RAILS_DEFAULT, codebook_depth: int = CODEBOOK_DEPTH):
        self.rails = rails
        self.codebook_depth = codebook_depth

        super().__init__(
            {
                # Streaming token activation & route ID inputs
                "x": In(signed(ACT_W)),
                "route_id": In(16),
                "valid_in": In(1),
                "flush": In(1),
                "flushing": Out(1),
                "start_reduction": In(1),
                "busy": Out(1),
                "done": Out(1),
                "y": Out(signed(ACC_W)),
                # Programming ports
                "prog_cb_en": In(1),
                "prog_cb_addr": In(16),
                "prog_cb_data": In(27),
                "prog_rail_en": In(1),
                "prog_rail_addr": In(max(1, (rails - 1).bit_length())),
                "prog_rail_data": In(signed(RAIL_W)),
                "active_bank": In(1, init=0),
                "prog_bank": In(1, init=0),
            }
        )

    def elaborate(self, platform):
        m = Module()

        # Instantiate decoder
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

        # Instantiate 3 Stage-A lanes
        lane0 = StageAInt8Bram(rails=self.rails)
        lane1 = StageAInt8Bram(rails=self.rails)
        lane2 = StageAInt8Bram(rails=self.rails)
        m.submodules.lane0 = lane0
        m.submodules.lane1 = lane1
        m.submodules.lane2 = lane2

        # x waits one cycle for the route decoder's registered codebook read.
        x_d = Signal(signed(ACT_W))
        m.d.sync += x_d.eq(self.x)

        m.d.comb += [
            lane0.x.eq(x_d),
            lane0.rail.eq(dec.t0_rail),
            lane0.sign.eq(dec.t0_sign),
            lane0.valid.eq(dec.t0_valid),
            lane0.flush.eq(self.flush),
            lane1.x.eq(x_d),
            lane1.rail.eq(dec.t1_rail),
            lane1.sign.eq(dec.t1_sign),
            lane1.valid.eq(dec.t1_valid),
            lane1.flush.eq(self.flush),
            lane2.x.eq(x_d),
            lane2.rail.eq(dec.t2_rail),
            lane2.sign.eq(dec.t2_sign),
            lane2.valid.eq(dec.t2_valid),
            lane2.flush.eq(self.flush),
            self.flushing.eq(lane0.flushing | lane1.flushing | lane2.flushing),
        ]

        # Instantiate Stage-B
        stg_b = StageBInt8(rails=self.rails)
        m.submodules.stg_b = stg_b

        m.d.comb += [
            stg_b.start.eq(self.start_reduction),
            lane0.g_addr.eq(stg_b.g_addr),
            lane1.g_addr.eq(stg_b.g_addr),
            lane2.g_addr.eq(stg_b.g_addr),
            stg_b.g0_data.eq(lane0.g_data),
            stg_b.g1_data.eq(lane1.g_data),
            stg_b.g2_data.eq(lane2.g_data),
            stg_b.rail_prog_en.eq(self.prog_rail_en),
            stg_b.rail_prog_addr.eq(self.prog_rail_addr),
            stg_b.rail_prog_data.eq(self.prog_rail_data),
            stg_b.active_bank.eq(self.active_bank),
            stg_b.prog_bank.eq(self.prog_bank),
            self.busy.eq(stg_b.busy),
            self.done.eq(stg_b.done),
            self.y.eq(stg_b.y_out),
        ]

        return m
