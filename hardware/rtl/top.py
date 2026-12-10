"""Top-Level Integrated Accelerator Architecture (RailNetTop).

Combines:
- AxiLiteCsr: Memory-mapped Control & Status Registers (CSR)
- AxiStream: Input activation DMA streaming (s_axis) and output result streaming (m_axis)
- PipelinedBroadcaster: Fan-out distribution across tiles
- RailNetGrid: Parametric 2D Multi-Tile INT8 Compute Array
- ResultGatherConcentrator: Output gathering onto AXI4-Stream master
- Hardware Performance Cycle Counter
"""

from amaranth import Cat, Module, Mux, Signal, signed, unsigned
from amaranth.lib import wiring
from amaranth.lib.wiring import In, Out

from hardware.rtl.axi import AxiLiteCsr
from hardware.rtl.bf16w_tile import ACT_W as BF16W_ACT_W
from hardware.rtl.bf16w_tile import CARD_ACC_W
from hardware.rtl.bf16w_tile import term_width
from hardware.rtl.grid import RailNetGrid
from railnet.runtime.card_caps import encode_caps
from hardware.rtl.int8_tile import ACC_W, ACT_W, RAILS_DEFAULT
from hardware.rtl.noc import PipelinedBroadcaster, ResultGatherConcentrator

# Width of each route-id field of a weight-stream beat. The activation field in
# front of them is the datapath's activation width (16 for INT8, 32 for BF16-weight).
STREAM_FIELD_W = 16


class RailNetTop(wiring.Component):
    """Top-Level RailNet Hardware Accelerator.

    Standard SoC / FPGA / ASIC Top-level wrapping an N-tile compute grid with
    standard AXI4-Lite (CSR) and AXI4-Stream (DMA) ports.
    """

    def __init__(
        self,
        num_tiles: int = 4,
        rails: int = RAILS_DEFAULT,
        codebook_depth: int = 64,
        route_depth: int = 512,
        sram_macro: bool = False,
        weight_stream: bool = False,
        datapath: str = "int8",
        lanes: int = 3,
        codebook_banks: int = 2,
        route_w: int = STREAM_FIELD_W,
        fp16_rails: bool = False,
        overlap: bool = False,
        codebook_share: int = 1,
        rail_share: bool = False,
        term_reg: bool = False,
        batch: int = 1,
        rmw_reg: bool = False,
        acc_lanes: int | None = None,
        defer_depth: int = 32,
        prog_entries: int = 1,
        result_words: int = 1,
        stage_b_rate: int = 1,
        k_split: int = 1,
        result_lanes: int = 1,
        acc_w: int | None = None,
        cb_side: int = 0,
        acc_split: int = 0,
    ):
        # acc_split = L > 0: split Stage A accumulators (RailNetGrid), a cycle more of drain
        # without rmw_reg (the high parts are written a stage after the low ones)
        self.acc_split = int(acc_split)
        # cb_side = S > 0: two-term codebook words, third terms in an S-entry side table
        # (RailNetGrid); reported, so the driver orders each codebook for it
        self.cb_side = int(cb_side)
        # acc_w: the BF16-weight tiles' Stage A accumulator width (CARD_ACC_W by default),
        # reported in the capability registers so the driver can refuse a layer needing more
        self.acc_w = int(acc_w or CARD_ACC_W) if datapath == "bf16w" else None
        # stage_b_rate = R > 1: Stage B walks R rails a cycle (RailNetGrid); the lanes'
        # flush, R memories at once, then takes rails / R cycles
        self.stage_b_rate = stage_b_rate
        # result_words = R > 1: the results leave R tiles' a beat (m_axis_tkeep marks the
        # active ones) -- a pass of N tiles empties in N / R cycles (ResultGatherConcentrator),
        # batched: token by token
        self.result_words = result_words
        # result_lanes = P > 1 (batched): with ``result_parallel`` high when a pass's gather
        # starts, a beat carries P tokens' R results at once (m_axis_tpar; lane u token
        # u B / P + t in round t, m_axis_tuser = t) -- a stream a layer unit
        # (ResultGatherConcentrator lanes)
        self.result_lanes = result_lanes
        if batch > 1 and (datapath != "bf16w" or not weight_stream):
            raise ValueError("batched passes need BF16-weight tiles and the weight stream")
        # batch = B > 1: a beat carries B activations (token b at bits [b * act_w, ...)) and
        # one route id per tile; a pass computes B tokens' results from one weight stream and
        # sends them token by token (RailNetGrid, ResultGatherConcentrator)
        self.batch = batch
        # codebook_share=2: each pair of tiles reads one codebook (RailNetGrid)
        self.codebook_share = codebook_share
        # rail_share: one rail memory for every tile (RailNetGrid)
        self.rail_share = rail_share
        # term_reg: each tile registers its decoded route terms (RailNetGrid); the drain
        # before Stage B waits a cycle more
        self.term_reg = term_reg
        # rmw_reg: the lanes write their accumulators a cycle after computing them (RailNetGrid)
        self.rmw_reg = rmw_reg
        self.drain_cycles = 3 + int(term_reg) + int(rmw_reg) + int(bool(acc_split) and not rmw_reg)
        if overlap and datapath != "bf16w":
            raise ValueError("overlapped passes are a BF16-weight (exact) grid option")
        # overlap: a pass's Stage B (the walk over the rails) and result readout run while
        # the next pass streams its inputs into the other accumulator bank, so a pass costs
        # the card its inputs, not inputs + rails. Only the on-card sequencer (seq_start)
        # starts a pass early; a host start still waits for the previous pass to finish.
        self.overlap = overlap
        self.num_tiles = num_tiles
        # fp16_rails (exact-weight grids): the tiles also take FP16 rails, selected per
        # layer by bit 8 of REG_RAIL_EXP_BASE; off, the BF16-only RTL is unchanged.
        self.fp16_rails = fp16_rails
        self.rails = rails
        self.codebook_depth = codebook_depth
        self.route_depth = route_depth
        self.sram_macro = sram_macro
        # weight_stream: each s_axis beat carries the activation in bits [0:16]
        # and, for every tile i, the route id of that tile's output row for this
        # input in bits [16 + 16*i : 32 + 16*i]. The tiles then need no route
        # table (RailNetGrid route_source="stream"), and the host or an on-card
        # DMA engine streams the weights instead of programming them over CSR.
        self.weight_stream = weight_stream
        # datapath="bf16w": BF16-weight tiles (exact BF16 rails, 32-bit block-fixed
        # activations, float32 results before the host's power-of-two scales).
        # Codebook words are wider than 32 bits for 4 lanes or > 128 rails; the
        # in-band path takes the bits above 32 from REG_PROG_DATA_HI.
        self.datapath = datapath
        self.lanes = lanes
        # acc_lanes=2: two-lane tiles with a deferred third route term (RailNetGrid)
        self.acc_lanes = lanes if acc_lanes is None else acc_lanes
        self.defer_depth = defer_depth
        # prog_entries = w: the programming pins write w codebook entries or rails a cycle
        # (RailNetGrid); an in-band (AXI-Lite) write is still one entry, its slot masked
        self.prog_entries = prog_entries
        self.codebook_banks = codebook_banks
        self.act_w = ACT_W if datapath == "int8" else BF16W_ACT_W
        self.cb_w = 27 if datapath == "int8" else term_width(rails) * lanes
        # route_w: bits per route id on a weight-stream beat. 16 by default; the codebook
        # address needs only ceil(log2(codebook_depth)) bits (8 for INT8's 256 entries), and
        # every bit here is card-memory traffic per weight.
        cb_bits = max(1, (codebook_depth - 1).bit_length())
        if weight_stream and not cb_bits <= route_w <= 16:
            raise ValueError(
                f"route_w must hold a {codebook_depth}-entry codebook address (>= {cb_bits}) and be <= 16"
            )
        self.route_w = route_w
        # k_split = S > 1 (BF16-weight grid): a beat carries S activation words, part p's
        # at bits [p * part_w, ...), for the tiles of part p (RailNetGrid k_split)
        if k_split > 1 and datapath != "bf16w":
            raise ValueError("K-split needs the BF16-weight datapath")
        self.k_split = k_split
        self.part_w = self.act_w * batch  # a part's activations a beat: B tokens'
        self.x_w = self.part_w * k_split  # activation bits per beat
        self.stream_w = self.x_w + route_w * num_tiles if weight_stream else max(32, self.act_w)
        self.tidx_w = max(1, (num_tiles - 1).bit_length())
        rail_shape = signed(8) if datapath == "int8" else unsigned(16)

        super().__init__(
            {
                # -----------------------------------------------------
                # AXI4-Lite Slave Interface (CSR)
                # -----------------------------------------------------
                "s_axi_awaddr": In(12),
                "s_axi_awvalid": In(1),
                "s_axi_awready": Out(1),
                "s_axi_wdata": In(32),
                "s_axi_wstrb": In(4),
                "s_axi_wvalid": In(1),
                "s_axi_wready": Out(1),
                "s_axi_bresp": Out(2),
                "s_axi_bvalid": Out(1),
                "s_axi_bready": In(1),
                "s_axi_araddr": In(12),
                "s_axi_arvalid": In(1),
                "s_axi_arready": Out(1),
                "s_axi_rdata": Out(32),
                "s_axi_rresp": Out(2),
                "s_axi_rvalid": Out(1),
                "s_axi_rready": In(1),
                "irq": Out(1),
                # -----------------------------------------------------
                # AXI4-Stream Slave Interface (Input Activations)
                # -----------------------------------------------------
                "s_axis_tdata": In(self.stream_w),
                "s_axis_tvalid": In(1),
                "s_axis_tready": Out(1),
                "s_axis_tlast": In(1),
                # -----------------------------------------------------
                # AXI4-Stream Master Interface (Output Results)
                # -----------------------------------------------------
                "m_axis_tdata": Out(
                    signed(ACC_W) if result_words == 1 else ACC_W * result_words * result_lanes
                ),
                "m_axis_tvalid": Out(1),
                "m_axis_tready": In(1),
                "m_axis_tlast": Out(1),
                **({"m_axis_tkeep": Out(result_words)} if result_words > 1 else {}),
                **({"m_axis_tuser": Out(range(batch))} if batch > 1 else {}),
                **({"result_parallel": In(1), "m_axis_tpar": Out(1)} if result_lanes > 1 else {}),
                # -----------------------------------------------------
                # Direct Weight/Route Programming Interface
                # -----------------------------------------------------
                "prog_tile_idx": In(self.tidx_w),
                "prog_route_en": In(1),
                "prog_route_addr": In(max(1, (route_depth - 1).bit_length())),
                "prog_route_data": In(16),
                "prog_cb_en": In(1),
                "prog_cb_addr": In(16),
                "prog_cb_data": In(self.cb_w * prog_entries),
                "prog_cb_mask": In(prog_entries, init=(1 << prog_entries) - 1),
                "prog_rail_en": In(1),
                "prog_rail_addr": In(max(1, (rails - 1).bit_length())),
                "prog_rail_data": In(
                    rail_shape if prog_entries == 1 else unsigned(16 * prog_entries)
                ),
                "prog_rail_mask": In(prog_entries, init=(1 << prog_entries) - 1),
                # Direct-pin writes go to every tile (used by an on-card
                # programming engine; in-band writes use REG_PROG_ADDR bit 11).
                "prog_broadcast": In(1),
                # On-card sequencer control (ResidentWeightTop): start a pass
                # and set its tile mask without going through AXI-Lite.
                "seq_start": In(1),
                "seq_mask_en": In(1),
                "seq_tile_mask": In(num_tiles),
                "pass_done": Out(1),  # the pass has streamed all its results
                # a seq_start is taken now: the previous pass is done, or (overlap) has
                # handed its accumulators to Stage B
                "in_ready": Out(1),
                # BF16-weight grids: the rail exponent base from an on-card engine
                # (ResidentWeightTop) instead of REG_RAIL_EXP_BASE.
                "ext_rail_exp_base_en": In(1),
                "ext_rail_exp_base": In(8),
                # held high by an on-card engine (ResidentWeightTop) while it aborts a
                # layer: the core stays in its soft reset until the engine is done
                "ext_abort": In(1),
                # no tile is busy (Stage B walking, converting or holding a result) and no
                # result is being gathered
                "grid_idle": Out(1),
            }
        )
        # What the capability registers report (railnet/runtime/card_caps.py); a top that
        # wraps this one (ResidentWeightTop) replaces it with its own, fuller description.
        self.card_caps: dict | None = None

    def hw_caps(self) -> dict:
        """This grid as its driver sees it (the driver's hw_caps keys)."""
        return {
            "num_tiles": self.num_tiles,
            "rails": self.rails,
            "codebook_depth": self.codebook_depth,
            "route_depth": self.route_depth,
            "max_terms": self.lanes,
            "datapath": self.datapath,
            "lanes": self.lanes,
            "act_w": self.act_w,
            "term_w": term_width(self.rails) if self.datapath == "bf16w" else 9,
            "route_w": self.route_w,  # bits per route id on a weight word / stream beat
            "prog_block": True,  # REG_PROG_DATA_INC + broadcast (hardware/rtl/axi.py)
            "weight_stream": self.weight_stream,
            "stream_width": self.stream_w,
            "codebook_banks": self.codebook_banks,
            "resident_words": 0,
            "x_depth": 0,
            "prog_engine": False,
            "layer_sequencer": False,
            "weight_port": None,
            "prog_port": None,
            "fp16_rails": bool(self.fp16_rails),
            "overlap": bool(self.overlap),
            "codebook_share": int(self.codebook_share),
            "rail_share": bool(self.rail_share),
            "route_code_short": 0,
            "route_code_groups": 0,
            "prog_words": 0,
            "word_w": None,
            "load_w": None,
            "batch": int(self.batch),
            "abort": False,  # the pass aborts on a soft reset; no engine state to report
            # 0: a lane for every route term (as every card built before two-lane tiles)
            "acc_lanes": int(self.acc_lanes) if self.acc_lanes < self.lanes else 0,
            "defer_depth": int(self.defer_depth) if self.acc_lanes < self.lanes else 0,
            "prog_entries": int(self.prog_entries),
            "topk": 0,  # the top-k unit sits on the resident card's results
            "prog_overlap": False,  # codebooks load between layers (ResidentWeightTop)
            "result_words": int(self.result_words),
            "k_split": int(self.k_split),
            "acc_w": self.acc_w,
            "cb_side": self.cb_side,
        }

    def elaborate(self, platform):
        m = Module()

        # 1. Instantiate Submodules
        caps = self.card_caps if self.card_caps is not None else self.hw_caps()
        csr = AxiLiteCsr(
            num_tiles=self.num_tiles, fp16_rails=self.fp16_rails, caps_words=encode_caps(caps)
        )
        m.submodules.csr = csr

        grid = RailNetGrid(
            num_tiles=self.num_tiles,
            rails=self.rails,
            codebook_depth=self.codebook_depth,
            route_depth=self.route_depth,
            sram_macro=self.sram_macro,
            route_source="stream" if self.weight_stream else "bram",
            datapath=self.datapath,
            lanes=self.lanes,
            codebook_banks=self.codebook_banks,
            fp16_rails=self.fp16_rails,
            overlap=self.overlap,
            codebook_share=self.codebook_share,
            rail_share=self.rail_share,
            term_reg=self.term_reg,
            batch=self.batch,
            rmw_reg=self.rmw_reg,
            acc_lanes=self.acc_lanes,
            defer_depth=self.defer_depth,
            prog_entries=self.prog_entries,
            stage_b_rate=self.stage_b_rate,
            k_split=self.k_split,
            acc_w=self.acc_w,
            cb_side=self.cb_side,
            acc_split=self.acc_split,
        )
        # A soft reset (CTRL bit 1, a one-cycle pulse) aborts a pass wherever it is: the
        # pass FSM restarts, so no more beats enter the broadcaster and no Stage B or gather
        # starts. Nothing else is reset -- a second reset net on the grid's, broadcaster's and
        # gather's registers (spread next to every tile) stopped the 14-tile card routing --
        # it drains by itself: the broadcaster's pipeline in a few cycles, Stage A's last
        # beats soon after, a Stage B walk after its rails, a gather after its results (which
        # an engine that aborts drops). grid_idle says when it has; ResidentWeightTop's abort
        # waits for it. Every accumulator bank counts as dirty afterwards, and the next pass
        # flushes it.
        abort = Signal()
        m.d.comb += abort.eq(csr.ctrl_soft_reset | self.ext_abort)
        m.submodules.grid = grid
        if self.fp16_rails:
            m.d.comb += grid.rail_fp16.eq(csr.rail_fp16)

        broadcaster = PipelinedBroadcaster(num_tiles=self.num_tiles, act_w=self.x_w)
        m.submodules.broadcaster = broadcaster

        gather = ResultGatherConcentrator(
            num_tiles=self.num_tiles,
            batch=self.batch,
            words=self.result_words,
            lanes=self.result_lanes,
        )
        m.submodules.gather = gather

        m.d.comb += self.grid_idle.eq(
            ~Cat(*(getattr(grid, f"tile_busy_{i}") for i in range(self.num_tiles))).any()
            & ~gather.busy
        )

        # 2. Connect AXI-Lite Ports to CSR
        m.d.comb += [
            csr.awaddr.eq(self.s_axi_awaddr),
            csr.awvalid.eq(self.s_axi_awvalid),
            self.s_axi_awready.eq(csr.awready),
            csr.wdata.eq(self.s_axi_wdata),
            csr.wstrb.eq(self.s_axi_wstrb),
            csr.wvalid.eq(self.s_axi_wvalid),
            self.s_axi_wready.eq(csr.wready),
            self.s_axi_bresp.eq(csr.bresp),
            self.s_axi_bvalid.eq(csr.bvalid),
            csr.bready.eq(self.s_axi_bready),
            csr.araddr.eq(self.s_axi_araddr),
            csr.arvalid.eq(self.s_axi_arvalid),
            self.s_axi_arready.eq(csr.arready),
            self.s_axi_rdata.eq(csr.rdata),
            self.s_axi_rresp.eq(csr.rresp),
            self.s_axi_rvalid.eq(csr.rvalid),
            csr.rready.eq(self.s_axi_rready),
            self.irq.eq(csr.irq),
        ]

        # 3. Connect Programming Ports to Grid (OR direct external pins with CSR in-band strobe)
        in_band_prog = csr.prog_strobe
        is_route = csr.prog_mem_type == 0
        is_cb = csr.prog_mem_type == 1
        is_rail = csr.prog_mem_type == 2

        route_addr_w = max(1, (self.route_depth - 1).bit_length())
        rail_addr_w = max(1, (self.rails - 1).bit_length())
        # an in-band write is one entry: its word, and its slot in the word's mask
        n_prog = self.prog_entries
        sel_w = (n_prog - 1).bit_length()
        if self.datapath == "bf16w":
            one_hot = Signal(n_prog)
            m.d.comb += one_hot.eq(1 << csr.prog_addr[:sel_w] if sel_w else 1)
            m.d.comb += [
                grid.prog_cb_mask.eq(Mux(in_band_prog & is_cb, one_hot, self.prog_cb_mask)),
                grid.prog_rail_mask.eq(Mux(in_band_prog & is_rail, one_hot, self.prog_rail_mask)),
            ]

        m.d.comb += [
            grid.prog_tile_idx.eq(Mux(in_band_prog, csr.prog_tile_idx, self.prog_tile_idx)),
            grid.prog_broadcast.eq(Mux(in_band_prog, csr.prog_broadcast, self.prog_broadcast)),
            grid.prog_route_en.eq(self.prog_route_en | (in_band_prog & is_route)),
            grid.prog_route_addr.eq(
                Mux(in_band_prog & is_route, csr.prog_addr[0:route_addr_w], self.prog_route_addr)
            ),
            grid.prog_route_data.eq(
                Mux(in_band_prog & is_route, csr.prog_data[0:16], self.prog_route_data)
            ),
            grid.prog_cb_en.eq(self.prog_cb_en | (in_band_prog & is_cb)),
            grid.prog_cb_addr.eq(
                Mux(in_band_prog & is_cb, csr.prog_addr >> sel_w, self.prog_cb_addr)
            ),
            grid.prog_cb_data.eq(
                Mux(
                    in_band_prog & is_cb,
                    Cat(*[Cat(csr.prog_data, csr.prog_data_hi)[0 : self.cb_w]] * n_prog),
                    self.prog_cb_data,
                )
            ),
            grid.prog_rail_en.eq(self.prog_rail_en | (in_band_prog & is_rail)),
            grid.prog_rail_addr.eq(
                Mux(
                    in_band_prog & is_rail,
                    csr.prog_addr[0:rail_addr_w] >> sel_w,
                    self.prog_rail_addr,
                )
            ),
            grid.prog_rail_data.eq(
                Mux(
                    in_band_prog & is_rail,
                    csr.prog_data[0:8].as_signed()
                    if self.datapath == "int8"
                    else Cat(*[csr.prog_data[0:16]] * n_prog),
                    self.prog_rail_data,
                )
            ),
            grid.rail_exp_base.eq(
                Mux(self.ext_rail_exp_base_en, self.ext_rail_exp_base, csr.rail_exp_base)
            ),
            csr.status_range_error.eq(grid.range_error),
            csr.status_defer_overflow.eq(grid.defer_overflow),
            grid.active_bank.eq(csr.active_bank),
            grid.prog_bank.eq(csr.prog_bank),
        ]

        # 4. Connect Broadcaster outputs to Grid inputs
        rows = self.num_tiles // self.k_split  # K-split: tile i takes part i // rows's word
        for i in range(self.num_tiles):
            part = i // rows
            m.d.comb += [
                getattr(grid, f"in_x_{i}").eq(
                    getattr(broadcaster, f"out_x_{i}")[
                        part * self.part_w : (part + 1) * self.part_w
                    ]
                ),
                getattr(grid, f"in_valid_{i}").eq(getattr(broadcaster, f"out_valid_{i}")),
            ]
            if self.weight_stream:
                # One register, like the broadcaster's, so each tile's route id
                # reaches the grid in the same cycle as the activation it goes with.
                lo = self.x_w + self.route_w * i
                route_pipe = Signal(self.route_w, name=f"route_pipe_{i}")
                m.d.sync += route_pipe.eq(self.s_axis_tdata[lo : lo + self.route_w])
                m.d.comb += getattr(grid, f"in_route_{i}").eq(route_pipe)

        # 5. Connect Grid outputs to Gather inputs
        for i in range(self.num_tiles):
            m.d.comb += [
                getattr(gather, f"tile_done_{i}").eq(getattr(grid, f"tile_done_{i}")),
                getattr(gather, f"tile_y_{i}").eq(getattr(grid, f"tile_y_{i}")),
            ]

        # Connect Gather output to m_axis
        m.d.comb += [
            self.m_axis_tdata.eq(gather.m_axis_tdata),
            self.m_axis_tvalid.eq(gather.m_axis_tvalid),
            self.m_axis_tlast.eq(gather.m_axis_tlast),
            gather.m_axis_tready.eq(self.m_axis_tready),
            *([self.m_axis_tkeep.eq(gather.m_axis_tkeep)] if self.result_words > 1 else []),
            *([self.m_axis_tuser.eq(gather.m_axis_tuser)] if self.batch > 1 else []),
            *(
                [gather.parallel.eq(self.result_parallel), self.m_axis_tpar.eq(gather.m_axis_tpar)]
                if self.result_lanes > 1
                else []
            ),
        ]
        mask_now = Mux(self.seq_mask_en, self.seq_tile_mask, csr.tile_mask)

        # 6. Top-Level Control FSM & Performance Counter
        if self.overlap:
            self._overlapped_control(m, csr, grid, broadcaster, gather, mask_now, abort)
            return m
        m.d.comb += gather.tile_mask.eq(mask_now)
        state = Signal(range(8), reset=0)
        STATE_IDLE = 0
        STATE_FLUSH = 1
        STATE_STREAM_IN = 2
        STATE_DRAIN = 3
        STATE_START_RED = 4
        STATE_WAIT_RED = 5
        STATE_STREAM_OUT = 6
        STATE_DONE = 7

        cycle_counter = Signal(32, reset=0)
        flush_counter = Signal(range(self.rails + 10), reset=0)
        # Read-and-clear (BF16-weight tiles): a pass whose Stage B clears leaves every
        # accumulator at 0, and the next non-accumulating pass skips the R-cycle flush.
        # clear_pass: this pass clears (the host's CTRL bit 7, or the on-card sequencer,
        # whose passes never accumulate onto each other). acc_clean: every accumulator
        # is known to be 0 (never after a soft reset: an aborted pass may have left terms).
        clears = self.datapath == "bf16w"
        clear_pass = Signal()
        acc_clean = Signal(reset=0)
        drain_counter = Signal(range(self.drain_cycles + 1), reset=0)
        input_counter = Signal(16, reset=0)
        busy_sig = Signal(1, reset=0)
        done_sig = Signal(1, reset=0)

        m.d.comb += [self.pass_done.eq(done_sig), self.in_ready.eq(done_sig)]
        m.d.comb += [
            csr.status_busy.eq(busy_sig),
            csr.status_done.eq(done_sig),
            csr.cycle_count.eq(cycle_counter),
        ]

        if clears:
            m.d.comb += grid.acc_clear.eq(clear_pass)
        self._control_defaults(m, csr, grid, broadcaster, gather, busy_sig)

        start = Signal()
        accumulate = Signal()
        skip_flush = Signal()  # a non-accumulating pass that finds the accumulators at 0
        m.d.comb += [
            start.eq(csr.ctrl_start | self.seq_start),
            accumulate.eq(csr.ctrl_accumulate & ~self.seq_start),
            skip_flush.eq(accumulate | acc_clean),
        ]
        with m.If(start & ~busy_sig):
            m.d.sync += clear_pass.eq((csr.ctrl_clear | self.seq_start) if clears else 0)

        # Global soft-reset abort across all states
        with m.If(abort):
            m.d.sync += [
                state.eq(STATE_IDLE),
                busy_sig.eq(0),
                done_sig.eq(0),
                cycle_counter.eq(0),
                flush_counter.eq(0),
                drain_counter.eq(0),
                input_counter.eq(0),
                acc_clean.eq(0),
            ]
        with m.Else():
            with m.Switch(state):
                with m.Case(STATE_IDLE):
                    m.d.sync += [
                        busy_sig.eq(0),
                        done_sig.eq(0),
                    ]
                    with m.If(start):
                        with m.If(skip_flush):
                            # Multi-pass chunk: keep Stage-A accumulator contents, do not flush!
                            m.d.sync += [
                                state.eq(STATE_STREAM_IN),
                                busy_sig.eq(1),
                                cycle_counter.eq(0),
                                input_counter.eq(0),
                            ]
                        with m.Else():
                            m.d.sync += [
                                state.eq(STATE_FLUSH),
                                busy_sig.eq(1),
                                cycle_counter.eq(0),
                                flush_counter.eq(0),
                                input_counter.eq(0),
                            ]

                with m.Case(STATE_FLUSH):
                    m.d.sync += cycle_counter.eq(cycle_counter + 1)
                    with m.If(flush_counter == 0):
                        m.d.comb += [
                            grid.flush.eq(1),
                            broadcaster.in_flush.eq(1),
                        ]
                        m.d.sync += flush_counter.eq(1)
                    with m.Elif(flush_counter < self.rails // self.stage_b_rate + 3):
                        m.d.sync += flush_counter.eq(flush_counter + 1)
                    with m.Else():
                        m.d.sync += [
                            state.eq(STATE_STREAM_IN),
                            input_counter.eq(0),
                        ]

                with m.Case(STATE_STREAM_IN):
                    m.d.sync += cycle_counter.eq(cycle_counter + 1)
                    m.d.comb += self.s_axis_tready.eq(1)

                    with m.If(self.s_axis_tvalid):
                        # Broadcast activation token element to all tiles
                        m.d.comb += [
                            broadcaster.in_valid.eq(1),
                            broadcaster.in_x.eq(self.s_axis_tdata[0 : self.x_w].as_signed()),
                        ]
                        m.d.sync += input_counter.eq(input_counter + 1)

                        # Finished input stream on tlast or reached in_features
                        with m.If(self.s_axis_tlast | (input_counter + 1 >= csr.in_features)):
                            m.d.sync += [
                                state.eq(STATE_DRAIN),
                                drain_counter.eq(0),
                            ]

                with m.Case(STATE_DRAIN):
                    m.d.sync += cycle_counter.eq(cycle_counter + 1)
                    # Allow the broadcaster, the route decoder's registered codebook
                    # read and the Stage-A read-modify-write to settle before Stage-B
                    # reads the accumulators.
                    with m.If(drain_counter < self.drain_cycles):
                        m.d.sync += drain_counter.eq(drain_counter + 1)
                    with m.Else():
                        m.d.sync += state.eq(STATE_START_RED)

                with m.Case(STATE_START_RED):
                    m.d.sync += cycle_counter.eq(cycle_counter + 1)
                    m.d.comb += [
                        grid.start_reduction.eq(1),
                        broadcaster.in_start_reduction.eq(1),
                    ]
                    m.d.sync += [state.eq(STATE_WAIT_RED), acc_clean.eq(0)]

                with m.Case(STATE_WAIT_RED):
                    m.d.sync += cycle_counter.eq(cycle_counter + 1)
                    with m.If(grid.all_done):
                        m.d.comb += gather.start_gather.eq(1)
                        # Stage B has read (and, if clearing, zeroed) every accumulator
                        m.d.sync += [state.eq(STATE_STREAM_OUT), acc_clean.eq(clear_pass)]

                with m.Case(STATE_STREAM_OUT):
                    m.d.sync += cycle_counter.eq(cycle_counter + 1)
                    with m.If(gather.all_gathered):
                        m.d.sync += [
                            state.eq(STATE_DONE),
                            done_sig.eq(1),
                            busy_sig.eq(0),
                        ]

                with m.Case(STATE_DONE):
                    # Autonomous zero-bubble bank swap if armed
                    with m.If(csr.auto_swap_en & csr.bank_ready):
                        m.d.comb += csr.hw_bank_swap.eq(1)
                        m.d.sync += clear_pass.eq(csr.ctrl_clear if clears else 0)
                        with m.If(csr.ctrl_accumulate | acc_clean):
                            m.d.sync += [
                                state.eq(STATE_STREAM_IN),
                                busy_sig.eq(1),
                                done_sig.eq(0),
                                cycle_counter.eq(0),
                                input_counter.eq(0),
                            ]
                        with m.Else():
                            m.d.sync += [
                                state.eq(STATE_FLUSH),
                                busy_sig.eq(1),
                                done_sig.eq(0),
                                cycle_counter.eq(0),
                                flush_counter.eq(0),
                                input_counter.eq(0),
                            ]
                    # Remain done until next start
                    with m.Elif(start):
                        with m.If(skip_flush):
                            m.d.sync += [
                                state.eq(STATE_STREAM_IN),
                                busy_sig.eq(1),
                                done_sig.eq(0),
                                cycle_counter.eq(0),
                                input_counter.eq(0),
                            ]
                        with m.Else():
                            m.d.sync += [
                                state.eq(STATE_FLUSH),
                                busy_sig.eq(1),
                                done_sig.eq(0),
                                cycle_counter.eq(0),
                                flush_counter.eq(0),
                                input_counter.eq(0),
                            ]

        return m

    def _control_defaults(self, m, csr, grid, broadcaster, gather, busy_sig):
        """The programming-write guard and every control output's default."""
        # A write to any of the three banked memories (route table, codebook,
        # rail palette -- all addressed Cat(addr, prog_bank) on write and
        # Cat(addr, active_bank) on read, see int8_tile.py) must never land on
        # the bank an in-flight compute stream is reading. In manual
        # (non-auto-swap) mode prog_bank always equals active_bank (see
        # AxiLiteCsr.elaborate), so without this guard a host write during
        # STATE_STREAM_IN races the tile's read on the same physical memory;
        # for the route table specifically that memory is the
        # sky130_sram_1kbyte_1rw1r_8x1024_8 macro, which has no simulation
        # model here, so its same-address read/write collision behavior is
        # otherwise unverified until real silicon. Auto-swap mode is
        # unaffected since prog_bank is then always the opposite bank.
        # A single-banked codebook (codebook_banks=1) has no other bank to program into.
        same_bank = (csr.prog_bank == csr.active_bank) | (1 if self.codebook_banks == 1 else 0)
        with m.If(busy_sig & same_bank):
            m.d.comb += [
                grid.prog_route_en.eq(0),
                grid.prog_cb_en.eq(0),
                grid.prog_rail_en.eq(0),
            ]

        # Default control signals
        m.d.comb += [
            grid.flush.eq(0),
            grid.start_reduction.eq(0),
            broadcaster.in_valid.eq(0),
            broadcaster.in_flush.eq(0),
            broadcaster.in_start_reduction.eq(0),
            broadcaster.in_x.eq(self.s_axis_tdata[0 : self.x_w].as_signed()),
            gather.start_gather.eq(0),
            self.s_axis_tready.eq(0),
            csr.hw_bank_swap.eq(0),
        ]

    def _overlapped_control(self, m, csr, grid, broadcaster, gather, mask_now, abort):
        """Control with two accumulator banks: an input side (flush, stream, drain, hand
        off) and an output side (Stage B, gather), so the next pass streams while the
        previous one's Stage B walks the rails and its results go out.

        A pass accumulates into bank ``a_bank``. At hand-off -- once the output side is
        free -- Stage B starts on it (``b_bank``); a clearing pass (CTRL bit 7, or the
        sequencer's) then moves Stage A to the other bank, which the pass before cleared,
        and the input side takes the next start at once. A non-clearing pass leaves
        Stage A on the bank Stage B reads (the next may accumulate onto it) and waits.
        ``clean[k]``: every accumulator of bank k is 0 (a pass that finds its bank
        dirty flushes it first; after reset or a soft reset both count as dirty).
        """
        I_IDLE, I_FLUSH, I_STREAM, I_DRAIN, I_HANDOFF, I_WAIT_OUT = range(6)  # noqa: N806
        O_IDLE, O_WAIT_RED, O_STREAM_OUT = range(3)  # noqa: N806
        in_state = Signal(range(6))
        out_state = Signal(range(3))
        a_bank, b_bank = Signal(), Signal()
        clean0, clean1 = Signal(), Signal()
        clear_pass = Signal()  # the input side's pass clears its bank as Stage B reads it
        out_clear = Signal()  # the output side's pass does
        out_mask = Signal(self.num_tiles)  # tiles whose results the output side's pass sends
        cycle_counter = Signal(32)
        flush_counter = Signal(range(self.rails + 10))
        drain_counter = Signal(range(self.drain_cycles + 1))
        input_counter = Signal(16)
        done_sig = Signal()
        busy_sig = Signal()
        in_idle = Signal()
        m.d.comb += [
            in_idle.eq(in_state == I_IDLE),
            busy_sig.eq(~in_idle | (out_state != O_IDLE)),
            self.pass_done.eq(done_sig),
            self.in_ready.eq(in_idle),
            csr.status_busy.eq(busy_sig),
            csr.status_done.eq(done_sig),
            csr.cycle_count.eq(cycle_counter),
            grid.acc_a_bank.eq(a_bank),
            grid.acc_b_bank.eq(b_bank),
            grid.acc_clear.eq(out_clear),
            gather.tile_mask.eq(out_mask),
        ]
        self._control_defaults(m, csr, grid, broadcaster, gather, busy_sig)

        # A host start (or an auto-swap) waits for the previous pass to finish, as without
        # overlap; the sequencer's needs only the input side.
        auto = Signal()
        go = Signal()
        m.d.comb += [
            auto.eq(csr.auto_swap_en & csr.bank_ready & done_sig & ~busy_sig),
            go.eq(in_idle & (self.seq_start | ((csr.ctrl_start | auto) & ~busy_sig))),
        ]
        accumulate = csr.ctrl_accumulate & ~self.seq_start
        a_clean = Mux(a_bank, clean1, clean0)

        with m.If(busy_sig):  # from a start on an idle card to its last result
            m.d.sync += cycle_counter.eq(cycle_counter + 1)

        with m.If(abort):
            m.d.sync += [
                in_state.eq(I_IDLE),
                out_state.eq(O_IDLE),
                done_sig.eq(0),
                cycle_counter.eq(0),
                flush_counter.eq(0),
                drain_counter.eq(0),
                input_counter.eq(0),
                clean0.eq(0),
                clean1.eq(0),
            ]
        with m.Else():
            with m.Switch(in_state):
                with m.Case(I_IDLE):
                    with m.If(go):
                        m.d.comb += csr.hw_bank_swap.eq(auto & ~self.seq_start)
                        m.d.sync += [
                            clear_pass.eq(self.seq_start | csr.ctrl_clear),
                            input_counter.eq(0),
                            done_sig.eq(0),
                        ]
                        with m.If(~busy_sig):
                            m.d.sync += cycle_counter.eq(0)
                        with m.If(accumulate | a_clean):
                            m.d.sync += in_state.eq(I_STREAM)
                        with m.Else():
                            m.d.sync += [in_state.eq(I_FLUSH), flush_counter.eq(0)]
                        with m.If(a_bank):
                            m.d.sync += clean1.eq(0)
                        with m.Else():
                            m.d.sync += clean0.eq(0)

                with m.Case(I_FLUSH):  # zeroes bank a_bank only
                    with m.If(flush_counter == 0):
                        m.d.comb += [grid.flush.eq(1), broadcaster.in_flush.eq(1)]
                        m.d.sync += flush_counter.eq(1)
                    with m.Elif(flush_counter < self.rails // self.stage_b_rate + 3):
                        m.d.sync += flush_counter.eq(flush_counter + 1)
                    with m.Else():
                        m.d.sync += [in_state.eq(I_STREAM), input_counter.eq(0)]

                with m.Case(I_STREAM):
                    m.d.comb += self.s_axis_tready.eq(1)
                    with m.If(self.s_axis_tvalid):
                        m.d.comb += [
                            broadcaster.in_valid.eq(1),
                            broadcaster.in_x.eq(self.s_axis_tdata[0 : self.x_w].as_signed()),
                        ]
                        m.d.sync += input_counter.eq(input_counter + 1)
                        with m.If(self.s_axis_tlast | (input_counter + 1 >= csr.in_features)):
                            m.d.sync += [in_state.eq(I_DRAIN), drain_counter.eq(0)]

                with m.Case(I_DRAIN):  # the last terms reach the accumulators
                    with m.If(drain_counter < self.drain_cycles):
                        m.d.sync += drain_counter.eq(drain_counter + 1)
                    with m.Else():
                        m.d.sync += in_state.eq(I_HANDOFF)

                with m.Case(I_HANDOFF):  # Stage B is free once the output side is
                    with m.If(out_state == O_IDLE):
                        m.d.comb += [
                            grid.start_reduction.eq(1),
                            broadcaster.in_start_reduction.eq(1),
                        ]
                        m.d.sync += [
                            b_bank.eq(a_bank),
                            out_clear.eq(clear_pass),
                            out_mask.eq(mask_now),
                            out_state.eq(O_WAIT_RED),
                        ]
                        with m.If(clear_pass):
                            m.d.sync += [a_bank.eq(~a_bank), in_state.eq(I_IDLE)]
                        with m.Else():
                            m.d.sync += in_state.eq(I_WAIT_OUT)

                with m.Case(I_WAIT_OUT):  # Stage A's bank is Stage B's until it is done
                    with m.If(out_state == O_IDLE):
                        m.d.sync += in_state.eq(I_IDLE)

            with m.Switch(out_state):
                with m.Case(O_WAIT_RED):
                    with m.If(grid.all_done):
                        m.d.comb += gather.start_gather.eq(1)
                        m.d.sync += out_state.eq(O_STREAM_OUT)
                        with m.If(out_clear):  # Stage B has zeroed every accumulator
                            with m.If(b_bank):
                                m.d.sync += clean1.eq(1)
                            with m.Else():
                                m.d.sync += clean0.eq(1)

                with m.Case(O_STREAM_OUT):
                    with m.If(gather.all_gathered):
                        m.d.sync += out_state.eq(O_IDLE)
                        # done: no later pass has started
                        with m.If((in_idle & ~go) | (in_state == I_WAIT_OUT)):
                            m.d.sync += done_sig.eq(1)
