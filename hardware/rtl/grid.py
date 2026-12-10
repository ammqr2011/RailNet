"""Multi-Tile Compute Grid for RailNet Accelerator.

Provides:
- RailNetGrid: Parametric 2D array of tiles with local Weight-in-Silicon route
  BRAMs per tile for parallel GEMM execution. ``datapath="int8"`` (default) uses
  RailNetInt8Tile; ``datapath="bf16w"`` uses RailNetBf16wTile -- the model's exact
  BF16 rails, 32-bit block-fixed activations, exact integer Stage B.
"""

from amaranth import Cat, ClockSignal, Const, Instance, Module, Signal, signed, unsigned
from amaranth.lib import wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.int8_tile import (
    ACC_W,
    ACT_W,
    RAIL_W,
    RAILS_DEFAULT,
    RailNetInt8Tile,
)
from hardware.rtl.bf16w_tile import CARD_ACC_W, side_entries_ok
from hardware.rtl.bf16w_tile import ACT_W as BF16W_ACT_W
from hardware.rtl.bf16w_tile import (
    RailNetBf16wTile,
    RouteDecoderPair,
    _rail_group_memory,
    _wide_codebook,
    term_width,
)
from hardware.rtl.synth_attrs import LOCAL_COPY

ROUTE_DEPTH_DEFAULT = 512


class RailNetGrid(wiring.Component):
    """Parametric Multi-Tile Compute Grid.

    Instantiates N independent INT8 tiles, each equipped with its own local
    Route Table BRAM storing weight routes for one output neuron slice.
    """

    def __init__(
        self,
        num_tiles: int = 4,
        rails: int = RAILS_DEFAULT,
        codebook_depth: int = 64,
        route_depth: int = ROUTE_DEPTH_DEFAULT,
        sram_macro: bool = False,
        route_source: str = "bram",
        datapath: str = "int8",
        lanes: int = 3,
        codebook_banks: int = 2,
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
        stage_b_rate: int = 1,
        k_split: int = 1,
        acc_w: int | None = None,
        cb_side: int = 0,
        acc_split: int = 0,
    ):
        # acc_w: the BF16-weight tiles' Stage A accumulator width (CARD_ACC_W by default)
        self.acc_w = int(acc_w or CARD_ACC_W)
        # cb_side = S > 0: two-term codebook words and an S-entry side table for third terms
        # (bf16w_tile.RouteDecoderN side), in every tile's or tile pair's codebook
        if cb_side and datapath != "bf16w":
            raise ValueError("the two-term codebook layout is a BF16-weight grid option")
        side_entries_ok(cb_side, codebook_depth, lanes, prog_entries)
        self.cb_side = cb_side
        # k_split = S > 1: a row of more inputs than a pass should take is summed in S parts by
        # S tiles -- tile p * (num_tiles / S) + r holds row r's part p (its own activation
        # word, in_x of its part) -- and tile r adds the other parts' exact sums to its own
        # before the row's one rounding (RailNetBf16wTile k_split): the same float32 as one
        # tile summing every input, from passes S times shorter. Rows a pass: num_tiles / S.
        if k_split > 1 and (datapath != "bf16w" or num_tiles % k_split):
            raise ValueError("K-split needs BF16-weight tiles and a tile count it divides")
        self.k_split = k_split
        # stage_b_rate = R > 1: every tile's Stage B walks R rails a cycle (RailNetBf16wTile);
        # the shared rail memory then gives R rails a read (_rail_group_memory)
        if stage_b_rate > 1 and datapath != "bf16w":
            raise ValueError("Stage B's R rails a cycle are a BF16-weight (exact) grid option")
        self.stage_b_rate = stage_b_rate
        if batch < 1 or (batch > 1 and datapath != "bf16w"):
            raise ValueError("batched passes are a BF16-weight (exact) grid option")
        # batch = B > 1: every tile takes B activation vectors per beat against one set of
        # routes (in_x_i: token b at bits [b * act_w, ...)) and returns B results (tile_y_i:
        # token b at bits [32 b, 32 b + 32)) -- one weight fetch for B tokens
        self.batch = batch
        if codebook_share not in (1, 2):
            raise ValueError("codebook_share must be 1 or 2")
        if rail_share and datapath != "bf16w":
            raise ValueError("shared rails are a BF16-weight (exact) grid option")
        # rail_share: one rail memory for every tile instead of one per tile. A layer's
        # rails are the same in every tile (the driver and the on-card engine program them
        # by broadcast), and every tile's Stage B issues the same rail index at the same
        # cycle (one start_reduction, the same rail count), so tile 0's index addresses it
        # for all. A rail write to any tile writes the shared memory.
        self.rail_share = rail_share
        if term_reg and datapath != "bf16w":
            raise ValueError("registered route terms are a BF16-weight (exact) grid option")
        # term_reg: each tile registers its decoded route terms before the lanes; Stage A is
        # a cycle deeper, which the top's drain waits for (stage_a_extra)
        self.term_reg = term_reg
        # acc_split: split accumulators (bf16w_tile.StageALaneBatched split_low) write their
        # high parts a stage after the low ones -- a cycle more of Stage A without rmw_reg
        if acc_split and datapath != "bf16w":
            raise ValueError("split accumulators are a BF16-weight grid option")
        self.acc_split = acc_split
        self.stage_a_extra = int(term_reg) + int(rmw_reg) + int(bool(acc_split) and not rmw_reg)
        if rmw_reg and datapath != "bf16w":
            raise ValueError("registered accumulator writes are a BF16-weight (exact) grid option")
        # rmw_reg: each lane writes its accumulator a cycle after computing it (a cycle more
        # of Stage A, which the top's drain waits for)
        self.rmw_reg = rmw_reg
        if codebook_share == 2 and (datapath != "bf16w" or num_tiles % 2):
            raise ValueError("shared codebooks need BF16-weight tiles and an even tile count")
        # codebook_share=2: tiles 2p and 2p+1 read one codebook through the two ports of a
        # true dual-port block RAM (RouteDecoderPair): half the codebook memory. A codebook
        # write to either tile of a pair writes the pair's. codebook_banks=2: two of them,
        # the next layer's written while the tiles read the active one
        self.codebook_share = codebook_share
        if overlap and datapath != "bf16w":
            raise ValueError("overlapped passes are a BF16-weight (exact) grid option")
        # overlap: two accumulator banks per lane; acc_a_bank / acc_b_bank pick Stage A's
        # and Stage B's (see RailNetBf16wTile)
        self.overlap = overlap
        if route_source not in ("bram", "stream"):
            raise ValueError(f"route_source must be 'bram' or 'stream', not {route_source!r}")
        if datapath not in ("int8", "bf16w"):
            raise ValueError(f"datapath must be 'int8' or 'bf16w', not {datapath!r}")
        if datapath == "int8" and lanes != 3:
            raise ValueError("the INT8 tile has three lanes")
        self.datapath = datapath
        self.lanes = lanes
        # acc_lanes=2 (lanes=3): two-lane tiles, a route's third term deferred through a
        # FIFO of defer_depth entries (RailNetBf16wTile); the driver places the bubbles
        # (railnet/runtime/defer_plan.py) and defer_overflow ORs every tile's flag
        if acc_lanes not in (None, lanes) and datapath != "bf16w":
            raise ValueError("two-lane tiles are a BF16-weight (exact) grid option")
        self.acc_lanes = lanes if acc_lanes is None else acc_lanes
        self.defer_depth = defer_depth
        # prog_entries = w > 1: programming writes w codebook entries (or w rails) a cycle
        # -- prog_cb_addr / prog_rail_addr are then words (entry / w), prog_*_data holds w
        # entries and prog_*_mask picks the ones written; the codebooks and the shared rail
        # memory are w memories interleaved by the entry's low bits (_wide_codebook). A
        # layer's codebook loads w times faster; at thousands of tiles that load, between
        # linears, is most of a token (docs/MAIN_DESIGN.md).
        if prog_entries < 1 or prog_entries & (prog_entries - 1):
            raise ValueError("prog_entries must be a power of two")
        if prog_entries > 1 and (datapath != "bf16w" or not rail_share):
            raise ValueError("wide programming needs BF16-weight tiles and shared rails")
        self.prog_entries = prog_entries
        if codebook_banks != 2 and datapath != "bf16w":
            raise ValueError("single-banked codebooks are a BF16-weight grid option")
        self.codebook_banks = codebook_banks
        if fp16_rails and datapath != "bf16w":
            raise ValueError("FP16 rails are a BF16-weight (exact) grid option")
        # fp16_rails: the tiles also decode FP16 rails, chosen per layer by rail_fp16.
        self.fp16_rails = fp16_rails
        # Activation width into each tile, codebook word width, rail word width.
        self.act_w = ACT_W if datapath == "int8" else BF16W_ACT_W
        self.x_w = self.act_w * batch  # activation bits per beat
        self.cb_w = 27 if datapath == "int8" else term_width(rails) * lanes
        rail_shape = signed(RAIL_W) if datapath == "int8" else unsigned(16)
        self.num_tiles = num_tiles
        self.rails = rails
        self.codebook_depth = codebook_depth
        self.route_depth = route_depth
        # False: inferred memory, which simulates and is what the test suite
        # exercises. True: two sky130_sram_1kbyte_1rw1r_8x1024_8 macros per
        # tile, for ASIC builds. The macros have no simulation model here, so
        # the default must stay False.
        self.sram_macro = sram_macro
        # "bram": each tile reads its route ids from a local route table the host
        # programs over CSR (one entry per weight, rewritten every pass).
        # "stream": route ids arrive with each activation beat (in_route_i), so
        # the weights can live in on-card memory and be streamed by DMA; the
        # tiles keep only rails and codebook, and there is no route table.
        self.route_source = route_source
        self.tidx_w = max(1, (num_tiles - 1).bit_length())

        ports = {
            # Global reset / flush
            "flush": In(1),
            "start_reduction": In(1),
            "all_done": Out(1),
            # bf16w: Stage B clears the accumulators it reads (the next pass needs no flush)
            "acc_clear": In(1),
            **({"acc_a_bank": In(1), "acc_b_bank": In(1)} if overlap else {}),
            # Programming Bus (targets selected tile via prog_tile_idx)
            "prog_tile_idx": In(self.tidx_w),
            "prog_broadcast": In(1),
            "active_bank": In(1, init=0),
            "prog_bank": In(1, init=0),
            # 1) Program Route RAM
            "prog_route_en": In(1),
            "prog_route_addr": In(max(1, (route_depth - 1).bit_length())),
            "prog_route_data": In(16),
            # 2) Program Codebook (prog_entries > 1: a word of entries, masked)
            "prog_cb_en": In(1),
            "prog_cb_addr": In(16),
            "prog_cb_data": In(self.cb_w * prog_entries),
            "prog_cb_mask": In(prog_entries, init=(1 << prog_entries) - 1),
            # 3) Program Rails
            "prog_rail_en": In(1),
            "prog_rail_addr": In(max(1, (rails - 1).bit_length())),
            "prog_rail_data": In(rail_shape if prog_entries == 1 else unsigned(16 * prog_entries)),
            "prog_rail_mask": In(prog_entries, init=(1 << prog_entries) - 1),
            # BF16-weight grids: the layer's smallest rail exponent (exact Stage B
            # base) and the OR of every tile's range_error. Unused by INT8 tiles.
            "rail_exp_base": In(8),
            **({"rail_fp16": In(1)} if fp16_rails else {}),
            "range_error": Out(1),
            "defer_overflow": Out(1),
        }

        # Per-tile inputs/outputs
        for i in range(num_tiles):
            ports[f"in_x_{i}"] = In(signed(self.act_w) if batch == 1 else unsigned(self.x_w))
            ports[f"in_valid_{i}"] = In(1)
            if route_source == "stream":
                ports[f"in_route_{i}"] = In(16)
            ports[f"tile_done_{i}"] = Out(1)
            ports[f"tile_busy_{i}"] = Out(1)
            ports[f"tile_y_{i}"] = Out(signed(ACC_W) if batch == 1 else unsigned(ACC_W * batch))

        super().__init__(ports)

    def elaborate(self, platform):
        m = Module()

        done_signals = []
        tiles = []
        shared_dec = []  # (tile, route id, valid, programming select), codebook_share=2
        range_errors = []
        defer_flags = []
        r_addr_w = max(1, (self.route_depth - 1).bit_length())
        # The flush pulse reaches the lanes two cycles after the pass control's: registered
        # here, then in each tile's own register (LOCAL_COPY). As one net from the control,
        # gated by its abort, it was the 12-tile Artix-7 card's critical path (17.3 ns of
        # routing out to the far tiles' flush counters). The control waits rails + 3 cycles
        # after the pulse, so the lanes' rails cycles of zeroing still end before the stream.
        flush_hub = Signal()
        m.d.sync += flush_hub.eq(self.flush)
        # Stage B's start likewise, two cycles late: as one net from the pass control (gated
        # by its abort) into every tile's Stage B start and the resets it drives, it was the
        # 12-tile Artix-7 card's next critical path (aborting -> tile 6's start -> a far
        # flip-flop's reset, 18.0 of 18.7 ns routing, 53.50 MHz). The tiles start together,
        # as before; the control waits for all_done, and a start on its way counts as busy,
        # so an abort that comes meanwhile waits for that Stage B too.
        start_hub = Signal()
        m.d.sync += start_hub.eq(self.start_reduction)

        for i in range(self.num_tiles):
            # 1. Local route table for this tile (double depth for ping-pong).
            # The ports are lifted into plain signals so the control logic below
            # is identical whether they are backed by an inferred memory or by
            # foundry SRAM macros.
            route_rd_addr = Signal(r_addr_w + 1)
            route_rd_data = Signal(16)
            route_wr_addr = Signal(r_addr_w + 1)
            route_wr_data = Signal(16)
            route_wr_en = Signal()

            if self.route_source == "stream":
                pass  # no route table: ids come with the activations
            elif self.sram_macro:
                # Two 8-bit macros side by side give the 16-bit word. Port 1 is
                # the read port (always selected), port 0 does the writes.
                # csb0/web0/csb1 are ACTIVE LOW, and every macro input is
                # registered, so dout1 lands one cycle after addr1 - the same
                # latency as read_port(domain="sync"), which is why the pipeline
                # alignment below needs no change.
                for half, lo in (("lo", 0), ("hi", 8)):
                    dout = Signal(8, name=f"route_dout_{i}_{half}", attrs={"keep": "true"})
                    setattr(
                        m.submodules,
                        f"route_sram_{i}_{half}",
                        Instance(
                            "sky130_sram_1kbyte_1rw1r_8x1024_8",
                            a_keep=1,
                            i_clk0=ClockSignal("sync"),
                            i_csb0=~route_wr_en,
                            i_web0=~route_wr_en,
                            i_wmask0=Const(1, 1),
                            i_addr0=route_wr_addr,
                            i_din0=route_wr_data[lo : lo + 8],
                            o_dout0=Signal(8, name=f"route_dout0_{i}_{half}"),
                            i_clk1=ClockSignal("sync"),
                            i_csb1=Const(0, 1),
                            i_addr1=route_rd_addr,
                            o_dout1=dout,
                        ),
                    )
                    m.d.comb += route_rd_data[lo : lo + 8].eq(dout)
            else:
                route_mem = Memory(
                    shape=unsigned(16),
                    depth=2 * self.route_depth,
                    init=[0] * (2 * self.route_depth),
                )
                setattr(m.submodules, f"route_mem_{i}", route_mem)

                route_rd = route_mem.read_port(domain="sync")
                route_wr = route_mem.write_port()
                m.d.comb += [
                    route_rd.addr.eq(route_rd_addr),
                    route_rd_data.eq(route_rd.data),
                    route_wr.addr.eq(route_wr_addr),
                    route_wr.data.eq(route_wr_data),
                    route_wr.en.eq(route_wr_en),
                ]

            # Input activation index counter k
            k_counter = Signal(range(self.route_depth), reset=0)
            in_valid = getattr(self, f"in_valid_{i}")
            in_x = getattr(self, f"in_x_{i}")

            # Synchronous pipeline register to align input activation with 1-cycle SRAM read latency.
            # Each tile's own: fed alike by the broadcaster, the tiles' registers would be merged
            # into one driving every lane of the grid (hardware/rtl/synth_attrs.py)
            x_q = Signal.like(in_x, attrs=LOCAL_COPY)
            valid_q = Signal(1, reset=0)
            # Streamed route id, registered with x so it lines up the same way.
            route_q = Signal(16, reset=0)

            flush_t = Signal(name=f"flush_t{i}", attrs=LOCAL_COPY)
            start_t = Signal(name=f"start_t{i}", attrs=LOCAL_COPY)
            m.d.sync += [flush_t.eq(flush_hub), start_t.eq(start_hub)]
            # (the stream starts long after either: rails + 3 cycles after a flush, a whole
            # Stage B after a start)
            with m.If(flush_t | start_t):
                m.d.sync += [
                    k_counter.eq(0),
                    valid_q.eq(0),
                ]
            with m.Elif(in_valid):
                with m.If(k_counter < self.route_depth - 1):
                    m.d.sync += k_counter.eq(k_counter + 1)
                with m.Else():
                    m.d.sync += k_counter.eq(0)
                m.d.sync += [
                    x_q.eq(in_x),
                    valid_q.eq(1),
                ]
                if self.route_source == "stream":
                    m.d.sync += route_q.eq(getattr(self, f"in_route_{i}"))
            with m.Else():
                m.d.sync += valid_q.eq(0)

            m.d.comb += route_rd_addr.eq(Cat(k_counter[:r_addr_w], self.active_bank))

            # Route RAM programming
            is_targeted = (self.prog_tile_idx == i) | self.prog_broadcast
            m.d.comb += [
                route_wr_addr.eq(Cat(self.prog_route_addr[:r_addr_w], self.prog_bank)),
                route_wr_data.eq(self.prog_route_data),
                route_wr_en.eq(self.prog_route_en & is_targeted),
            ]

            # 2. Instantiate Tile
            if self.datapath == "int8":
                tile = RailNetInt8Tile(rails=self.rails, codebook_depth=self.codebook_depth)
            else:
                tile = RailNetBf16wTile(
                    rails=self.rails,
                    codebook_depth=self.codebook_depth,
                    act_w=self.act_w,
                    acc_w=self.acc_w,
                    cb_side=0 if self.codebook_share == 2 else self.cb_side,
                    acc_split=self.acc_split,
                    lanes=self.lanes,
                    stage_b="exact",
                    codebook_banks=self.codebook_banks,
                    fp16_rails=self.fp16_rails,
                    overlap=self.overlap,
                    external_decoder=self.codebook_share == 2,
                    external_rails=self.rail_share,
                    term_reg=self.term_reg,
                    batch=self.batch,
                    rmw_reg=self.rmw_reg,
                    acc_lanes=self.acc_lanes,
                    defer_depth=self.defer_depth,
                    prog_entries=self.prog_entries,
                    stage_b_rate=self.stage_b_rate,
                    k_split=self.k_split,
                )
                if self.acc_lanes < self.lanes:
                    defer_flags.append(tile.defer_overflow)
                m.d.comb += [
                    tile.rail_exp_base.eq(self.rail_exp_base),
                    tile.acc_clear.eq(self.acc_clear),
                ]
                if self.overlap:
                    m.d.comb += [
                        tile.acc_a_bank.eq(self.acc_a_bank),
                        tile.acc_b_bank.eq(self.acc_b_bank),
                    ]
                if self.fp16_rails:
                    m.d.comb += tile.rail_fp16.eq(self.rail_fp16)
                range_errors.append(tile.range_error)
            setattr(m.submodules, f"tile_{i}", tile)

            # Connect tile inputs
            tile_route = route_q if self.route_source == "stream" else route_rd_data
            if self.codebook_share == 2:
                shared_dec.append((tile, tile_route, valid_q, is_targeted))
            else:
                m.d.comb += [
                    tile.route_id.eq(tile_route),
                    tile.valid_in.eq(valid_q),
                    tile.prog_cb_en.eq(self.prog_cb_en & is_targeted),
                    tile.prog_cb_addr.eq(self.prog_cb_addr),
                    tile.prog_cb_data.eq(self.prog_cb_data),
                ]
                if self.datapath == "bf16w":
                    m.d.comb += tile.prog_cb_mask.eq(self.prog_cb_mask)
            m.d.comb += [
                tile.x.eq(x_q),
                tile.flush.eq(flush_t),
                tile.start_reduction.eq(start_t),
                tile.active_bank.eq(self.active_bank),
                tile.prog_bank.eq(self.prog_bank),
                getattr(self, f"tile_done_{i}").eq(tile.done),
                getattr(self, f"tile_busy_{i}").eq(tile.busy | start_t | start_hub),
                getattr(self, f"tile_y_{i}").eq(tile.y),
                # Programming
                tile.prog_rail_en.eq(self.prog_rail_en & is_targeted),
                tile.prog_rail_addr.eq(self.prog_rail_addr),
                tile.prog_rail_data.eq(self.prog_rail_data),
            ]

            done_signals.append(tile.done)
            tiles.append(tile)

        if self.rail_share:
            # one rail memory (two banks), read at tile 0's issue index for every tile;
            # prog_entries > 1 or stage_b_rate > 1: the larger of the two memories,
            # interleaved by the rail's low bits (written prog_entries, read R a cycle)
            ridx_w = max(1, (self.rails - 1).bit_length())
            n, rate = self.prog_entries, self.stage_b_rate
            sel_w = (n - 1).bit_length()
            gidx_w = max(1, (self.rails // rate - 1).bit_length())
            if rate == 1:
                write, read = _wide_codebook(m, "rail_mem", 16, 2 * (1 << ridx_w), n)
            else:
                write, read_group = _rail_group_memory(m, "rail_mem", 2 * (1 << ridx_w), n, rate)
            write(
                self.prog_rail_en,
                Cat(self.prog_rail_addr[: ridx_w - sel_w], self.prog_bank),
                self.prog_rail_data,
                self.prog_rail_mask,
            )
            r_addr = tiles[0].rail_addr
            if rate == 1:
                rails_rd = read(Cat(r_addr[:sel_w], r_addr[sel_w:], self.active_bank), "rd")
            else:
                rails_rd = read_group(Cat(r_addr[:gidx_w], self.active_bank), "rd")
            for tile in tiles:
                m.d.comb += tile.rail_rd_data.eq(rails_rd)

        # One codebook per pair of tiles (codebook_share=2)
        for p in range(len(shared_dec) // 2):
            (ta, ra, va, sel_a), (tb, rb, vb, sel_b) = shared_dec[2 * p], shared_dec[2 * p + 1]
            dec = RouteDecoderPair(
                rails=self.rails,
                depth=self.codebook_depth,
                lanes=self.lanes,
                prog_entries=self.prog_entries,
                banks=self.codebook_banks,
                side=self.cb_side,
            )
            setattr(m.submodules, f"codebook_{p}", dec)
            m.d.comb += [
                dec.active_bank.eq(self.active_bank),
                dec.prog_bank.eq(self.prog_bank),
                dec.route_id_a.eq(ra),
                dec.valid_in_a.eq(va),
                dec.route_id_b.eq(rb),
                dec.valid_in_b.eq(vb),
                dec.prog_en.eq(self.prog_cb_en & (sel_a | sel_b)),
                dec.prog_addr.eq(self.prog_cb_addr),
                dec.prog_data.eq(self.prog_cb_data),
                dec.prog_mask.eq(self.prog_cb_mask),
            ]
            for side, t in (("a", ta), ("b", tb)):
                for k in range(self.lanes):
                    for f in ("rail", "sign", "valid"):
                        m.d.comb += getattr(t, f"t{k}_{f}").eq(getattr(dec, f"{side}_t{k}_{f}"))

        # K-split: row r's other parts' exact sums into tile r, before its rounding
        S = self.k_split  # noqa: N806
        if S > 1:
            rows = self.num_tiles // S
            for t, tile in enumerate(tiles):
                if t < rows:
                    m.d.comb += tile.merge_in.eq(sum(tiles[p * rows + t].acc_now
                                                     for p in range(1, S)))  # fmt: skip
                else:
                    m.d.comb += tile.merge_in.eq(0)

        # all_done flag: 1 when all tiles assert done
        all_d = Signal(1)
        m.d.comb += all_d.eq(Cat(*done_signals).all())
        m.d.comb += self.all_done.eq(all_d)
        m.d.comb += self.range_error.eq(Cat(*range_errors).any() if range_errors else 0)
        m.d.comb += self.defer_overflow.eq(Cat(*defer_flags).any() if defer_flags else 0)

        return m
