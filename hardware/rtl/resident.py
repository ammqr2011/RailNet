"""Resident weights: the card keeps the route ids, the host sends activations.

``RailNetTop(weight_stream=True)`` takes route ids on its activation stream,
but somebody still has to build those wide beats. On a card that is the job of
on-card memory plus a fetch engine, and this module is that engine:

* **Weight memory** -- route ids live in card memory, loaded once per model over
  a load stream (``s_axis_load``; on a real card a host DMA into DRAM). Layout:
  one word per (output group, input) holding the route id of every tile's row.
* **Fetch** -- for each activation beat the engine reads the matching word and
  hands ``{x, route ids}`` to the core. ``REG_WEIGHT_BASE`` selects the output
  group's first word. Weights are fetched through a request/response memory
  port (address + valid/ready out, in-order data + valid back) with a prefetch
  FIFO, so the memory may answer with any latency and rate -- the shape of a
  DRAM controller's read port (LiteDRAM native, an AXI4 bridge). With
  ``weight_port="onchip"`` an on-chip memory answers it one cycle later; with
  ``"external"`` the port is the component's ``w_req_*`` / ``w_resp_*``.
* **Programming engine** -- every layer's rails and codebook are also stored in
  card memory (a program memory, loaded with the weights). ``REG_PLAYER_BASE``
  + ``REG_PLAYER_GO`` make the engine copy one layer's entries into all tiles
  itself, one entry per cycle with broadcast writes, so switching layers costs
  the host two register writes instead of rails + codebook over CSR. While it
  runs, the engine holds off AXI-Lite writes (AXI allows a slave to stall), so
  the host cannot start a pass on a half-programmed grid and needs no poll.
* **Layer sequencer** -- ``REG_SEQ_SHAPE`` (output groups, rows in the last
  group) + ``REG_SEQ_GO`` run every output group of a layer on the card: for
  each group it sets the weight base, records (first group) or replays the
  activations, sets the tile mask and starts the pass through the core's
  direct control pins, then waits for the pass to finish. The host writes
  four registers, streams the activation vector once and reads out_features
  results -- no per-group writes, no status polling.
* **Activation replay** -- an output group of N tiles needs the whole input
  vector, and a layer has out_features / N groups. In ``record`` mode the
  activations the host streams are also written to an activation buffer; in
  ``replay`` mode the engine streams them to the core itself, so the host sends
  each activation vector once per layer instead of once per group.

The host-side activation format is the route-table top's (x in bits [0:16] of
a 32-bit beat, or all 32 bits for ``datapath="bf16w"``); AXI-Lite and results
pass straight through. With ``datapath="bf16w"`` the core has BF16-weight tiles:
program-memory words are as wide as a codebook entry, rails are 16-bit BF16
patterns, and ``REG_PLAYER_GO`` bits [24:32] carry the layer's rail exponent
base, which the engine hands to the core (so a layer still costs six writes). The engine's own
registers are taken from the AXI-Lite writes it sees (the core ignores those
addresses): ``REG_WEIGHT_BASE``, ``REG_LOAD_ADDR``, ``REG_X_MODE``; replay
length comes from the core's own ``REG_IN_FEATURES``.

With ``prog_port="external"`` (needs ``weight_port="external"``) there is no
program memory on chip: a layer's rails and codebook sit in card memory next to
its weights, loaded the same way, and the engine reads them through the weight
port while the fetch is idle. A whole model's programs then fit -- Gemma3 1B
needs 52,234 program words for INT8 and 704,773 for BF16 weights (25 Mbit at 36
bits, about 7x an ECP5-85F's block RAM) -- and they cost the engine one card
memory read per entry.

With ``weight_port="onchip"`` the memories are on-chip ``Memory`` blocks,
standing in for card DRAM and its controller, which are board-dependent and not
designed (docs/HARDWARE.md).

``prog_overlap=True`` (the exact card, two codebook banks) loads the next layer's codebook
under the current one: with CTRL bit 5 set (auto-swap: the core programs the bank its
tiles do not read) the engine's writes go to the other bank and only the writes that need
the load done wait for it -- CTRL (bit 6 swaps the banks, and with them the rail exponent
base REG_PLAYER_GO gave) and the engine's own two. Its card-memory reads share the port
with the weight fetch, the fetch first; an owner FIFO says whose each in-order response
is. A layer's writes are then: its rail format, CTRL = swap, the next layer's
REG_PLAYER_BASE / _GO, its sequencer writes (``RailNetPCIeDriver.resident_dispatch``).
Evidence tier: SIMULATED.
"""

from __future__ import annotations

from amaranth import Cat, Const, Module, Mux, Signal, signed, unsigned
from amaranth.hdl import ResetInserter
from amaranth.lib import wiring
from amaranth.lib.fifo import SyncFIFO, SyncFIFOBuffered
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.axi import REG_CTRL, REG_IN_FEATURES
from hardware.rtl.int8_tile import ACC_W
from hardware.rtl.route_code import RouteCodeDecoder
from hardware.rtl.top import STREAM_FIELD_W, RailNetTop
from hardware.rtl.topk import TopKLanes

REG_WEIGHT_BASE = 0x40
REG_LOAD_ADDR = 0x44
REG_X_MODE = 0x48
REG_LOAD_TARGET = 0x4C  # 0: weight memory, 1: program memory
REG_PLAYER_BASE = 0x50  # program-memory address of a layer's rails, then its codebook
REG_PLAYER_GO = 0x54  # n_rails [0:10] | n_codebook [10:24]; starts the engine
PLAYER_RAILS_W = 10  # up to 1,023 rails
PLAYER_CODEBOOK_W = 14  # up to 16,383 codebook entries
REG_SEQ_SHAPE = 0x58  # output groups [0:16] | rows in the last group [16:24] | coded [24]
REG_SEQ_GO = 0x5C  # runs every group of the layer from REG_WEIGHT_BASE; coded: data = words
# route_code_groups > 1: the coded stream of decoder group g >= 1 is REG_CODE_LEN + 4 (g - 1)
# words long and follows group g - 1's (REG_SEQ_GO's data is group 0's length)
REG_CODE_LEN = 0x80
X_MODE_PASS, X_MODE_RECORD, X_MODE_REPLAY = 0, 1, 2
# read-only: what the engine is doing, for a driver whose dispatch did not finish --
# CARD_STATE: layer running [0], group pass running [1], programming [2], aborting [3],
# fetch armed [4], replaying [5], core takes a start [6], weight word ready [7],
# activation mode [8:10], coded stream [10], card memory stopped answering [11],
# output group [16:32];
# CARD_PROGRESS: inputs taken in the current pass [0:16], output groups [16:32]
REG_CARD_STATE = 0xA0
REG_CARD_PROGRESS = 0xA4
# topk > 0: REG_TOPK = n (the layer's rows) arms the top-k unit for the next layer: its n
# results go into the unit instead of to the host, which then gets the unit's k entries,
# 2k words -- row id (bit 31: entry filled), then its float32 result -- largest first
# (hardware/rtl/topk.py). One layer; 0 disarms.
REG_TOPK = 0xAC
TOPK_ID_W = 20  # rows up to 1,048,575 (Gemma3's vocabulary: 262,144)
PROG_WORD_W = 27  # a codebook entry; a rail uses the low 8 bits

_AXI_LITE = {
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
}


class ResidentWeightTop(wiring.Component):
    def __init__(
        self,
        num_tiles: int = 4,
        rails: int = 32,
        codebook_depth: int = 64,
        weight_words: int = 4096,
        x_depth: int = 2048,
        prog_words: int = 1024,
        weight_port: str = "onchip",
        fifo_depth: int = 16,
        datapath: str = "int8",
        lanes: int = 3,
        codebook_banks: int = 2,
        route_w: int = STREAM_FIELD_W,
        prog_port: str = "onchip",
        fp16_rails: bool = False,
        overlap: bool = False,
        codebook_share: int = 1,
        route_code_short: int = 0,
        rail_share: bool = False,
        route_code_groups: int = 1,
        term_reg: bool = False,
        batch: int = 1,
        rmw_reg: bool = False,
        abort_quiet: int = 64,
        mem_limit: int = 65536,
        abort: bool = True,
        acc_lanes: int | None = None,
        defer_depth: int = 32,
        prog_entries: int = 1,
        topk: int = 0,
        prog_overlap: bool = False,
        result_words: int = 1,
        stage_b_rate: int = 1,
        k_split: int = 1,
        result_lanes: int = 1,
        acc_w: int | None = None,
        cb_side: int = 0,
        acc_split: int = 0,
    ):
        # result_lanes = P > 1 (batched, result_words > 1): while r_axis_sel and no top-k is
        # armed, the core's results leave P tokens a beat on r_axis (r_axis_tpar; lane u's R
        # words token u B / P + t in round t, r_axis_tuser = t) -- a stream a layer unit; the
        # host's path and the top-k unit take them token by token as before (lane 0)
        if result_lanes > 1 and (batch % result_lanes or result_words < 2):
            raise ValueError("result lanes: a batched card with results R > 1 a beat, the lanes "
                             "dividing the batch")  # fmt: skip
        self.result_lanes = result_lanes
        # k_split = S > 1: each row summed in S parts by its tiles (RailNetTop k_split): the
        # host sends an input slot's S activations (part 0's input k, part 1's, ...) as S
        # consecutive beats, assembled into one activation word as a batch's tokens are, and
        # a group is num_tiles / S rows
        if k_split > 1 and batch > 1:
            raise ValueError("a K-split resident card takes one token a pass")
        self.k_split = k_split
        if prog_overlap and (datapath != "bf16w" or codebook_banks != 2):
            raise ValueError("loading a codebook under a pass needs the exact card (bf16w) "
                             "and two codebook banks")  # fmt: skip
        self.prog_overlap = bool(prog_overlap)
        # result_words = R > 1: the core's results leave R a beat; the host still reads a word
        # a beat, the card's own consumer (the layer sequencer's dispatcher) takes them R a
        # beat on r_axis while r_axis_sel
        self.result_words = result_words
        if topk and datapath != "bf16w":
            raise ValueError("the top-k unit takes the exact card's float32 results (bf16w)")
        self.topk = topk
        if route_code_groups < 1 or num_tiles % route_code_groups:
            raise ValueError(f"route_code_groups={route_code_groups} must divide {num_tiles} tiles")
        if route_code_groups > 1 and not route_code_short:
            raise ValueError("route_code_groups > 1 splits a coded stream: set route_code_short")
        if weight_port not in ("onchip", "external"):
            raise ValueError("weight_port must be 'onchip' or 'external'")
        if prog_port not in ("onchip", "external"):
            raise ValueError("prog_port must be 'onchip' or 'external'")
        if prog_port == "external" and weight_port != "external":
            raise ValueError(
                "prog_port='external' reads program words through the external weight port"
            )
        self.weight_port = weight_port
        self.prog_port = prog_port
        # an abort ends once no activation beat has arrived for this many cycles (and every
        # card-memory response owed has come back): the tail of a host DMA still in flight
        # is drained, not left for the next dispatch
        self.abort_quiet = max(1, int(abort_quiet))
        # abort=False builds without the abort engine and REG_CARD_STATE / _PROGRESS (CTRL
        # bit 1 then resets only the core's pass FSM): a fit study at a device's routing limit
        self.abort = bool(abort)
        # card memory that stops answering must not wedge the card: an abort, or the
        # programming engine, waiting on responses owed gives up after this many cycles
        # without one (REG_CARD_STATE bit 11 then says so)
        self.mem_limit = max(2, int(mem_limit))
        self.fifo_depth = fifo_depth
        # prog_overlap: the engine's card-memory reads in flight at most (beside the fetch's)
        self.eng_window = 2 * fifo_depth
        self.num_tiles = num_tiles
        self.prog_words = prog_words
        self.weight_words = weight_words
        self.x_depth = x_depth
        self.route_w = route_w
        self.word_w = (
            route_w * num_tiles
        )  # one route id per tile: card-memory bits per weight x tiles
        self.datapath = datapath
        self.core = RailNetTop(
            num_tiles=num_tiles,
            rails=rails,
            codebook_depth=codebook_depth,
            route_depth=16,
            weight_stream=True,
            datapath=datapath,
            lanes=lanes,
            codebook_banks=codebook_banks,
            route_w=route_w,
            fp16_rails=fp16_rails,  # the format bit is REG_RAIL_EXP_BASE bit 8, set by the host
            # the sequencer starts each group's pass as soon as the core takes it: with
            # overlap, while the previous group's Stage B and results are still under way
            overlap=overlap,
            # one codebook per pair of tiles: every tile of a layer holds the same route set
            codebook_share=codebook_share,
            # one rail memory for every tile: the engine writes rails by broadcast
            rail_share=rail_share,
            # each tile registers its decoded route terms (a cycle more of Stage A)
            term_reg=term_reg,
            # B tokens per weight pass: the host streams B activations per input (token-
            # interleaved: input 0 of tokens 0..B-1, then input 1, ...), the engine hands the
            # core all B with the input's weight word, and the results come back token by
            # token within each output group
            batch=batch,
            # each lane writes its accumulator a cycle after computing it
            rmw_reg=rmw_reg,
            # two-lane tiles: a route's third term deferred (the driver places bubbles)
            acc_lanes=acc_lanes,
            defer_depth=defer_depth,
            # the engine writes prog_entries codebook entries (or rails) a cycle
            prog_entries=prog_entries,
            result_words=result_words,
            # Stage B walks stage_b_rate rails a cycle
            stage_b_rate=stage_b_rate,
            k_split=k_split,
            result_lanes=result_lanes,
            # the tiles' Stage A accumulator width (reported; the driver checks layers against it)
            acc_w=acc_w,
            # two-term codebook words and a side table of this many third terms (0: none)
            cb_side=cb_side,
            # split Stage A accumulators: the low bits every term, the high on a carry
            acc_split=acc_split,
        )
        self.batch = batch
        self.fp16_rails = fp16_rails
        self.overlap = overlap
        self.codebook_share = codebook_share
        # route_code_short > 0: the weight stream may be two-level coded (route_code.py):
        # REG_SEQ_SHAPE bit 24 turns the decoder on for a layer, REG_SEQ_GO's data then
        # gives the layer's stream length in words. 0 builds no decoder.
        self.route_code_short = route_code_short
        # route_code_groups = G > 1: one decoder per G-th of the tiles, each on its own
        # stream, fetched independently (a decoder's area and delay grow with its tiles)
        self.route_code_groups = route_code_groups
        self.act_w = self.core.act_w
        self.x_w = self.core.x_w  # a beat's activations: B x act_w
        # program memory: a codebook entry, or a rail (8-bit int8 / 16-bit BF16 pattern) --
        # prog_entries of them a word (prog_slot_w bits each), which the engine writes into
        # the tiles in one cycle; a layer's rails start a word, its codebook the next one
        self.prog_entries = prog_entries
        self.prog_slot_w = max(PROG_WORD_W, self.core.cb_w, 16 if datapath == "bf16w" else 8)
        self.prog_w = self.prog_slot_w * prog_entries
        self.load_w = max(self.word_w, self.prog_w)
        if prog_port == "external" and self.prog_w > self.word_w:
            raise ValueError(
                f"program words ({self.prog_w} bits) must fit a card-memory word ({self.word_w} bits: "
                f"route_w={route_w} x {num_tiles} tiles) to be read through the weight port"
            )
        ports = dict(_AXI_LITE)
        ports.update(
            {
                "s_axis_tdata": In(32),
                "s_axis_tvalid": In(1),
                "s_axis_tready": Out(1),
                "s_axis_tlast": In(1),
                "m_axis_tdata": Out(signed(ACC_W)),
                "m_axis_tvalid": Out(1),
                "m_axis_tready": In(1),
                "m_axis_tlast": Out(1),
                "s_axis_load_tdata": In(self.load_w),
                "s_axis_load_tvalid": In(1),
                "s_axis_load_tready": Out(1),
            }
        )
        if batch > 1 or k_split > 1:
            # the card's own producer (the layer sequencer's dispatcher): an input's B
            # activations in one beat (token b at bits [32 b, 32 b + 32)) while x_axis_sel,
            # where the host sends them as B beats of s_axis (K-split: an input slot's S
            # parts, the same way)
            ports.update(
                {
                    "x_axis_sel": In(1),
                    "x_axis_tdata": In(32 * batch * k_split),
                    "x_axis_tvalid": In(1),
                    "x_axis_tready": Out(1),
                    "x_axis_tlast": In(1),
                }
            )
        if result_words > 1:
            ports.update(
                {
                    "r_axis_sel": In(1),
                    "r_axis_tdata": Out(ACC_W * result_words * result_lanes),
                    "r_axis_tkeep": Out(result_words),
                    "r_axis_tvalid": Out(1),
                    "r_axis_tready": In(1),
                    "r_axis_tlast": Out(1),
                    # batched: the beat's token (the gather sends them token by token)
                    **({"r_axis_tuser": Out(range(batch))} if batch > 1 else {}),
                    **({"r_axis_tpar": Out(1)} if result_lanes > 1 else {}),
                }
            )
        if weight_port == "external":
            ports.update(
                {
                    "w_req_addr": Out(32),
                    "w_req_valid": Out(1),
                    "w_req_ready": In(1),
                    "w_resp_data": In(self.word_w),
                    "w_resp_valid": In(1),
                }
            )
        super().__init__(ports)
        # the core's capability registers describe the whole resident card
        self.core.card_caps = self.hw_caps()

    def hw_caps(self) -> dict:
        """This card as its driver sees it (the driver's hw_caps keys): the core's grid,
        driven through card memory, the program engine and the layer sequencer."""
        return self.core.hw_caps() | {
            "weight_stream": False,  # the host streams activations; the card fetches weights
            "stream_width": 32,
            "resident_words": self.weight_words,
            "x_depth": self.x_depth,
            "prog_engine": True,
            "layer_sequencer": True,
            "weight_port": self.weight_port,
            "prog_port": self.prog_port,
            "route_code_short": int(self.route_code_short),
            "route_code_groups": self.route_code_groups if self.route_code_short else 0,
            "prog_words": self.prog_words if self.prog_port == "onchip" else 0,
            "word_w": self.word_w,
            "load_w": self.load_w,
            "batch": self.batch,
            "abort": self.abort,  # CTRL bit 1 aborts a layer; REG_CARD_STATE / _PROGRESS
            "topk": self.topk,
            "prog_overlap": self.prog_overlap,  # a codebook loads under the pass before
            "result_words": self.result_words,
        }

    def elaborate(self, platform):
        m = Module()
        core = self.core
        m.submodules.core = core
        w_addr_w = max(1, (self.weight_words - 1).bit_length())
        x_addr_w = max(1, (self.x_depth - 1).bit_length())

        eng_busy = Signal()
        aborting = Signal()  # CTRL bit 1: the engine is aborting whatever it was doing
        # register writes wait while the programming engine or an abort runs -- with
        # prog_overlap and the core's auto-swap on (swap_on: CTRL bit 5, as last written),
        # only those that need the engine done: CTRL (a bank swap) and the engine's own
        swap_on = Signal()
        background = Signal()  # the engine writes the bank the tiles do not read
        m.d.comb += background.eq(swap_on if self.prog_overlap else 0)
        eng_reg = Signal()
        m.d.comb += eng_reg.eq(
            (self.s_axi_awaddr[0:8] == REG_CTRL)
            | (self.s_axi_awaddr[0:8] == REG_PLAYER_BASE)
            | (self.s_axi_awaddr[0:8] == REG_PLAYER_GO)
        )
        hold_aw, hold_w = Signal(), Signal()
        m.d.comb += [
            hold_aw.eq(aborting | (eng_busy & (~background | eng_reg))),
            # a data beat without its address may be an engine register's: it waits too
            hold_w.eq(aborting | (eng_busy & (~background | eng_reg | ~self.s_axi_awvalid))),
        ]

        # ---- AXI-Lite pass-through + snooping of the engine's registers.
        # Write address/data handshakes are held off while the programming
        # engine or an abort runs; everything else passes straight through,
        # but for the engine's own read-only registers. ----
        own = ("s_axi_awvalid", "s_axi_awready", "s_axi_wvalid", "s_axi_wready", "s_axi_rdata")
        for name, member in _AXI_LITE.items():
            if name in own:
                continue
            if member.flow == wiring.In:
                m.d.comb += getattr(core, name).eq(getattr(self, name))
            else:
                m.d.comb += getattr(self, name).eq(getattr(core, name))
        m.d.comb += [
            core.s_axi_awvalid.eq(self.s_axi_awvalid & ~hold_aw),
            self.s_axi_awready.eq(core.s_axi_awready & ~hold_aw),
            core.s_axi_wvalid.eq(self.s_axi_wvalid & ~hold_w),
            self.s_axi_wready.eq(core.s_axi_wready & ~hold_w),
        ]
        # REG_CARD_STATE / REG_CARD_PROGRESS: the core answers the read (0, an address it
        # does not decode) with its usual handshake; the data comes from here
        own_read, own_sel, own_word = Signal(), Signal(), Signal(32)
        with m.If(self.s_axi_arvalid & self.s_axi_arready & int(self.abort)):
            m.d.sync += [
                own_read.eq(
                    (self.s_axi_araddr[0:8] == REG_CARD_STATE)
                    | (self.s_axi_araddr[0:8] == REG_CARD_PROGRESS)
                ),
                own_sel.eq(self.s_axi_araddr[0:8] == REG_CARD_PROGRESS),
            ]
        m.d.comb += self.s_axi_rdata.eq(Mux(own_read, own_word, core.s_axi_rdata))

        snoop_addr = Signal(12)
        snoop_data = Signal(32)
        with m.If(self.s_axi_awvalid & self.s_axi_awready):
            m.d.sync += snoop_addr.eq(self.s_axi_awaddr)
        with m.If(self.s_axi_wvalid & self.s_axi_wready):
            m.d.sync += snoop_data.eq(self.s_axi_wdata)
        commit = core.s_axi_bvalid & self.s_axi_bready

        weight_base = Signal(w_addr_w)
        load_ptr = Signal(max(w_addr_w, max(1, (self.prog_words - 1).bit_length())))
        load_target = Signal()
        x_mode = Signal(2)
        in_features = Signal(16, init=1)
        k = Signal(16)  # index of the next beat within the pass
        replaying = Signal()

        # the programming engine's side of the card-memory port (prog_port="external")
        p_req_valid = Signal()
        p_req_ready = Signal()
        p_req_addr = Signal(32)
        p_resp_valid = Signal()
        p_owns_resp = Signal()
        owner_clear = Signal()  # responses owed written off: whose they were, forgotten

        # ---- weight fetch: request/response port + prefetch FIFO ----
        # A fetch stream is a contiguous run of weight words: one pass (per-group
        # control, armed by REG_X_MODE) or a whole layer (armed by REG_SEQ_GO --
        # the groups' words are consecutive in memory, so the next group's words
        # stream into the FIFO while the current pass is still running and a
        # DRAM's latency is paid once per layer, not once per group).
        # With route_code_groups = G > 1 a coded layer is G streams, one per decoder,
        # each with its own channel (counters, FIFO); the channels share the port,
        # lowest first, and a tag FIFO says which channel each in-order response is for.
        # Channel 0 alone carries an uncoded stream.
        G = self.route_code_groups
        fifos = [SyncFIFOBuffered(width=self.word_w, depth=self.fifo_depth) for _ in range(G)]
        # A new coded stream empties the channels' FIFOs (G > 1), the decoders and the
        # decoded-beat FIFO. The register write asks for it (flush_req); the flush itself
        # comes a cycle later from a register -- as one path, the AXI bridge's state, the
        # write decode and the resets of every decoder and FIFO across the chip were the
        # 12-tile card's critical path on Artix-7 (17.6 ns of routing). No word is requested
        # or decoded in the flush cycle.
        flush_req = Signal()
        flush = Signal()
        m.d.sync += flush.eq(flush_req)
        if G == 1:
            # (an abort ends with a flush too: the FIFO may hold the aborted layer's words)
            m.submodules.wfifo = ResetInserter(flush)(fifos[0])
        else:
            for g, f in enumerate(fifos):
                m.submodules[f"wfifo{g}"] = ResetInserter(flush)(f)
        fifo = fifos[0]
        req_idx = [Signal(32, name=f"req_idx{g}") for g in range(G)]  # next word to request
        req_limit = [Signal(32, name=f"req_limit{g}") for g in range(G)]  # words in the stream
        stream_base = [Signal(32, name=f"stream_base{g}") for g in range(G)]
        armed = [Signal(name=f"armed{g}") for g in range(G)]
        outstanding = [Signal(range(self.fifo_depth + 2), name=f"outstanding{g}") for g in range(G)]
        code_len = [Signal(32, name=f"code_len{g}") for g in range(1, G)]
        base_run = Signal(32)  # the next group's stream base, while they are being set
        base_step = Signal(range(max(2, G)))  # the group whose base is set next; 0: done
        elig = [Signal(name=f"req_elig{g}") for g in range(G)]
        grant = [Signal(name=f"req_grant{g}") for g in range(G)]
        req_valid = Signal()
        req_ready = Signal()
        req_addr = Signal(32)
        resp_valid = Signal()
        resp_data = Signal(self.word_w)
        for g in range(G):
            m.d.comb += [
                elig[g].eq(
                    armed[g]
                    & ~flush
                    & (base_step == 0)
                    & (req_idx[g] < req_limit[g])
                    & (outstanding[g] + fifos[g].level < self.fifo_depth)
                ),
                grant[g].eq(elig[g] & ~Cat(*elig[:g]).any() if g else elig[0]),
            ]
            with m.If(grant[g]):
                m.d.comb += req_addr.eq(stream_base[g] + req_idx[g])
        m.d.comb += req_valid.eq(Cat(*elig).any())
        # G > 1: the later groups' stream bases, summed one per cycle after REG_SEQ_GO --
        # as a chain of G - 1 adders in the write's cycle they were the 14-tile card's
        # critical path. No word is requested until they are all set.
        if G > 1:
            code_len_now = Signal(32)
            for g in range(1, G):
                with m.If(base_step == g):
                    m.d.comb += code_len_now.eq(code_len[g - 1])
                    m.d.sync += stream_base[g].eq(base_run)
            with m.If(base_step != 0):
                m.d.sync += [
                    base_run.eq(base_run + code_len_now),
                    base_step.eq(Mux(base_step == G - 1, 0, base_step + 1)),
                ]
        req_fire = req_valid & req_ready
        resp_to = [resp_valid] * G
        if G > 1:
            tags = SyncFIFO(width=(G - 1).bit_length(), depth=G * (self.fifo_depth + 2))
            m.submodules.wtags = ResetInserter(flush)(tags)
            m.d.comb += [tags.w_en.eq(req_fire), tags.r_en.eq(resp_valid)]
            for g in range(1, G):
                with m.If(grant[g]):
                    m.d.comb += tags.w_data.eq(g)
            resp_to = [resp_valid & (tags.r_data == g) for g in range(G)]
        for g in range(G):
            fire = req_fire & grant[g]
            with m.If(fire):
                m.d.sync += req_idx[g].eq(req_idx[g] + 1)
                # A stream requests exactly req_limit words, then stops: a later
                # register write for the next layer must not resume it with the next
                # layer's weight base (that stale word would sit in the FIFO).
                with m.If(req_idx[g] + 1 >= req_limit[g]):
                    m.d.sync += armed[g].eq(0)
            with m.If(fire & ~resp_to[g]):
                m.d.sync += outstanding[g].eq(outstanding[g] + 1)
            with m.Elif(resp_to[g] & ~fire):
                m.d.sync += outstanding[g].eq(outstanding[g] - 1)
            # an abort discards what is still owed to the aborted stream
            m.d.comb += [
                fifos[g].w_en.eq(resp_to[g] & ~aborting),
                fifos[g].w_data.eq(resp_data),
            ]
        fetch_idle = ~Cat(*armed).any() & Cat(*(o == 0 for o in outstanding)).all()

        m.d.comb += self.s_axis_load_tready.eq(1)
        if self.weight_port == "onchip":
            # host DMA into card memory at model load; answers a request next cycle
            wmem = Memory(shape=unsigned(self.word_w), depth=self.weight_words, init=[])
            m.submodules.wmem = wmem
            w_wr = wmem.write_port()
            w_rd = wmem.read_port(domain="sync")
            resp_q = Signal()
            m.d.sync += resp_q.eq(req_fire)
            m.d.comb += [
                w_wr.en.eq(self.s_axis_load_tvalid & ~load_target),
                w_wr.addr.eq(load_ptr),
                w_wr.data.eq(self.s_axis_load_tdata[: self.word_w]),
                req_ready.eq(1),
                w_rd.en.eq(req_fire),
                w_rd.addr.eq(req_addr),
                resp_valid.eq(resp_q),
                resp_data.eq(w_rd.data),
            ]
        elif self.prog_overlap:
            # The programming engine shares the port with the fetch, which goes first: the
            # engine asks in the cycles the fetch does not. Responses are in order; the
            # owner FIFO holds, per request, whether it was the engine's.
            own = SyncFIFO(width=1, depth=G * (self.fifo_depth + 2) + self.eng_window + 2)
            m.submodules.wowner = ResetInserter(owner_clear)(own)
            room = own.w_rdy
            m.d.comb += [
                self.w_req_addr.eq(Mux(req_valid, req_addr, p_req_addr)),
                self.w_req_valid.eq((req_valid | p_req_valid) & room),
                req_ready.eq(self.w_req_ready & room),
                p_req_ready.eq(self.w_req_ready & room & ~req_valid),
                own.w_en.eq(self.w_req_valid & self.w_req_ready),
                own.w_data.eq(~req_valid),
                own.r_en.eq(self.w_resp_valid),
                p_owns_resp.eq(own.r_rdy & own.r_data),
                p_resp_valid.eq(self.w_resp_valid & p_owns_resp),
                resp_valid.eq(self.w_resp_valid & ~p_owns_resp),
                resp_data.eq(self.w_resp_data),
            ]
        else:
            # The programming engine may share the port (prog_port="external"): it
            # only issues while the fetch is disarmed with nothing outstanding, and
            # responses are in order, so every response that arrives while the
            # engine has requests outstanding is the engine's.
            m.d.comb += [
                self.w_req_addr.eq(Mux(p_req_valid, p_req_addr, req_addr)),
                self.w_req_valid.eq(req_valid | p_req_valid),
                req_ready.eq(self.w_req_ready & ~p_req_valid),
                p_req_ready.eq(self.w_req_ready),
                p_resp_valid.eq(self.w_resp_valid & p_owns_resp),
                resp_valid.eq(self.w_resp_valid & ~p_owns_resp),
                resp_data.eq(self.w_resp_data),
            ]

        # ---- program memory + programming engine ----
        # Each entry the engine reads (q_valid, q_idx, q_data) is broadcast to
        # every tile in the same cycle. The entries come from an on-chip program
        # memory, or (prog_port="external") from card memory through the weight
        # port, at whatever latency and rate it answers -- so the program store
        # is as large as card memory and a whole model's layers stay resident.
        p_addr_w = max(1, (self.prog_words - 1).bit_length())
        prog_ext = self.prog_port == "external"
        player_base = Signal(32 if prog_ext else p_addr_w)
        eng_idx = Signal(16)  # next entry to read
        eng_total = Signal(16)
        eng_rails = Signal(PLAYER_RAILS_W)
        q_valid = Signal()  # an entry for the tiles this cycle
        pw_valid = Signal()  # the entry the tiles write this cycle (q_valid, a cycle later)
        q_idx = Signal(16)
        q_data = Signal(self.prog_w)
        prog_owed = Signal()  # card-memory responses still owed to the engine
        # A card memory that stops answering (a DRAM controller fault) must not wedge the
        # card: mem_idle counts the cycles since the last response while any is owed, and
        # at mem_limit (give_up) an abort or the programming engine writes the debt off and
        # mem_lost (REG_CARD_STATE bit 11) says so, until the memory answers again.
        owed = Cat(*(o != 0 for o in outstanding)).any() | prog_owed
        mem_idle = Signal(range(self.mem_limit + 1))
        mem_lost = Signal()
        give_up = Signal()
        m.d.comb += give_up.eq(mem_idle == self.mem_limit)
        with m.If(resp_valid | p_resp_valid):  # the memory answers (again)
            m.d.sync += [mem_idle.eq(0), mem_lost.eq(0)]
        with m.Elif(~owed):
            m.d.sync += mem_idle.eq(0)
        with m.Elif(~give_up):
            m.d.sync += mem_idle.eq(mem_idle + 1)
        if not prog_ext:
            pmem = Memory(shape=unsigned(self.prog_w), depth=self.prog_words, init=[])
            m.submodules.pmem = pmem
            p_wr = pmem.write_port()
            p_rd = pmem.read_port(domain="sync")
            m.d.comb += [
                p_wr.en.eq(self.s_axis_load_tvalid & load_target),
                p_wr.addr.eq(load_ptr),
                p_wr.data.eq(self.s_axis_load_tdata[: self.prog_w]),
            ]
            m.d.comb += [p_rd.en.eq(1), p_rd.addr.eq(player_base + eng_idx), q_data.eq(p_rd.data)]
            issuing = eng_busy & (eng_idx < eng_total)
            m.d.sync += [q_valid.eq(issuing), q_idx.eq(eng_idx)]
            with m.If(issuing):
                m.d.sync += eng_idx.eq(eng_idx + 1)
            with m.If(eng_busy & ~issuing & ~q_valid & ~pw_valid):
                m.d.sync += eng_busy.eq(0)
        else:
            p_outstanding = Signal(16)
            if self.prog_overlap:  # beside the fetch, at most eng_window reads in flight
                p_may = p_outstanding < self.eng_window
            else:  # the fetch must be idle: disarmed, with no response still owed to it
                p_may = fetch_idle
            if not self.prog_overlap:  # (overlapped: the owner FIFO says)
                m.d.comb += p_owns_resp.eq(p_outstanding != 0)
            m.d.comb += [
                p_req_valid.eq(eng_busy & (eng_idx < eng_total) & p_may),
                p_req_addr.eq(player_base + eng_idx),
                q_valid.eq(p_resp_valid),
                q_data.eq(self.w_resp_data[: self.prog_w]),
            ]
            p_req_fire = p_req_valid & p_req_ready
            with m.If(p_req_fire):
                m.d.sync += eng_idx.eq(eng_idx + 1)
            with m.If(p_req_fire & ~p_resp_valid):
                m.d.sync += p_outstanding.eq(p_outstanding + 1)
            with m.Elif(p_resp_valid & ~p_req_fire):
                m.d.sync += p_outstanding.eq(p_outstanding - 1)
            with m.If(p_resp_valid):
                m.d.sync += q_idx.eq(q_idx + 1)
            m.d.comb += prog_owed.eq(p_outstanding != 0)
            with m.If(eng_busy & (eng_idx >= eng_total) & (p_outstanding == 0) & ~pw_valid):
                m.d.sync += eng_busy.eq(0)
            with m.If(eng_busy & give_up & prog_owed):  # its memory stopped answering
                m.d.sync += [eng_busy.eq(0), p_outstanding.eq(0), mem_lost.eq(1)]
                m.d.comb += owner_clear.eq(1)
        # The entries reach the tiles a cycle later, from registers: the engine's response
        # logic (the port's valid, the outstanding count) and the broadcast into every
        # tile's rail and codebook memories are not one path -- on the 12-tile card they
        # were its critical path, 16 ns of routing across the chip. eng_busy holds until
        # the last entry is written.
        is_rail = q_idx < eng_rails
        pw_rail, pw_cb = Signal(), Signal()
        pw_rail_addr, pw_cb_addr = Signal(16), Signal(16)
        pw_data = Signal(self.prog_w)
        m.d.sync += [
            pw_valid.eq(q_valid),
            pw_rail.eq(q_valid & is_rail),
            pw_cb.eq(q_valid & ~is_rail),
            pw_rail_addr.eq(q_idx),
            pw_cb_addr.eq(q_idx - eng_rails),
            pw_data.eq(q_data),
        ]
        m.d.comb += [
            core.prog_broadcast.eq(pw_valid),
            core.prog_rail_en.eq(pw_rail),
            core.prog_rail_addr.eq(pw_rail_addr),
            core.prog_rail_data.eq(
                Cat(
                    *(
                        pw_data[k * self.prog_slot_w :][: 16 if self.datapath == "bf16w" else 8]
                        for k in range(self.prog_entries)
                    )
                )
            ),
            core.prog_cb_en.eq(pw_cb),
            core.prog_cb_addr.eq(pw_cb_addr),
            core.prog_cb_data.eq(
                Cat(
                    *(
                        pw_data[k * self.prog_slot_w :][: self.core.cb_w]
                        for k in range(self.prog_entries)
                    )
                )
            ),
        ]
        exp_base = Signal(8)  # BF16-weight grids: the layer's rail exponent base
        exp_next = Signal(8)  # prog_overlap: the next layer's, the bank swap's to take
        m.d.comb += [
            core.ext_rail_exp_base_en.eq(1 if self.datapath == "bf16w" else 0),
            core.ext_rail_exp_base.eq(exp_base),
        ]
        with m.If(self.s_axis_load_tvalid):
            m.d.sync += load_ptr.eq(load_ptr + 1)

        # ---- activation buffer (record / replay) ----
        # one entry per input: all B tokens' activations of it (batch > 1)
        xmem = Memory(shape=unsigned(self.x_w), depth=self.x_depth, init=[])
        m.submodules.xmem = xmem
        x_wr = xmem.write_port()
        x_rd = xmem.read_port(domain="sync")

        # The sequencer sets up a group (weight base, k, activation source) in
        # one cycle; no beat may be taken in that cycle, or it would pair with
        # the previous group's weight base and k would reset under it.
        seq_setup = Signal()

        # ---- source: host beats, or replayed ones ----
        src_valid = Signal()
        src_x = Signal(self.x_w)
        src_last = Signal()
        # batch = B > 1: the host sends an input's B activations as B consecutive beats; the
        # first B - 1 wait in asm, and the input goes to the core with the B-th (K-split: its
        # S parts' activations, the same way)
        B, AW = self.batch * self.k_split, self.act_w  # noqa: N806
        host_valid = Signal()
        host_x = Signal(self.x_w)
        asm_full = Signal()
        # the card's producer's beats (batched)
        wide_port = self.batch > 1 or self.k_split > 1
        x_wide = self.x_axis_sel if wide_port else Const(0, 1)
        if B > 1:
            asm_n = Signal(range(B))  # beats of the current input held
            asm = Signal((B - 1) * AW)
            m.d.comb += asm_full.eq((asm_n == B - 1) | x_wide)
            if wide_port:  # the producer's B tokens (S parts) in one beat, or the host's assembled
                m.d.comb += [
                    host_valid.eq(Mux(x_wide, self.x_axis_tvalid, self.s_axis_tvalid & asm_full)),
                    host_x.eq(
                        Mux(
                            x_wide,
                            Cat(*[self.x_axis_tdata.word_select(b, 32)[0:AW] for b in range(B)]),
                            Cat(asm, self.s_axis_tdata[0:AW]),
                        )
                    ),
                ]
            with m.If(self.s_axis_tvalid & self.s_axis_tready & ~asm_full & ~aborting):
                m.d.sync += [
                    asm.word_select(asm_n, AW).eq(self.s_axis_tdata[0:AW]),
                    asm_n.eq(asm_n + 1),
                ]
            with m.Elif(self.s_axis_tvalid & self.s_axis_tready & ~aborting):
                m.d.sync += asm_n.eq(0)
        else:
            m.d.comb += [
                asm_full.eq(1),
                host_valid.eq(self.s_axis_tvalid),
                host_x.eq(self.s_axis_tdata[0:AW]),
            ]
        m.d.comb += [
            src_valid.eq(
                ~seq_setup & ~aborting & Mux(replaying, 1, host_valid & (x_mode != X_MODE_REPLAY))
            ),
            src_x.eq(host_x),
            src_last.eq(
                Mux(
                    replaying,
                    k + 1 >= in_features,
                    Mux(x_wide, self.x_axis_tlast, self.s_axis_tlast)
                    if wide_port
                    else self.s_axis_tlast,
                )
            ),  # fmt: skip
        ]

        # ---- output stage feeding the core; both memories are read at the
        # edge a beat is captured, so their data lines up with that beat ----
        out_valid = Signal()
        out_last = Signal()
        out_x = Signal(self.x_w)
        out_w = Signal(self.word_w)
        out_from_replay = Signal()
        load = Signal()
        take = Signal()
        w_ok = Signal()  # this beat's weight word has arrived (decoded, when coded)
        w_word = Signal(self.word_w)
        code_on = Signal()  # this layer's stream is two-level coded
        chunks = []  # G > 1: the lane of its channel's head word each decoder reads next
        # Decoded beats wait in a small FIFO: the decoders advance on its (registered) room,
        # never on the core's handshake -- as one path, the core's take reached every
        # decoder's buffer update across the chip (the 12-tile card's critical path on
        # Artix-7). A new stream empties it: a decoder may decode a phantom beat from its
        # stream's padding after the last real one.
        beat_flush = Signal()
        if self.route_code_short:
            beats = SyncFIFOBuffered(width=self.word_w, depth=4)
            m.submodules.code_beats = ResetInserter(beat_flush)(beats)
            m.d.comb += beats.r_en.eq(take & code_on)
        if self.route_code_short and G > 1:
            # decoder g: tiles [g * gsize, (g + 1) * gsize), its stream in lane_w-bit lanes,
            # G lanes per card word; the combined beat goes when every decoder has its part
            gsize, lane_w = self.num_tiles // G, self.word_w // G
            decs = []
            for g in range(G):
                dec = RouteCodeDecoder(
                    word_w=lane_w, tiles=gsize, route_w=self.route_w, short_w=self.route_code_short
                )
                m.submodules[f"route_code{g}"] = dec
                decs.append(dec)
                chunk = Signal(range(G), name=f"code_lane{g}")
                chunks.append(chunk)
                pop = dec.in_valid & dec.in_ready
                with m.If(flush):
                    m.d.sync += chunk.eq(0)
                with m.Elif(pop):
                    m.d.sync += chunk.eq(Mux(chunk == G - 1, 0, chunk + 1))
                m.d.comb += [
                    dec.in_data.eq(fifos[g].r_data.word_select(chunk, lane_w)),
                    dec.in_valid.eq(fifos[g].r_rdy & code_on & ~flush),
                    dec.clear.eq(flush),
                ]
                if g:
                    m.d.comb += fifos[g].r_en.eq(pop & (chunk == G - 1))
            dec_valid = Cat(*(d.out_valid for d in decs)).all()
            m.d.comb += [d.out_ready.eq(dec_valid & beats.w_rdy & code_on) for d in decs]
            m.d.comb += [
                beats.w_en.eq(dec_valid & code_on),
                beats.w_data.eq(Cat(*(d.out_data for d in decs))),
                beat_flush.eq(flush),
                w_ok.eq(Mux(code_on, beats.r_rdy, fifo.r_rdy)),
                w_word.eq(Mux(code_on, beats.r_data, fifo.r_data)),
                fifo.r_en.eq(
                    Mux(code_on, decs[0].in_valid & decs[0].in_ready & (chunks[0] == G - 1), take)
                ),
            ]
        elif self.route_code_short:
            dec = RouteCodeDecoder(
                word_w=self.word_w,
                tiles=self.num_tiles,
                route_w=self.route_w,
                short_w=self.route_code_short,
            )
            m.submodules.route_code = dec
            m.d.comb += [
                dec.in_data.eq(fifo.r_data),
                dec.in_valid.eq(fifo.r_rdy & code_on & ~flush),
                dec.out_ready.eq(beats.w_rdy & code_on),
                beats.w_en.eq(dec.out_valid & code_on),
                beats.w_data.eq(dec.out_data),
                dec.clear.eq(flush),
                beat_flush.eq(flush),
                w_ok.eq(Mux(code_on, beats.r_rdy, fifo.r_rdy)),
                w_word.eq(Mux(code_on, beats.r_data, fifo.r_data)),
                fifo.r_en.eq(Mux(code_on, dec.in_valid & dec.in_ready, take)),
            ]
        else:
            m.d.comb += [w_ok.eq(fifo.r_rdy), w_word.eq(fifo.r_data), fifo.r_en.eq(take)]
        s_ready = Signal()  # the activation beat (s_axis, or x_axis while x_axis_sel) taken
        if wide_port:
            m.d.comb += self.x_axis_tready.eq(s_ready & x_wide)
        m.d.comb += [
            load.eq(~out_valid | core.s_axis_tready),
            take.eq(load & src_valid & w_ok),
            # an input's first B - 1 beats wait only for room in asm; its last goes with its
            # weight word. An abort takes (and drops) every beat that arrives.
            s_ready.eq(
                aborting
                | (
                    Mux(asm_full, load & w_ok, 1)
                    & ~seq_setup
                    & ~replaying
                    & (x_mode != X_MODE_REPLAY)
                )
            ),
            self.s_axis_tready.eq(s_ready & ~x_wide),
            x_rd.en.eq(load),
            x_rd.addr.eq(k[:x_addr_w]),
            x_wr.en.eq(take & ~replaying & (x_mode == X_MODE_RECORD)),
            x_wr.addr.eq(k[:x_addr_w]),
            x_wr.data.eq(src_x),
            core.s_axis_tvalid.eq(out_valid),
            core.s_axis_tlast.eq(out_last),
            core.s_axis_tdata.eq(Cat(Mux(out_from_replay, x_rd.data, out_x), out_w)),
        ]
        with m.If(load):
            m.d.sync += [
                out_valid.eq(src_valid & w_ok),
                out_last.eq(src_last),
                out_x.eq(src_x),
                out_w.eq(w_word),
                out_from_replay.eq(replaying),
            ]
        with m.If(take):
            m.d.sync += k.eq(Mux(src_last, 0, k + 1))
            with m.If(replaying & src_last):
                m.d.sync += replaying.eq(0)

        # ---- layer sequencer ----
        seq_active = Signal()
        seq_running = Signal()  # 0: start the next group's pass, 1: wait for it
        seq_g = Signal(16)
        seq_groups = Signal(16)
        seq_last_n = Signal(8)
        seq_wbase = Signal(w_addr_w)
        last_group = seq_g + 1 == seq_groups
        mask = Signal(self.num_tiles)
        rows = self.num_tiles // self.k_split  # a group's rows (K-split: part 0's tiles)
        for i in range(self.num_tiles):
            m.d.comb += mask[i].eq(
                (i < rows) & (~last_group | (seq_last_n == 0) | (i < seq_last_n))
            )
        m.d.comb += [
            core.seq_mask_en.eq(seq_active),
            core.seq_tile_mask.eq(mask),
            seq_setup.eq(seq_active & ~seq_running),
        ]
        with m.If(seq_active & ~seq_running):
            # One cycle: point the fetch at this group's weights, choose the
            # activation source and start the pass.
            m.d.comb += core.seq_start.eq(1)
            m.d.sync += [weight_base.eq(seq_wbase), k.eq(0), seq_running.eq(1)]
            with m.If(seq_g == 0):
                m.d.sync += [x_mode.eq(X_MODE_RECORD), replaying.eq(0)]
            with m.Else():
                m.d.sync += [x_mode.eq(X_MODE_REPLAY), replaying.eq(1)]
        with m.Elif(seq_active & seq_running & core.in_ready):
            m.d.sync += [
                seq_running.eq(0),
                seq_g.eq(seq_g + 1),
                seq_wbase.eq(seq_wbase + in_features),
            ]
            with m.If(last_group):
                m.d.sync += seq_active.eq(0)

        # ---- abort ----
        # A write of CTRL bit 1 (the soft reset) aborts the layer wherever it is: the
        # sequencer and the fetch stop, the core is held in its soft reset, activation beats
        # are taken and dropped, results dropped, and card-memory responses still owed are
        # discarded as they arrive. Once nothing is owed, no beat has arrived for abort_quiet
        # cycles and the tiles are idle (a Stage B walk ends by itself), the fetch FIFOs,
        # decoders and decoded beats are emptied (the
        # stream-start flush) and register writes, held until then, go through again: the
        # card is as after a layer that finished, its memories and programmed tiles intact.
        abort_left = Signal(range(self.abort_quiet + 1))
        # The end condition is taken from registers, a cycle old, off the paths from every
        # tile's busy flag and the memory counters into the flush. That is exact: once the
        # abort has started no tile starts again and no read is issued, so the grid's
        # idleness and the debt change only when a response arrives -- and a cycle that
        # follows one (resp_r) does not end the abort, so a response at the very cycle
        # the memory was given up on keeps the debt it pays rather than having the rest of
        # it written off.
        grid_idle_r, owed_r, give_up_r, resp_r = Signal(), Signal(), Signal(), Signal()
        m.d.sync += [
            grid_idle_r.eq(core.grid_idle),
            owed_r.eq(owed),
            give_up_r.eq(give_up),
            resp_r.eq(resp_valid | p_resp_valid),
        ]
        m.d.comb += core.ext_abort.eq(aborting)
        with m.If(aborting):
            with m.If(self.s_axis_tvalid):
                m.d.sync += abort_left.eq(self.abort_quiet)
            with m.Elif(abort_left != 0):
                m.d.sync += abort_left.eq(abort_left - 1)
            with m.Elif(grid_idle_r & ~resp_r & (~owed_r | give_up_r)):
                m.d.sync += [aborting.eq(0), k.eq(0)]
                if B > 1:
                    m.d.sync += asm_n.eq(0)
                m.d.comb += flush_req.eq(1)
                with m.If(owed_r):  # responses that will not come: written off
                    m.d.sync += [o.eq(0) for o in outstanding]
                    m.d.sync += mem_lost.eq(1)
                    m.d.comb += owner_clear.eq(1)

        # Register writes land after the core's own (at the response handshake)
        # and win over the counter updates above.
        with m.If(commit):
            with m.Switch(snoop_addr[0:8]):
                with m.Case(REG_CTRL):
                    m.d.sync += swap_on.eq(snoop_data[5])  # the core's auto-swap, mirrored
                    if self.prog_overlap:
                        with m.If(snoop_data[6]):  # the banks swapped: the loaded layer's base
                            m.d.sync += exp_base.eq(exp_next)
                    with m.If(snoop_data[1] & int(self.abort)):
                        m.d.sync += [
                            aborting.eq(1),
                            abort_left.eq(self.abort_quiet),
                            seq_active.eq(0),
                            seq_running.eq(0),
                            replaying.eq(0),
                            x_mode.eq(X_MODE_PASS),
                            k.eq(0),
                            out_valid.eq(0),
                            mem_lost.eq(0),
                        ]
                        m.d.sync += [a.eq(0) for a in armed]
                        if G > 1:
                            m.d.sync += base_step.eq(0)
                        if B > 1:
                            m.d.sync += asm_n.eq(0)
                with m.Case(REG_WEIGHT_BASE):
                    m.d.sync += [weight_base.eq(snoop_data), k.eq(0)]
                    m.d.sync += [a.eq(0) for a in armed]
                with m.Case(REG_LOAD_ADDR):
                    m.d.sync += load_ptr.eq(snoop_data)
                with m.Case(REG_LOAD_TARGET):
                    m.d.sync += load_target.eq(snoop_data[0])
                with m.Case(REG_PLAYER_BASE):
                    m.d.sync += player_base.eq(snoop_data)
                with m.Case(REG_SEQ_SHAPE):
                    m.d.sync += [seq_groups.eq(snoop_data[0:16]), seq_last_n.eq(snoop_data[16:24])]
                    if self.route_code_short:
                        m.d.sync += code_on.eq(snoop_data[24])
                with m.Case(REG_SEQ_GO):
                    if B > 1:
                        m.d.sync += asm_n.eq(0)
                    m.d.sync += [
                        seq_active.eq(seq_groups != 0),
                        seq_running.eq(0),
                        seq_g.eq(0),
                        seq_wbase.eq(weight_base),
                        # one stream for the whole layer
                        armed[0].eq(seq_groups != 0),
                        req_idx[0].eq(0),
                        stream_base[0].eq(weight_base),
                        # a coded stream's length is data-dependent: the host gives it
                        req_limit[0].eq(Mux(code_on, snoop_data, seq_groups * in_features)),
                    ]
                    if G > 1:
                        # decoder group g's stream follows group g - 1's
                        # group g's stream starts where group g - 1's ends; the bases are
                        # summed one per cycle after the write (base_step), not as a chain
                        m.d.sync += [base_run.eq(weight_base + snoop_data), base_step.eq(1)]
                        for g in range(1, G):
                            m.d.sync += [
                                armed[g].eq(code_on & (seq_groups != 0)),
                                req_idx[g].eq(0),
                                req_limit[g].eq(code_len[g - 1]),
                            ]
                        m.d.comb += flush_req.eq(1)  # the last layer's leftover lanes
                        m.d.sync += [o.eq(0) for o in outstanding]
                    elif self.route_code_short:
                        m.d.comb += flush_req.eq(1)  # a new layer's stream
                with m.Case(REG_PLAYER_GO):
                    # rails and codebook entries, counted in program words of prog_entries
                    sh = (self.prog_entries - 1).bit_length()
                    n_rail_w = (snoop_data[0:PLAYER_RAILS_W] + (self.prog_entries - 1)) >> sh
                    n_cb_w = (snoop_data[PLAYER_RAILS_W:24] + (self.prog_entries - 1)) >> sh
                    with m.If(background):  # the next layer's: the swap takes it
                        m.d.sync += exp_next.eq(snoop_data[24:32])
                    with m.Else():
                        m.d.sync += exp_base.eq(snoop_data[24:32])
                    m.d.sync += [
                        eng_rails.eq(n_rail_w),
                        eng_total.eq(n_rail_w + n_cb_w),
                        eng_idx.eq(0),
                        eng_busy.eq(1),
                    ]
                    if prog_ext:
                        m.d.sync += q_idx.eq(0)  # counts responses: the entry each one fills
                with m.Case(REG_X_MODE):
                    if B > 1:
                        m.d.sync += asm_n.eq(0)
                    m.d.sync += [
                        x_mode.eq(snoop_data[0:2]),
                        k.eq(0),
                        replaying.eq(snoop_data[0:2] == X_MODE_REPLAY),
                        armed[0].eq(1),
                        req_idx[0].eq(0),
                        stream_base[0].eq(weight_base),
                        req_limit[0].eq(in_features),
                    ]
                    if G > 1:
                        m.d.comb += flush_req.eq(1)
                        m.d.sync += [a.eq(0) for a in armed[1:]]
                        m.d.sync += [o.eq(0) for o in outstanding]
                    if self.route_code_short:
                        # one group from the host: always one word per input, never coded
                        m.d.sync += code_on.eq(0)
                with m.Case(REG_IN_FEATURES):
                    m.d.sync += in_features.eq(snoop_data[0:16])
                for g in range(1, G):
                    with m.Case(REG_CODE_LEN + 4 * (g - 1)):
                        m.d.sync += code_len[g - 1].eq(snoop_data)

        # ---- results: to the host (a word a beat), into the top-k unit, or -- R a beat --
        # to the card's own consumer on r_axis (an abort drops them) ----
        R = self.result_words  # noqa: N806
        c_wide, c_valid, c_last = core.m_axis_tdata, core.m_axis_tvalid, core.m_axis_tlast
        c_data = c_wide[: ACC_W * R] if self.result_lanes > 1 else c_wide  # lane 0
        c_keep = core.m_axis_tkeep if R > 1 else Const(1, 1)
        c_ready = Signal()
        m.d.comb += core.m_axis_tready.eq(c_ready | aborting)
        c_count = Signal(range(R + 1))  # the beat's results (a prefix of its words)
        for n in range(R):
            with m.If(c_keep[n]):
                m.d.comb += c_count.eq(n + 1)
        # the host's path: a word a beat (R > 1: each beat's results one after another)
        h_data, h_valid, h_last, h_ready = Signal(ACC_W), Signal(), Signal(), Signal()
        h_take = Signal()  # the host path takes the core's beat now
        if R == 1:
            m.d.comb += [
                h_data.eq(c_data), h_valid.eq(c_valid), h_last.eq(c_last),
                h_take.eq(h_ready),
            ]  # fmt: skip
        else:
            sbuf, scount = Signal(ACC_W * R), Signal(range(R + 1))
            spos, slast, sfull = Signal(range(R)), Signal(), Signal()
            m.d.comb += [
                h_data.eq(sbuf.word_select(spos, ACC_W)),
                h_valid.eq(sfull),
                h_last.eq(slast & (spos == scount - 1)),
                h_take.eq(~sfull),
            ]
            with m.If(sfull & h_ready):
                m.d.sync += spos.eq(spos + 1)
                with m.If(spos == scount - 1):
                    m.d.sync += sfull.eq(0)
        to_host = Signal()  # the host's path is the core's results' consumer now
        if R > 1:
            take_host = to_host & h_take & c_valid & ~aborting
            with m.If(take_host):
                m.d.sync += [sbuf.eq(c_data), scount.eq(c_count), spos.eq(0), slast.eq(c_last),
                             sfull.eq(1)]  # fmt: skip
            with m.If(aborting):
                m.d.sync += sfull.eq(0)
        wide = self.r_axis_sel if R > 1 else Const(0, 1)
        if R > 1:
            m.d.comb += [
                self.r_axis_tdata.eq(c_wide),
                self.r_axis_tkeep.eq(c_keep),
                self.r_axis_tlast.eq(c_last),
            ]
            if self.batch > 1:
                m.d.comb += self.r_axis_tuser.eq(core.m_axis_tuser)
            if self.result_lanes > 1:
                m.d.comb += self.r_axis_tpar.eq(core.m_axis_tpar)
        out_data = Signal(ACC_W)
        out_valid, out_last = Signal(), Signal()
        m.d.comb += [
            self.m_axis_tdata.eq(out_data),
            self.m_axis_tvalid.eq(out_valid & ~aborting),
            self.m_axis_tlast.eq(out_last),
        ]
        if not self.topk:
            if self.result_lanes > 1:  # the dispatcher's stream: every lane's token a beat
                m.d.comb += core.result_parallel.eq(wide)
            m.d.comb += [out_data.eq(h_data), out_valid.eq(h_valid), out_last.eq(h_last),
                         h_ready.eq(self.m_axis_tready), to_host.eq(~wide)]  # fmt: skip
            if R > 1:
                with m.If(wide):
                    m.d.comb += [
                        self.r_axis_tvalid.eq(c_valid & ~aborting),
                        c_ready.eq(self.r_axis_tready),
                    ]
                with m.Else():
                    m.d.comb += c_ready.eq(h_take)
            else:
                m.d.comb += c_ready.eq(self.m_axis_tready)
        else:
            # ... or, armed by REG_TOPK, into the top-k unit (R lanes, merged at the end),
            # which then sends its entries
            # batched: a unit a token, each beat to its token's (m_axis_tuser), every token's
            # entries out once all its rows are in, token by token
            kk, B = self.topk, self.batch  # noqa: N806
            units = []
            for b in range(B):
                u = TopKLanes(k=kk, id_w=TOPK_ID_W, lanes=R)
                m.submodules[f"topk{b}" if B > 1 else "topk"] = u
                units.append(u)
            rows = Signal(TOPK_ID_W + 1)  # armed: the layer's rows; 0: results pass through
            if self.result_lanes > 1:  # lanes for the dispatcher's stream, not the top-k unit
                m.d.comb += core.result_parallel.eq(wide & (rows == 0))
            seen = [Signal(TOPK_ID_W + 1, name=f"seen{b}") for b in range(B)]
            total = Signal(TOPK_ID_W + 1 + B.bit_length())  # every token's results in
            merging = Signal()  # every row in: the lanes merge, then the entries go out
            emitting = Signal()
            e = Signal(range(2 * kk))
            et = Signal(range(max(2, B)))  # the token whose entries go out
            take = c_valid & (rows != 0) & ~merging & ~emitting & ~aborting
            tok = core.m_axis_tuser if B > 1 else Const(0, 1)
            for b, u in enumerate(units):
                m.d.comb += [
                    u.value.eq(c_data),
                    u.id.eq(seen[b]),
                    u.keep.eq(c_keep),
                    u.valid.eq(take & (tok == b)),
                ]
            with m.If(take):
                for b in range(B):
                    with m.If(tok == b):
                        m.d.sync += seen[b].eq(seen[b] + c_count)
                m.d.sync += total.eq(total + c_count)
                with m.If(total + c_count >= rows * B):
                    if R == 1:  # one lane: its entries are the k largest already
                        m.d.sync += [emitting.eq(1), e.eq(0), et.eq(0)]
                    else:
                        m.d.sync += merging.eq(1)
                        m.d.comb += [u.merge.eq(1) for u in units]
            with m.If(merging & Cat(*[u.merged for u in units]).all()):
                m.d.sync += [merging.eq(0), emitting.eq(1), e.eq(0), et.eq(0)]
            entry = e >> 1
            id_word = Signal(32)
            val_word = Signal(32)
            entry_w = len(entry)
            with m.Switch(Cat(entry, et) if B > 1 else entry):
                for b, u in enumerate(units):
                    ids = [u.ids[TOPK_ID_W * j : TOPK_ID_W * (j + 1)] for j in range(kk)]
                    vals = [u.vals[32 * j : 32 * (j + 1)] for j in range(kk)]
                    for j in range(kk):
                        with m.Case(j | (b << entry_w)):
                            m.d.comb += [
                                id_word.eq(Cat(ids[j], Const(0, 31 - TOPK_ID_W), u.filled[j])),
                                val_word.eq(vals[j]),
                            ]
            last_tok = et == B - 1 if B > 1 else Const(1, 1)
            with m.If(emitting):
                m.d.comb += [
                    out_data.eq(Mux(e[0], val_word, id_word)),
                    out_valid.eq(1),
                    out_last.eq((e == 2 * kk - 1) & last_tok),
                ]
                with m.If(self.m_axis_tready & ~aborting):
                    m.d.sync += e.eq(e + 1)
                    with m.If((e == 2 * kk - 1) & ~last_tok):  # the next token's entries
                        m.d.sync += [e.eq(0), et.eq(et + 1)]
                    with m.If((e == 2 * kk - 1) & last_tok):  # sent: disarmed, emptied
                        m.d.sync += [emitting.eq(0), rows.eq(0), total.eq(0)]
                        m.d.sync += [x.eq(0) for x in seen]
                        m.d.comb += [u.clear.eq(1) for u in units]
            with m.Elif((rows != 0) & ~merging):
                m.d.comb += c_ready.eq(1)  # a beat a cycle into the unit
            with m.Elif(rows == 0):
                m.d.comb += [out_data.eq(h_data), out_valid.eq(h_valid), out_last.eq(h_last),
                             h_ready.eq(self.m_axis_tready), to_host.eq(~wide)]  # fmt: skip
                if R > 1:
                    with m.If(wide):
                        m.d.comb += [
                            self.r_axis_tvalid.eq(c_valid & ~aborting),
                            c_ready.eq(self.r_axis_tready),
                        ]
                    with m.Else():
                        m.d.comb += c_ready.eq(h_take)
                else:
                    m.d.comb += c_ready.eq(self.m_axis_tready)
            with m.If(aborting):
                m.d.sync += [emitting.eq(0), merging.eq(0), rows.eq(0), total.eq(0)]
                m.d.sync += [x.eq(0) for x in seen]
                m.d.comb += [u.clear.eq(1) for u in units]
            with m.If(commit & (snoop_addr[0:8] == REG_TOPK)):
                m.d.sync += [rows.eq(snoop_data[0 : TOPK_ID_W + 1]), total.eq(0), emitting.eq(0),
                             merging.eq(0)]  # fmt: skip
                m.d.sync += [x.eq(0) for x in seen]
                m.d.comb += [u.clear.eq(1) for u in units]

        # ---- what the engine is doing (REG_CARD_STATE, REG_CARD_PROGRESS) ----
        card_state = Cat(
            seq_active,
            seq_running,
            eng_busy,
            aborting,
            Cat(*armed).any(),
            replaying,
            core.in_ready,
            w_ok,
            x_mode,
            code_on,
            mem_lost,
            Const(0, 4),
            seq_g,
        )
        m.d.sync += own_word.eq(Mux(own_sel, Cat(k, seq_groups), card_state))
        return m
