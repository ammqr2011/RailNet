"""Resident weights: the card keeps the route ids, the host sends activations.

``RailNetTop(weight_stream=True)`` takes route ids on its activation stream,
but somebody still has to build those wide beats. On a card that is the job of
on-card memory plus a fetch engine, and this module is that engine:

* **Weight memory** -- route ids live in card memory, loaded once per model over
  a load stream (``s_axis_load``; on a real card a host DMA into DRAM). Layout:
  one word per (output group, input) holding the route id of every tile's row.
* **Fetch** -- for each activation beat the engine reads the matching word and
  hands ``{x, route ids}`` to the core. ``REG_WEIGHT_BASE`` selects the output
  group's first word.
* **Activation replay** -- an output group of N tiles needs the whole input
  vector, and a layer has out_features / N groups. In ``record`` mode the
  activations the host streams are also written to an activation buffer; in
  ``replay`` mode the engine streams them to the core itself, so the host sends
  each activation vector once per layer instead of once per group.

The host-side activation format is the route-table top's (x in bits [0:16] of
a 32-bit beat); AXI-Lite and results pass straight through. The engine's own
registers are taken from the AXI-Lite writes it sees (the core ignores those
addresses): ``REG_WEIGHT_BASE``, ``REG_LOAD_ADDR``, ``REG_X_MODE``; replay
length comes from the core's own ``REG_IN_FEATURES``.

Both memories are on-chip ``Memory`` here, standing in for card DRAM and its
controller, which are not designed (docs/HARDWARE.md). Evidence tier:
SIMULATED.
"""

from __future__ import annotations

from amaranth import Cat, Module, Mux, Signal, signed, unsigned
from amaranth.lib import wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from hardware.rtl.axi import REG_IN_FEATURES
from hardware.rtl.int8_tile import ACC_W
from hardware.rtl.top import STREAM_FIELD_W, RailNetTop

REG_WEIGHT_BASE = 0x40
REG_LOAD_ADDR = 0x44
REG_X_MODE = 0x48
X_MODE_PASS, X_MODE_RECORD, X_MODE_REPLAY = 0, 1, 2

_AXI_LITE = {
    "s_axi_awaddr": In(12), "s_axi_awvalid": In(1), "s_axi_awready": Out(1),
    "s_axi_wdata": In(32), "s_axi_wstrb": In(4), "s_axi_wvalid": In(1), "s_axi_wready": Out(1),
    "s_axi_bresp": Out(2), "s_axi_bvalid": Out(1), "s_axi_bready": In(1),
    "s_axi_araddr": In(12), "s_axi_arvalid": In(1), "s_axi_arready": Out(1),
    "s_axi_rdata": Out(32), "s_axi_rresp": Out(2), "s_axi_rvalid": Out(1), "s_axi_rready": In(1),
    "irq": Out(1),
}


class ResidentWeightTop(wiring.Component):
    def __init__(self, num_tiles: int = 4, rails: int = 32, codebook_depth: int = 64,
                 weight_words: int = 4096, x_depth: int = 2048):
        self.num_tiles = num_tiles
        self.weight_words = weight_words
        self.x_depth = x_depth
        self.word_w = STREAM_FIELD_W * num_tiles
        self.core = RailNetTop(num_tiles=num_tiles, rails=rails, codebook_depth=codebook_depth,
                               route_depth=16, weight_stream=True)
        ports = dict(_AXI_LITE)
        ports.update({
            "s_axis_tdata": In(32), "s_axis_tvalid": In(1), "s_axis_tready": Out(1),
            "s_axis_tlast": In(1),
            "m_axis_tdata": Out(signed(ACC_W)), "m_axis_tvalid": Out(1),
            "m_axis_tready": In(1), "m_axis_tlast": Out(1),
            "s_axis_load_tdata": In(self.word_w), "s_axis_load_tvalid": In(1),
            "s_axis_load_tready": Out(1),
        })
        super().__init__(ports)

    def elaborate(self, platform):
        m = Module()
        core = self.core
        m.submodules.core = core
        w_addr_w = max(1, (self.weight_words - 1).bit_length())
        x_addr_w = max(1, (self.x_depth - 1).bit_length())

        # ---- AXI-Lite pass-through + snooping of the engine's registers ----
        for name, member in _AXI_LITE.items():
            if member.flow == wiring.In:
                m.d.comb += getattr(core, name).eq(getattr(self, name))
            else:
                m.d.comb += getattr(self, name).eq(getattr(core, name))
        # RailNetTop's direct programming pins stay 0: programming is in-band.

        snoop_addr = Signal(12)
        snoop_data = Signal(32)
        with m.If(self.s_axi_awvalid & core.s_axi_awready):
            m.d.sync += snoop_addr.eq(self.s_axi_awaddr)
        with m.If(self.s_axi_wvalid & core.s_axi_wready):
            m.d.sync += snoop_data.eq(self.s_axi_wdata)
        commit = core.s_axi_bvalid & self.s_axi_bready

        weight_base = Signal(w_addr_w)
        load_ptr = Signal(w_addr_w)
        x_mode = Signal(2)
        in_features = Signal(16, init=1)
        k = Signal(16)  # index of the next beat within the pass
        replaying = Signal()

        # ---- weight load stream (host DMA into card memory at model load) ----
        wmem = Memory(shape=unsigned(self.word_w), depth=self.weight_words, init=[])
        m.submodules.wmem = wmem
        w_wr = wmem.write_port()
        w_rd = wmem.read_port(domain="sync")
        m.d.comb += [
            self.s_axis_load_tready.eq(1),
            w_wr.en.eq(self.s_axis_load_tvalid),
            w_wr.addr.eq(load_ptr),
            w_wr.data.eq(self.s_axis_load_tdata),
        ]
        with m.If(self.s_axis_load_tvalid):
            m.d.sync += load_ptr.eq(load_ptr + 1)

        # ---- activation buffer (record / replay) ----
        xmem = Memory(shape=unsigned(16), depth=self.x_depth, init=[])
        m.submodules.xmem = xmem
        x_wr = xmem.write_port()
        x_rd = xmem.read_port(domain="sync")

        # ---- source: host beats, or replayed ones ----
        src_valid = Signal()
        src_x = Signal(16)
        src_last = Signal()
        m.d.comb += [
            src_valid.eq(Mux(replaying, 1, self.s_axis_tvalid & (x_mode != X_MODE_REPLAY))),
            src_x.eq(self.s_axis_tdata[0:16]),
            src_last.eq(Mux(replaying, k + 1 >= in_features, self.s_axis_tlast)),
        ]

        # ---- output stage feeding the core; both memories are read at the
        # edge a beat is captured, so their data lines up with that beat ----
        out_valid = Signal()
        out_last = Signal()
        out_x = Signal(16)
        out_from_replay = Signal()
        load = Signal()
        take = Signal()
        m.d.comb += [
            load.eq(~out_valid | core.s_axis_tready),
            take.eq(load & src_valid),
            self.s_axis_tready.eq(load & ~replaying & (x_mode != X_MODE_REPLAY)),
            w_rd.en.eq(load),
            w_rd.addr.eq(weight_base + k),
            x_rd.en.eq(load),
            x_rd.addr.eq(k[:x_addr_w]),
            x_wr.en.eq(take & ~replaying & (x_mode == X_MODE_RECORD)),
            x_wr.addr.eq(k[:x_addr_w]),
            x_wr.data.eq(src_x),
            core.s_axis_tvalid.eq(out_valid),
            core.s_axis_tlast.eq(out_last),
            core.s_axis_tdata.eq(Cat(Mux(out_from_replay, x_rd.data, out_x), w_rd.data)),
        ]
        with m.If(load):
            m.d.sync += [
                out_valid.eq(src_valid),
                out_last.eq(src_last),
                out_x.eq(src_x),
                out_from_replay.eq(replaying),
            ]
        with m.If(take):
            m.d.sync += k.eq(Mux(src_last, 0, k + 1))
            with m.If(replaying & src_last):
                m.d.sync += replaying.eq(0)

        # Register writes land after the core's own (at the response handshake)
        # and win over the counter updates above.
        with m.If(commit):
            with m.Switch(snoop_addr[0:8]):
                with m.Case(REG_WEIGHT_BASE):
                    m.d.sync += [weight_base.eq(snoop_data), k.eq(0)]
                with m.Case(REG_LOAD_ADDR):
                    m.d.sync += load_ptr.eq(snoop_data)
                with m.Case(REG_X_MODE):
                    m.d.sync += [
                        x_mode.eq(snoop_data[0:2]),
                        k.eq(0),
                        replaying.eq(snoop_data[0:2] == X_MODE_REPLAY),
                    ]
                with m.Case(REG_IN_FEATURES):
                    m.d.sync += in_features.eq(snoop_data[0:16])

        # ---- results pass straight through ----
        m.d.comb += [
            self.m_axis_tdata.eq(core.m_axis_tdata),
            self.m_axis_tvalid.eq(core.m_axis_tvalid),
            self.m_axis_tlast.eq(core.m_axis_tlast),
            core.m_axis_tready.eq(self.m_axis_tready),
        ]
        return m
