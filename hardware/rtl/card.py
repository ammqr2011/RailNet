"""The card top-level: the resident-weight accelerator behind a PCIe-clock boundary.

``RailNetCardTop`` is what a board integration instantiates: the host-facing
interfaces a PCIe endpoint + DMA engine (LitePCIe, Xilinx XDMA) drives, in the
PCIe clock domain (``host``), and the whole accelerator -- ``ResidentWeightTop``
with its card weight memory, programming engine, layer sequencer and tile grid,
INT8 or BF16-weight -- in its own clock domain (``core``). Every crossing is a
Gray-coded asynchronous FIFO (hardware/rtl/cdc.py):

* AXI4-Lite CSR (BAR0)             host -> core -> host   ``AxiLiteCDCBridge``
* activations  (H2C AXI4-Stream)   host -> core           ``AxisCDCFIFO``
* model load   (H2C AXI4-Stream)   host -> core           ``AxisCDCFIFO``
* results      (C2H AXI4-Stream)   core -> host           ``AxisCDCFIFO``
* irq                              core -> host           two-flop synchronizer

A model-load DMA and the register writes that follow it travel through different
FIFOs, and a slow core can still be draining load words when a later write (say
REG_LOAD_TARGET back to the weight memory) arrives -- the last program words would
land in the weight memory. So the card holds off AXI-Lite writes, on the host side,
until the load FIFO is empty: every loaded word has reached card memory before the
next register changes. (A PCIe driver would otherwise need a read-back to order its
posted writes after the DMA; here the ordering is the hardware's job.) The gate
cannot deadlock: the resident top takes a load word every cycle, whatever its
registers say. Activation beats need no such gate: the core does not take them
until it is armed. Found by tests/hardware/test_card_top_cosim.py -- with the core
clock slower than the host's and no gate, every output was wrong.

With ``weight_port="external"`` the weight-memory read port (``w_req_*`` /
``w_resp_*``) is exposed in the core domain, for a DRAM controller; with
``"onchip"`` an on-chip memory stands in for it. The host-side port names are
the resident top's, so the PCIe driver runs unchanged against either -- which
is how tests/hardware/test_card_top_cosim.py drives it, with the two clocks at
different rates.

This replaces ``RailNetDualClockTop`` (which wraps the route-table core) as the
integration target; the PCIe endpoint, DMA engine and DRAM controller themselves
are board-dependent and not part of it.
"""

from __future__ import annotations

from amaranth import ClockDomain, DomainRenamer, Module, Signal, signed
from amaranth.lib import wiring
from amaranth.lib.cdc import FFSynchronizer
from amaranth.lib.wiring import In, Out

from hardware.rtl.axi import REG_CTRL
from hardware.rtl.cdc import AxiLiteCDCBridge, AxisCDCFIFO, AxisSkid
from hardware.rtl.int8_tile import ACC_W
from hardware.rtl.resident import ResidentWeightTop

_AXI = (
    "awaddr",
    "awvalid",
    "awready",
    "wdata",
    "wstrb",
    "wvalid",
    "wready",
    "bresp",
    "bvalid",
    "bready",
    "araddr",
    "arvalid",
    "arready",
    "rdata",
    "rresp",
    "rvalid",
    "rready",
)


class RailNetCardTop(wiring.Component):
    def __init__(self, fifo_depth: int = 32, **resident_kwargs):
        self.fifo_depth = fifo_depth
        self.core = ResidentWeightTop(**resident_kwargs)
        self.weight_port = self.core.weight_port
        # what the co-sim bridge and the driver read off the resident top
        self.act_w, self.load_w, self.word_w = self.core.act_w, self.core.load_w, self.core.word_w
        self.datapath, self.route_w = self.core.datapath, self.core.route_w
        self.hw_caps = self.core.hw_caps  # what its capability registers report
        ports = {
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
        if self.weight_port == "external":  # core domain, toward the DRAM controller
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

    def elaborate(self, platform):
        m = Module()
        m.domains += ClockDomain("host")
        m.domains += ClockDomain("core")
        core = DomainRenamer({"sync": "core"})(self.core)
        m.submodules.core = core

        # AXI4-Lite CSR, both directions; writes wait for the model-load FIFO to drain
        m.submodules.axi = axi = AxiLiteCDCBridge(host_domain="host", core_domain="core")
        load_pending = Signal()
        gated = {"awvalid", "awready", "wvalid", "wready"}
        for name in _AXI:
            if name in gated:
                continue
            host, inner = getattr(self, f"s_axi_{name}"), getattr(self.core, f"s_axi_{name}")
            h, c = getattr(axi, f"h_{name}"), getattr(axi, f"c_{name}")
            if name in (
                "awready",
                "wready",
                "bresp",
                "bvalid",
                "arready",
                "rdata",
                "rresp",
                "rvalid",
            ):
                m.d.comb += [host.eq(h), c.eq(inner)]
            else:
                m.d.comb += [h.eq(host), inner.eq(c)]
        for ch in ("aw", "w"):
            m.d.comb += [
                getattr(axi, f"h_{ch}valid").eq(getattr(self, f"s_axi_{ch}valid") & ~load_pending),
                getattr(self, f"s_axi_{ch}ready").eq(getattr(axi, f"h_{ch}ready") & ~load_pending),
                getattr(self.core, f"s_axi_{ch}valid").eq(getattr(axi, f"c_{ch}valid")),
                getattr(axi, f"c_{ch}ready").eq(getattr(self.core, f"s_axi_{ch}ready")),
            ]

        # activations and model load: host -> core; results: core -> host
        def crossing(name, width, w_domain, r_domain):
            fifo = AxisCDCFIFO(
                data_width=width, depth=self.fifo_depth, w_domain=w_domain, r_domain=r_domain
            )
            setattr(m.submodules, name, fifo)
            return fifo

        x = crossing("x_cdc", 32, "host", "core")
        # a register slice between the crossing's read side and the core: the core's ready
        # (which an abort gates) no longer drives the crossing's read pointer in its cycle
        m.submodules.x_skid = xs = DomainRenamer({"sync": "core"})(AxisSkid(32))
        m.d.comb += [
            x.w_tdata.eq(self.s_axis_tdata),
            x.w_tvalid.eq(self.s_axis_tvalid),
            x.w_tlast.eq(self.s_axis_tlast),
            self.s_axis_tready.eq(x.w_tready),
            xs.i_data.eq(x.r_tdata),
            xs.i_valid.eq(x.r_tvalid),
            xs.i_last.eq(x.r_tlast),
            x.r_tready.eq(xs.i_ready),
            self.core.s_axis_tdata.eq(xs.o_data),
            self.core.s_axis_tvalid.eq(xs.o_valid),
            self.core.s_axis_tlast.eq(xs.o_last),
            xs.o_ready.eq(self.core.s_axis_tready),
        ]
        ld = crossing("load_cdc", self.load_w, "host", "core")
        m.d.comb += [
            ld.w_tdata.eq(self.s_axis_load_tdata),
            ld.w_tvalid.eq(self.s_axis_load_tvalid),
            ld.w_tlast.eq(0),
            self.s_axis_load_tready.eq(ld.w_tready),
            self.core.s_axis_load_tdata.eq(ld.r_tdata),
            self.core.s_axis_load_tvalid.eq(ld.r_tvalid),
            ld.r_tready.eq(self.core.s_axis_load_tready),
        ]
        # A write waits while a model-load word is in the crossing. The hold is a register
        # -- the FIFO's level comes from the Gray-code arithmetic, and as one path with the
        # AXI bridge's state it was the host clock's critical path on the 12-tile card
        # (99.97 MHz for 100); the 14-tile card's (98.79 MHz) was the load stream's valid,
        # ORed in after the register -- so it holds writes a cycle longer at the end of a
        # load, and a write that arrives in the very cycle a load's first word does is not
        # held. That needs a host that writes a register while its own load is still being
        # sent, which no driver here does: the board streams no model load (card memory is
        # written through the DMA loader, s_axis_load idle), and the simulated cards'
        # bridges send the whole load before the next write.
        m.d.host += load_pending.eq((ld.w_level != 0) | self.s_axis_load_tvalid)
        y = crossing("y_cdc", ACC_W, "core", "host")
        # An abort (a write of CTRL bit 1) drops the results the core sends from then on
        # (ResidentWeightTop), but those already in the crossing would reach the host as the
        # next dispatch's first. They are dropped here, from the abort's write response until
        # the response to the host's next write -- which the core holds until its abort is
        # over, so no result of the aborted layer is still to come -- and the crossing is empty.
        w_addr, w_data = Signal(8), Signal(32)
        with m.If(self.s_axi_awvalid & self.s_axi_awready):
            m.d.host += w_addr.eq(self.s_axi_awaddr[0:8])
        with m.If(self.s_axi_wvalid & self.s_axi_wready):
            m.d.host += w_data.eq(self.s_axi_wdata)
        b_done = self.s_axi_bvalid & self.s_axi_bready
        dropping, written = Signal(), Signal()  # written: a write after the abort's is done
        with m.If(b_done & (w_addr == REG_CTRL) & w_data[1]):
            m.d.host += [dropping.eq(1), written.eq(0)]
        with m.Elif(dropping):
            with m.If(b_done):
                m.d.host += written.eq(1)
            with m.If((written | b_done) & ~y.r_tvalid):
                m.d.host += dropping.eq(0)
        m.d.comb += [
            y.w_tdata.eq(self.core.m_axis_tdata),
            y.w_tvalid.eq(self.core.m_axis_tvalid),
            y.w_tlast.eq(self.core.m_axis_tlast),
            self.core.m_axis_tready.eq(y.w_tready),
            self.m_axis_tdata.eq(y.r_tdata),
            self.m_axis_tvalid.eq(y.r_tvalid & ~dropping),
            self.m_axis_tlast.eq(y.r_tlast),
            y.r_tready.eq(self.m_axis_tready | dropping),
        ]
        m.submodules.irq_sync = FFSynchronizer(self.core.irq, self.irq, o_domain="host")

        if self.weight_port == "external":
            m.d.comb += [
                self.w_req_addr.eq(self.core.w_req_addr),
                self.w_req_valid.eq(self.core.w_req_valid),
                self.core.w_req_ready.eq(self.w_req_ready),
                self.core.w_resp_data.eq(self.w_resp_data),
                self.core.w_resp_valid.eq(self.w_resp_valid),
            ]
        return m


__all__ = ["RailNetCardTop"]
