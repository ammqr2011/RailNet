"""The RailNet exact card on a PCIe board: SQRL Acorn CLE-215+ (Artix-7 XC7A200T), LiteX.

The card (``railnet_card_top``, exported by ``python -m hardware.rtl.export --exact-card``)
needs a PCIe endpoint, DMA and a DRAM controller around it (docs/CARD_INTERFACE.md section
6). This is that board top, built with LiteX: LitePCIe has a 7-series PCIe PHY (none for
ECP5), LiteDRAM drives the Acorn's DDR3, and litex_boards' ``sqrl_acorn`` target brings the
clocks and pins.

=====================  ===================================================================
BAR0 + 0x00000         the SoC's CSRs (LitePCIe DMA channels, the loader below, ...)
BAR0 + 0x10000         the card's registers (``s_axi``, 12-bit addresses; card_caps.py)
DMA0 reader (H2C)      activations: 32-bit words, down-converted from the DMA width
DMA0 writer (C2H)      results: 32-bit words, up-converted to the DMA width
DMA1 reader (H2C)      card memory load: ``word_w``-bit card words at ``stride`` bytes each,
                       written to DDR3 from word ``railnet_loader_base`` on (a CSR) upward
DDR3, read by the card ``w_req`` / ``w_resp``: a LiteDRAM native read port as wide as a
                       card-memory word's stride, in the card's own clock domain
MSI                    the card's ``irq`` next to the DMA interrupts
=====================  ===================================================================

The card's host side runs on ``sys`` (where LitePCIe's DMA streams are), its core on its own
PLL output (``--railnet-clk``, 75 MHz by default); the card crosses between them itself.

GENERATED, NOT BUILT: this writes the SoC's Verilog and Vivado script (``--build`` runs
Vivado, which this repository's environment does not have). No bitstream has been made and
no board has run it; ``tests/hardware/test_railnet_acorn.py`` checks that the gateware is
generated and that every card port is connected at its width.

    python -m hardware.rtl.export --exact-card --tiles 12 --out build/card/railnet_card_top.v
    python -m hardware.fpga.boards.railnet_acorn --card-verilog build/card/railnet_card_top.v

Needs LiteX, which is not a project dependency: ``pip install litex litedram litepcie
litex-boards`` and migen from git at a 2024 commit (``git+https://github.com/m-labs/migen@
6e3a9e1``): PyPI's migen 0.9.2 cannot name clock domains on Python 3.11, and migen's 2025
FIFOs use write-only memory ports that LiteX 2024.12's memory generator does not handle.
(Both install with ``SETUPTOOLS_USE_DISTUTILS=stdlib pip install --no-build-isolation``.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from migen import ClockDomain, ClockSignal, If, Instance, ResetSignal, Signal

from litex.gen import LiteXModule
from litex.soc.integration.builder import Builder
from litex.soc.integration.soc import SoCRegion
from litex.soc.interconnect import axi, stream
from litex.soc.interconnect.csr import CSRStatus, CSRStorage
from litex_boards.targets.sqrl_acorn import BaseSoC

CARD_BAR0_OFFSET = 0x10000  # the card's registers: BAR0 maps onto the CSR region and on
CARD_REGION_SIZE = 0x1000  # 12-bit AXI-Lite addresses


def stride_bits(word_w: int) -> int:
    """A card-memory word's footprint (railnet/runtime/card_dma.py stride_bytes, in bits)."""
    size = 4
    while size * 8 < word_w:
        size *= 2
    return size * 8


class CardMemoryLoader(LiteXModule):
    """Host DMA words into card memory: the DMA stream, converted to card-memory words of
    ``port.data_width`` bits, written to DDR3 from word ``base`` upward."""

    def __init__(self, port, sink_width: int):
        from litedram.frontend.dma import LiteDRAMDMAWriter

        self.sink = stream.Endpoint([("data", sink_width)])
        self.base = CSRStorage(32, description="card-memory word address of the next word")
        self.words = CSRStatus(32, description="words written since base was set")

        conv = stream.Converter(sink_width, port.data_width)
        writer = LiteDRAMDMAWriter(port, fifo_depth=16)
        self.submodules += conv, writer
        addr = Signal(32)
        count = Signal(32)
        take = Signal()
        self.comb += [
            self.sink.connect(conv.sink),
            take.eq(conv.source.valid & writer.sink.ready),
            writer.sink.valid.eq(conv.source.valid),
            writer.sink.address.eq(addr),
            writer.sink.data.eq(conv.source.data),
            conv.source.ready.eq(writer.sink.ready),
            self.words.status.eq(count),
        ]
        self.sync += [
            If(self.base.re, addr.eq(self.base.storage), count.eq(0)).Elif(
                take, addr.eq(addr + 1), count.eq(count + 1)
            )
        ]


class RailNetAcornSoC(BaseSoC):
    """sqrl_acorn's BaseSoC (DDR3, clocks) with PCIe, two DMA channels and the card."""

    def __init__(self, card_verilog: str, card_params: dict, railnet_clk_freq=75e6, **kwargs):
        from litepcie.phy.s7pciephy import S7PCIEPHY

        kwargs.setdefault("cpu_type", None)
        kwargs.setdefault("with_uart", False)
        super().__init__(with_pcie=False, with_led_chaser=False, **kwargs)
        platform = self.platform
        word_w, load_w = int(card_params["WORD_W"]), int(card_params["LOAD_W"])
        result_w = int(card_params["RESULT_W"])
        stride = stride_bits(word_w)

        # The card's core clock.
        self.cd_railnet = ClockDomain()
        self.crg.pll.create_clkout(self.cd_railnet, railnet_clk_freq)

        # The card: host side on sys (the DMA streams), core on railnet.
        card = {
            name: Signal(width, name=f"card_{name}")
            for name, width in (
                ("s_axi_awaddr", 12),
                ("s_axi_awvalid", 1),
                ("s_axi_awready", 1),
                ("s_axi_wdata", 32),
                ("s_axi_wstrb", 4),
                ("s_axi_wvalid", 1),
                ("s_axi_wready", 1),
                ("s_axi_bresp", 2),
                ("s_axi_bvalid", 1),
                ("s_axi_bready", 1),
                ("s_axi_araddr", 12),
                ("s_axi_arvalid", 1),
                ("s_axi_arready", 1),
                ("s_axi_rdata", 32),
                ("s_axi_rresp", 2),
                ("s_axi_rvalid", 1),
                ("s_axi_rready", 1),
                ("irq", 1),
                ("s_axis_tdata", 32),
                ("s_axis_tvalid", 1),
                ("s_axis_tready", 1),
                ("s_axis_tlast", 1),
                ("m_axis_tdata", result_w),
                ("m_axis_tvalid", 1),
                ("m_axis_tready", 1),
                ("m_axis_tlast", 1),
                ("s_axis_load_tdata", load_w),
                ("s_axis_load_tvalid", 1),
                ("s_axis_load_tready", 1),
                ("w_req_addr", 32),
                ("w_req_valid", 1),
                ("w_req_ready", 1),
                ("w_resp_data", word_w),
                ("w_resp_valid", 1),
            )
        }
        outputs = {
            "s_axi_awready",
            "s_axi_wready",
            "s_axi_bresp",
            "s_axi_bvalid",
            "s_axi_arready",
            "s_axi_rdata",
            "s_axi_rresp",
            "s_axi_rvalid",
            "irq",
            "s_axis_tready",
            "m_axis_tdata",
            "m_axis_tvalid",
            "m_axis_tlast",
            "s_axis_load_tready",
            "w_req_addr",
            "w_req_valid",
        }
        self.specials += Instance(
            "railnet_card_top",
            i_host_clk=ClockSignal("sys"),
            i_host_rst=ResetSignal("sys"),
            i_core_clk=ClockSignal("railnet"),
            i_core_rst=ResetSignal("railnet"),
            **{("o_" if n in outputs else "i_") + n: s for n, s in card.items()},
        )
        platform.add_source(card_verilog)

        # PCIe: BAR0 onto the CSR region (and the card's registers after it), two DMAs.
        self.comb += platform.request("pcie_clkreq_n").eq(0)
        self.pcie_phy = S7PCIEPHY(
            platform, platform.request("pcie_x4"), data_width=128, bar0_size=0x20000
        )
        self.add_pcie(
            phy=self.pcie_phy, ndmas=2, address_width=64, msis={"RAILNET_CARD": card["irq"]}
        )
        platform.add_period_constraint(self.crg.cd_sys.clk, 1e9 / self.sys_clk_freq)

        # The card's registers: an AXI-Lite slave at BAR0 + CARD_BAR0_OFFSET.
        axil = axi.AXILiteInterface(data_width=32, address_width=32)
        self.bus.add_slave(
            name="railnet",
            slave=axil,
            region=SoCRegion(
                origin=self.mem_map["csr"] + CARD_BAR0_OFFSET,
                size=CARD_REGION_SIZE,
                cached=False,
            ),
        )
        self.comb += [
            card["s_axi_awaddr"].eq(axil.aw.addr[:12]),
            card["s_axi_awvalid"].eq(axil.aw.valid),
            axil.aw.ready.eq(card["s_axi_awready"]),
            card["s_axi_wdata"].eq(axil.w.data),
            card["s_axi_wstrb"].eq(axil.w.strb),
            card["s_axi_wvalid"].eq(axil.w.valid),
            axil.w.ready.eq(card["s_axi_wready"]),
            axil.b.resp.eq(card["s_axi_bresp"]),
            axil.b.valid.eq(card["s_axi_bvalid"]),
            card["s_axi_bready"].eq(axil.b.ready),
            card["s_axi_araddr"].eq(axil.ar.addr[:12]),
            card["s_axi_arvalid"].eq(axil.ar.valid),
            axil.ar.ready.eq(card["s_axi_arready"]),
            axil.r.data.eq(card["s_axi_rdata"]),
            axil.r.resp.eq(card["s_axi_rresp"]),
            axil.r.valid.eq(card["s_axi_rvalid"]),
            card["s_axi_rready"].eq(axil.r.ready),
        ]

        # DMA0: activations in, results out (32-bit words, little endian).
        dma_w = len(self.pcie_dma0.reader.source.data)
        act = stream.Converter(dma_w, 32)
        res = stream.Converter(32, dma_w)
        self.submodules += act, res
        self.comb += [
            self.pcie_dma0.reader.source.connect(act.sink),
            card["s_axis_tdata"].eq(act.source.data),
            card["s_axis_tvalid"].eq(act.source.valid),
            card["s_axis_tlast"].eq(act.source.last),
            act.source.ready.eq(card["s_axis_tready"]),
            res.sink.data.eq(card["m_axis_tdata"][:32]),
            res.sink.valid.eq(card["m_axis_tvalid"]),
            res.sink.last.eq(card["m_axis_tlast"]),
            card["m_axis_tready"].eq(res.sink.ready),
            res.source.connect(self.pcie_dma0.writer.sink),
            # programs live in card memory (prog_port="external"): no load stream
            card["s_axis_load_tvalid"].eq(0),
            card["s_axis_load_tdata"].eq(0),
        ]

        # DMA1: the host's card-memory load, into DDR3.
        load_port = self.sdram.crossbar.get_port(mode="write", data_width=stride)
        self.railnet_loader = CardMemoryLoader(load_port, dma_w)
        self.comb += self.pcie_dma1.reader.source.connect(self.railnet_loader.sink)

        # The card's weight/program reads: a native read port, stride bits wide, in the card's
        # clock domain; responses come back in order, as the card requires.
        read_port = self.sdram.crossbar.get_port(
            mode="read", data_width=stride, clock_domain="railnet"
        )
        self.comb += [
            read_port.cmd.valid.eq(card["w_req_valid"]),
            read_port.cmd.we.eq(0),
            read_port.cmd.last.eq(1),
            read_port.cmd.addr.eq(card["w_req_addr"][: len(read_port.cmd.addr)]),
            card["w_req_ready"].eq(read_port.cmd.ready),
            card["w_resp_data"].eq(read_port.rdata.data[:word_w]),
            card["w_resp_valid"].eq(read_port.rdata.valid),
            read_port.rdata.ready.eq(1),  # the card never holds a response off
        ]
        self.add_constant("RAILNET_CARD_BAR0_OFFSET", CARD_BAR0_OFFSET)
        self.add_constant("RAILNET_CARD_WORD_W", word_w)
        self.add_constant("RAILNET_CARD_STRIDE_BITS", stride)


def _ip_stub(soc, module: str) -> str:
    """A Verilog black box for a vendor IP the SoC instantiates (its ports, directions and
    widths as the SoC connects them), so that Yosys can check the rest of the design."""
    from migen import Instance

    def specials(mod):  # every special of a module and its submodules
        yield from mod._fragment.specials
        for _name, sub in mod._submodules:
            yield from specials(sub)

    inst = next(s for s in specials(soc) if isinstance(s, Instance) and s.of == module)
    decls = []
    for item in inst.items:
        if isinstance(item, (Instance.Input, Instance.Output, Instance.InOut)):
            kind = {Instance.Input: "input", Instance.Output: "output", Instance.InOut: "inout"}[
                type(item)
            ]
            n = len(item.expr)
            decls.append(f"  {kind} {'[' + str(n - 1) + ':0] ' if n > 1 else ''}{item.name}")
    return f"(* blackbox *)\nmodule {module}(\n" + ",\n".join(decls) + "\n);\nendmodule\n"


def check_elaboration(soc, gateware_dir, card_verilog) -> dict:
    """Yosys-elaborate the generated board top with the card: every module resolves (7-series
    primitives from Yosys' cell library, the PCIe IP as a black box), and every card port is
    connected at its own width (a mismatch is only a Verilog warning, so it counts here)."""
    import contextlib
    import shutil

    from yowasp_yosys import run_yosys

    gw = Path(gateware_dir)
    top = soc.platform.name
    shutil.copy(card_verilog, gw / "railnet_card_top.v")
    (gw / "pcie_s7_stub.v").write_text(_ip_stub(soc, "pcie_s7"), encoding="utf-8")
    (gw / "check_railnet.ys").write_text(
        "read_verilog -lib +/xilinx/cells_sim.v\n"
        "read_verilog -lib +/xilinx/cells_xtra.v\n"
        "read_verilog -lib pcie_s7_stub.v\n"
        "read_verilog railnet_card_top.v\n"
        f"read_verilog {top}.v\n"
        f"hierarchy -check -top {top}\n"
        "select -assert-count 1 t:railnet_card_top\n",
        encoding="utf-8",
    )
    log = gw / "check_railnet.log"
    log.unlink(missing_ok=True)
    with contextlib.chdir(gw):
        try:
            rc = run_yosys(["-q", "-l", log.name, "-s", "check_railnet.ys"])
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    resized = [ln.strip() for ln in text.splitlines() if "Resizing cell port" in ln]
    return {
        "rc": rc,
        "card_width_mismatches": [ln for ln in resized if "railnet_card_top" in ln],
        "other_width_warnings": len(resized),
        "errors": [ln.strip() for ln in text.splitlines() if ln.startswith("ERROR")],
        "ok": rc == 0 and not any("railnet_card_top" in ln for ln in resized),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--card-verilog", required=True, help="railnet_card_top.v (export.py)")
    ap.add_argument(
        "--card-json", default=None, help="its railnet_card_top.json (default: next to it)"
    )
    ap.add_argument("--railnet-clk", type=float, default=75e6)
    ap.add_argument("--output-dir", default="hardware/fpga/build/railnet_acorn")
    ap.add_argument("--build", action="store_true", help="run Vivado (not available here)")
    args = ap.parse_args()
    card_v = Path(args.card_verilog).resolve()
    params = json.loads(
        Path(args.card_json or card_v.with_suffix(".json")).read_text(encoding="utf-8")
    )
    soc = RailNetAcornSoC(str(card_v), params, railnet_clk_freq=args.railnet_clk)
    builder = Builder(soc, output_dir=args.output_dir, compile_software=False)
    builder.build(run=args.build)
    check = check_elaboration(soc, Path(args.output_dir) / "gateware", card_v)
    print(json.dumps(check, indent=2))
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
