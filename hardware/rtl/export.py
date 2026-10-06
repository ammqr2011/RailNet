"""Export RailNet accelerator to synthesizable Verilog-2001.

Usage:
    python hardware/rtl/export.py [--tiles 4] [--out railnet_top.v]
    python hardware/rtl/export.py --dual-clock [--tiles 4] [--out railnet_dual_clk_top.v]
    python -m hardware.rtl.export --card [--datapath bf16w] [--route-w 16]   (railnet_card_top.v)
"""

import argparse
import contextlib
from pathlib import Path
import re


from hardware.rtl.synth_attrs import YOSYS_KEEP_LOCAL_COPIES
from hardware.rtl.top import RailNetTop


def export_verilog(
    num_tiles: int = 4,
    rails: int = 32,
    sram_macro: bool = False,
    out_path: str = "hardware/rtl/build/railnet_top.v",
):
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dut = RailNetTop(
        num_tiles=num_tiles,
        rails=rails,
        codebook_depth=64,
        route_depth=512,
        sram_macro=sram_macro,
    )

    ports = [
        # AXI4-Lite
        dut.s_axi_awaddr,
        dut.s_axi_awvalid,
        dut.s_axi_awready,
        dut.s_axi_wdata,
        dut.s_axi_wstrb,
        dut.s_axi_wvalid,
        dut.s_axi_wready,
        dut.s_axi_bresp,
        dut.s_axi_bvalid,
        dut.s_axi_bready,
        dut.s_axi_araddr,
        dut.s_axi_arvalid,
        dut.s_axi_arready,
        dut.s_axi_rdata,
        dut.s_axi_rresp,
        dut.s_axi_rvalid,
        dut.s_axi_rready,
        dut.irq,
        # AXI4-Stream In
        dut.s_axis_tdata,
        dut.s_axis_tvalid,
        dut.s_axis_tready,
        dut.s_axis_tlast,
        # AXI4-Stream Out
        dut.m_axis_tdata,
        dut.m_axis_tvalid,
        dut.m_axis_tready,
        dut.m_axis_tlast,
        # Programming
        dut.prog_tile_idx,
        dut.prog_route_en,
        dut.prog_route_addr,
        dut.prog_route_data,
        dut.prog_cb_en,
        dut.prog_cb_addr,
        dut.prog_cb_data,
        dut.prog_rail_en,
        dut.prog_rail_addr,
        dut.prog_rail_data,
    ]

    print(f"Converting RailNetTop ({num_tiles} tiles, {rails} rails) to RTLIL...")
    from amaranth.back import rtlil
    from yowasp_yosys import run_yosys

    il_text = rtlil.convert(dut, name="railnet_top", ports=ports)
    root = Path(__file__).resolve().parents[2]
    il_file = out_file.with_suffix(".il")
    with open(il_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(il_text)

    ys_file = out_file.with_suffix(".ys")
    il_rel = il_file.resolve().relative_to(root).as_posix()
    out_rel = out_file.resolve().relative_to(root).as_posix()
    ys_rel = ys_file.resolve().relative_to(root).as_posix()

    ys_script = (
        f"read_rtlil {il_rel}\n"
        f"hierarchy -top railnet_top\n"
        f"proc\n"
        f"opt\n"
        f"write_verilog -noattr {out_rel}\n"
    )
    with open(ys_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(ys_script)

    print("Running yowasp-yosys to generate clean Verilog-2001...")
    run_yosys(["-q", "-s", ys_rel])

    if out_file.exists():
        v_code = out_file.read_text(encoding="utf-8")
        if sram_macro:
            v_code = re.sub(
                r"(\s*)(sky130_sram_1kbyte_1rw1r_8x1024_8\s+route_sram_)",
                r"\1(* keep = 1 *)\n\1\2",
                v_code,
            )
            out_file.write_text(v_code, encoding="utf-8")
        print(
            f"Successfully generated synthesizable Verilog: {out_file.resolve()} ({len(v_code):,} chars, {v_code.count(chr(10))} lines)"
        )
        return out_file
    raise RuntimeError(f"Failed to generate {out_file}")


def export_dual_clock_verilog(
    num_tiles: int = 4,
    rails: int = 32,
    out_path: str = "hardware/rtl/build/railnet_dual_clk_top.v",
):
    """Export RailNetDualClockTop (host_clk + core_clk) to Verilog."""
    from amaranth import ClockSignal, ResetSignal
    from hardware.rtl.cdc import RailNetDualClockTop

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dut = RailNetDualClockTop(
        num_tiles=num_tiles,
        rails=rails,
        codebook_depth=64,
        route_depth=512,
        fifo_depth=32,
    )

    ports = [
        # Clock and Reset (exported as top-level ports)
        ClockSignal("host"),
        ResetSignal("host"),
        ClockSignal("core"),
        ResetSignal("core"),
        # AXI4-Lite
        dut.s_axi_awaddr,
        dut.s_axi_awvalid,
        dut.s_axi_awready,
        dut.s_axi_wdata,
        dut.s_axi_wstrb,
        dut.s_axi_wvalid,
        dut.s_axi_wready,
        dut.s_axi_bresp,
        dut.s_axi_bvalid,
        dut.s_axi_bready,
        dut.s_axi_araddr,
        dut.s_axi_arvalid,
        dut.s_axi_arready,
        dut.s_axi_rdata,
        dut.s_axi_rresp,
        dut.s_axi_rvalid,
        dut.s_axi_rready,
        dut.irq,
        # AXI4-Stream
        dut.s_axis_tdata,
        dut.s_axis_tvalid,
        dut.s_axis_tready,
        dut.s_axis_tlast,
        dut.m_axis_tdata,
        dut.m_axis_tvalid,
        dut.m_axis_tready,
        dut.m_axis_tlast,
        # Programming
        dut.prog_tile_idx,
        dut.prog_route_en,
        dut.prog_route_addr,
        dut.prog_route_data,
        dut.prog_cb_en,
        dut.prog_cb_addr,
        dut.prog_cb_data,
        dut.prog_rail_en,
        dut.prog_rail_addr,
        dut.prog_rail_data,
    ]

    top_name = "railnet_dual_clk_top"
    print(
        f"Converting RailNetDualClockTop ({num_tiles} tiles, {rails} rails, dual-clock) to RTLIL..."
    )
    from amaranth.back import rtlil
    from yowasp_yosys import run_yosys

    il_text = rtlil.convert(dut, name=top_name, ports=ports)
    root = Path(__file__).resolve().parents[2]
    il_file = out_file.with_suffix(".il")
    with open(il_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(il_text)

    ys_file = out_file.with_suffix(".ys")
    il_rel = il_file.resolve().relative_to(root).as_posix()
    out_rel = out_file.resolve().relative_to(root).as_posix()
    ys_rel = ys_file.resolve().relative_to(root).as_posix()

    ys_script = (
        f"read_rtlil {il_rel}\n"
        f"hierarchy -top {top_name}\n"
        f"proc\n"
        f"opt\n"
        f"write_verilog -noattr {out_rel}\n"
    )
    with open(ys_file, "w", encoding="utf-8", newline="\n") as f:
        f.write(ys_script)

    print("Running yowasp-yosys to generate clean Verilog-2001 (dual-clock)...")
    run_yosys(["-q", "-s", ys_rel])

    if out_file.exists():
        v_code = out_file.read_text(encoding="utf-8")
        print(
            f"Successfully generated dual-clock Verilog: {out_file.resolve()} ({len(v_code):,} chars, {v_code.count(chr(10))} lines)"
        )
        return out_file
    raise RuntimeError(f"Failed to generate {out_file}")


def export_card_verilog(
    out_path: str = "hardware/rtl/build/railnet_card_top.v",
    num_tiles: int = 4,
    rails: int = 32,
    codebook_depth: int = 256,
    weight_words: int = 1 << 20,
    x_depth: int = 2048,
    prog_words: int = 1024,
    datapath: str = "int8",
    lanes: int = 3,
    codebook_banks: int = 2,
    route_w: int = 16,
    fifo_depth: int = 32,
    prog_port: str = "external",
    fp16_rails: bool = False,
    overlap: bool = False,
    codebook_share: int = 1,
    route_code_short: int = 0,
    rail_share: bool = False,
    route_code_groups: int = 1,
    term_reg: bool = False,
    batch: int = 1,
    rmw_reg: bool = False,
) -> dict:
    """Export RailNetCardTop (host_clk + core_clk, DRAM weight port) to Verilog.

    This is the module ``hardware/fpga/railnet_card_wrapper.v`` instantiates. The
    widths that depend on the configuration are returned (and written next to the
    Verilog as JSON) so the wrapper's parameters can be set to match. By default
    each layer's rails and codebook are read from card DRAM too (``prog_port``), so
    the program store is as large as card memory. The JSON also holds ``hw_caps``, what
    the card's capability registers report to the driver (railnet/runtime/card_caps.py).
    """
    import json

    from amaranth import ClockSignal, ResetSignal
    from amaranth.back import rtlil
    from yowasp_yosys import run_yosys

    from hardware.rtl.card import RailNetCardTop

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    dut = RailNetCardTop(
        num_tiles=num_tiles,
        rails=rails,
        codebook_depth=codebook_depth,
        weight_words=weight_words,
        x_depth=x_depth,
        prog_words=prog_words,
        weight_port="external",
        fifo_depth=fifo_depth,
        datapath=datapath,
        lanes=lanes,
        codebook_banks=codebook_banks,
        route_w=route_w,
        prog_port=prog_port,
        fp16_rails=fp16_rails,
        overlap=overlap,
        codebook_share=codebook_share,
        route_code_short=route_code_short,
        rail_share=rail_share,
        route_code_groups=route_code_groups,
        term_reg=term_reg,
        batch=batch,
        rmw_reg=rmw_reg,
    )
    ports = [ClockSignal("host"), ResetSignal("host"), ClockSignal("core"), ResetSignal("core")]
    ports += [value for _path, _member, value in dut.signature.flatten(dut)]

    top_name = "railnet_card_top"
    print(f"Converting RailNetCardTop ({datapath}, {num_tiles} tiles, {rails} rails) to RTLIL...")
    il_file = out_file.with_suffix(".il")
    il_file.write_text(
        rtlil.convert(dut, name=top_name, ports=ports), encoding="utf-8", newline="\n"
    )
    ys_file = out_file.with_suffix(".ys")
    # The per-tile copies of the activation (synth_attrs.LOCAL_COPY) are kept through opt
    # (which would merge them) and written out with their attributes, which Vivado reads;
    # every other attribute (source locations, Amaranth's and Yosys's bookkeeping) is not.
    strip = " ".join(f"-remove {a}" for a in _INTERNAL_ATTRS)
    ys_file.write_text(
        f"read_rtlil {il_file.name}\n"
        f"{YOSYS_KEEP_LOCAL_COPIES}\n"
        f"hierarchy -top {top_name}\n"
        f"proc\n"
        f"opt\n"
        f"attrmap {strip}\n"
        f"attrmap -modattr {strip}\n"
        f"write_verilog {out_file.name}\n",
        encoding="utf-8",
        newline="\n",
    )
    out_file.unlink(missing_ok=True)  # never report a stale file as this run's output
    with contextlib.chdir(out_file.parent):  # yowasp-yosys sees only the working directory
        run_yosys(["-q", "-s", ys_file.name])
    if not out_file.exists():
        raise RuntimeError(f"Failed to generate {out_file}")

    params = {
        "LOAD_W": dut.load_w,
        "WORD_W": dut.word_w,
        "RESULT_W": len(dut.m_axis_tdata),
        "config": {
            "num_tiles": num_tiles,
            "rails": rails,
            "codebook_depth": codebook_depth,
            "weight_words": weight_words,
            "x_depth": x_depth,
            "prog_words": prog_words,
            "datapath": datapath,
            "lanes": lanes,
            "codebook_banks": codebook_banks,
            "route_w": route_w,
            "fifo_depth": fifo_depth,
            "prog_port": prog_port,
            "fp16_rails": fp16_rails,
            "overlap": overlap,
            "codebook_share": codebook_share,
            "route_code_short": route_code_short,
            "rail_share": rail_share,
            "route_code_groups": route_code_groups,
            "term_reg": term_reg,
            "batch": batch,
            "rmw_reg": rmw_reg,
        },
        "hw_caps": dut.hw_caps(),
    }
    out_file.with_suffix(".json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    v_code = out_file.read_text(encoding="utf-8")
    print(
        f"Generated {out_file.resolve()} ({v_code.count(chr(10))} lines); wrapper parameters: "
        f"LOAD_W={params['LOAD_W']} WORD_W={params['WORD_W']} RESULT_W={params['RESULT_W']}"
    )
    return params


# attributes the card's Verilog does not carry: where each line came from, and Amaranth's
# and Yosys's own bookkeeping
_INTERNAL_ATTRS = (
    "src",
    "generator",
    "top",
    "amaranth.hierarchy",
    "amaranth.decoding",
    "hdlname",
)
CARD_WRAPPER_V = Path(__file__).resolve().parents[1] / "fpga" / "railnet_card_wrapper.v"


def elaborate_card_wrapper(workdir, params: dict, wrapper=CARD_WRAPPER_V) -> dict:
    """Yosys-elaborate railnet_card_wrapper.v around ``workdir``/railnet_card_top.v
    (from ``export_card_verilog``) with the widths in ``params``.

    Every wrapper connection must name a real port at its real width: Verilog only
    warns on a width mismatch ("Resizing cell port"), so those are collected and count
    as a failure, as does ``check -assert`` (undriven or multiply-driven nets).
    """
    import shutil

    from yowasp_yosys import run_yosys

    workdir = Path(workdir)
    shutil.copy(wrapper, workdir / Path(wrapper).name)
    chparam = " ".join(f"-set {k} {params[k]}" for k in ("LOAD_W", "WORD_W", "RESULT_W"))
    (workdir / "card_wrapper_check.ys").write_text(
        "read_verilog railnet_card_top.v\n"
        f"read_verilog {Path(wrapper).name}\n"
        f"chparam {chparam} railnet_card_wrapper\n"
        "hierarchy -check -top railnet_card_wrapper\n"
        "proc\n"
        "opt_clean\n"
        "check -assert\n",
        encoding="utf-8",
        newline="\n",
    )
    log_file = workdir / "card_wrapper_check.log"
    log_file.unlink(missing_ok=True)
    with contextlib.chdir(workdir):  # yowasp-yosys sees only the working directory
        rc = run_yosys(["-q", "-l", log_file.name, "-s", "card_wrapper_check.ys"])
    log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
    mismatches = [ln.strip() for ln in log.splitlines() if "Resizing cell port" in ln]
    return {"rc": rc, "log": log, "width_mismatches": mismatches, "ok": rc == 0 and not mismatches}


def main():
    parser = argparse.ArgumentParser(description="Export RailNetTop to Verilog")
    parser.add_argument("--tiles", type=int, default=4, help="Number of compute tiles (default: 4)")
    parser.add_argument(
        "--rails", type=int, default=32, help="Number of shared rails (default: 32)"
    )
    parser.add_argument("--out", type=str, default=None, help="Output file path")
    parser.add_argument("--dual-clock", action="store_true", help="Export dual-clock CDC version")
    parser.add_argument(
        "--sram-macro",
        action="store_true",
        help="Instantiate sky130 SRAM macros instead of flip-flops",
    )
    parser.add_argument(
        "--card",
        action="store_true",
        help="Export RailNetCardTop (resident weights, DRAM port, CDC) for railnet_card_wrapper.v",
    )
    parser.add_argument(
        "--datapath", choices=("int8", "bf16w"), default="int8", help="--card: tile datapath"
    )
    parser.add_argument("--lanes", type=int, default=3, help="--card: route terms per weight")
    parser.add_argument(
        "--codebook-depth", type=int, default=256, help="--card: codebook entries per tile"
    )
    parser.add_argument(
        "--route-w", type=int, default=16, help="--card: route-id bits per tile in a weight word"
    )
    parser.add_argument("--codebook-banks", type=int, default=2, help="--card: 1 or 2")
    parser.add_argument("--fp16-rails", action="store_true", help="--card: FP16 rails too")
    parser.add_argument("--overlap", action="store_true", help="--card: overlapped passes")
    parser.add_argument(
        "--codebook-share", type=int, default=1, help="--card: tiles per codebook (1 or 2)"
    )
    parser.add_argument(
        "--route-code-short",
        type=int,
        default=0,
        help="--card: two-level coded weight stream, short codes of this many bits (0: off)",
    )
    parser.add_argument(
        "--rail-share", action="store_true", help="--card: one rail memory for every tile"
    )
    parser.add_argument(
        "--route-code-groups",
        type=int,
        default=1,
        help="--card, coded stream: one decoder per this many groups of tiles, own streams",
    )
    parser.add_argument(
        "--term-reg",
        action="store_true",
        help="--card, bf16w: register the decoded route terms before the lanes",
    )
    parser.add_argument(
        "--rmw-reg",
        action="store_true",
        help="--card, bf16w: each lane writes its accumulator a cycle after computing it",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="--card, bf16w: tokens per weight pass (B accumulators per rail, B-wide beats)",
    )
    parser.add_argument(
        "--exact-card",
        action="store_true",
        help="--card with the exact card as placed and routed (docs/RAILS.md): BF16 weights, "
        "256 rails, 3 lanes, 8,192-entry codebooks shared by pairs of tiles, one bank, "
        "13-bit route ids, FP16 rails, 10-bit short codes, one rail memory for every tile, "
        "registered route terms, a coded-stream decoder per 4 tiles",
    )
    args = parser.parse_args()

    if args.exact_card:
        args.card = True
        exact = dict(
            datapath="bf16w",
            rails=256,
            lanes=3,
            codebook_depth=8192,
            codebook_banks=1,
            route_w=13,
            fp16_rails=True,
            codebook_share=2,
            route_code_short=10,
            rail_share=True,
            term_reg=True,
            # a decoder per 4 tiles, each on its own stream (CLM-56: one for 12 tiles was
            # the 12-tile card's critical path)
            route_code_groups=args.tiles // 4 if args.tiles % 4 == 0 else 1,
        )
        for key, value in exact.items():
            setattr(args, key, value)
    if args.card:
        export_card_verilog(
            out_path=args.out or "hardware/rtl/build/railnet_card_top.v",
            num_tiles=args.tiles,
            rails=args.rails,
            codebook_depth=args.codebook_depth,
            datapath=args.datapath,
            lanes=args.lanes,
            route_w=args.route_w,
            codebook_banks=args.codebook_banks,
            fp16_rails=args.fp16_rails,
            overlap=args.overlap,
            codebook_share=args.codebook_share,
            route_code_short=args.route_code_short,
            rail_share=args.rail_share,
            route_code_groups=args.route_code_groups,
            term_reg=args.term_reg,
            batch=args.batch,
            rmw_reg=args.rmw_reg,
        )
    elif args.dual_clock:
        out = args.out or "hardware/rtl/build/railnet_dual_clk_top.v"
        export_dual_clock_verilog(num_tiles=args.tiles, rails=args.rails, out_path=out)
    else:
        out = args.out or "hardware/rtl/build/railnet_top.v"
        export_verilog(
            num_tiles=args.tiles, rails=args.rails, sram_macro=args.sram_macro, out_path=out
        )


if __name__ == "__main__":
    main()
