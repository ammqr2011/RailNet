"""The route table can be backed by real sky130 SRAM macros instead of flip-flops.

Why this matters: with the memories inferred as flip-flops, railnet_top is
317,850 cells / 2,309,721 um2 -- 9.4x the logic area -- the 4-tile design could
not be placed at all, and the single tile failed global routing with GRT-0119
"routing congestion too high". The 16b x 1024 route memories are the only
arrays in the design that fit a PDK macro cleanly, so wiring them to
sky130_sram_1kbyte_1rw1r_8x1024_8 pairs is the change that makes the design
physically realisable.

The macros have no simulation model in this repo, so the inferred-memory path
stays the default and every existing test keeps exercising it.

These tests emit RTLIL, not Verilog: Amaranth's Verilog backend shells out to a
Yosys binary that is not on PATH here (the repo uses yowasp-yosys), while RTLIL
is pure Python and still shows the instantiated cells and their connections.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("amaranth")

from amaranth.back import rtlil  # noqa: E402

from hardware.rtl.grid import RailNetGrid  # noqa: E402
from hardware.rtl.top import RailNetTop  # noqa: E402

MACRO = "sky130_sram_1kbyte_1rw1r_8x1024_8"


def _emit(**kwargs) -> str:
    return rtlil.convert(RailNetGrid(**kwargs), name="grid")


def _emit_top(**kwargs) -> str:
    return rtlil.convert(RailNetTop(**kwargs), name="top")


def test_default_path_instantiates_no_macro():
    """The default must stay simulatable: no foundry cell in the netlist."""
    assert MACRO not in _emit(num_tiles=1)


def test_macro_path_emits_two_macros_per_tile():
    """16-bit words need two 8-bit macros side by side."""
    assert _emit(num_tiles=1, sram_macro=True).count(MACRO) == 2
    assert _emit(num_tiles=2, sram_macro=True).count(MACRO) == 4


def test_macro_path_drives_both_ports():
    """Port 1 reads, port 0 writes: the 1RW1R macro is used as 1RW1R, not as
    two halves of one port."""
    rtl = _emit(num_tiles=1, sram_macro=True)
    for port in (
        "clk0",
        "csb0",
        "web0",
        "wmask0",
        "addr0",
        "din0",
        "clk1",
        "csb1",
        "addr1",
        "dout1",
    ):
        assert f"connect \\{port}" in rtl, f"macro port {port} is not connected"


def test_macro_write_ports_are_gated_by_route_wr_en():
    """csb0/web0 must be ~route_wr_en, not a stray constant or the wrong
    signal: test_macro_path_drives_both_ports above only checks that *some*
    net is connected to each port name, so it would keep passing even if a
    future edit tied csb0/web0 to the wrong source. Each macro half inverts
    route_wr_en once for csb0 and once for web0, so 2 macros x 2 ports = 4
    $not cells with A tied to \\route_wr_en."""
    rtl = _emit(num_tiles=1, sram_macro=True)
    assert rtl.count("connect \\A \\route_wr_en") == 4


def test_macro_read_port_is_always_selected():
    """Port 1 (csb1) must stay active-low-selected (tied to constant 0) on
    both macro halves so the tile can read every cycle; if this regressed to
    route_wr_en or a stray constant 1, the tile would silently stop reading
    routes and test_macro_path_drives_both_ports would not notice."""
    rtl = _emit(num_tiles=1, sram_macro=True)
    assert rtl.count("connect \\csb1 1'0") == 2


def test_read_data_is_split_into_two_distinct_nets():
    """A swapped or shared byte here would silently read wrong weights and no
    functional test would catch it, so pin that the halves are separate nets."""
    rtl = _emit(num_tiles=1, sram_macro=True)
    assert "route_dout_0_lo" in rtl
    assert "route_dout_0_hi" in rtl


def test_both_macro_instances_are_named_and_distinct():
    rtl = _emit(num_tiles=1, sram_macro=True)
    assert "route_sram_0_lo" in rtl
    assert "route_sram_0_hi" in rtl


def test_address_is_ten_bits_for_the_default_depth():
    """route_depth 512 double-banked is 1024 words: exactly ADDR_WIDTH=10."""
    grid = RailNetGrid(num_tiles=1, sram_macro=True)
    assert 2 * grid.route_depth == 1024


def test_macro_flag_is_off_by_default():
    assert RailNetGrid(num_tiles=1).sram_macro is False


def test_top_default_path_instantiates_no_macro():
    assert MACRO not in _emit_top(num_tiles=1)


def test_top_macro_path_instantiates_macros():
    assert _emit_top(num_tiles=1, sram_macro=True).count(MACRO) == 2
    assert _emit_top(num_tiles=2, sram_macro=True).count(MACRO) == 4


def test_top_macro_flag_is_off_by_default():
    assert RailNetTop(num_tiles=1).sram_macro is False


def test_export_verilog_keeps_macro_instances_from_being_optimized_out():
    """export_verilog's sram_macro=True branch regex-injects `(* keep = 1 *)`
    before each macro instance in the Yosys-generated Verilog text, so a
    downstream synthesis run's opt pass cannot prune or merge the two
    per-tile macros. That regex runs on the real `write_verilog -noattr`
    output, which the RTLIL-only tests above never exercise -- a Yosys
    version bump changing indentation/formatting could silently break the
    match and this is the only test that would catch it.

    out_path must stay under the repo root: export_verilog resolves it
    relative to the repo root internally, so a pytest tmp_path (elsewhere on
    disk) raises ValueError.
    """
    pytest.importorskip("yowasp_yosys")
    from hardware.rtl.export import export_verilog

    root = Path(__file__).resolve().parents[2]
    out_path = root / "hardware" / "rtl" / "build" / "test_sram_macro_export.v"
    try:
        out_file = export_verilog(num_tiles=1, sram_macro=True, out_path=str(out_path))
        v_code = out_file.read_text(encoding="utf-8")
        assert v_code.count(MACRO) == 2
        assert v_code.count("(* keep = 1 *)") == 2
    finally:
        for suffix in (".v", ".il", ".ys"):
            out_path.with_suffix(suffix).unlink(missing_ok=True)
