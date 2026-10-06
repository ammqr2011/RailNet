"""Every tile keeps its own copy of the activation through synthesis (hardware/rtl/synth_attrs.py).

The broadcaster drives every tile's activation input from one register, so the grid's and
the tiles' activation registers hold the same bits, and Yosys merges identical flip-flops:
in the 12-tile card's netlist every tile's x_q / x_d and every lane's r1_x were one net, one
register feeding all 36 lanes' adders across the device (the Artix-7 card's critical path).
Two tiles fed alike, as the broadcaster feeds them: without the LOCAL_COPY marks they merge;
with them and YOSYS_KEEP_LOCAL_COPIES before synthesis, each tile keeps its own.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

pytest.importorskip("amaranth")

from amaranth import Elaboratable, Module, Signal, signed  # noqa: E402
from amaranth.back import rtlil  # noqa: E402

import hardware.rtl.bf16w_tile as tile_mod  # noqa: E402
import hardware.rtl.grid as grid_mod  # noqa: E402
from hardware.rtl.synth_attrs import YOSYS_KEEP_LOCAL_COPIES  # noqa: E402

YOSYS = shutil.which("yowasp-yosys") or shutil.which("yosys")


class _FedAlike(Elaboratable):
    """Two exact tiles (registered terms and accumulator writes, as placed) whose activation
    and valid inputs come from one signal."""

    def __init__(self):
        self.grid = grid_mod.RailNetGrid(
            num_tiles=2,
            rails=8,
            codebook_depth=16,
            datapath="bf16w",
            codebook_banks=1,
            term_reg=True,
            rmw_reg=True,
        )
        self.x = Signal(signed(tile_mod.ACT_W))
        self.valid = Signal()

    def elaborate(self, platform):
        m = Module()
        m.submodules.grid = g = self.grid
        for i in range(2):
            m.d.comb += [
                getattr(g, f"in_x_{i}").eq(self.x),
                getattr(g, f"in_valid_{i}").eq(self.valid),
            ]
        return m


def _nets(tmp_path, monkeypatch, marked: bool) -> dict:
    if not marked:
        monkeypatch.setattr(grid_mod, "LOCAL_COPY", {})
        monkeypatch.setattr(tile_mod, "LOCAL_COPY", {})
    top = _FedAlike()
    ports = [top.x, top.valid] + [
        getattr(top.grid, n)
        for n in top.grid.signature.members
        if not n.startswith(("in_x_", "in_valid_"))
    ]
    name = "marked" if marked else "plain"
    (tmp_path / f"{name}.il").write_text(rtlil.convert(top, name="top", ports=ports))
    keep = YOSYS_KEEP_LOCAL_COPIES + "; " if marked else ""
    script = f"read_rtlil {name}.il; {keep}synth -flatten -top top; write_json {name}.json"
    subprocess.run([YOSYS, "-q", "-p", script], cwd=tmp_path, check=True, capture_output=True)
    nets = json.loads((tmp_path / f"{name}.json").read_text())["modules"]["top"]["netnames"]
    return {w: nets[f"grid.{w}"]["bits"] for w in ("tile_0.x_d", "tile_1.x_d")} | {
        w: nets[f"grid.{w}"]["bits"] for w in ("tile_0.lane0.r1_x", "tile_1.lane0.r1_x")
    }


@pytest.mark.skipif(YOSYS is None, reason="needs yosys")
def test_each_tile_keeps_its_activation_registers(tmp_path, monkeypatch):
    marked = _nets(tmp_path, monkeypatch, marked=True)
    assert marked["tile_0.x_d"] != marked["tile_1.x_d"]
    assert marked["tile_0.lane0.r1_x"] != marked["tile_1.lane0.r1_x"]
    plain = _nets(tmp_path, monkeypatch, marked=False)  # what the 12-tile card was
    assert plain["tile_0.x_d"] == plain["tile_1.x_d"]
    assert plain["tile_0.lane0.r1_x"] == plain["tile_1.lane0.r1_x"]


@pytest.mark.skipif(YOSYS is None, reason="needs yosys")
def test_the_exported_card_tells_vivado_to_keep_them(tmp_path):
    """The Verilog the board build hands Vivado (export_card_verilog) keeps every tile's
    registers, each declared with equivalent_register_removal = "no", which Vivado reads
    (Yosys's opt in the export would merge them without the keep step, and -noattr dropped
    the attribute)."""
    import re

    from hardware.rtl.export import export_card_verilog

    out = tmp_path / "card.v"
    export_card_verilog(
        out_path=str(out),
        num_tiles=2,
        rails=8,
        codebook_depth=16,
        x_depth=64,
        datapath="bf16w",
        codebook_banks=1,
        route_w=8,
        prog_port="onchip",
        term_reg=True,
        rmw_reg=True,
    )
    text = out.read_text()
    # declared reg, marked, the activation's width: the grid's x_q and the tile's x_d and
    # x_dd per tile (Yosys may name a register after another of its nets, e.g. the lane's x)
    marked = re.findall(
        r'\(\* equivalent_register_removal = "no" \*\)\s*\(\* keep = "true" \*\)\s*'
        r"reg (?:signed )?\[(\d+):0\] ",
        text,
    )
    assert marked == ["31"] * 6
