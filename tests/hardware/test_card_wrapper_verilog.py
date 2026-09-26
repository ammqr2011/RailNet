"""The board-facing Verilog: railnet_card_wrapper.v around the exported RailNetCardTop.

hardware/rtl/export.py --card writes railnet_card_top.v plus the widths the wrapper
must be given (railnet_card_top.json). Yosys elaborates the two together: every
wrapper connection must name a real port at its real width -- a width mismatch
is only a warning in Verilog ("Resizing cell port"), so the test fails on it --
and the result must pass ``check -assert`` (no undriven or multiply-driven nets).
This checks the integration contract, not behaviour: tests/hardware/
test_card_top_cosim.py runs the same RailNetCardTop through the PCIe driver.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hardware.rtl.export import elaborate_card_wrapper, export_card_verilog

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = ROOT / "hardware" / "fpga" / "railnet_card_wrapper.v"


def _elaborate(workdir: Path, params: dict) -> str:
    res = elaborate_card_wrapper(workdir, params, WRAPPER)
    assert res["rc"] == 0, res["log"][-3000:]
    return res["log"]


@pytest.mark.parametrize(
    "kw",
    [
        {"datapath": "int8", "rails": 16, "route_w": 8},
        {"datapath": "bf16w", "rails": 16, "route_w": 9, "lanes": 4, "codebook_banks": 1},
    ],
    ids=["int8", "bf16w"],
)
def test_card_wrapper_matches_the_exported_card_top(tmp_path, kw):
    params = export_card_verilog(
        out_path=str(tmp_path / "railnet_card_top.v"),
        num_tiles=4,
        codebook_depth=32,
        x_depth=64,
        prog_words=64,
        **kw,
    )
    assert (
        json.loads((tmp_path / "railnet_card_top.json").read_text())["LOAD_W"] == params["LOAD_W"]
    )
    log = _elaborate(tmp_path, params)
    assert "Resizing cell port" not in log, [ln for ln in log.splitlines() if "Resizing" in ln]


def test_a_wrong_wrapper_width_is_caught(tmp_path):
    params = export_card_verilog(
        out_path=str(tmp_path / "railnet_card_top.v"),
        num_tiles=4,
        rails=16,
        codebook_depth=32,
        x_depth=64,
        prog_words=64,
        route_w=8,
    )
    wrong = dict(params, LOAD_W=params["LOAD_W"] + 16)
    assert "Resizing cell port" in _elaborate(tmp_path, wrong)
