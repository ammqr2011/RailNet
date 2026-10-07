"""The OpenLane 2 configurations of the sky130 blocks (hardware/asic/ol2/*/config.json).

A macro's power hookup names nets and pins nothing checks before the PDN step, which only
warns: the SRAM tile's six macros once hung on ``vccd1`` / ``vssd1`` -- the macro's pin
names, not the design's nets -- and the PDN left all of them unpowered. These read the
configurations and the exported Verilog the way OpenLane will.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

OL2 = Path(__file__).resolve().parents[2] / "hardware" / "asic" / "ol2"
CONFIGS = sorted(OL2.glob("*/config.json"))


def _with_macros():
    return [p for p in CONFIGS if json.loads(p.read_text(encoding="utf-8")).get("MACROS")]


def test_configs_are_found():
    assert {p.parent.name for p in CONFIGS} >= {"stage_b_exact", "exact_tile", "exact_tile_sram"}


@pytest.mark.parametrize("path", _with_macros(), ids=lambda p: p.parent.name)
def test_macro_power_hookup_names_the_designs_nets(path):
    """Every placed macro instance has a PDN connection, to the design's power and ground
    nets (VPWR / VGND unless the configuration names others), by the macro's own pins."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    vdd_nets = set(cfg.get("VDD_NETS") or ["VPWR"])
    gnd_nets = set(cfg.get("GND_NETS") or ["VGND"])
    instances = {
        name: macro for macro, view in cfg["MACROS"].items() for name in view["instances"]
    }
    covered = set()
    for entry in cfg.get("PDN_MACRO_CONNECTIONS", []):
        pattern, vdd_net, gnd_net, vdd_pin, gnd_pin = entry.split()
        assert vdd_net in vdd_nets, f"{entry!r}: {vdd_net} is not a power net of the design"
        assert gnd_net in gnd_nets, f"{entry!r}: {gnd_net} is not a ground net of the design"
        hits = {name for name in instances if re.fullmatch(pattern, name)}
        assert hits, f"{entry!r} matches no placed macro instance"
        covered |= hits
        for name in hits:  # the pins are the macro's own (when its LEF is here)
            lef = path.parent / "macros" / f"{instances[name]}.lef"
            if lef.exists():
                text = lef.read_text(encoding="utf-8", errors="replace")
                for pin in (vdd_pin, gnd_pin):
                    assert re.search(rf"^\s*PIN {re.escape(pin)}\b", text, re.M), (
                        f"{instances[name]} has no pin {pin}"
                    )
    assert covered == set(instances), f"unpowered macros: {sorted(set(instances) - covered)}"


@pytest.mark.parametrize("path", _with_macros(), ids=lambda p: p.parent.name)
def test_placed_macro_instances_are_in_the_netlist(path):
    """``MACROS.*.instances`` names (``parent.leaf``) exist in the exported Verilog: the leaf
    instantiates the macro inside a module the top instantiates as ``parent``."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    top = cfg["DESIGN_NAME"]
    verilog = "\n".join(
        (path.parent / f.replace("dir::", "")).read_text(encoding="utf-8")
        for f in cfg["VERILOG_FILES"]
    )
    for macro, view in cfg["MACROS"].items():
        for name in view["instances"]:
            parent, leaf = name.rsplit(".", 1)
            module = re.search(
                rf"module \\{re.escape(top)}\.{re.escape(parent)} \(.*?endmodule",
                verilog,
                re.S,
            )
            assert module, f"{name}: no module for the instance {parent} of {top}"
            assert re.search(rf"\b{re.escape(macro)} {re.escape(leaf)} \(", module.group(0)), (
                f"{name}: {leaf} does not instantiate {macro}"
            )
