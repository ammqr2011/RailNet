"""Automated FPGA Synthesis & Place-and-Route (P&R) Engine for RailNet (GATE 2 Hardened).

Executes physical FPGA implementation for RailNet across low-cost targets:
1. Lattice ECP5-85F (100% open-source toolchain: Yosys + nextpnr-ecp5)
2. QMTech Xilinx Artix-7 XC7A35T / XC7A100T (Vivado batch mode or Yosys synth_xilinx)

Board-facing flow (``--with-wrapper``): the card's wrapper
(hardware/fpga/railnet_card_wrapper.v) around the exported RailNetCardTop
(hardware/rtl/export.py --card), elaborated together in Yosys with a port-width
check; for Artix-7 a Vivado TCL script synthesizes it out of context (its AXI,
stream and DRAM ports meet a PCIe IP and a DRAM controller inside the FPGA, not
pins), or without Vivado Yosys synth_xilinx maps it. The card is placed on ECP5
by ``python -m hardware.fpga.pnr_harness --card`` (two clocks, LFSR stimulus).
The board pin files (qmtech_artix7_pcie.xdc, ecp5_versa.lpf) are for a board top
that adds the PCIe IP and clocking; it is not written, and their pin sites have
not been checked against the boards' schematics.

Legacy: ``--with-dual-clock`` adds RailNetDualClockTop, the route-table top behind
the CDC bridges (railnet_pcie_wrapper.v's core); the card replaced it.

Evidence tiers: SIMULATED (dry-run) vs SYNTHESIZED (tech-mapped, no timing) vs
PLACED & ROUTED (nextpnr or Vivado static timing). Nothing here is FPGA-MEASURED:
that tier requires a physical board, which this project does not have.

Outputs:
- hardware/fpga/build/* (netlists, P&R logs, TCL/YS scripts, bitstream configs)
- results/fpga_pnr_results.json (auditable physical timing and device utilization)
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from amaranth.back import rtlil

# Two independent packages: the rtl extra installs only Yosys, which is all the
# wrapper elaboration and the Artix-7 tech-mapping flow need; nextpnr-ecp5 is
# needed only for ECP5 place and route.
try:
    from yowasp_yosys import run_yosys

    HAVE_YOSYS = True
except ImportError:
    HAVE_YOSYS = False
try:
    from yowasp_nextpnr_ecp5 import run_nextpnr_ecp5

    HAVE_NEXTPNR_ECP5 = True
except ImportError:
    HAVE_NEXTPNR_ECP5 = False

from hardware.rtl.cdc import RailNetDualClockTop
from hardware.rtl.synth_attrs import YOSYS_KEEP_LOCAL_COPIES
from hardware.rtl.int8_tile import RailNetInt8Tile, StageBInt8
from hardware.rtl.tiles import StageABram
from hardware.rtl.top import RailNetTop

HAVE_YOWASP = HAVE_YOSYS and HAVE_NEXTPNR_ECP5  # the full ECP5 flow

BUILD = Path(__file__).resolve().parent / "build"
ROOT = Path(__file__).resolve().parents[2]
XDC_ARTIX7 = Path(__file__).resolve().parent / "qmtech_artix7_pcie.xdc"
LPF_ECP5 = Path(__file__).resolve().parent / "ecp5_versa.lpf"
CARD_WRAPPER_V = Path(__file__).resolve().parent / "railnet_card_wrapper.v"
LEGACY_WRAPPER_V = (
    Path(__file__).resolve().parent / "railnet_pcie_wrapper.v"
)  # route-table top; legacy
WRAPPER_V = CARD_WRAPPER_V
PLL_ECP5_V = Path(__file__).resolve().parent / "pll_ecp5.v"
CLK_WIZ_ARTIX7_V = Path(__file__).resolve().parent / "clk_wiz_artix7.v"


def parse_nextpnr_fmax(log_text: str) -> tuple[float | None, float | None]:
    """(post-route Fmax, post-placement estimate) in MHz from a nextpnr log.

    nextpnr reports timing twice: an estimate after placement, and the analysis
    of the routed design after "Routing complete". Only the second describes the
    design; the first can be off either way (measured here: 71.89 vs 88.44 MHz on
    the 8-tile grid). Until 2026-09-25 both parsers took the first report. The
    post-route value is None when the log has no routed report.
    """
    pattern = r"Max frequency for clock\s+['\$\w]+:\s*([\d\.]+)\s*MHz"
    head, sep, tail = log_text.partition("Routing complete")
    placed = re.findall(pattern, head)
    routed = re.findall(pattern, tail) if sep else []
    return (float(routed[-1]) if routed else None, float(placed[-1]) if placed else None)


def parse_nextpnr_clocks(log_text: str) -> dict[str, dict]:
    """Per-clock timing of a multi-clock design, from a nextpnr log.

    ``{clock net: {"post_route_mhz", "post_placement_mhz", "constraint_mhz", "pass"}}``;
    ``constraint_mhz`` / ``pass`` come from the routed report ("(PASS at 75.00 MHz)"),
    and are None when the log has none. Cross-domain paths are not in these figures:
    between unrelated clocks they go through the synchronizers of hardware/rtl/cdc.py.
    """
    pattern = r"Max frequency for clock\s+'([^']+)':\s*([\d\.]+)\s*MHz\s*\((PASS|FAIL) at\s*([\d\.]+)\s*MHz\)"
    head, sep, tail = log_text.partition("Routing complete")
    clocks: dict[str, dict] = {}
    for name, mhz, _verdict, _target in re.findall(pattern, head):
        clocks.setdefault(name, {"post_route_mhz": None, "constraint_mhz": None, "pass": None})
        clocks[name]["post_placement_mhz"] = float(mhz)
    for name, mhz, verdict, target in re.findall(pattern, tail) if sep else []:
        clocks.setdefault(name, {"post_placement_mhz": None})
        clocks[name].update(
            post_route_mhz=float(mhz), constraint_mhz=float(target), **{"pass": verdict == "PASS"}
        )
    return clocks


def parse_nextpnr_critical_paths(
    log_text: str, routed_marker: str = "Routing complete"
) -> dict[str, dict]:
    """Each clock's critical path in the routed design, from a nextpnr log:
    ``{clock net: {"total_ns", "logic_ns", "routing_ns", "source", "sink"}}`` (source and
    sink: the path's first and last cell). Empty when the log has no routed report
    (``routed_marker``: the line after which it comes; nextpnr-xilinx has its own)."""
    _head, sep, tail = log_text.partition(routed_marker)
    paths: dict[str, dict] = {}
    if not sep:
        return paths
    blocks = re.split(r"Critical path report for ", tail)[1:]
    for block in blocks:
        m = re.match(r"clock '([^']+)'", block)
        split = re.search(r"([\d.]+) ns logic, ([\d.]+) ns routing", block)
        if not m or not split:
            continue  # cross-domain paths go through the card's synchronizers
        cells = re.findall(r"(?:Source|Sink) (\S+)", block[: split.start()])
        logic, routing = float(split.group(1)), float(split.group(2))
        paths[m.group(1)] = {
            "total_ns": round(logic + routing, 2),
            "logic_ns": logic,
            "routing_ns": routing,
            "source": cells[0].rsplit(".", 1)[0] if cells else None,
            "sink": cells[-1].rsplit(".", 1)[0] if cells else None,
            # the first cell on the path with a design name (synthesis names some $auto$...)
            "through": next((c.rsplit(".", 1)[0] for c in cells if not c.startswith("$")), None),
        }
    return paths


def _derive_pnr_status(pnr_exit_code: int, pnr_errors: list[str], routed_success: bool) -> str:
    """Classify a P&R run.

    A non-zero tool exit, any ERROR line, or a log that never reports routing
    completion all mean the design did not route — so no timing or utilisation
    number parsed from that log describes anything.
    """
    if pnr_exit_code != 0 or pnr_errors or not routed_success:
        return "PNR_FAILED"
    return "PNR_COMPLETED"


def _validate_xdc(xdc_path: Path) -> dict:
    """Validate XDC contains required PCIe constraints (PERST, REFCLK, CDC)."""
    res = {
        "exists": xdc_path.exists(),
        "has_perst": False,
        "has_refclk": False,
        "has_cdc": False,
        "has_sys_clk": False,
        "warnings": [],
    }
    if not res["exists"]:
        res["warnings"].append(f"XDC not found: {xdc_path}")
        return res
    try:
        txt = xdc_path.read_text(encoding="utf-8")
        res["has_perst"] = "pcie_rst_n" in txt or "PERST" in txt
        res["has_refclk"] = "pcie_refclk" in txt
        res["has_cdc"] = "set_clock_groups" in txt and "asynchronous" in txt
        res["has_sys_clk"] = "sys_clk" in txt or "pcie_clk" in txt
        if not res["has_perst"]:
            res["warnings"].append("XDC missing PERST# pin (pcie_rst_n)")
        if not res["has_refclk"]:
            res["warnings"].append("XDC missing PCIe REFCLK (pcie_refclk_p/n)")
        if not res["has_cdc"]:
            res["warnings"].append("XDC missing CDC set_clock_groups -asynchronous for host<->core")
        if not res["has_sys_clk"]:
            res["warnings"].append("XDC missing sys_clk / pcie_clk period constraint")
    except Exception as e:
        res["warnings"].append(f"XDC read error: {e}")
    return res


def _validate_lpf(lpf_path: Path) -> dict:
    """Validate LPF contains required ECP5 constraints."""
    res = {"exists": lpf_path.exists(), "has_core_clk": False, "has_cdc": False, "warnings": []}
    if not res["exists"]:
        res["warnings"].append(f"LPF not found: {lpf_path}")
        return res
    try:
        txt = lpf_path.read_text(encoding="utf-8")
        res["has_core_clk"] = "FREQUENCY" in txt and "core_clk" in txt
        res["has_cdc"] = "BLOCK ASYNCPATHS" in txt or "ASYNCPATHS" in txt
        # Any clock constraint will do: a single-clock design (the P&R harness)
        # constrains its one clock port, not a net named core_clk.
        if "FREQUENCY" not in txt:
            res["warnings"].append("LPF has no FREQUENCY constraint")
    except Exception as e:
        res["warnings"].append(f"LPF read error: {e}")
    return res


def _validate_pll() -> dict:
    """Validate PLL stubs exist for ECP5 and Artix-7."""
    res = {
        "pll_ecp5_exists": PLL_ECP5_V.exists(),
        "clk_wiz_artix7_exists": CLK_WIZ_ARTIX7_V.exists(),
        "warnings": [],
    }
    if not res["pll_ecp5_exists"]:
        res["warnings"].append(f"PLL ECP5 stub not found: {PLL_ECP5_V}")
    if not res["clk_wiz_artix7_exists"]:
        res["warnings"].append(f"CLK WIZ Artix-7 stub not found: {CLK_WIZ_ARTIX7_V}")
    # Check content
    for p, key in [(PLL_ECP5_V, "pll_ecp5"), (CLK_WIZ_ARTIX7_V, "clk_wiz_artix7")]:
        if p.exists():
            try:
                txt = p.read_text(encoding="utf-8")
                if "module pll_ecp5" not in txt and "module clk_wiz_artix7" not in txt:
                    res["warnings"].append(f"{key} missing module definition")
            except Exception as e:
                res["warnings"].append(f"{key} read error: {e}")
    return res


def _xilinx_stat(log_text: str) -> dict:
    """7-series cell counts from a Yosys ``stat`` report (the last one in the log)."""
    counts: dict = {}
    for m in re.finditer(
        r"^\s*(?:(\d+)\s+([A-Z][A-Z0-9_]+)|([A-Z][A-Z0-9_]+)\s+(\d+))\s*$", log_text, re.M
    ):
        cell, n = (m.group(2), m.group(1)) if m.group(1) else (m.group(3), m.group(4))
        counts[cell] = int(n)
    return {
        "lut": sum(v for k, v in counts.items() if re.fullmatch(r"LUT[1-6]", k)),
        "ff": sum(counts.get(k, 0) for k in ("FDRE", "FDSE", "FDCE", "FDPE")),
        "dsp48e1": counts.get("DSP48E1", 0),
        "ramb18e1": counts.get("RAMB18E1", 0),
        "ramb36e1": counts.get("RAMB36E1", 0),
        # distributed (LUT) RAM and shift registers, as cells: not included in "lut"
        "lutram_cells": {
            k: v for k, v in counts.items() if re.fullmatch(r"RAM\d+(M|X1[SD])|SRLC?\d+E", k)
        },
    }


def _check_card_wrapper(card_kwargs: dict | None = None) -> dict:
    """Export RailNetCardTop into the build directory and elaborate the card wrapper
    around it in Yosys: every connection must name a real port at its real width."""
    from hardware.rtl.export import elaborate_card_wrapper, export_card_verilog

    res = {
        "wrapper": CARD_WRAPPER_V.as_posix(),
        "exists": CARD_WRAPPER_V.exists(),
        "syntax_ok": False,
        "width_mismatches": [],
        "params": None,
        "warnings": [],
    }
    if not res["exists"]:
        res["warnings"].append(f"Wrapper not found: {CARD_WRAPPER_V}")
        return res
    if not HAVE_YOSYS:
        res["warnings"].append("yowasp-yosys not installed: the wrapper was not elaborated")
        return res
    BUILD.mkdir(parents=True, exist_ok=True)
    params = export_card_verilog(out_path=str(BUILD / "railnet_card_top.v"), **(card_kwargs or {}))
    check = elaborate_card_wrapper(BUILD, params, CARD_WRAPPER_V)
    res.update(
        syntax_ok=check["ok"],
        width_mismatches=check["width_mismatches"],
        params={k: params[k] for k in ("LOAD_W", "WORD_W", "RESULT_W")},
        config=params["config"],
    )
    if check["rc"] != 0:
        res["warnings"].append("Yosys could not elaborate the wrapper around railnet_card_top")
    return res


def synth_and_pnr_ecp5(
    name: str,
    module,
    target_freq_mhz: float = 25.0,
    device: str = "85k",
    package: str = "CABGA381",
    speed: str = "8",
    dry_run: bool = False,
    lpf: Path | None = None,
    synth_opts: str = "",
    seed: int | None = None,
    router: str | None = None,
) -> dict:
    """Run end-to-end Yosys synthesis and nextpnr-ecp5 P&R for an Amaranth module.

    ``lpf`` overrides the pin file (default: ecp5_versa.lpf for the top-level
    targets, none for tiles). A dry run only writes the scripts, so it needs no toolchain.
    ``seed``: nextpnr's placement seed (its default when None); the achieved clock of one
    seed varies by a few percent, so a claim resting on it should say which. ``router``:
    nextpnr's router ("router1", its default, or "router2", which copes better with a
    congested design).
    """
    BUILD.mkdir(parents=True, exist_ok=True)
    il_path = BUILD / f"{name}.il"
    json_path = BUILD / f"{name}_ecp5.json"
    ys_path = BUILD / f"{name}_ecp5.ys"
    synth_log = BUILD / f"{name}_ecp5_synth.log"
    pnr_log = BUILD / f"{name}_ecp5_pnr.log"

    print(f"[{name} - ECP5] 1. Exporting Amaranth RTLIL...")
    il_text = rtlil.convert(module, name=name)
    with open(il_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(il_text)

    il_rel = il_path.relative_to(ROOT).as_posix()
    json_rel = json_path.relative_to(ROOT).as_posix()
    ys_rel = ys_path.relative_to(ROOT).as_posix()
    synth_log_rel = synth_log.relative_to(ROOT).as_posix()
    pnr_log_rel = pnr_log.relative_to(ROOT).as_posix()

    # Validate LPF for top-level targets
    if lpf is None and name in ("railnet_top_2x2", "railnet_dual_clk_top") and LPF_ECP5.exists():
        lpf = LPF_ECP5
    lpf_info = _validate_lpf(lpf) if lpf is not None else {"warnings": []}
    if lpf_info.get("warnings"):
        for w in lpf_info["warnings"]:
            print(f"[{name} - ECP5] LPF WARNING: {w}")

    print(f"[{name} - ECP5] 2. Running Yosys synth_ecp5...")
    ys_content = (
        f"read_rtlil {il_rel}\n"
        f"{YOSYS_KEEP_LOCAL_COPIES}\n"
        f"hierarchy -top {name}\n"
        f"synth_ecp5 -top {name} {synth_opts} -json {json_rel}\n"
    )
    with open(ys_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(ys_content)

    if dry_run:
        print(f"[{name} - ECP5] Dry-run enabled. Generated scripts without executing P&R.")
        return {
            "module": name,
            "target_device": f"Lattice ECP5 LFE5U-{device.upper()}-{speed}{package}",
            "target_freq_mhz": target_freq_mhz,
            "status": "DRY_RUN_SCRIPTS_GENERATED",
            "evidence_tier": "SIMULATED (Dry-run)",
            "lpf_validation": lpf_info,
            "generated_files": [il_path.as_posix(), ys_path.as_posix()],
        }

    if not HAVE_YOWASP:
        raise RuntimeError("yowasp-yosys or yowasp-nextpnr-ecp5 not installed.")
    t0 = time.perf_counter()
    run_yosys(["-q", "-s", ys_rel, "-l", synth_log_rel])
    synth_time = time.perf_counter() - t0

    if not json_path.exists():
        raise RuntimeError(f"Yosys synthesis failed for {name}. See {synth_log}")

    print(
        f"[{name} - ECP5] 3. Running nextpnr-ecp5 P&R (target: {target_freq_mhz} MHz, device: {device})..."
    )
    pnr_args = [
        f"--{device}",
        "--package",
        package,
        "--speed",
        speed,
        "--freq",
        str(target_freq_mhz),
        "--json",
        json_rel,
        "-l",
        pnr_log_rel,
        "-q",
    ]
    if seed is not None:
        pnr_args.extend(["--seed", str(int(seed))])
    if router is not None:
        pnr_args.extend(["--router", router])
    # Only top-level grids need LPF; tiles use default auto placement
    if lpf is not None:
        pnr_args.extend(["--lpf", Path(lpf).resolve().relative_to(ROOT).as_posix()])

    t1 = time.perf_counter()
    # nextpnr signals failure by raising SystemExit. Swallowing it silently made
    # an unroutable design look like a clean run: any Fmax or utilisation parsed
    # from the log afterwards describes a P&R that never completed.
    pnr_exit_code = 0
    # A log left by an earlier run must not be read as this run's result (a run
    # that could not write its log -- the D: drive dropping out -- once did that).
    pnr_log.unlink(missing_ok=True)
    try:
        run_nextpnr_ecp5(pnr_args)
    except SystemExit as exc:
        pnr_exit_code = exc.code if isinstance(exc.code, int) else 1
    pnr_time = time.perf_counter() - t1

    if not pnr_log.exists():
        raise RuntimeError(f"nextpnr-ecp5 failed for {name}. See {pnr_log}")

    pnr_text = pnr_log.read_text(encoding="utf-8", errors="replace")

    # Achieved Fmax: the routed design's, not the post-placement estimate
    fmax, fmax_placed = parse_nextpnr_fmax(pnr_text)

    # Parse critical path delay
    crit_delay = None
    delay_match = re.search(r"critical path delay:\s*([\d\.]+)\s*ns", pnr_text, re.IGNORECASE)
    if delay_match:
        crit_delay = float(delay_match.group(1))
    elif fmax and fmax > 0:
        crit_delay = round(1000.0 / fmax, 3)

    # Parse device utilization
    lut_match = re.search(r"TRELLIS_COMB:\s*(\d+)/", pnr_text)
    ff_match = re.search(r"TRELLIS_FF:\s*(\d+)/", pnr_text)
    dram_match = re.search(r"TRELLIS_RAM16:\s*(\d+)/", pnr_text)
    bram_match = re.search(r"DP16KD:\s*(\d+)/", pnr_text)
    dsp_match = re.search(r"MULT18X18D:\s*(\d+)/", pnr_text)

    lut_count = int(lut_match.group(1)) if lut_match else 0
    ff_count = int(ff_match.group(1)) if ff_match else 0
    dram_count = int(dram_match.group(1)) if dram_match else 0
    bram_count = int(bram_match.group(1)) if bram_match else 0
    dsp_count = int(dsp_match.group(1)) if dsp_match else 0

    routed_success = "Routing complete." in pnr_text or "routing complete" in pnr_text.lower()
    timing_met = fmax is not None and fmax >= target_freq_mhz
    clocks = parse_nextpnr_clocks(pnr_text)
    if len(clocks) > 1:
        # one Fmax per clock, each against its own constraint; a single number
        # (the last clock the log happens to list) would describe neither
        fmax = crit_delay = None
        timing_met = routed_success and all(c.get("pass") for c in clocks.values())
    pnr_errors = [ln.strip() for ln in pnr_text.splitlines() if ln.lstrip().startswith("ERROR:")]
    pnr_status = _derive_pnr_status(pnr_exit_code, pnr_errors, routed_success)
    failed = pnr_status == "PNR_FAILED"
    # routed, but a clock missed its target: the routed timing is still a measurement of
    # this design (the clock it reached, its critical path), and is kept
    timing_only = (
        failed
        and routed_success
        and pnr_exit_code == 0
        and all("Max frequency for clock" in e for e in pnr_errors)
    )

    res = {
        "module": name,
        "platform": "Lattice ECP5",
        "target_device": f"LFE5U-{device.upper()}-{speed}{package}",
        "target_freq_mhz": target_freq_mhz,
        "seed": seed,  # None: nextpnr's default
        "router": router or "router1",
        "status": pnr_status,
        "pnr_exit_code": pnr_exit_code,
        "pnr_errors": pnr_errors,
        "pnr_log": pnr_log.as_posix(),
        # Numbers parsed from a failed run describe nothing; do not publish them.
        "achieved_fmax_mhz": None if failed else fmax,
        "fmax_post_placement_estimate_mhz": fmax_placed if len(clocks) <= 1 else None,
        "clocks": None if (failed and not timing_only) or len(clocks) <= 1 else clocks,
        "critical_path_ns": None if failed else crit_delay,
        "critical_paths": parse_nextpnr_critical_paths(pnr_text) if routed_success else None,
        "timing_met": False if failed else timing_met,
        "routed_success": routed_success,
        "resources": {
            "lut4": lut_count,
            "dff": ff_count,
            "dist_ram16": dram_count,
            "ebr_bram18k": bram_count,
            "dsp_mult18x18": dsp_count,
        },
        "synthesis_wall_s": round(synth_time, 2),
        "pnr_wall_s": round(pnr_time, 2),
        # Tier 5, not Tier 6: nextpnr timing is a tool estimate on a device model.
        # Tier 6 ("FPGA-MEASURED") requires a physical board, which this project
        # does not have.
        "evidence_tier": (
            "PLACED & ROUTED, TIMING MISSED at the target (nextpnr-ecp5 static timing of the "
            "routed design; no physical board)"
            if timing_only
            else "NONE (P&R did not complete)"
            if failed
            else "PLACED & ROUTED (nextpnr-ecp5 static timing; no physical board)"
        ),
        "lpf_validation": lpf_info,
        "synth_opts": synth_opts,
    }

    if failed:
        detail = pnr_errors[0] if pnr_errors else "design did not route"
        print(f"[{name} - ECP5] P&R FAILED (exit {pnr_exit_code}) -> {detail} | log: {pnr_log}\n")
    else:
        print(
            f"[{name} - ECP5] Done -> Fmax: {fmax} MHz | Crit Delay: {crit_delay} ns | LUT: {lut_count}, FF: {ff_count}, DSP: {dsp_count}\n"
        )
    return res


def synth_and_pnr_artix7(
    name: str,
    module,
    target_freq_mhz: float = 50.0,
    part: str = "xc7a35tcsg324-1",
    dry_run: bool = False,
) -> dict:
    """Vivado batch P&R (when Vivado is installed) or Yosys synth_xilinx tech mapping of
    one Amaranth module for Artix-7, out of context: the module's ports are internal
    interfaces, not pins, so no board pin file applies. The card's board-facing flow is
    ``card_wrapper_artix7``.
    """
    BUILD.mkdir(parents=True, exist_ok=True)
    v_path = BUILD / f"{name}.v"
    tcl_path = BUILD / f"{name}_artix7.tcl"
    ys_path = BUILD / f"{name}_artix7.ys"
    log_path = BUILD / f"{name}_artix7.log"

    print(f"[{name} - Artix-7] 1. Exporting Amaranth RTLIL...")
    il_path = BUILD / f"{name}.il"
    il_text = rtlil.convert(module, name=name)
    with open(il_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(il_text)

    il_rel = il_path.relative_to(ROOT).as_posix()
    v_rel = v_path.relative_to(ROOT).as_posix()
    xdc_info = _validate_xdc(XDC_ARTIX7)  # the board pin file: reported, not applied here

    period = 1000.0 / target_freq_mhz
    tcl_content = (
        f"# Vivado out-of-context implementation of {name} ({part}); no board pins, no bitstream\n"
        f"set_param general.maxThreads 4\n"
        f"read_verilog {v_path.as_posix()}\n"
        f"synth_design -top {name} -part {part} -mode out_of_context\n"
        f"if {{[llength [get_ports -quiet clk]]}} {{create_clock -period {period:.3f} -name clk [get_ports clk]}}\n"
        f"opt_design\n"
        f"place_design\n"
        f"route_design\n"
        f"report_timing_summary -file {(BUILD / f'{name}_timing.rpt').as_posix()}\n"
        f"report_utilization -file {(BUILD / f'{name}_utilization.rpt').as_posix()}\n"
        f"write_checkpoint -force {(BUILD / f'{name}_routed.dcp').as_posix()}\n"
    )
    with open(tcl_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(tcl_content)

    vivado_bin = shutil.which("vivado")

    if dry_run:
        print(f"[{name} - Artix-7] Dry-run enabled. Generated {tcl_path} and {il_path}.")
        return {
            "module": name,
            "platform": "Xilinx Artix-7",
            "target_device": part,
            "target_freq_mhz": target_freq_mhz,
            "status": "DRY_RUN_SCRIPTS_GENERATED",
            "evidence_tier": "SIMULATED (Dry-run)",
            "xdc_validation": xdc_info,
            "generated_files": [
                str(tcl_path),
                str(il_path),
                str(v_path) + " (pending Yosys conversion)",
            ],
            "vivado_found": vivado_bin is not None,
        }

    if not HAVE_YOSYS:  # both branches below run Yosys
        raise RuntimeError("yowasp-yosys not installed.")

    fmax = None
    stats = {"lut": 0, "ff": 0, "dsp48e1": 0, "ramb18e1": 0, "ramb36e1": 0}
    t0 = time.perf_counter()
    if vivado_bin:
        print(
            f"[{name} - Artix-7] 2. Converting RTLIL to Verilog, then Vivado batch P&R ({vivado_bin})..."
        )
        run_yosys(["-p", f"read_rtlil {il_rel}; write_verilog {v_rel}"])
        res = subprocess.run(
            [vivado_bin, "-mode", "batch", "-source", str(tcl_path)],
            cwd=str(BUILD),
            capture_output=True,
            text=True,
        )
        log_path.write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
        # Static timing of a routed design on a device model -- not a measurement on a board.
        evidence_tier = "PLACED & ROUTED (Vivado static timing, out of context; no physical board)"
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        wns_m = re.search(r"WNS\(ns\)\s+([-\d\.]+)", txt)
        if wns_m:
            wns = float(wns_m.group(1))
            fmax = round(1000.0 / (period - wns), 2)
    else:
        print(
            f"[{name} - Artix-7] 2. Vivado not found. Running Yosys synth_xilinx technology mapping..."
        )
        ys_content = (
            f"read_rtlil {il_rel}\n"
            f"hierarchy -top {name}\n"
            f"synth_xilinx -family xc7 -top {name}\n"
            f"stat\n"
        )
        with open(ys_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(ys_content)
        log_path.unlink(missing_ok=True)
        try:
            run_yosys(
                [
                    "-q",
                    "-s",
                    ys_path.relative_to(ROOT).as_posix(),
                    "-l",
                    log_path.relative_to(ROOT).as_posix(),
                ]
            )
        except SystemExit:
            pass
        # Technology mapping only: no placement, no routing, no timing analysis.
        evidence_tier = "SYNTHESIZED (Xilinx 7-series tech-mapped; no timing analysis)"
        if log_path.exists():
            stats = _xilinx_stat(log_path.read_text(encoding="utf-8", errors="replace"))
    elapsed = time.perf_counter() - t0

    res_dict = {
        "module": name,
        "platform": "Xilinx Artix-7",
        "target_device": part,
        "target_freq_mhz": target_freq_mhz,
        "achieved_fmax_mhz": fmax,
        "critical_path_ns": round(1000.0 / fmax, 3) if fmax else None,
        "timing_met": (fmax >= target_freq_mhz) if fmax else None,
        "routed_success": vivado_bin is not None,
        "resources": stats,
        "build_wall_s": round(elapsed, 2),
        "evidence_tier": evidence_tier,
        "xdc_validation": xdc_info,
        "vivado_found": vivado_bin is not None,
    }
    print(f"[{name} - Artix-7] Done -> {stats} | Fmax: {fmax} | Tier: {evidence_tier}\n")
    return res_dict


def card_wrapper_artix7(
    part: str = "xc7a35tcsg324-1",
    host_mhz: float = 100.0,
    core_mhz: float = 75.0,
    dry_run: bool = False,
    card_kwargs: dict | None = None,
) -> dict:
    """The card's board-facing Verilog on Artix-7: railnet_card_wrapper.v around the
    exported RailNetCardTop, elaborated in Yosys (port widths checked), then a Vivado TCL
    that synthesizes, places and routes it out of context with two asynchronous clocks
    (run when Vivado is installed), or Yosys synth_xilinx tech mapping without Vivado.

    Out of context because the wrapper's AXI, stream and DRAM ports meet a PCIe IP and a
    DRAM controller inside the FPGA, not pins; a bitstream needs the board top that adds
    them, which is not written. ``host_mhz`` / ``core_mhz`` are assumed clock targets.
    """
    name = "railnet_card_wrapper"
    check = _check_card_wrapper(card_kwargs)
    res = {
        "module": name,
        "platform": "Xilinx Artix-7",
        "target_device": part,
        "clocks_mhz": {"pcie_clk": host_mhz, "core_clk": core_mhz},
        "wrapper_validation": check,
    }
    if not check["syntax_ok"]:
        res.update(
            status="WRAPPER_CHECK_FAILED",
            evidence_tier="NONE (the wrapper does not match the card top)",
        )
        return res
    params = check["params"]
    xdc_path = BUILD / f"{name}_artix7.xdc"
    xdc_path.write_text(
        f"create_clock -period {1000.0 / host_mhz:.3f} -name pcie_clk [get_ports pcie_clk]\n"
        f"create_clock -period {1000.0 / core_mhz:.3f} -name core_clk [get_ports core_clk]\n"
        "set_clock_groups -asynchronous -group [get_clocks pcie_clk] -group [get_clocks core_clk]\n",
        encoding="utf-8",
        newline="\n",
    )
    generics = " ".join(f"-generic {k}={v}" for k, v in params.items())
    tcl_path = BUILD / f"{name}_artix7.tcl"
    tcl_path.write_text(
        f"# Vivado out-of-context implementation of the card wrapper ({part}); no board pins, no bitstream\n"
        f"set_param general.maxThreads 4\n"
        f"read_verilog {CARD_WRAPPER_V.as_posix()}\n"
        f"read_verilog {(BUILD / 'railnet_card_top.v').as_posix()}\n"
        f"read_xdc -mode out_of_context {xdc_path.as_posix()}\n"
        f"synth_design -top {name} -part {part} -mode out_of_context {generics}\n"
        f"opt_design\n"
        f"place_design\n"
        f"route_design\n"
        f"report_timing_summary -file {(BUILD / f'{name}_timing.rpt').as_posix()}\n"
        f"report_clock_interaction -file {(BUILD / f'{name}_clock_interaction.rpt').as_posix()}\n"
        f"report_utilization -file {(BUILD / f'{name}_utilization.rpt').as_posix()}\n"
        f"write_checkpoint -force {(BUILD / f'{name}_routed.dcp').as_posix()}\n",
        encoding="utf-8",
        newline="\n",
    )
    res["generated_files"] = [
        tcl_path.as_posix(),
        xdc_path.as_posix(),
        (BUILD / "railnet_card_top.v").as_posix(),
    ]
    vivado_bin = shutil.which("vivado")
    res["vivado_found"] = vivado_bin is not None
    if dry_run:
        res.update(
            status="DRY_RUN_SCRIPTS_GENERATED",
            evidence_tier="SIMULATED (Dry-run; wrapper elaborated)",
        )
        return res
    t0 = time.perf_counter()
    log_path = BUILD / f"{name}_artix7.log"
    log_path.unlink(missing_ok=True)
    if vivado_bin:
        out = subprocess.run(
            [vivado_bin, "-mode", "batch", "-source", str(tcl_path)],
            cwd=str(BUILD),
            capture_output=True,
            text=True,
        )
        log_path.write_text(out.stdout + "\n" + out.stderr, encoding="utf-8")
        res.update(
            status="VIVADO_RUN" if out.returncode == 0 else "VIVADO_FAILED",
            evidence_tier="PLACED & ROUTED (Vivado static timing, out of context; no physical board)",
            timing_report=(BUILD / f"{name}_timing.rpt").as_posix(),
        )
    else:
        import contextlib

        if not HAVE_YOSYS:
            raise RuntimeError("yowasp-yosys not installed.")
        chparam = " ".join(f"-set {k} {v}" for k, v in params.items())
        ys = BUILD / f"{name}_artix7.ys"
        ys.write_text(
            "read_verilog railnet_card_top.v\n"
            f"read_verilog {CARD_WRAPPER_V.name}\n"
            f"chparam {chparam} {name}\n"
            f"synth_xilinx -family xc7 -top {name} -noiopad\n"  # out of context: no I/O buffers
            "stat\n",
            encoding="utf-8",
            newline="\n",
        )
        with contextlib.chdir(BUILD):  # yowasp-yosys sees only the working directory
            try:
                run_yosys(["-q", "-l", log_path.name, "-s", ys.name])
            except SystemExit:
                pass
        stats = (
            _xilinx_stat(log_path.read_text(encoding="utf-8", errors="replace"))
            if log_path.exists()
            else None
        )
        res.update(
            status="SYNTHESIZED" if stats and stats["lut"] else "SYNTH_FAILED",
            evidence_tier="SYNTHESIZED (Xilinx 7-series tech-mapped; no timing analysis)",
            resources=stats,
            achieved_fmax_mhz=None,
        )
    res["build_wall_s"] = round(time.perf_counter() - t0, 2)
    return res


def get_default_targets(with_dual_clock: bool = False) -> dict:
    """Return dictionary of core prototype target modules."""
    targets = {
        "railnet_top_2x2": (
            RailNetTop(num_tiles=4, rails=16, codebook_depth=32, route_depth=64),
            20.0,
        ),
        "stagea_bram": (
            StageABram(32),
            50.0,
        ),
        "stageb_int8": (
            StageBInt8(32),
            50.0,
        ),
        "full_int8_tile": (
            RailNetInt8Tile(32, codebook_depth=32),
            30.0,
        ),
    }
    if with_dual_clock:  # legacy: the route-table top behind the CDC bridges
        targets["railnet_dual_clk_top"] = (
            RailNetDualClockTop(
                num_tiles=4, rails=32, codebook_depth=64, route_depth=512, fifo_depth=32
            ),
            25.0,
        )
    return targets


def build_fpga(
    target_platform: str = "ecp5",
    dry_run: bool = False,
    device_override: str | None = None,
    with_wrapper: bool = False,
    with_dual_clock: bool = False,
    results_path: Path | None = None,
) -> dict:
    """Execute automated build for selected platform(s)."""
    targets = get_default_targets(with_dual_clock=with_dual_clock)
    # Filter: if with_wrapper without dual_clock, still include dual for wrapper sanity
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform_selection": target_platform,
        "dry_run": dry_run,
        "with_wrapper": with_wrapper,
        "with_dual_clock": with_dual_clock,
        "wrapper_path": CARD_WRAPPER_V.as_posix() if with_wrapper else None,
        "pll_ecp5_path": PLL_ECP5_V.as_posix() if PLL_ECP5_V.exists() else None,
        "clk_wiz_artix7_path": CLK_WIZ_ARTIX7_V.as_posix() if CLK_WIZ_ARTIX7_V.exists() else None,
        "xdc_validation": _validate_xdc(XDC_ARTIX7)
        if target_platform in ("artix7", "all")
        else None,
        "lpf_validation": _validate_lpf(LPF_ECP5) if target_platform in ("ecp5", "all") else None,
        "wrapper_validation": None,
        "pll_validation": _validate_pll() if with_wrapper else None,
        "targets": {},
    }

    if target_platform in ("ecp5", "all"):
        dev = device_override or "85k"
        print(
            f"\n>>> Building Targets for Lattice ECP5 (Device: {dev}) WrapperCheck={with_wrapper} <<<\n"
        )
        for name, (mod, freq) in targets.items():
            # Skip dual clock for ECP5 if not requested (ECP5 dual uses same wrapper but LPF needs both clocks)
            if name == "railnet_dual_clk_top" and not with_dual_clock:
                continue
            res = synth_and_pnr_ecp5(name, mod, target_freq_mhz=freq, device=dev, dry_run=dry_run)
            results["targets"][f"{name}_ecp5"] = res

    if target_platform in ("artix7", "all"):
        part = device_override or "xc7a35tcsg324-1"
        print(
            f"\n>>> Building Targets for QMTech Xilinx Artix-7 (Part: {part}) Wrapper={with_wrapper} <<<\n"
        )
        for name, (mod, freq) in targets.items():
            res = synth_and_pnr_artix7(name, mod, target_freq_mhz=freq, part=part, dry_run=dry_run)
            results["targets"][f"{name}_artix7"] = res
        if with_wrapper:
            card = card_wrapper_artix7(part=part, dry_run=dry_run)
            results["targets"]["railnet_card_wrapper_artix7"] = card
            results["wrapper_validation"] = card["wrapper_validation"]

    if with_wrapper:
        if results["wrapper_validation"] is None:
            results["wrapper_validation"] = _check_card_wrapper()
        # On ECP5 the card's ports are internal interfaces too; it is placed with LFSR
        # stimulus and its two real clocks by the P&R harness.
        results["card_pnr"] = (
            "python -m hardware.fpga.pnr_harness --card "
            "(results/fpga_railnet_card4_pnr.json, results/fpga_railnet_card4_bf16w_pnr.json)"
        )

    failed_targets = [
        k
        for k, v in results["targets"].items()
        if v.get("status")
        in ("PNR_FAILED", "WRAPPER_CHECK_FAILED", "SYNTH_FAILED", "VIVADO_FAILED")
    ]
    results["failed_targets"] = failed_targets
    results["build_status"] = "FAILED" if failed_targets else "OK"

    # A dry run generates scripts, not timing. Writing it to the evidence file
    # would erase real P&R results, and the test suite runs dry-run builds.
    if results_path is not None:
        results_file = results_path
    elif dry_run:
        results_file = ROOT / "results" / "fpga_pnr_dryrun.json"
    else:
        results_file = ROOT / "results" / "fpga_pnr_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[OK] Results written to {results_file}")
    if failed_targets:
        print(f"[FAIL] P&R did not complete for: {', '.join(failed_targets)}")
    if with_wrapper:
        print(f"[OK] Wrapper validation: {results.get('wrapper_validation')}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="RailNet Multi-Target FPGA Build & Sign-off Engine (Gate 2 Hardened)"
    )
    parser.add_argument(
        "--target",
        choices=["ecp5", "artix7", "all"],
        default="ecp5",
        help="Target FPGA platform (ecp5, artix7, or all)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Specific device part override (e.g., '85k' for ECP5, 'xc7a100tcsg324-1' for Artix-7)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate RTLIL/Verilog, TCL, and YS scripts without running physical P&R",
    )
    parser.add_argument(
        "--with-wrapper",
        action="store_true",
        help="Card wrapper (railnet_card_wrapper.v around the exported RailNetCardTop): Yosys port-width "
        "check; on Artix-7 an out-of-context Vivado TCL, or synth_xilinx without Vivado",
    )
    parser.add_argument(
        "--with-dual-clock",
        action="store_true",
        help="Legacy: include RailNetDualClockTop (the route-table top behind the CDC bridges)",
    )
    args = parser.parse_args()

    results = build_fpga(
        target_platform=args.target,
        dry_run=args.dry_run,
        device_override=args.device,
        with_wrapper=args.with_wrapper,
        with_dual_clock=args.with_dual_clock,
    )
    # Exit non-zero when a target did not route, otherwise a failed P&R passes
    # silently through CI.
    if results.get("build_status") == "FAILED":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
