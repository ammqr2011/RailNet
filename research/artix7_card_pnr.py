"""The exact card placed and routed on an Artix-7 with open tools (openXC7 nextpnr-xilinx).

The PCIe board the card is aimed at is an Artix-7 (docs/CARD_INTERFACE.md §6: LitePCIe has
no ECP5 PHY); until now the card had only Yosys technology-mapping numbers there
(research/artix7_card_fit.py). This places and routes the whole card -- ``RailNetCardTop``,
as on ECP5 (hardware/fpga/pnr_harness.py: CardPnRHarness, LFSR stimulus and folded
signatures, no path between the two clocks but the card's own crossings) -- on an
XC7A200T-3 FBG484 (the SQRL Acorn CLE-215+) with the openXC7 flow: Yosys ``synth_xilinx``,
nextpnr-xilinx on the Project X-Ray database. The two clocks come from two clock-capable
pins (the harness's ``sim_core_clk``), both constrained to ``--freq``: no MMCM, whose
output nextpnr-xilinx would not time.

PLACED & ROUTED with an open-source timing model: nextpnr-xilinx's delays come from the
Project X-Ray database, not Xilinx's sign-off timing, so the clock is an estimate of what
Vivado would report, not a replacement for it. Not the PCIe core or DRAM controller.

Needs nextpnr-xilinx and its chipdb (built here from openXC7/nextpnr-xilinx; set
NEXTPNR_XILINX and XC7_CHIPDB, or pass --nextpnr / --chipdb):

    python research/artix7_card_pnr.py --tiles 4 [--freq 75] [--route-code-groups 1]
        -> results/artix7_card_pnr_t4.json

``--bitstream``: the routed design's FASM (nextpnr-xilinx ``--fasm``) through Project
X-Ray's ``fasm2frames`` and ``xc7frames2bit`` into a .bit for the part (``--prjxray``: the
prjxray checkout, its database and the built ``xc7frames2bit``). A bitstream of the P&R
harness -- the card with its LFSR stimulus and signature LEDs, two clock pins -- not of
the PCIe board: it shows the routed card is a complete, loadable configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hardware.rtl.synth_attrs import YOSYS_KEEP_LOCAL_COPIES  # noqa: E402
from research.artix7_card_fit import EXACT_CARD  # noqa: E402

BUILD = ROOT / "hardware" / "fpga" / "build"
PART = "xc7a200tfbg484-3"  # SQRL Acorn CLE-215+ (litex_boards sqrl_acorn)
# clock-capable pins (MRCC) of the FBG484 package for the two clocks, plain I/O for the rest
XDC_PINS = {
    "clk": "D17",  # IO_L12P_T1_MRCC_16
    "sim_core_clk": "H4",  # IO_L12P_T1_MRCC_35
    "rst_n": "B21",
    "debug_leds[0]": "C22",
    "debug_leds[1]": "E21",
    "debug_leds[2]": "E22",
    "debug_leds[3]": "G21",
}
# DS180 / DS181: XC7A200T resources
XC7A200T = {"lut": 133800, "ff": 267600, "bram36": 365, "dsp": 740}
# nextpnr-xilinx prints no "Routing complete"; the routed timing follows this line
ROUTED_MARKER = "Running post-routing legalisation"


def write_xdc(path: Path) -> None:
    lines = []
    for port, pin in XDC_PINS.items():
        lines.append(f"set_property PACKAGE_PIN {pin} [get_ports {{{port}}}]")
        lines.append(f"set_property IOSTANDARD LVCMOS33 [get_ports {{{port}}}]")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_log(text: str) -> dict:
    """Per-clock post-route Fmax and the device utilisation from a nextpnr-xilinx log."""
    clocks: dict = {}
    for name, mhz, verdict, target in re.findall(
        r"Max frequency for clock '([^']+)': ([\d.]+) MHz \((PASS|FAIL) at ([\d.]+) MHz\)", text
    ):
        # nextpnr prints an estimate after placement and the analysis after routing; the
        # last line per clock is the routed one
        clocks[name] = {"post_route_mhz": float(mhz), "met": verdict == "PASS"}
        clocks[name]["target_mhz"] = float(target)
    util: dict = {}
    block = text.rsplit("Device utilisation:", 1)
    if len(block) == 2:
        for name, used, total in re.findall(r"Info:\s+(\w+):\s+(\d+)/\s*(\d+)", block[1]):
            if name in util:
                break
            util[name] = {"used": int(used), "total": int(total)}
    return {"clocks": clocks, "utilisation": util}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--freq", type=float, default=75.0, help="target clock of both domains, MHz")
    ap.add_argument("--route-code-groups", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--router",
        choices=["router1", "router2"],
        default="router2",
        help="nextpnr's router (router2, its default, stalled on the 4-token-per-pass card)",
    )
    ap.add_argument("--batch", type=int, default=1, help="tokens per weight pass")
    ap.add_argument(
        "--rmw-reg", action="store_true", help="lanes write their accumulators a cycle later"
    )
    ap.add_argument(
        "--overlap",
        action="store_true",
        help="two accumulator banks per lane: each group's Stage B under the next group's inputs",
    )
    ap.add_argument("--nextpnr", default=os.environ.get("NEXTPNR_XILINX", "nextpnr-xilinx"))
    ap.add_argument("--chipdb", default=os.environ.get("XC7_CHIPDB", ""))
    ap.add_argument("--out", default=None)
    ap.add_argument("--bitstream", action="store_true", help="FASM -> frames -> .bit")
    ap.add_argument("--prjxray", default=os.environ.get("PRJXRAY", "/home/user/openxc7/prjxray"))
    ap.add_argument(
        "--prjxray-db",
        default=os.environ.get("PRJXRAY_DB", ""),
        help="Project X-Ray database for the family (default: the chipdb's, artix7)",
    )
    args = ap.parse_args()
    nextpnr = shutil.which(args.nextpnr) or args.nextpnr
    if not Path(nextpnr).exists() or not Path(args.chipdb).is_file():
        raise SystemExit("needs nextpnr-xilinx and an xc7a200t chipdb: --nextpnr, --chipdb")

    from amaranth.back import rtlil
    from yowasp_yosys import run_yosys

    from hardware.fpga.build_fpga import parse_nextpnr_critical_paths
    from hardware.fpga.pnr_harness import CardPnRHarness

    name = (
        f"artix7_card{args.tiles}"
        + (f"_cg{args.route_code_groups}" if args.route_code_groups > 1 else "")
        + ("_overlap" if args.overlap else "")
        + (f"_b{args.batch}" if args.batch > 1 else "")
        + ("_rmwreg" if args.rmw_reg else "")
    )
    BUILD.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    harness = CardPnRHarness(
        core_mhz=75.0,  # a PLL preset; unused without the PLL
        pll=False,
        num_tiles=args.tiles,
        x_depth=2048,
        prog_words=1024,
        prog_port="external",
        **EXACT_CARD,
        **({"route_code_groups": args.route_code_groups} if args.route_code_groups > 1 else {}),
        **({"overlap": True} if args.overlap else {}),
        **({"batch": args.batch} if args.batch > 1 else {}),
        **({"rmw_reg": True} if args.rmw_reg else {}),
    )
    il = BUILD / f"{name}.il"
    il.write_text(rtlil.convert(harness, name="top"), encoding="utf-8", newline="\n")
    ys = BUILD / f"{name}.ys"
    ys.write_text(
        f"read_rtlil {il.name}\n"
        f"{YOSYS_KEEP_LOCAL_COPIES}\n"
        "synth_xilinx -flatten -abc9 -arch xc7 -top top\n"
        f"write_json {name}.json\n",
        encoding="utf-8",
    )
    synth_log = BUILD / f"{name}_synth.log"
    cwd = os.getcwd()
    os.chdir(BUILD)  # yowasp-yosys sees only the working directory
    try:
        rc = run_yosys(["-q", "-l", synth_log.name, "-s", ys.name])
    finally:
        os.chdir(cwd)
    if rc:
        raise SystemExit(f"yosys failed ({rc}); see {synth_log}")
    t_synth = time.perf_counter() - t0

    xdc = BUILD / f"{name}.xdc"
    write_xdc(xdc)
    pnr_log = BUILD / f"{name}_pnr.log"
    cmd = [
        nextpnr,
        "--chipdb",
        args.chipdb,
        "--xdc",
        str(xdc),
        "--json",
        str(BUILD / f"{name}.json"),
        "--write",
        str(BUILD / f"{name}_routed.json"),
        "--freq",
        str(args.freq),
        "--seed",
        str(args.seed),
        "--router",
        args.router,
        "--log",
        str(pnr_log),
    ]
    fasm = BUILD / f"{name}.fasm"
    if args.bitstream:
        cmd += ["--fasm", str(fasm)]
    t1 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    t_pnr = time.perf_counter() - t1
    text = pnr_log.read_text(encoding="utf-8", errors="replace") if pnr_log.exists() else ""
    parsed = parse_log(text)
    routed = proc.returncode == 0 and ROUTED_MARKER in text
    clocks = parsed["clocks"]
    report = {
        "description": __doc__.split("\n\n")[0],
        "measured": time.strftime("%Y-%m-%d"),
        "part": PART,
        "flow": "Yosys synth_xilinx -abc9 (yowasp) + nextpnr-xilinx (openXC7, Project X-Ray db)",
        "card": dict(
            EXACT_CARD,
            num_tiles=args.tiles,
            route_code_groups=args.route_code_groups,
            overlap=args.overlap,
            batch=args.batch,
            rmw_reg=args.rmw_reg,
        ),
        "target_mhz": args.freq,
        "seed": args.seed,
        "router": args.router,
        # nextpnr-xilinx's HeAP density target (NEXTPNR_PLACER_BETA, default 0.4): lower
        # spreads the cells, for designs whose default placement leaves local hotspots
        "placer_beta": float(os.environ.get("NEXTPNR_PLACER_BETA", "0.4")),
        "routed": routed,
        "exit_code": proc.returncode,
        "clocks": clocks,
        "timing_met": bool(clocks) and all(c["met"] for c in clocks.values()),
        "critical_paths": parse_nextpnr_critical_paths(text, ROUTED_MARKER),
        "utilisation": parsed["utilisation"],
        "xc7a200t": XC7A200T,
        "synth_s": round(t_synth, 1),
        "pnr_s": round(t_pnr, 1),
        "pnr_log_tail": text.splitlines()[-8:] if not routed else None,
        "bitstream": _bitstream(args, fasm, name) if args.bitstream and routed else None,
        "evidence_tier": "PLACED & ROUTED (nextpnr-xilinx timing on the Project X-Ray "
        "database: an open-source estimate, not Vivado sign-off; no PCIe core, DRAM "
        "controller or board)",
    }
    out = Path(
        args.out or ROOT / "results" / f"{name.replace('artix7_card', 'artix7_card_pnr_t')}.json"
    )
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("routed", "clocks", "timing_met")}, indent=2))
    print(f"-> {out}")
    return 0 if routed else 1


def _bitstream(args, fasm: Path, name: str) -> dict:
    """The routed design's FASM -> frames (prjxray fasm2frames) -> .bit (xc7frames2bit)."""
    import hashlib

    xray = Path(args.prjxray)
    # the chipdb is built in nextpnr-xilinx/xilinx/, beside the database it came from
    db = Path(args.prjxray_db or Path(args.chipdb).parent / "external" / "prjxray-db" / "artix7")
    frames, bit = BUILD / f"{name}.frames", BUILD / f"{name}.bit"
    env = dict(os.environ, PYTHONPATH=f"{xray}:{xray / 'third_party' / 'fasm'}")
    t0 = time.perf_counter()
    f2f = subprocess.run(
        [sys.executable, str(xray / "utils" / "fasm2frames.py"), "--part", PART,
         "--db-root", str(db), "--sparse", str(fasm), str(frames)],
        capture_output=True, text=True, env=env,
    )  # fmt: skip
    out = {"fasm_lines": sum(1 for _ in fasm.open()) if fasm.exists() else 0,
           "fasm2frames_rc": f2f.returncode}  # fmt: skip
    if f2f.returncode:
        out["fasm2frames_err"] = f2f.stderr.splitlines()[-6:]
        return out
    tool = shutil.which("xc7frames2bit") or str(xray / "build" / "tools" / "xc7frames2bit")
    f2b = subprocess.run(
        [tool, f"--part_file={db / PART / 'part.yaml'}", f"--part_name={PART}",
         f"--frm_file={frames}", f"--output_file={bit}"],
        capture_output=True, text=True,
    )  # fmt: skip
    out["xc7frames2bit_rc"] = f2b.returncode
    if f2b.returncode or not bit.exists():
        out["xc7frames2bit_err"] = (f2b.stderr or f2b.stdout).splitlines()[-6:]
        return out
    data = bit.read_bytes()
    out |= {
        "bit_file": str(bit.relative_to(ROOT)),
        "bit_bytes": len(data),
        "bit_sha256": hashlib.sha256(data).hexdigest(),
        "frames": sum(1 for _ in frames.open()),
        "s": round(time.perf_counter() - t0, 1),
    }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
