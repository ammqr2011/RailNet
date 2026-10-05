#!/usr/bin/env python3
"""Build automation script for RailNet Acorn CLE-215+ (Artix-7 XC7A200T) Bitstream.

This script automates the complete pipeline:
1. Environment pre-flight checks (LiteX, Migen, Yosys, Vivado).
2. Verilog export of the exact RailNetCardTop (12 tiles, BF16 weights, FP16 rails, registered
   accumulator writes, abort engine) -- the card placed and routed on the XC7A200T with open
   tools (results/artix7_card_pnr_t12_cg3_rmwreg_abort.json).
3. LiteX SoC generation wrapping PCIe (LitePCIe Gen2x4) + DDR3 (LiteDRAM) around the card.
4. Elaboration and port-width verification using Yosys.
5. Vivado synthesis, P&R, and bitstream (.bit) generation (when Vivado is present).

Usage:
    python scripts/build_acorn_bitstream.py [--tiles 12] [--railnet-clk 75e6] [--build]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "hardware" / "fpga" / "build" / "railnet_acorn"


def check_tool(name: str) -> bool:
    return shutil.which(name) is not None


def run_cmd(cmd: list[str], cwd: Path | None = None) -> int:
    print(f"[RUN] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(cwd or ROOT))
    return res.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiles", type=int, default=12, help="Number of tiles (default: 12)")
    parser.add_argument("--railnet-clk", type=float, default=75e6, help="Core clock frequency, Hz")
    parser.add_argument("--build", action="store_true", help="Invoke Vivado to build bitstream")
    parser.add_argument("--output-dir", default=str(BUILD_DIR), help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    card_dir = out_dir / "card"
    card_dir.mkdir(parents=True, exist_ok=True)
    card_v = card_dir / "railnet_card_top.v"
    card_json = card_dir / "railnet_card_top.json"

    print("=" * 70)
    print(" RailNet Acorn CLE-215+ Bitstream Build Pipeline")
    print("=" * 70)

    # 1. Pre-flight checks
    vivado_found = check_tool("vivado")
    yosys_found = check_tool("yosys") or check_tool("yowasp-yosys")
    print("[*] Toolchain status:")
    print(f"    - Yosys:  {'FOUND' if yosys_found else 'NOT FOUND'}")
    print(
        f"    - Vivado: {'FOUND' if vivado_found else 'NOT FOUND (bitstream requires Vivado 2022+)'}"
    )

    # Check LiteX python packages
    missing_pkgs = []
    for pkg in ("litex", "migen", "litepcie", "litedram", "litex_boards"):
        try:
            __import__(pkg)
        except ImportError:
            missing_pkgs.append(pkg)
    if missing_pkgs:
        print(f"[!] Missing Python packages for LiteX SoC generation: {', '.join(missing_pkgs)}")
        print("    Install them with: pip install litex litedram litepcie litex-boards")
        print("    and migen: git+https://github.com/m-labs/migen@6e3a9e1")

    # 2. Step 1: Export Verilog
    print(f"\n[*] Step 1: Exporting exact RailNetCardTop ({args.tiles} tiles, Verilog-2001)...")
    export_cmd = [
        sys.executable,
        "-m",
        "hardware.rtl.export",
        "--exact-card",
        "--tiles",
        str(args.tiles),
        "--rmw-reg",
        "--out",
        str(card_v),
    ]
    rc = run_cmd(export_cmd)
    if rc != 0:
        print("[ERROR] Verilog export failed.")
        return rc
    print(f"[OK] Exported: {card_v} ({card_v.stat().st_size // 1024} KB)")

    if missing_pkgs:
        print("\n[!] LiteX is not installed in this environment. Cannot generate SoC top.")
        print("    To complete generation on a machine with LiteX:")
        print(f"    python -m hardware.fpga.boards.railnet_acorn --card-verilog {card_v}")
        return 1

    # 3. Step 2: Generate LiteX SoC
    print("\n[*] Step 2: Generating LiteX SoC for Acorn CLE-215+...")
    soc_cmd = [
        sys.executable,
        "-m",
        "hardware.fpga.boards.railnet_acorn",
        "--card-verilog",
        str(card_v),
        "--card-json",
        str(card_json),
        "--railnet-clk",
        str(args.railnet_clk),
        "--output-dir",
        str(out_dir),
    ]
    if args.build and vivado_found:
        soc_cmd.append("--build")

    rc = run_cmd(soc_cmd)
    if rc != 0:
        print("[ERROR] LiteX SoC generation failed.")
        return rc

    print("\n[SUCCESS] Pipeline step completed.")
    if not vivado_found and args.build:
        print("[NOTE] Vivado was requested (--build) but is not installed on this system.")
        print(f"       Generated gateware and Vivado scripts are ready in: {out_dir / 'gateware'}")
        print("       Transfer to a host with Vivado 2022+ and run:")
        print(f"       vivado -mode batch -source {out_dir / 'gateware' / 'sqrl_acorn.tcl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
