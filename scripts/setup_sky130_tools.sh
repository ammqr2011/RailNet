#!/usr/bin/env bash
# The sky130 hardening toolchain without Docker: OpenROAD, Magic, Netgen and Yosys from the
# litex-hub conda channel, the sky130A PDK (the parts a sky130_fd_sc_hd design needs) from
# litex-hub's open_pdks package, and OpenLane 2 from PyPI. Needs only conda.anaconda.org,
# repo.anaconda.com and pypi.org (no GitHub release downloads, no container runtime).
#
#   scripts/setup_sky130_tools.sh [DEST]      # DEST defaults to ~/.local/share/railnet-sky130
#
# Then:  export PATH=DEST/env/bin:$PATH
#        openlane --manual-pdk --pdk-root DEST/pdk/share/pdk --pdk sky130A \
#                 --scl sky130_fd_sc_hd --skip KLayout.StreamOut --skip KLayout.XOR \
#                 --skip Checker.XOR config.json
# (hardware/asic/ol2/README.md). KLayout is not installed: its stream-out and XOR check are
# skipped; Magic streams the GDS out, checks DRC and extracts for Netgen's LVS.
set -euo pipefail

DEST="${1:-$HOME/.local/share/railnet-sky130}"
mkdir -p "$DEST"
cd "$DEST"

# micromamba, from conda-forge's package (a static binary)
if [ ! -x bin/micromamba ]; then
    curl -fsSL -o micromamba.tar.bz2 \
        https://conda.anaconda.org/conda-forge/linux-64/micromamba-1.5.10-0.tar.bz2
    tar xjf micromamba.tar.bz2 bin/micromamba
    rm micromamba.tar.bz2
fi
export MAMBA_ROOT_PREFIX="$DEST/root"

# the tools, at builds of 2024-02 (OpenROAD's needs libboost 1.73 from Anaconda's defaults)
if [ ! -x env/bin/openroad ]; then
    bin/micromamba create -y -p "$DEST/env" \
        -c litex-hub -c conda-forge -c https://repo.anaconda.com/pkgs/main \
        "openroad=2.0_12381_g01bba3695" "magic=8.3.465_0_g5477395" \
        "netgen=1.5.272_0_g178af5f" "yosys=0.38_93_g84116c9a3" "python=3.10" "fmt=8"
fi
# OpenLane 2 (click 8.2 breaks its command line)
env/bin/python -m pip install -q "openlane==2.0.8" "click<8.2"

# the PDK: sky130_fd_sc_hd, the primitives, the I/O cells' LEF and Verilog, the tech files
if [ ! -d pdk/share/pdk/sky130A/libs.ref/sky130_fd_sc_hd ]; then
    mkdir -p pdk
    curl -fsSL -o pdk/open_pdks.sky130a.tar.bz2 \
        https://conda.anaconda.org/litex-hub/noarch/open_pdks.sky130a-1.0.471_0_g97d0844-20240223_100318.tar.bz2
    tar xjf pdk/open_pdks.sky130a.tar.bz2 -C pdk --wildcards \
        'share/pdk/sky130A/libs.tech/openlane/*' 'share/pdk/sky130A/libs.tech/magic/*' \
        'share/pdk/sky130A/libs.tech/netgen/*' 'share/pdk/sky130A/libs.tech/klayout/*' \
        'share/pdk/sky130A/libs.ref/sky130_fd_sc_hd/*' 'share/pdk/sky130A/libs.ref/sky130_fd_pr/*' \
        'share/pdk/sky130A/libs.ref/sky130_fd_io/lef/*' \
        'share/pdk/sky130A/libs.ref/sky130_fd_io/verilog/*' \
        'share/pdk/sky130A/libs.ref/sky130_fd_io/cdl/*' \
        'share/pdk/sky130A/libs.ref/sky130_fd_io/spice/*'
    rm pdk/open_pdks.sky130a.tar.bz2
fi
# OpenRAM's sky130 SRAM macros (the exact tile's accumulators): the 32 x 256 one, by git
if [ ! -d sky130_sram_macros/sky130_sram_1kbyte_1rw1r_32x256_8 ]; then
    git clone -q --depth 1 --filter=blob:none --no-checkout \
        https://github.com/efabless/sky130_sram_macros sky130_sram_macros
    git -C sky130_sram_macros sparse-checkout set sky130_sram_1kbyte_1rw1r_32x256_8
    git -C sky130_sram_macros checkout -q
fi
echo "sky130 tools in $DEST: export PATH=$DEST/env/bin:\$PATH; PDK root $DEST/pdk/share/pdk"
echo "SRAM macro views: $DEST/sky130_sram_macros/sky130_sram_1kbyte_1rw1r_32x256_8"
