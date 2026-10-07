# Card blocks in sky130 with OpenLane 2 — without Docker

The earlier sky130 runs (`../openlane/`, CLM-17) used OpenLane classic in its Docker image,
which this repository's cloud environment cannot run. Here the same open-source flow runs
from conda packages and PyPI:

| Piece | Where from | Version |
|---|---|---|
| OpenROAD | litex-hub conda channel (+ `libboost` 1.73 and `fmt` 8 from Anaconda / conda-forge) | 2.0-12381-g01bba3695 (2024-02) |
| Magic, Netgen, Yosys | litex-hub | 8.3.465, 1.5.272, 0.38 |
| sky130A PDK | litex-hub's `open_pdks.sky130a` (the parts a `sky130_fd_sc_hd` design needs) | open_pdks 1.0.471 |
| OpenLane 2 | PyPI (`click<8.2`) | 2.0.8 |

`scripts/setup_sky130_tools.sh` installs all of it (only conda.anaconda.org,
repo.anaconda.com and pypi.org are needed). KLayout is not installed: its stream-out and
XOR are skipped -- Magic streams the GDS out, checks DRC and extracts for Netgen's LVS.
Two steps of OpenLane 2.0.8 call OpenROAD functions newer than this build
(`analyze_power_grid -voltage_file`, `dbMTerm.hasDiffArea`) and are skipped too: the IR-drop
report and the generated LEF's antenna-property check (informational).

```
python research/sky130_ol2.py export stage_b_exact          # src/stage_b_exact.v
cd hardware/asic/ol2/stage_b_exact
export PATH=<setup dest>/env/bin:$PATH
openlane --manual-pdk --pdk-root <setup dest>/pdk/share/pdk --pdk sky130A \
    --scl sky130_fd_sc_hd --run-tag r5 \
    --skip OpenROAD.IRDropReport --skip Odb.CheckDesignAntennaProperties \
    --skip KLayout.StreamOut --skip KLayout.XOR --skip Checker.XOR config.json
python research/sky130_ol2.py collect stage_b_exact --run r5   # results/sky130_stage_b_exact.json
```

## Blocks

* **`stage_b_exact`** -- the card's exact Stage B (`hardware/rtl/bf16w_tile.py: StageBExact`,
  FP16-capable, rails read from the grid's shared memory, so no memory in the block): each
  rail's decoded significand times the lanes' summed accumulator, the wide shift, the
  integer accumulator and the four-stage float conversion. The arithmetic that makes the
  card exact, in standard cells.

### Result (CLM-74, `results/sky130_stage_b_exact.json`)

| run | change | DRC (Magic / route) | LVS errors | antenna nets | worst setup slack | violations |
|---|---|---:|---:|---:|---:|---:|
| r2 | defaults (50 MHz, 40 % core utilization) | 0 / 0 | 0 | 6 | -0.32 ns (slow corner) | 5 |
| r3 | heuristic diode insertion, diodes on inputs | 0 / 0 | 0 | 1 | -0.28 ns | 5 |
| r4 | antenna repair margin 20 %, resizer setup margins 0.4 / 0.3 ns | 0 / 0 | 0 | 0 | -0.08 ns | 1 |
| **r5** | resizer setup margins 0.6 / 0.5 ns | **0 / 0** | **0** | **0** | **+0.15 ns** | **0** |

r5: 17,986 cells (321 hold buffers), 98,710 um^2 of cells, a 476.96 x 487.68 um die
(0.233 mm^2, 45.6 % utilization), 262 mm of wire, 9.4 mW; hold slack +0.11 ns; the typical
corner has +10.1 ns (about 100 MHz). A block, not a chip; nothing fabricated.
