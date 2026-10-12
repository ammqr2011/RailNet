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
    --skip Odb.CheckMacroAntennaProperties \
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

* **`exact_tile_sram`** -- a whole exact tile as the card places it (three lanes, registered
  route terms and accumulator writes, FP16 rails, the decoder and rails outside), its lane
  accumulators (3 x 256 x 48 bits) in six of OpenRAM's `sky130_sram_1kbyte_1rw1r_32x256_8`
  macros (two a lane: port 1 reads, port 0 writes). The macros are not in the repository:
  `scripts/setup_sky130_tools.sh` fetches them; copy their GDS, LEF, LVS netlist and TT
  liberty into `exact_tile_sram/macros/`.

### SRAM tile runs (`results/sky130_exact_tile_sram.json`: s12)

| run | change | outcome |
|---|---|---|
| s2 | first try | the macros on no power net (`PDN_MACRO_CONNECTIONS` named `vccd1`, the macro's pin, not a net of the design); ran out of disk |
| s3 | power on `VPWR`/`VGND` | OpenROAD's antenna check failed (`ODB-0391 order_wires`) after heuristic diode insertion |
| s4 | heuristic diodes off | through: route DRC 0, LVS clean, 77 antenna nets; slow corner -2.36 ns |
| s5-s9 | long wires buffered (400 / 200 um), density, halo | the same OpenROAD failure each time, deterministic: diodes clustered beside the driving buffer |
| s10 | diode padding 2 sites | through: LVS clean, 98 antenna nets, slow corner -3.07 ns -- the worst path starts at a macro's `dout1` at the clock's **falling** edge |
| s11 | **the macros on the inverted clock**, 60-um margins and 132-um channels (1500 x 1600 um), no wire buffering | **setup and hold met at all nine corners** (worst +0.012 ns slow, +6.43 ns typical), LVS clean, route DRC 0, Magic DRC 0 (below); 116 antenna nets |
| **s12** | heuristic diodes back on (with the padding), 10 antenna repair iterations | **Magic DRC 0, LVS 0, route DRC 0, setup and hold met at all nine corners** (worst +0.032 ns slow, +6.49 typical); **14 antenna nets** |
| s13 | diodes from 50-um nets, 30 % margin | the order_wires failure again |
| s14 | the same, diode padding 4 | through, but worse: 19 antenna nets, -0.148 ns at the slow corner |

What each fix was:

* **The macros' power.** `PDN_MACRO_CONNECTIONS` is `<instance> <vdd net> <gnd net> <vdd pin>
  <gnd pin>`; the nets must be the design's (`VPWR`/`VGND`), the pins the macro's
  (`vccd1`/`vssd1`). The PDN only warns otherwise. `tests/unit/test_sky130_configs.py` checks it.
* **OpenROAD 2024-02's `order_wires` failure** after antenna diode insertion: the diodes went
  next to the driving buffer; `DIODE_PADDING: 2` spreads them and the check runs.
* **Magic DRC with OpenRAM macros.** On the GDS, Magic's full deck flags every bit cell (their
  SRAM-rule marker layers, 33/42, 33/43, 22/21, 22/22, 235/0, are unknown to it: 725 MB of
  report, and OpenLane ran out of memory parsing it); on the DEF it flags nwell.4 in every row
  (the standard cells as LEF abstracts). So `RUN_MAGIC_DRC: false`, and
  `drc_macro_abstract.tcl` runs the full deck on the GDS with the macros as their LEF
  abstracts: every placed cell and wire, against the macros' pins and obstructions too. A
  positive control (a 0.05-um met1 square painted in the core) gives 12 errors.
  `MAGIC_CAPTURE_ERRORS: false`: OpenLane counted Magic's unknown-layer notes while it only
  read the macro's bounding box.
* **The macro's read timing.** It registers its inputs at its clock's rising edge and drives
  `dout` after the falling edge, so on the tile's clock the read-modify-write's adder had half
  a cycle. `bf16w_tile.py` now clocks the macros inverted: address and data are taken half a
  cycle after the registers that drive them, the read data arrives just after the next rising
  edge -- the same memory cycle for cycle (the `sram="model"` tests pass unchanged).
* **Channels.** The macro has pins on all four sides (port 0 bottom and left, port 1 top and
  right): every edge needs room for wires.

s12: 37,366 cells (of which six macros: 1.144 mm^2), 1.304 mm^2 of instances on a 1.5 x
1.6 mm die (2.4 mm^2), 759 mm of wire, 20.5 mW at the typical corner. Left: 14 antenna nets
and 1,305 max-slew pins on long nets around the macros (each macro has pins on all four
sides; a lane's read-modify-write runs from port 1 at its top to port 0 at its bottom); the
macro's liberty is its TT one at every corner. Against flip-flops: the same tile with its
accumulators as flip-flops (`exact_tile`, run t3, `results/sky130_exact_tile.json`) is DRC- and
LVS-clean through the same flow too (detailed routing 32,757 -> 2,137 -> 54 -> 0 violations),
but needs 2.34 mm^2 of cells (256,629 instances) on a 5.03 mm^2 die, leaves 386 antenna nets,
-2.41 ns setup at the slow corner and -1.89 ns hold, and draws 177 mW: the SRAM tile's die is
about 2.1x smaller and its power about 8.6x lower, although OpenRAM's 1 KB macro is large
(0.19 mm^2). (Its heuristic diodes are off: with them OpenROAD's antenna checker crashed.)


### Two-lane SRAM tile runs (`results/sky130_exact_tile_sram2.json`: d3)

The two-lane tile (`exact_tile_sram2`: `acc_lanes=2, defer_depth=16`, CLM-80) -- the same
bits as the three-lane tile, a route's third term deferred through a FIFO -- with four
macros instead of six, on a 1.5 x 1.07 mm die (d1 did not finish).

| run | change | outcome |
|---|---|---|
| d2 | the SRAM tile's config, four macros, 1500 x 1070 um | route DRC 0, LVS 0, Magic DRC 0; **-0.934 ns** at the slow corner (12 paths): a ripple chain of 21 OR gates that Yosys/ABC's default area script built for a wide OR |
| **d3** | `SYNTH_STRATEGY: "DELAY 1"` | **setup and hold met at all nine corners (worst +3.13 ns slow, +6.11 typical; hold +0.036)**, route DRC 0, LVS 0, Magic DRC 0; 8 antenna nets |

d3: 44,882 cells (of which four macros: 0.763 mm^2), 1.000 mm^2 of instances (64 %) on a
1.605 mm^2 die, 22.0 mW (d2's area script: 35,915 cells, 0.952 mm^2, 19.7 mW). Against the
three-lane tile (s12: 2.4 mm^2 die, 20.5 mW) the die is **1.50x smaller** for 0.137 % more
pass cycles on 12 tiles (the bubbles, CLM-80), so about 1.49x the throughput per die area; its slack at
the slow corner went from +0.032 to +3.13 ns. Its standard cells are 0.237 mm^2 (s12: 0.160):
the FIFO and the delay script's faster gates. Left, as in s12: 1,813 max-slew pins around
the macros and 8 antenna nets.
