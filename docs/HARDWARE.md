# HARDWARE RESEARCH DIRECTIVES

RailNet's ultimate ambition extends beyond CPU/GPU runtime abstractions. Because RailNet maps continuous floating-point spaces into discrete combinatorial routing structures, it naturally translates into specialized hardware architectures.

## ASIC / FPGA Roadmap

The mathematical operations required for a RailNet forward pass are uniquely suited for spatial computing (FPGAs) or Application-Specific Integrated Circuits (ASICs). The core transformation replaces Dense Matrix Multiply-Accumulate (MAC) grids with **Routing Fabrics**.

### 1. The Routing Fabric

In traditional architectures, weights are loaded from HBM/DRAM into SRAM, where they are multiplied by inputs. 

In a RailNet Architecture (`RailFabric` concept), the **Shared Rails** are permanently stored in ultra-fast local registers (e.g., 96 float registers on-die). The "weight matrix" is replaced by a massive routing switch.

When an input vector $X$ arrives, the hardware uses the compressed **Route Map** (which dictates which Rails apply to which $(i, j)$ element) to physically route the inputs to summing junctions.
- No `fma` (fused multiply-add) instructions are executed across the bulk matrix.
- Instead, inputs are purely routed and accumulated (adds/subtracts based on the term sign).
- The final sum at each router node is multiplied *once* by the canonical Rail value.

### 2. Multiplier-less Inference

By pushing the complexity into the routing topology, RailNet effectively removes millions of multiplier circuits from the hardware pipeline, replacing them with cheaper multiplexers and adders.

- Dense layer: $O(N \times M)$ Multiplications
- RailNet layer: $O(N \times M)$ Additions + $O(N)$ Multiplications

### 3. Latency and Power Target

If fully realized in hardware, RailNet targets lower dynamic power from fewer multipliers. It
does **not** eliminate weight traffic: the per-weight route map must still be read, at 12–13
bits per weight on Gemma3 1B versus 16 for dense BF16 (the compact artifact's linears are
0.80× dense bytes, `results/rnmodel_verification.json`). These are targets, not measurements —
no RailNet silicon or programmed FPGA exists.

## Status of the hardware path (2026-09-25)

| Piece | State | Evidence |
|---|---|---|
| INT8 W8A16 tile (int8 rails, int16 activations, ≤3 terms/route) | RTL simulated bit-exact | `hardware/rtl/test_int8_tile.py`, `tests/hardware/test_pcie_end_to_end.py` |
| 4-tile grid on ECP5-85F | placed & routed, 93.01 MHz post-route (small config) | `results/fpga_grid_harness_pnr.json` (CLM-05) |
| PCIe driver hardware path ↔ RTL | exact INT8 results in co-simulation | `tests/hardware/test_driver_rtl_cosim.py` (CLM-24) |
| sky130 1-tile with SRAM macro | routed; DRC 14 violations (at the SRAM macro's edges); **LVS not matching** — the remaining gap traced to 85 cells with unconnected n-wells beside the macros; fix (`PL_MACRO_HALO 10 10`) being run | `results/sky130_signoff_1tile.json`, `results/sky130_signoff_root_cause.json` (CLM-17) |
| BF16 tile (float32 accumulators) | RTL simulated bit-exact to its golden model; unpipelined, 13.65 MHz / 10,207 LUT4 on ECP5; not in the grid | `hardware/rtl/bf16_tile.py`, `results/rtl_timing.json` (CLM-33) |
| BF16-weight tile (exact BF16 rails, 32-bit fixed-point activations, exact integer Stage B, 3 or 4 lanes) | RTL simulated bit-exact to its golden model, incl. 64 consecutive real Gemma weights; 70.9 MHz / 3,632 LUT4 / 14 EBR on ECP5 (4 lanes: 72.0 MHz / 4,005 / 18) | `hardware/rtl/bf16w_tile.py`, `results/bf16w_tile_pnr.json` (CLM-34) |
| BF16-weight card: grid + top + PCIe driver (`datapath="bf16w"`) | driver → RTL → driver exact to the golden model on real Gemma weights, also resident (6 writes, 0 reads per layer); 2.1e-8 from the checkpoint product where INT8 is 1.9%; 4-tile grid 64.98 MHz / 40 EBR on ECP5 (256-entry codebook), 100 EBR with a 4,096-entry codebook for resident layers | `tests/hardware/test_bf16w_card_cosim.py`, `results/rtl_cosim_bf16w_slice*.json` (CLM-35) |
| Card top-level (`RailNetCardTop`): resident top in its own clock domain behind async FIFOs for CSR, activations, model load and results; DRAM port in the core domain | driver → RTL → driver exact with two unrelated clocks (core slower and faster than the host), INT8 and BF16-weight; exported to Verilog with a board-facing wrapper; placed & routed with both clocks: INT8 core 89.79 / host 135.78 MHz, exact-weight core 70.69 / host 134.93 MHz; every layer's rails + codebook in card DRAM (CLM-39) | `tests/hardware/test_card_top_cosim.py`, `tests/hardware/test_card_wrapper_verilog.py`, `results/fpga_railnet_card4*_pnr.json` (CLM-38) |
| PCIe link, DMA engine, board bring-up | **not done — needs a physical card** | CLM-08 |
| Weight streaming (route ids on the activation stream, no per-tile route table) | RTL simulated exact, incl. real Gemma weights | `tests/hardware/test_weight_stream_cosim.py`, `results/rtl_cosim_real_slice_stream.json` (CLM-25) |
| Resident weights: card-side weight memory, fetch engine, activation record/replay | RTL simulated exact, incl. real Gemma weights; memory is an on-chip stand-in | `hardware/rtl/resident.py`, `tests/hardware/test_resident_weights_cosim.py`, `results/rtl_cosim_modes_16x128.json` (CLM-26) |
| Card DRAM + its controller, host DMA engine | **not designed** — needs a board choice | see below |
| Two-lane exact tile (`acc_lanes=2`): a route's third term deferred through a 16-entry FIFO, the driver's bubbles | RTL and driver co-simulation exact against the three-lane golden model, incl. real Gemma weights; bubbles 0.137 % of pass cycles on Gemma3 1B (measured); sky130 SRAM tile 0.952 mm^2 of cells / 1.605 mm^2 die vs 1.304 / 2.4 (run d1) | `hardware/rtl/bf16w_tile.py`, `railnet/runtime/defer_plan.py`, `results/two_lane_tile.json` (CLM-80) |
| Wide programming (`prog_entries`): codebook and rails written w entries a cycle | co-simulation exact (w = 2, 4); one layer's dispatch 1,212 -> 983 cycles at w = 4 | `tests/hardware/test_wide_programming.py` (CLM-81) |
| Layer unit blocks: float64 add / multiply / divide / sqrt / rint / exp, attention scores in the host's order | RTL simulated, numpy's / hostmath's bits; sky130 synthesis 0.024 / 0.116 mm^2 (add / multiply), 1.28 mm^2 for 8 multiply-adds a cycle | `hardware/rtl/fp64.py`, `hardware/rtl/layer_unit.py` (CLM-82); the main card: `docs/MAIN_DESIGN.md` |

**The memory system is the missing architecture piece** (measured,
`research/hw_codebook_pressure.py` → `results/hw_codebook_pressure.json`). Each tile holds a
small codebook of decoded routes (RTL default 64 entries) and a route table the driver fills
over AXI-Lite. Real Gemma3 1B rows use ~650–1,600 distinct routes each, so with the default
codebook a pass covers ~64 inputs (gate_proj: 18 passes per 4-row group). A 1,024-entry
codebook cuts that to 3, after which the route table is the limit. But at *every* codebook
depth, in-band programming costs **~5.5–5.9 AXI-Lite writes per weight per inference**,
because the route table (one entry per weight) is rewritten every pass. For a 1B-parameter
model that is ~4×10⁹ register writes per token. So a card for real models has to keep the
routing tables resident on the card (~1.1 GB for Gemma3 1B) and stream them to the tiles by
DMA, with each tile's codebook holding a tensor's full route set (thousands of entries). The
current tile grid is a compute prototype for that system, not the system.

**First step taken — weight streaming** (`RailNetTop(weight_stream=True)`): each AXI-Stream
beat carries the activation plus one 16-bit route id per tile (80 bits for 4 tiles), and the
tiles have no route table at all. The driver programs rails and codebook once per layer over
CSR and streams everything else. On the real 8×128 Gemma slice this is exact on the RTL with
2 passes instead of 4, 5,704 simulated cycles instead of 16,909, and 1,762 CSR writes instead
of 5,469 — and the CSR count is now a per-layer constant (rails + codebook) rather than
~5.3 per weight. For INT8 layers a 256-entry codebook holds every route (one per int8
value), so a whole layer is one pass per output group. What is still missing is the part
that makes this a card: on-card DRAM holding the ~0.7–1.1 GB of route ids, and a DMA
engine that interleaves them with activations at the stream's width. Today the host builds
the beats.

**Second step — resident weights** (`hardware/rtl/resident.py`, `ResidentWeightTop`): the
fetch engine now sits on the card. Route ids are loaded into a weight memory once per model
(`RailNetPCIeDriver.load_resident`, one word per output group and input). For each
activation the engine reads the matching word and builds the wide beat itself. The first
output group *records* the activation vector into an on-card buffer, and the remaining
groups *replay* it, so the host sends each activation vector once per layer. On a real
16×128 Gemma slice (4 output groups), all three modes are exact on the RTL
(`results/rtl_cosim_modes_16x128.json`):

| Mode | Passes | Cycles | CSR writes | Host → card bytes per inference |
|---|---|---|---|---|
| route table | 8 | 33,413 | 10,803 | 2,048 (x per pass) |
| weight stream | 4 | 7,448 | 2,204 | 5,120 (x + route ids per group) |
| resident | 4 | 7,465 | 2,213 | **512** (x once) |

Almost all remaining CSR writes were rails + codebook, re-programmed per layer per token and
per tile. **Broadcast + auto-increment programming** (`REG_PROG_DATA_INC`, `REG_PROG_ADDR` bit
11) now writes each entry once for all tiles with one register write: resident mode on the same
slice drops from 2,213 to 213 CSR writes (1,465 simulated cycles), still exact. **On-card
programming engine:** every layer's rails + codebook now also sit in card program memory,
and two register writes (`REG_PLAYER_BASE`, `REG_PLAYER_GO`) make an engine copy them into
all tiles at one entry per cycle. While it runs, the wrapper holds off AXI-Lite writes: 31
CSR writes per inference on the slice, still exact. **Layer sequencer:** `REG_SEQ_SHAPE` +
`REG_SEQ_GO` make the card walk every output group itself (weight base, record/replay, tile
mask, start), so a layer costs the host **6 register writes and no reads**, and the slice
runs exact in 1,044 cycles. The host-side work per layer is now: stream the activation vector
once, and collect the results.

**DRAM-ready fetch:** the weight fetch now goes through a generic in-order request/response
port with a prefetch FIFO (`weight_port="external"`), so a DRAM controller can be attached.
Against a simulated DRAM it is exact at every latency and rate tried
(`results/dram_latency_sweep.json`). A FIFO as deep as the latency hides it; the memory must
deliver one word (N × 16 bits for N tiles) per cycle. With cross-group prefetch, the
sequencer streams a whole layer's weights as one run, so the latency is paid once per layer:
latency 200 with a 256-entry FIFO costs +11.7% (down from +47%).

**The card top-level** (`hardware/rtl/card.py`, `RailNetCardTop`) is what a board
integration instantiates: the resident top in a core clock domain, and every host-facing
interface — AXI-Lite CSR, activation stream, model-load stream, result stream, IRQ — in the
PCIe clock domain, crossed through Gray-coded asynchronous FIFOs. The weight port stays in
the core domain, toward the DRAM controller. The unchanged PCIe driver runs against it in
co-simulation with a 100 MHz host clock and a core clock of 77 or 143 MHz, INT8 and
BF16-weight, all exact (`tests/hardware/test_card_top_cosim.py`). One ordering rule came out
of it: a model load and the register writes after it travel through different FIFOs, so the
card holds off AXI-Lite writes until the load FIFO has drained — without that, a slow core
put the last program words into the wrong memory. `python -m hardware.rtl.export --card`
writes it as Verilog (`railnet_card_top.v`), and `hardware/fpga/railnet_card_wrapper.v` is
the board-facing wrapper (reset synchronizers, two H2C channels, C2H, IRQ, DRAM port). Placed
and routed with its two clocks on an ECP5-85F (host on the 100 MHz pin, core from a PLL,
`pnr_harness.py --card`), the INT8 card closes at **89.79 MHz core / 135.78 MHz host**
post-route, 9,123 LUT4 / 6 EBR (`results/fpga_railnet_card4_pnr.json`); the exact-weight card
(96 rails, single-banked 8,192-entry codebook, 4 lanes) at **70.69 MHz core / 134.93 MHz host**,
18,568 LUT4 / 104 EBR (`results/fpga_railnet_card4_bf16w_pnr.json`).

**The program store is in card memory** (`ResidentWeightTop(prog_port="external")`, the
default for the card export and P&R): each layer's rails and codebook sit in card DRAM right
after its weights, and the programming engine reads them through the weight port while the
weight fetch is idle. An on-chip program memory cannot hold a model — Gemma3 1B needs 52,234
program words for INT8 (about half an ECP5-85F's block RAM) and 704,773 for BF16 weights
(25 Mbit, ~7× the device's block RAM) — so before this the driver ran out of room after a few
layers. In card DRAM they take 0.03% / 0.4% of the weights' memory on a 4-tile card. Co-simulated
exact: every layer of a 14-layer card image in both orders through a DRAM with latency, the
BF16-weight card, and the card top with weights and programs in DRAM on the core clock
(`tests/hardware/test_card_image_cosim.py`, `test_card_top_cosim.py`; CLM-39).

**The host interface at the byte level** (`railnet/runtime/card_dma.py`, `docs/CARD_INTERFACE.md`):
the bytes each DMA channel and the card memory carry, and a driver bridge over any board's DMA
engine; the driver runs exactly through those bytes into the RTL
(`tests/hardware/test_card_dma_bytes.py`, CLM-40). `docs/CARD_INTERFACE.md` is the hand-off for a
board integration. The route-table wrapper (`railnet_pcie_wrapper.v` around
`RailNetDualClockTop`) and the driver paths written for it — `LitePCIeBridge`'s int16
activations, the XDMA path — are marked legacy; `LitePCIeBridge` also serves as the card's
`DmaTransport` for CSR, activations and results. `build_fpga.py --with-wrapper` now targets the
card wrapper; tech-mapped for Artix-7 by Yosys (no timing), the default INT8 card is 3,330
logic LUTs + 205 LUT-RAM cells, 3,553 FF, 9 DSP48E1, 4 RAMB18 + 1 RAMB36
(`results/fpga_card_wrapper_artix7_synth.json`).

**A model on the card** (`railnet/runtime/card_device.py`): `CardDevice` runs a card image's
linears on a card through the driver, as the runtime's `backend="card"`. A small Gemma3-architecture
model (synthetic weights) generates on the card top's RTL through the whole host stack —
driver, the byte-level interface, weights and programs in DRAM, two clocks — with logits
bit-identical to the CPU emulator that ran Gemma3 1B, 6 register writes and 0 reads per linear
(`results/rtl_card_generation.json`, CLM-41). The exact card does the same with the model's
lossless compile (`ExactCardDevice`): logits bit-identical to `Bf16wCardEmulator` and on the same
BF16 bits as the exact CPU rail path (`results/rtl_card_generation_bf16w.json`).

What a real card still needs, and none of it is designed yet because it depends on the board:
1. **Card DRAM and its controller** (e.g. LiteDRAM, or an AXI4 bridge to a vendor controller)
   attached to the card top's `w_req_*` / `w_resp_*` port (weights and programs), with a second
   port for the host's DMA writes at model load.
2. **A PCIe endpoint and DMA engine** (e.g. LitePCIe) attached to the card wrapper's AXI-Lite,
   activation, model-load and result ports, in the PCIe clock domain.
3. **A board build**: pin constraints, the PLL for the core clock, and the vendor flow
   (or nextpnr/openXC7) for the chosen FPGA.

**Throughput model** (`research/card_throughput_model.py`, MODELLED): one weight per tile per
cycle plus 81 cycles per pass (measured with the RTL's counter), and ~1,820 LUT4 per tile with a
256-entry codebook, 97.9→84.8 MHz from 1 to 8 tiles (nextpnr post-route, `-noabc9`). The codebook used to
be read combinationally and built from LUTs (~3,660 LUT4 per tile). A registered read, one
cycle of decoder latency, now maps it to block RAM. For INT8 Gemma3 1B the model predicts
~0.46 tok/s (4 tiles, ECP5-85F), ~1.6 (38 tiles, the most that fit), ~7.3 (64 tiles) and
~25 (256 tiles). Weight streaming overlaps compute in the RTL as built: the prefetch FIFO fills
while a pass runs, and `results/dram_latency_sweep.json` has a 4-group layer at half memory
bandwidth taking 2,163 cycles against a 2,048-cycle memory bound (+5.6%), not the 3,470 a
serialized fetch would take — so the model's headline is the max of compute and memory
(1.2 / 4.7 / 13 tok/s if they were serialized). With `ResidentWeightTop(route_w=8)` the weight
words carry 8-bit route ids (all INT8 needs; co-simulated exact), which is the model's one byte
per weight — the default 16-bit field would double the card-memory traffic. The weight and
activation memories here are on-chip `Memory` blocks standing in for card DRAM. A real card
needs a DRAM controller (e.g. LiteDRAM on an FPGA board) behind the same load/fetch
interface, sized for ~0.7 GB of 8-bit route ids for an INT8 Gemma3 1B.

## The BF16 path: what a card needs to stay on the exact result

The CPU runtime is exact because it computes in float64 in one fixed order. A card has
narrower arithmetic, so `research/bf16_datapath_study.py` fed the real inputs of 21 Gemma3 1B
linears (layers 0, 13, 25; 6 tokens; 317,952 outputs) through bit-accurate models of candidate
datapaths and counted outputs whose BF16 bits differ from the exact CPU result
(`results/bf16_datapath_study.json`, MEASURED):

| Activations into the card | Datapath | Outputs off the exact result |
|---|---|---|
| BF16 (round to nearest even) | any: float64, float32 tile, dense float32 matmul | **39.1%** |
| 16-bit block fixed point | integer Stage A, float32 Stage B | 11.6% |
| 24-bit block fixed point | integer Stage A, float32 Stage B | 0.11% |
| 24-bit block fixed point | integer Stage A, exact Stage B | 0.11% |
| 32-bit block fixed point | integer Stage A, float32 Stage B | 0.018% |
| **32-bit block fixed point** | **integer Stage A, exact Stage B** | **0.0009% (3 outputs)** |
| float32 | float32 Stage B | 0.020% |
| float32 | float64 | 0.0019% (6 outputs) |

(The exact Stage B is modelled with the float64 rail path, which is within ~1e-15 of the exact
sum and so lands on the same BF16 bits; the RTL's own exactness is checked against rationals.)

- **Rounding activations to BF16 is what moves the result**, not the accumulator. Given BF16
  inputs, every float32 datapath lands within 0.012–0.015% of float64 arithmetic. A
  conventional dense BF16 accelerator shows the same 39% (124,213 vs 124,212 outputs). A card
  fed BF16 activations cannot reproduce the exact CPU path, whatever its accumulator.
- **Fixed point needs no float adder in the per-input loop.** Activations as one power-of-two
  scale per vector plus integers make Stage A an exact integer sum — the INT8 tile's lane,
  widened — so only Stage B, once per rail per output, needs float32.
- **The rail representation itself costs nothing:** in all 697,761,792 weights of the model
  the rail sum equals the checkpoint weight exactly in real arithmetic, not only after rounding
  (`research/route_value_exactness.py` → `results/route_value_exactness.json`; the compiler's
  check rounds, by truncation, so it would have accepted a sum up to one BF16 ulp off). The
  rail-factored product is the dense product.
- 0.17% of these weights need four terms; the tiles decode three, so a real layer needs a
  fourth lane or a compiler constraint.
- An exact fixed-point Stage A for BF16 activations would need 76 bits: activation vectors span
  a median of 15 and up to 54 binades.

**Found on the way:** the RTL float32 multiplier (`Fp32Multiplier`, the BF16 tile's Stage B)
truncated its 48-bit product instead of rounding. About half of all products were 1 ULP low,
and subnormal inputs came out as powers of two; both are fixed (IEEE round to nearest even,
flush-to-zero for subnormals). The float32-accumulating BF16 tile is now bit-exact to a golden
model (`railnet/runtime/bf16_tile_model.py`), including on a real Gemma row.

**The BF16-weight tile** (`hardware/rtl/bf16w_tile.py`, `RailNetBf16wTile`) is built on that
result: the INT8 tile's structure with the model's own BF16 rails, and no float adder at all.
Activations arrive as 32-bit block fixed point (the host keeps one power-of-two scale per
vector), and Stage A is the INT8 lane widened to 48-bit exact integer sums. Stage B is exact
too: each BF16 rail is its signed 8-bit significand and a shift from the layer's smallest rail
exponent (one register, `rail_exp_base`), and `(G0 + G1 + ...) × significand << shift` is added
into a 113-bit integer accumulator. Converting that sum to float32 (round to nearest even) is
the tile's only rounding; the host applies the two power-of-two scales. So the tile returns the
exact dot product of the checkpoint's BF16 weights with the fixed-point activations, rounded
once. It covers non-zero rails within 47 binades of each other (Gemma3 1B's layers span at most
36; zero rails, which a compiler pads a palette with, add nothing and are ignored) and raises
`range_error` otherwise; four lanes (36-bit codebook words) take four-term routes. The
float32 Stage B (`stage_b="float"`) is kept for comparison.

It is bit-exact to its golden models (`exact_tile_row`, `fixed_tile_row`) on random data — 3
and 4 lanes, rails over ~40 binades, subnormal rails, full 32-bit activations — and on **64
consecutive real weights** of a layer-0 `q_proj` row (a four-term route included; the test
first checks that the route ids reproduce the checkpoint's weights), where it also equals the
dot product computed with exact rationals, rounded once. Six injected
bugs (no hidden bit, a shift off by one, a dropped fourth lane, a broken leading-zero count, no
rounding, subnormal exponents) each fail the tests. On ECP5-85F, one tile with 96 rails and a
256-entry codebook (the module's ports as pins, as in `results/rtl_timing.json`;
`results/bf16w_tile_pnr.json`; post-route):

| Tile | Fmax | LUT4 | FF | EBR | DSP |
|---|---|---|---|---|---|
| INT8 (32 int8 rails) | 91.4 MHz | 1,677 | 549 | 1 | 2 |
| **BF16-weight, exact Stage B** (96 BF16 rails, 32-bit activations) | **70.9 MHz** | **3,632** | 1,380 | 14 | 3 |
| BF16-weight, exact Stage B, four lanes | 72.0 MHz | 4,005 | 1,577 | 18 | 3 |
| BF16-weight, float32 Stage B | 35.9 MHz | 3,105 | 967 | 14 | 4 |
| float32-accumulating BF16 (96 rails, 64 entries) | 13.7 MHz | 10,207 | 434 | 0 | 4 |

The float32 Stage B was held back by its single-cycle float32 accumulate; the exact Stage B
replaces it with an integer adder and pipelines the rest, and runs at ~78% of the INT8 tile's
clock at ~2.2× its area.

**The BF16-weight card** (`RailNetTop(datapath="bf16w")`, CLM-35) wires those tiles into the
grid, top and PCIe driver: 32-bit activation fields on the stream, codebook words above 32 bits
through `REG_PROG_DATA_HI`, the layer's rail exponent base in `REG_RAIL_EXP_BASE`, `range_error`
in STATUS bit 4. The driver quantizes each activation vector to 32-bit block fixed point,
programs the BF16 rails as they are, and rescales each float32 result by two powers of two. In
RTL simulation, through the driver's real code path, every output of a synthetic layer (both
modes, codebook chunks accumulated in Stage A) and of 8×128 real layer-0 `q_proj` weights
equals the golden model. On the INT8 card's comparison slice (8×128 of layer-0 `gate_proj`, a
real token embedding; `research/rtl_cosim_bf16w_slice.py`):

| Card | Error vs the float64 product of the checkpoint weights (relative L2) |
|---|---|
| INT8 (int8 weights, int16 activations) | 1.9% |
| **BF16-weight** (exact BF16 rails, 32-bit activations, exact sum) | **2.1×10⁻⁸** |

**FP16 rails on the same tiles** (`fp16_rails=True`, 2026-09-26, CLM-46): the exact Stage B also
decodes FP16 rails -- 5-bit exponent, 11-bit significand, host scale 2^(base − 25) instead of
2^(base − 134) -- selected per layer by bit 8 of `REG_RAIL_EXP_BASE`, so one card runs BF16 and
FP16 layers. The sum stays an exact integer; the only rounding is the final float32. With the
option off (the default) the generated RTL is identical to the BF16-only design, so the P&R
numbers above still describe it. The FP16-capable tile, placed and routed with the BF16-only
one in the same session (`research/bf16w_tile_pnr.py` → `results/bf16w_tile_pnr_fp16.json`,
ECP5-85F, one seed each): 3 lanes 71.3 MHz / 3,557 LUT4 against 71.0 MHz / 3,535; 4 lanes
71.0 MHz / 3,874 against 73.6 MHz / 3,854 -- about 20 LUT4 and 15 FF, the same DSP and block
RAM; the Fmax differences are within one-seed noise. (This session's toolchain gives the
BF16-only exact tile 3,535 LUT4 / 8 EBR where the published run above gave 3,632 / 14.) The
whole card too, both ways in one session (`python -m hardware.fpga.pnr_harness --card --datapath
bf16w ... [--fp16-rails]`, 4 tiles, 96 rails, 8,192-entry codebooks): 17,635 against 17,537 LUT4
(+0.6%), 7,605 against 7,544 FF, the same 104 EBR and 13 DSP, both meeting the 62.5 MHz core /
100 MHz host clocks (core 66.0 / 64.1 MHz post-route). In RTL simulation: tile outputs equal the golden model
with FP16 rails over the whole fp16 range (subnormals, ±max); times their scale they equal the
float32 rounding of the exact rational sum; one tile switches BF16 → FP16 → BF16 layers; and a
compiled FP16 model runs on the card top (card DRAM, two clocks, byte-level interface) with
logits bit-identical to `Bf16wCardEmulator` on the F16 weights and on the exact CPU path's BF16
bits, at one extra CSR write for the whole model.

All 8 outputs land on the exact CPU result's BF16 bits. 7,068 simulated cycles and 2,127 CSR
writes with route tables, 3,972 and 1,093 with weight streaming.

**The whole model through the card's arithmetic** (`railnet/runtime/bf16w_card_emulator.py`,
bit-exact to the golden model; `research/bf16w_card_quality.py`, CLM-36): with every linear of
Gemma3 1B computed as the BF16-weight card computes it, against the exact float64 forward pass
on 3 prompts × 8 greedy tokens — top-1 3/3, mean KL ~4×10⁻¹⁵, greedy 24/24 identical, 39 of
786,432 prompt-end logits on different BF16 bits, largest logit difference 3.4×10⁻⁶. The INT8
card on the same prompts: KL 3.5×10⁻⁴. Wider (`research/card_quality_wide.py`, with the native
emulator): 24 prompts × 32 greedy tokens — English, Turkish, German, code, SQL, HTML,
arithmetic — **24/24 continuations identical to the exact CPU path (768/768 tokens)**, 286 of
6,291,456 prompt-end logits on different BF16 bits; a 295-token passage teacher-forced —
**top-1 295/295, perplexity 26.0839258 on the card against 26.0839259**, mean KL 2.1×10⁻¹⁴,
largest logit difference 6.1×10⁻⁶ (`results/card_quality_wide.json`, 24 min).

**Resident mode and the codebook.** On the resident top (`ResidentWeightTop(datapath="bf16w")`,
weights in card memory, on-card engine and sequencer, six writes per layer) every tile's
codebook must hold the layer's whole route set. A BF16 Gemma3 1B linear uses 2,676–4,780
distinct routes (median 3,700; 12–13-bit route ids), against at most 256 for INT8. With a
4,096-entry codebook — enough for the median layer, not the largest — the 4-tile grid routes at
66.76 MHz with **100 EBR** (25 per tile: 16 codebook, 8 lanes, 1 rails;
`results/fpga_grid4_bf16w_cb4096_harness_pnr.json`), so about 8 such tiles fit an ECP5-85F, and
every layer would need 8,192 entries. The codebook's second bank exists to program the next
layer while one runs, but on 8 tiles loading every layer's routes costs ~0.8% of a token's
compute cycles (~10% on the smallest layers), so `codebook_banks=1` drops it: an 8,192-entry
single-banked codebook, enough for every layer, routes at **68.89 MHz with the same 100 EBR**
(`results/fpga_grid4_bf16w_cb8192_1bank_harness_pnr.json`) — about 8 tiles on an ECP5-85F. A
true-dual-port block RAM serving two tiles' codebook reads per cycle would halve it again (not
built); a larger FPGA (UltraRAM / M20K-rich) has room for it as is.

**Rails, lanes and overlapped passes (2026-09-29, [RAILS.md](RAILS.md), CLM-53).** The
compiler now defaults to 256 rails with at most 3 route terms, so the exact tile needs three
Stage A lanes, not four. Two RTL changes go with it:

* **Read-and-clear.** Stage B zeroes each accumulator as it reads it (`StageAInt8Bram.clear`;
  CTRL bit 7, set by the driver on a linear's last chunk and always by the sequencer), and the
  top tracks that the accumulators are clean, so the next pass skips the flush walk: a pass
  costs in_features + rails + 23 cycles instead of in_features + 2 x rails + 27 (21 and 25
  until Stage B's start was registered in every tile, 20 and 24 until the exact Stage B's
  float conversion took a fourth pipeline stage).
* **Overlapped passes** (`overlap=True` on the tile, grid, `RailNetTop`, `ResidentWeightTop`,
  `pnr_harness.py --overlap`): each lane has two accumulator banks; a clearing pass hands its
  bank to Stage B and the sequencer's next pass streams into the other at once (a split
  input / output control FSM; host-started passes still wait for the previous one). An output
  group then costs in_features + 8 cycles at any rail count (`results/card_layer_cycles.json`).
  It doubles each lane's accumulator block RAM.

The exact Stage B also decodes each rail -- its significand, sign and shift -- in the cycle that
reads it, so the next cycle is the multiply alone: the first 256-rail card missed 62.5 MHz
(59.94) on a path through the significand multiplexer, the multiply and a 60-bit negation.

Whole 4-tile card (`pnr_harness.py --card --datapath bf16w --fp16-rails`, 8,192-entry
codebook, ECP5-85F, one seed): 96 rails / 4 lanes 72.87 MHz, 16,982 LUT4, 104 EBR; **256 rails
/ 3 lanes 71.29 MHz, 16,073 LUT4, 92 EBR**; 256 / 3 with overlap 74.11 MHz, 18,295 LUT4, 116 EBR.
Real Gemma3 rows at the default -- 16 whole rows of layer-0 gate_proj, 1,152 inputs, 256 rails,
2,070 routes loaded by the on-card engine -- are exact on the resident card, 16 / 16 on the CPU
exact path's BF16 bits (`results/rtl_cosim_bf16w_slice_resident*.json`).

**Throughput of the exact-weight card** (`research/card_throughput_model_bf16w.py`, MODELLED):
each configuration from its own whole-card P&R and its layer cycles measured on the resident
card (groups x (in_features + per group) + per layer), a weight costs 13 bits of card-memory
traffic (`route_w=13` addresses the 8,192-entry codebook; 11.39 with the coded stream, measured
over the whole model; INT8: 8), and the engine loads each
layer's real route set. Streaming overlaps compute, as built:

| Setup | 96 rails, 4 lanes | 256 / 3 | 256 / 3, overlap | 256 / 3, codebook per pair | 256 / 3, pair + overlap | 256 / 3, pair + coded stream | ..., + shared rails | INT8 card |
|---|---|---|---|---|---|---|---|---|
| ECP5-85F, tiles that fit (exact: 8 / 9 / 7 / 12 / 8 / 12 / 12 placed; INT8: 38) | 0.77 | 0.77 | 0.73 | 0.97 | 0.84 | 1.05 | **0.90** | 1.58 |
| 64 tiles, larger FPGA | 5.8 | 5.2 | 6.3 | 5.3 | 6.3 | 5.3 | **6.4** | 7.3 |
| 256 tiles, larger FPGA | 15.7 | 15.7 | 15.7 | 15.7 | 15.7 | 17.6 | **17.8** | 25.3 |

The coded-stream column uses the median core clock over five placement seeds (73.22 MHz;
71.68-75.19, `results/fpga_railnet_card4_bf16w_fp16_cbshare_code10_r256_l3_seeds_pnr.json`,
`pnr_harness.py --seeds 1,2,3,4,5`); the others one seed each, which moves them by a few
percent. **Every row but the placed 12-tile card takes the 4-tile card's clock**, also for
64 and 256 tiles, and that is an assumption, not a measurement: the whole 12-tile card
(CLM-56) met 37.94 MHz first, because one path grew with the tile count (the coded-stream
decoder's chain through the beat, since removed), then 56.96 and, placed for 50 MHz, 62.89
-- below the 4-tile card's 73. A larger grid is claimed only once it is placed and routed
itself.

**These rates count the card's linears only.** A token also needs the host's own work --
embedding, norms, attention, GELU and the LM head over 262,144 tokens -- which one
sequence's decode runs between the card's passes. Measured with a card that answers at
once (`research/host_step_cost.py`, `results/host_step_cost.json`, this repository's CPU):
~50 ms per token at 256 tokens of context, 36 of them the LM head (memory-bound over its
604 MB table). Greedy decoding needs only the LM head's largest logit, and the host now
takes it from an int8 copy of the table with a rigorous error bound per row, computing
exactly only the rows that could hold the maximum (`railnet/embedding.py: Q8ArgmaxHead`,
CLM-67: the same tokens, half the table read): 25.6 ms instead of 41.0 for one vector, 42.5
instead of 97.3 for four; with the attention steps trimmed, GELU's cube as `x * x * x` (numpy's
`x**3` is a `pow()` per element, 40x slower) and the host's BLAS on one thread (below),
**26.3 ms of host work per token at 256 tokens of context** (28.1 at 16, 46.8 at 1,024;
`results/host_step_cost.json`). The model reports `tok_s_with_host_work`: 14-tile
ECP5-85F 1.008 -> 0.98, 64 tiles 6.8 -> 5.8, **256 tiles 17.8 -> 12.1 tokens/s** -- on a
large card the host's work is still a third of the token. (Attention used to copy the
key/value cache for every query head, 70 ms per token at 1,024 tokens of context; it no
longer does.) numpy's BLAS (OpenBLAS) ran the attention's small products on every core,
and with any core busy -- another program, or the runtime's own background threads -- its
threads waited on each other: 20.8 ms of a decode step's host work at 1,024 tokens became
143 ms with a busy loop on one core of four. A model now sets one BLAS thread
(`railnet/blas.py`, `RAILNET_BLAS_THREADS`): 30-38 ms there idle or loaded, the same at 256
tokens, and hidden states that no longer depend on the machine's core count (three and
four threads split a prefill differently; `results/host_blas_threads.json`). Since
2026-10-06 the float64 path does not call the BLAS at all: the attention's products, exp,
tanh and the rotary tables are `railnet/hostmath.py`'s, in a defined order, the same bits
on every kind of CPU (CLM-69) -- OpenBLAS's kernel for the CPU and numpy's SIMD code had
changed the last bits of 98 % of the hidden states between CPUs.

**Stage B's start, registered in every tile (2026-10-06).** With the activation copies and
the AXI-Stream slice in place, the 12-tile Artix-7 card's critical path (seed 3: 53.50 MHz)
was the pass control's Stage B start: combinational from the abort flag (`aborting` gates
the pass state machine), out to every tile's `_starting` and from there to the synchronous
resets it drives -- 18.0 of 18.7 ns routing across the device. The grid now registers the
start once at the hub and once in each tile (`start_hub`, `start_t` with `LOCAL_COPY`), as
it does the flush: the tiles still start together, two cycles later; the control waits for
their done pulse; and a start on its way counts as busy, so an abort that comes meanwhile
waits for that Stage B. Same seed, same placement settings: **53.50 -> 63.08 MHz** core,
host 105.46 MHz (`results/artix7_card_pnr_t12_cg3_rmwreg_abort_startreg.json`; open-source
timing, not Vivado), the best 12-tile Artix-7 result so far (55.93 with the copies alone,
seed 1). A pass costs two cycles more. Modelled on the Acorn: 0.80 -> 0.90 tok/s.

**One codebook per pair of tiles** (`codebook_share=2` on the grid, `RailNetTop`,
`ResidentWeightTop`, `pnr_harness.py --codebook-share 2`; CLM-54). A resident layer puts the
same route set in every tile's codebook, so two tiles now read one through the two ports of
a true dual-port block RAM (`RouteDecoderPair`): port A is tile 2p's read and the
programming write (one address), port B tile 2p+1's read, declared transparent to the write
so that yosys keeps both tiles on one set of block RAMs (without that it copies the memory:
30 block RAMs for the pair instead of 15). Whole card at 256 rails / 3 lanes: 92 -> **62
EBR**, 16,073 -> 15,065 LUT4, 73.27 MHz; with overlap 116 -> 86 EBR, 74.47 MHz. 12 tiles fit
an ECP5-85F instead of 9, and it becomes bound by card-memory bandwidth, not compute.
Requires `codebook_banks=1` (no programming while a pass runs) and an even tile count.

About half to three quarters of the INT8 card's rate at the same tile count, for output on the exact result. On the block-RAM-bound ECP5-85F overlap costs more tiles than it saves cycles; the shared codebook is what helps there.

**What the weight stream could shrink to** (`research/route_id_entropy.py`,
`results/route_id_entropy.json`, measured on the 256-rail compile): the card streams 13 bits
per weight (an 8,192-entry codebook address). Over all 697,761,792 weights, the tightest fixed
width per layer is 12.82 bits (-1.4%), a two-level code with the best short width per layer
11.35 bits (-12.7%), the card's code below (one short width, 10 bits, for every layer) 11.39
bits (-12.4%), and the order-0 entropy of the route ids 10.44 bits (-19.7%). A three-class
prefix code the card could decode the same way ("0" + 9 bits, "10" + 10 bits, "11" + 13
bits, one setting for every layer) would stream **10.92 bits** (-4.1% on the card's code); a
four-class code with 2-bit tags does no better (10.92), nor does a setting per layer
(10.915) -- a few percent on the memory-bound rows, for a decoder with a prefix sum of
class lengths instead of a popcount (not built).

**The coded weight stream** (`ResidentWeightTop(route_code_short=10)`, also `RtlSimBridge`,
`pnr_harness.py --route-code-short 10`; `hardware/rtl/route_code.py`; CLM-55). Each route id
goes as 10 bits when its codebook address is below 1,024 -- the driver puts a layer's most
frequent routes there (`load_resident`) -- or as the full 13 bits, with a flag bit saying
which: 11 or 14 bits per weight, LSB first, one continuous stream per layer. A beat (one
input, every tile's id) carries its tiles' flags first, then the ids (CLM-56: with each
flag in front of its own id, finding id t took a chain through every id before it, the
12-tile card's critical path). `RouteCodeDecoder` sits between the prefetch FIFO and the core and turns card
memory words back into one beat of route ids per cycle: a bit buffer (a worst-case beat plus
two words) takes a word at its fill level and drops a beat's bits from the bottom (tiles + 1
possible shift amounts), and a decoded beat waits in an output register. The layer sequencer
runs it: `REG_SEQ_SHAPE` bit 24 marks a coded layer and `REG_SEQ_GO` carries the stream's
length in words, which the card cannot work out itself; a group the host starts itself
(`REG_X_MODE`) is always uncoded. Measured:

* real Gemma3 1B rows (16 whole rows of layer-0 gate_proj, 1,152 inputs, 2,070 routes, so
  12-bit addresses in this slice): **4,608 -> 4,327 card-memory words**, 16 / 16 on the CPU
  exact path's BF16 bits, **8,327 dispatch cycles, as uncoded** -- the decoder keeps up
  (`results/rtl_cosim_bf16w_slice_resident_cbshare_code10.json`); at 12-bit addresses a short
  code saves one bit and a long one costs one, hence -6% here against -12.4% at 13 bits;
* whole 4-tile card, 256 rails / 3 lanes, codebook per pair: **73.48 MHz, 16,668 LUT4
  (+1,603), 62 EBR** (unchanged; `..._code10_r256_l3_precaps_pnr.json`). The same card with
  the capability registers (CLM-57): 71.88 MHz, 16,338 LUT4, 62 EBR -- its critical path is in
  a tile's Stage B float rounding, two thirds of it routing, so the difference is one seed's
  placement, not the registers. The first build missed timing (51.64 MHz): yosys mapped the
  beat length, `n_long x 3`, to a DSP multiplier, and the decode, the core's handshake and the
  buffer update were one combinational path; the length is now a table of tiles + 1
  constants and the beat is registered before the core sees it.

**The clock is a spread, not a number.** The same card placed with five seeds: 71.68, 72.70,
73.22, 73.50, 75.19 MHz (median 73.22; LUTs and block RAM identical -- only the placement
moves), every one above the 62.5 MHz target. Modelled at the median (table above): on the
ECP5-85F 0.97 -> **1.05 tok/s** (+8%; 903 ms of weight streaming per token against 942 ms of
compute, so compute-bound again); at 256 tiles 15.7 -> **17.6 tok/s** (+12%). At 64 tiles,
compute-bound already, nothing gained.

**One rail memory for every tile** (`rail_share=True` on the grid and the tops,
`pnr_harness.py --rail-share`; CLM-58). A layer's rails are the same in every tile -- the
driver and the on-card engine write them by broadcast -- and every tile's Stage B issues the
same rail index in the same cycle (one start, one rail count). So the grid keeps one rail
memory (both banks) and reads it at tile 0's index for all of them; each tile's Stage B
takes the rail on a port instead of reading its own block RAM. Whole 4-tile card (codebook
per pair, coded stream): **62 -> 59 EBR**, 16,338 -> 16,222 LUT4, 72.83 MHz. A block RAM per
tile is what the ECP5-85F card is short of: by the 4-tile card's resources 14 tiles fit
instead of 12. `export --exact-card` includes it. **The whole 12-tile card with it, placed
and routed** (CLM-56): 47,012 LUT4 (56%), 167 / 208 EBR (80%), 37 DSP, 56.96 MHz placed for
62.5 -- the decoder serving 12 tiles the critical path (17.56 ns, 13.78 of it routing).
Placed for 50 MHz the same card routes **timing-clean at 62.89 MHz** (47,885 LUT4, 167 EBR;
`..._railshare_r256_l3_50mhz_pnr.json`; the decoder still critical, 15.9 ns, 12.59 routing),
so the ECP5-85F row uses this card at that clock: **0.90 tok/s** modelled, compute-bound. The card as it is now
(this, and the flags-first decoder): 16,355 LUT4, 59 EBR, 69.70 / 73.46 / 78.57 MHz over
three seeds -- and with the float conversion in four stages (below) 81.39 / 88.37 / 90.51
(`..._railshare_r256_l3_seeds_pnr.json`).

**The exact Stage B's float conversion in four stages** (CLM-60). With the rest of the card
fast enough, the 4-tile card's critical path on ECP5 and on Artix-7 alike was the last step
of `IntToFp32Pipe`: a 118-bit normalize shift, the sticky OR below the kept bits and the
rounding carry into the exponent in one cycle. Normalize (with the exponent before rounding
and the zero flag) is now a stage of its own. Whole 4-tile card, ECP5-85F, seeds 1 / 2 / 3:
**69.70 / 78.57 / 73.46 -> 81.39 / 90.51 / 88.37 MHz** (median 73.46 -> **88.37**),
16,264 LUT4 (-91), 7,587 FF (+516), 59 EBR; on the Acorn's XC7A200T-3 (nextpnr-xilinx,
open-source timing) 61.19 -> 71.41 MHz. The critical path is now Stage A's codebook read
into the lane accumulators on ECP5 (11-12 ns) and the coded-stream decoder's loop on
Artix-7. A pass costs one cycle more (in + R + 21). Modelled with the new median: 64 tiles
5.3 -> **6.4 tok/s**, 256 tiles 17.8 (weight-memory-bound); the ECP5-85F row stays the placed
12-tile card, measured on the three-stage RTL (0.90).

**Registered route terms** (`term_reg=True`, part of `export --exact-card`; CLM-60). The next
critical path ran from the codebook block RAM's output -- 4.26 ns clock-to-output on ECP5, no
output register -- through the term decode into the lanes' accumulator read address. Each
tile now registers its decoded terms (x waits a cycle more; the top's drain before Stage B
too): 4-tile card, seeds 1 / 2 / 3, **95.17 / 91.67 / 94.18 MHz** (median 88.37 -> **94.18**),
16,418 LUT4, 7,740 FF, 59 EBR, one cycle more per pass. What is critical now is the
accumulator memory's own read-modify-write and its reads into Stage B (10.5-10.9 ns).
**Decoded beats wait in a 4-entry FIFO** (the coded stream's decoders advance on its room,
never on the core's handshake: on Artix-7 the core's acceptance of a beat reached every
decoder's buffer update across the chip). Modelled with both, one decoder per 4 tiles: 64
tiles **6.8 tok/s**, 256 tiles 17.8; the ECP5-85F row waits for that 12-tile card's place and
route.

**A real layer at scale on the card as placed** (CLM-59; `rtl_cosim_bf16w_slice.py --resident
--codebook-share 2 --route-code-short 10 --rail-share --rows 256`): 256 whole rows of layer-0
gate_proj (1,152 inputs each, 3,136 distinct routes, 64 output groups) on the resident card
RTL -- every output on the CPU exact path's BF16 bits (**256 / 256**), bit-exact to the golden
model, card memory 73,728 -> 69,251 words, 95,253 dispatch cycles
(`results/rtl_cosim_bf16w_slice_resident_cbshare_code10_railshare_rows256.json`).

**14 tiles on the ECP5-85F** (CLM-64). The 12-tile card's clock went 58.81 -> 59.69 MHz as
its critical paths were taken off one by one: the start pulse no longer clears every tile's
Stage B accumulator (the pass's first term loads it), the programming engine's writes reach
the tiles from registers, then a lane's accumulator read-modify-write was critical (3.24 ns
of logic, 13.52 of routing -- lane logic and block RAM far apart), so each lane now
registers its new value and writes it a cycle later (`rmw_reg`: two earlier writes
forwarded, their hits compared a cycle early; one cycle more per pass). With that the card
takes **14 tiles** (seven coded-stream decoders): **194 / 208 EBR, 59,635 LUT4, 60.67 MHz**
post-route (seed 1), its critical path REG_SEQ_GO's chain of stream-base adders, now summed
one per cycle. 112 real gate_proj rows on it are bit-exact (Verilator). Modelled on the
placed card: **1.008 tok/s**, the first ECP5-85F row above one token a second. On the
Artix-7 the same change first routed slower (53.22 MHz): there the coded-stream flush,
decoded straight from the AXI write, fanned out to every decoder's and FIFO's reset (17.6 ns
of routing); the flush now comes from a register.

**14 tiles with the abort engine** (2026-10-06). With the engine (CLM-66) the 14-tile card
had not routed in three tries; it now does, timing-clean: **63.01 MHz core, 117.07 MHz host**
(50 / 100 met; the card without the engine missed the host's 100 at 98.79), 61,874 LUT4,
194 / 208 EBR, 43 DSP, router2 in 37 iterations, seed 1 -- modelled **1.047 tok/s** (1.019
with the host's work), the ECP5-85F's best row. The RTL had three changes since: the
maintainer's (bdf73eb) abort end condition taken from registers and the card top's write
hold as one register, and every tile keeping its own copy of the activation through
synthesis (below). Which made the difference is not isolated: one seed each.

**Every tile keeps its own copy of the activation** (`hardware/rtl/synth_attrs.py`). The
broadcaster drives every tile from one register, so the grid's and the tiles' activation
registers hold the same bits, and synthesis merges identical flip-flops: in the 12-tile
card's Artix-7 netlist every tile's `x_q`, `x_d` and every lane's `r1_x` were one net, one
register for all 36 lanes, the sign's negation computed once in tile 0 and routed to every
accumulator adder -- that card's critical path (15.2 of 18.4 ns routing, 54.17 MHz). Marked
`LOCAL_COPY` (Vivado's `equivalent_register_removal = "no"` and `keep`, written into the
exported Verilog) and kept by a Yosys `setattr` before synthesis, the copies stay apart: 12
`x_d` nets for 12 tiles, +1,400 flip-flops, 55.93 MHz; the next path was the flush pulse,
one combinational net from the pass control (gated by its abort) to every lane's flush
counter, which now reaches the lanes through a register at the hub and one per tile.

**All of Gemma3 1B on the card RTL** (CLM-61; `hardware/rtl/verilator_sim.py`,
`research/rtl_full_model_verilator.py`). Amaranth's simulator runs the 12-tile card at a few
thousand cycles a second: slices of layers, not a model. `VerilatorBridge` compiles the same
`ResidentWeightTop` with Verilator and runs the bench (AXI-Lite, the activation and result
streams, a card DRAM answering the weight port at a fixed latency) in C++ behind the
driver's bridge API; for every dispatch it returns the Amaranth simulation's results in the
same number of cycles (`tests/hardware/test_verilator_bridge.py`). With it the driver loads
every one of the 182 linears of the 256-rail compile -- 50,994,388 card-memory words of 156
bits, every stream coded -- into the card as placed (12 tiles, a decoder per 4 tiles,
registered terms), and a forward pass of a two-token prompt runs every linear on the RTL:
logits **262,144 / 262,144 bit-identical** to `Bf16wCardEmulator`, 262,105 on the exact CPU
path's BF16 bits (the card rounds each linear's output to float32 once), greedy token 607 on
both, **70,031,100 card cycles per token** -- 1.44% more than the 4-tile layer fit predicts
(69,034,732; the 12-tile gather and coded streams). 106.5 k simulated cycles per second: 22
minutes for the pass, after 8 minutes of loading (`results/rtl_full_model_verilator.json`).

**Batched passes: B tokens per weight word read** (`batch=B` on the tile, grid, `RailNetTop`,
`ResidentWeightTop`, `pnr_harness.py --batch`, `export --batch`; `docs/CARD_INTERFACE.md`
section 5). A pass reads each weight word once and, until now, used it for one token. With
`batch=B` every beat carries B activations, each lane's accumulator word holds B
accumulators (`StageALaneBatched`: B adders on one read-modify-write), Stage B walks the
rails once per token and the gather returns the results token by token; the host sends an
input's B activations as consecutive words, which the fetch engine assembles into one beat
with the input's weight word. The driver gives every token its own block-fixed scale and
splits a 2-D dispatch into passes of B; `generate_batch` (railnet/runtime/batched_generation.py)
decodes several sequences in step so that each decode step fills a pass. It serves a
prompt's tokens (prefill) and several sequences at once -- not one sequence's decode, whose
tokens come one at a time. Every token of B = 2, 3, 4 equals the golden model, with and
without overlap, the coded stream and registered terms, and three sequences decoded together
on the batched card top get the tokens they get alone (`tests/hardware/test_batched_card.py`).
Cycles per output group (4 tiles, 256 rails, all fits exact, `results/card_batched_cycles.json`):

| tokens per pass | without overlap | with overlap |
|---|---|---|
| 1 | in + 280 | max(in + 8, 273) |
| 2 | in + 541 | max(in + 8, 534) |
| 4 | in + 1,063 | max(in + 8, 1,056) |

With overlap, every Gemma3 1B group (1,024 inputs or more) costs in + 8 at B = 2: two tokens
for the price of one; at B = 4 the 1,024-input o_proj is just bound by Stage B. A layer's
first group also takes the host's B x in activation words at one per cycle (32-bit stream).
Modelled over the whole model at 12 tiles, per token: 69.0 M cycles (B = 1), 39.7 M (B = 2),
25.0 M (B = 4); with overlap 58.7 M, 29.5 M and 15.0 M (3.9x). The accumulator memories grow B-fold
in width: the 12-tile card with B = 2 (no overlap) synthesizes to **207 / 208 EBR** and
59,032 LUT4 on the ECP5-85F -- it fits.

Measured on a real layer (CLM-62; `research/card_batched_passes.py`,
`results/card_batched_passes.json`): every linear of Gemma3 1B layer 0 on the real inputs of
an 8-token prompt, on the 12-tile card as placed, compiled by Verilator for each B, every
output bit-identical to `Bf16wCardEmulator`:

| tokens per pass | cycles per token | card words read per token | with overlap: cycles per token |
|---|---|---|---|
| 1 | 2,692,994 | 1,992,372 | 2,282,266 |
| 2 | 1,551,607 (1.74x) | 996,186 | 1,148,948 (1.99x) |
| 4 | 980,914 (2.75x) | 498,093 | **583,595 (3.91x)** |

The speed-ups are what the 4-tile fits predict for 12 tiles (1.739x and 2.758x without
overlap). Times 26 layers: 70.0 M card cycles per token unbatched, 15.2 M with four tokens
per overlapped pass.

**One sequence's decode on a batched card: speculative verification**
(`railnet/runtime/speculative.py`). Decoding one sequence offers the card one token per
pass. `generate_speculative` guesses the next tokens from the text so far -- what followed
the latest earlier occurrence of its last n tokens, no draft model -- and runs the last real
token and B - 1 guesses as one chunk, one pass; it keeps the guesses the model agrees with
and drops the rest from the KV cache. The tokens are exactly `generate`'s: a verification
chunk's attention gives each row the bits a one-token step gives it -- since 2026-10-06 the
host's softmax sums in a defined order to which the keys masked at a row's end add nothing
(`hostmath.softmax`); before, the chunk ran one query row at a time
(`TransformerContext.row_exact`), as one product with numpy's sum 75 of a 4-token chunk's 96
logits differed in their last bits -- and the card and the exact CPU path compute every row
of a linear on its own. Tested on the CPU exact path, the card model and the batched card RTL (four
tokens per pass: one pass per linear per chunk, the tokens of plain greedy decoding).
Measured on Gemma3 1B (CLM-63; `research/speculative_decode.py`,
`results/speculative_decode.json`): five prompts, 200 new tokens, every token identical to
`generate`'s; tokens per pass **1.22** with one guess (B = 2) and **1.31** with three (B = 4),
from 1.04 on a story to 2.0 on a repetition. A four-token overlapped pass costs 1.023 times a
one-token one, so one sequence decodes ~1.28x faster on the B = 4 card than on the B = 1 card
(modelled from the measured pass cycles). Prompt lookup is a weak guesser on open text; a
draft model would guess better, at its own cost.

The whole 4-tile BF16-weight grid (96 rails, 256-entry codebook, four lanes, weight streaming;
`pnr_harness.py --datapath bf16w`, `results/fpga_grid4_bf16w_stream_harness_pnr.json`) places
and routes on ECP5-85F at **64.98 MHz** post-route, 16,001 LUT4 / 6,403 FF / **40 EBR** / 12 DSP.
Its first version used 72 EBR (18 per tile, 67.55 MHz): each lane's 96 × 48-bit accumulator
had a second read port for Stage B, and a memory with two read ports is built as two copies.
Stage B only reads after Stage A has drained, so the lanes now share one port
(`StageAInt8Bram(shared_read_port=True)`; removing the port switch breaks the tests): 10 EBR per
tile, and about **18 tiles** fit an ECP5-85F, bound by LUTs now (~3,820 per tile) — against ~38
INT8 tiles — with a 256-entry codebook, i.e. per-chunk codebooks from the host; see above for
whole layers resident on the card. Not yet done: the resident top (weights in
card memory, on-card programming engine and sequencer) for this datapath.

## Current Emulation (`railnet.hardware`)

The `railnet.hardware` module provides early software emulation for these physical concepts:
- `MemorySubsystem`: Simulates constrained bandwidth and distinct memory pools (Shared Registers vs HBM).
- `RoutingFabric`: Simulates the routing of inputs based on topology matrices, measuring theoretical crossbar latency.
- `ComputeFabric`: Simulates the isolated phase of multiplying the accumulated values with the shared rails.

These modules serve as the blueprint for eventual hardware translation.
