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

## Status of the hardware path (2026-09-24)

| Piece | State | Evidence |
|---|---|---|
| INT8 W8A16 tile (int8 rails, int16 activations, ≤3 terms/route) | RTL simulated bit-exact | `hardware/rtl/test_int8_tile.py`, `tests/hardware/test_pcie_end_to_end.py` |
| 4-tile grid on ECP5-85F | placed & routed, 85.57 MHz (small config) | `results/fpga_grid_harness_pnr.json` (CLM-05) |
| PCIe driver hardware path ↔ RTL | exact INT8 results in co-simulation | `tests/hardware/test_driver_rtl_cosim.py` (CLM-24) |
| sky130 1-tile with SRAM macro | routed; DRC 14 violations; **LVS not matching** | `results/sky130_signoff_1tile.json` (CLM-17) |
| BF16 tile | RTL exists; 34 MHz on ECP5; not in the grid | `hardware/rtl/bf16_tile.py` |
| PCIe link, DMA engine, board bring-up | **not done — needs a physical card** | CLM-08 |
| Weight streaming (route ids on the activation stream, no per-tile route table) | RTL simulated exact, incl. real Gemma weights | `tests/hardware/test_weight_stream_cosim.py`, `results/rtl_cosim_real_slice_stream.json` (CLM-25) |
| Resident weights: card-side weight memory, fetch engine, activation record/replay | RTL simulated exact, incl. real Gemma weights; memory is an on-chip stand-in | `hardware/rtl/resident.py`, `tests/hardware/test_resident_weights_cosim.py`, `results/rtl_cosim_modes_16x128.json` (CLM-26) |
| Card DRAM + its controller, host DMA engine | **not designed** — needs a board choice | see below |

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

What a real card still needs, and none of it is designed yet because it depends on the board:
1. **Card DRAM and its controller** (e.g. LiteDRAM, or an AXI4 bridge to a vendor controller)
   attached to the external weight port; the program memory is still on-chip.
2. **A PCIe endpoint and DMA engine** (e.g. LitePCIe) carrying AXI-Lite, the activation
   stream, the result stream and the model-load stream.
3. **Overlap** of weight fetch with compute, so a large grid runs at its compute bound
   (the model's "target").

**Throughput model** (`research/card_throughput_model.py`, MODELLED): one weight per tile per
cycle plus 81 cycles per pass (measured with the RTL's counter), and ~1,810 LUT4 per tile with a
256-entry codebook, 102→72 MHz from 1 to 8 tiles (nextpnr, `-noabc9`). The codebook used to
be read combinationally and built from LUTs (~3,660 LUT4 per tile). A registered read, one
cycle of decoder latency, now maps it to block RAM. For INT8 Gemma3 1B the model predicts
~0.27 tok/s (4 tiles, ECP5-85F), ~1.0 (38 tiles, the most that fit), ~3.4 (64 tiles) and
~8.8 (256 tiles), rising to 6 / 24 with resident codebooks and overlap. The weight and
activation memories here are on-chip `Memory` blocks standing in for card DRAM. A real card
needs a DRAM controller (e.g. LiteDRAM on an FPGA board) behind the same load/fetch
interface, sized for ~0.7 GB of 8-bit route ids for an INT8 Gemma3 1B.

## Current Emulation (`railnet.hardware`)

The `railnet.hardware` module provides early software emulation for these physical concepts:
- `MemorySubsystem`: Simulates constrained bandwidth and distinct memory pools (Shared Registers vs HBM).
- `RoutingFabric`: Simulates the routing of inputs based on topology matrices, measuring theoretical crossbar latency.
- `ComputeFabric`: Simulates the isolated phase of multiplying the accumulated values with the shared rails.

These modules serve as the blueprint for eventual hardware translation.
