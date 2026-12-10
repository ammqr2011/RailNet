# RailNet card: host interface and board integration

What a PCIe board integration has to connect, and what the driver sends over it. Everything
here runs in simulation today: the unchanged driver drives the RTL through these exact bytes
(`tests/hardware/test_card_dma_bytes.py`). **No board has been programmed**; the PCIe
endpoint, DMA engine and DRAM controller are board-dependent and not part of this repository.

## 1. The block to instantiate

`hardware/fpga/railnet_card_wrapper.v` around `railnet_card_top` (generated:
`python -m hardware.rtl.export --card [--datapath bf16w] [--route-w N]`, which also writes
`railnet_card_top.json` with the wrapper's `LOAD_W` / `WORD_W` / `RESULT_W`).

| Port group | Clock | Connects to |
|---|---|---|
| `s_axi_*` (AXI4-Lite, 12-bit address, 32-bit data) | `pcie_clk` | PCIe BAR0 |
| `s_axis_act_*` (32-bit) | `pcie_clk` | DMA H2C channel 0 |
| `s_axis_load_*` (`LOAD_W`-bit) | `pcie_clk` | DMA H2C channel 1 (only with an on-chip program memory) |
| `m_axis_res_*` (32-bit) | `pcie_clk` | DMA C2H channel 0 |
| `irq_out` | `pcie_clk` | MSI |
| `w_req_*` / `w_resp_*` (`WORD_W`-bit words, in-order responses) | `core_clk` | card DRAM controller, read port |

`pcie_clk` and `core_clk` are unrelated; every crossing is inside the card (Gray-coded FIFOs).
Constrain them as asynchronous clock groups. PERST# resets both domains. Placed & routed on an
ECP5-85F with both clocks: INT8 card 89.79 MHz core / 135.78 MHz host, exact-weight card
70.69 / 134.93 MHz (CLM-38, CLM-39); the exact card as it is now (256 rails, 3 lanes,
codebook per pair of tiles, coded weight stream, 4 tiles) 73.48 / 134.46 MHz (CLM-55).

## 2. Registers (BAR0, 32-bit)

| Offset | Name | Use |
|---|---|---|
| 0x00 | CTRL | bit 0 start, 1 soft reset (a pulse: aborts whatever the card is doing, see *Aborting a dispatch*), 2 accumulate, 3 IRQ enable, 4 arm next bank, 5 auto swap, 6 manual swap, 7 read-and-clear (Stage B zeroes each accumulator as it reads it; the sequencer always does) |
| 0x04 | STATUS | bit 0 busy, 1 done, 2 active bank, 3 bank ready, 4 range_error (BF16 rails); [15:8] tile count |
| 0x08 | IN_FEATURES | inputs per activation vector |
| 0x0C | OUT_FEATURES | outputs in a pass |
| 0x10 | TILE_MASK | active tiles |
| 0x14 | CYCLE_COUNT | cycle counter |
| 0x18–0x28 | PROG_* | host programming of rails/codebooks over CSR (not used with the on-card engine) |
| 0x2C | RAIL_EXP_BASE | [7:0] the layer's rail exponent base (exact-weight tiles; the on-card engine takes it from PLAYER_GO instead); [8] FP16 rails, on cards built with `fp16_rails=True` (resets to 0, BF16) -- the driver writes it only when a layer's format differs from the last |
| 0x40 | WEIGHT_BASE | card-memory word address of a layer's first weight word |
| 0x44 | LOAD_ADDR | where the next model-load words go |
| 0x48 | X_MODE | per-group control: 0 pass, 1 record, 2 replay activations |
| 0x4C | LOAD_TARGET | on-chip program memory only: 0 weights, 1 program memory |
| 0x50 | PLAYER_BASE | address of a layer's program (rails, then codebook) |
| 0x54 | PLAYER_GO | [9:0] rails (up to 1,023), [23:10] codebook entries (up to 16,383), [31:24] rail exponent base (BF16 or FP16, per RAIL_EXP_BASE bit 8); starts the engine |
| 0x58 | SEQ_SHAPE | [15:0] output groups, [23:16] rows in the last group, [24] the layer's weight stream is two-level coded (cards built with `route_code_short`) |
| 0x5C | SEQ_GO | runs every output group of the layer; for a coded layer the written value is its stream length in card-memory words (with `route_code_groups` G > 1: decoder group 0's stream) |
| 0x60 | CARD_ID | read only: 0x524E4301 ("RNC", capability layout 1); 0 on a card without capability registers |
| 0x64–0x7C | CAPS0–CAPS6 | read only, fixed at synthesis: what the card is -- tiles, lanes, rails, route-id bits, codebook depth and sharing, coded-stream short width and decoder groups, FP16 rails, overlap, tokens per weight pass (`batch`), card-memory and load word widths, memory sizes, datapath, and (CAPS7 at 0xA8 [20:26]) the tiles' Stage A accumulator width `acc_w` -- 0 on a card built before it, read as 48; the driver refuses a layer whose rail sums need more -- and (CAPS7 [26:31], log2) `cb_side`, the entries of a two-term codebook's side table for third terms -- 0: three-term codebook words; the driver writes each codebook as a start block of three-term routes, the rest, an end block of three-term routes, and refuses a layer whose blocks need more entries (field layout: `railnet/runtime/card_caps.py`) |
| 0x80 + 4 (g − 1) | CODE_LEN g | cards with `route_code_groups` G > 1, g = 1 … G − 1: the length in card-memory words of decoder group g's coded stream, which follows group g − 1's in card memory; written before SEQ_GO |
| 0xA0 | CARD_STATE | read only (cards with the `abort` capability): [0] a layer is running, [1] an output group's pass is running, [2] the programming engine runs, [3] an abort runs, [4] the weight fetch is armed, [5] replaying activations, [6] the core takes a start, [7] the next weight word is ready, [9:8] activation source (0 host, 1 record, 2 replay), [10] coded stream, [11] card memory stopped answering (until it answers again), [31:16] output group |
| 0xA4 | CARD_PROGRESS | read only: [15:0] inputs taken in the current pass, [31:16] output groups in the layer |

**The card describes itself.** The driver reads CARD_ID and CAPS once (`RailNetPCIeDriver.card_caps()`)
and drives the card from them; `CardDmaBridge(transport)` takes its byte formats (`word_w`,
`load_w`) from them too. A configuration given to the driver anyway (a bridge's `hw_caps`,
`hw_caps=`) may leave a feature off or claim less memory than the card has, but a different
geometry (tiles, rails, lanes, route-id width, codebook sharing, datapath, word widths) or a
feature the card lacks is refused with the offending keys -- such a mismatch otherwise gives
wrong numbers, not an error (`tests/hardware/test_card_caps_rtl.py`,
`tests/hardware/test_shared_codebook.py`). `python -m hardware.rtl.export --exact-card`
exports the card as placed and routed; its JSON holds the same description (`hw_caps`).

## 3. Bytes on each channel (`railnet/runtime/card_dma.py`)

| Channel | Format |
|---|---|
| H2C 0, activations | one 32-bit little-endian word per activation. INT8 card: the int16 value sign-extended; BF16-weight card: 32-bit block fixed point (one power-of-two scale per vector, kept by the host) |
| H2C 1, model load | `LOAD_W`-bit words, little endian, each padded to `stride_bytes(LOAD_W)` |
| C2H 0, results | one 32-bit little-endian word per output: int32 accumulator (INT8) or float32 bits (BF16) |
| card memory | word `a` of `WORD_W` bits at byte `a * stride_bytes(WORD_W)`, little endian |

`stride_bytes(bits)` is the next power of two bytes, at least 4 (27–32 bits → 4, 33–64 → 8).
The old route-table wrapper (`railnet_pcie_wrapper.v`, now marked legacy) took 16-bit
activations; the card does not — packing two int16 activations per beat gives wrong results
(tested).

Which driver paths speak which contract:

| Path | Contract |
|---|---|
| `CardDmaBridge` over `RtlDmaTransport` (RTL simulation) | the card — all of it, tested through the RTL |
| `CardDmaBridge` over `LitePCIeBridge` | the card for CSR, activations and results. Model load raises `NotImplementedError`: the bridge has no node for H2C channel 1 or card memory (`tests/unit/test_litepcie_card_transport.py`) |
| `LitePCIeBridge.stream_activations`, the driver's XDMA path, `MockPCIeBridge` | legacy route-table wrapper (int16 / no model load); kept for their retry, chunking and timeout tests |

The LitePCIe device-node layout the bridge assumes (BAR0 mmap on `/dev/litepcie0`, one DMA
writer and one reader node read and written as byte streams) has not been checked against the
LitePCIe kernel driver or a board.

## 4. Card memory layout

For each layer, loaded once per model:

* **Weights**: one word per (output group, input). A group is `num_tiles` output rows; the word
  holds each tile's route id (the index into that layer's codebook) in bits
  `[route_w·t, route_w·(t+1))`. Groups are consecutive, so a layer is one contiguous run of
  `groups × in_features` words.
* **Program** (with `prog_port="external"`, the default for the card): right after the
  weights, the layer's rails (8-bit INT8 values or 16-bit BF16 patterns, one per word), then its
  codebook words (INT8 27 bits; BF16-weight 3 or 4 terms × 9 or 10 bits). Gemma3 1B: 52,234 program words
  for INT8, 704,773 for BF16 weights.

`RailNetPCIeDriver.load_resident` / `load_card_image` build these words and hand them to the
bridge as card-memory writes at `LOAD_ADDR`.

## 5. Per-layer inference: six register writes

```
PLAYER_BASE  <- program address
PLAYER_GO    <- rails | codebook << 8 | exp_base << 24   (engine programs every tile)
WEIGHT_BASE  <- weights address
IN_FEATURES  <- in_features
SEQ_SHAPE    <- groups | last_rows << 16
SEQ_GO       <- 1
H2C 0        <- in_features activations (once; the card replays them for every group)
C2H 0        -> out_features results
```

**Batched cards** (`batch` = B > 1 in CAPS6, `ResidentWeightTop(batch=B)`, BF16-weight only):
every weight word the card reads serves B tokens -- a prompt's tokens (prefill) or B
independent sequences. The register writes are the same (`IN_FEATURES` is still the input
count); the streams change:

* H2C 0 carries `B × in_features` words, input by input: input 0 of tokens 0 … B − 1, then
  input 1 of tokens 0 … B − 1, and so on. Each token has its own block-fixed scale, kept by
  the host. A dispatch of fewer than B tokens pads with zero vectors.
* C2H 0 returns `B × out_features` words, output group by output group; within a group,
  token 0's rows, then token 1's, … (`RailNetPCIeDriver._unbatch`).

Each lane's accumulator word holds B accumulators, and Stage B walks the rails once per
token, so a group's Stage B takes B times as long; with overlapped passes it runs under the
next group's inputs until B × rails passes in_features
(`research/card_batched_cycles.py`). `tests/hardware/test_batched_card.py` checks every
token of B = 2, 3, 4 against the golden model, with and without overlap and the coded stream.

Ordering the card enforces itself: register writes are held (AXI-Lite handshake stalled) while
the engine programs the tiles, and while model-load words are still crossing into the card.
The driver reads a layer's results before starting the next layer.

## 6. What a board integration provides

1. A PCIe endpoint with BAR0 mapped to `s_axi_*`, and a DMA engine with two H2C and one C2H
   channel, width-converted to the card's 32-bit / `LOAD_W` / 32-bit streams.
2. A DRAM controller with the card's read port (in-order responses, any latency; a prefetch
   FIFO as deep as the latency hides it) and a write path for the host's model load.
3. A `DmaTransport` for the driver — `mmio_write`, `mmio_read`, `h2c`, `c2h`,
   `card_mem_write` — over the endpoint's host driver (e.g. LitePCIe, XDMA). `CardDmaBridge`
   does the rest. `LitePCIeBridge` covers the first four on its assumed nodes; the model-load
   paths are the board's.
4. Clocks (a PLL for `core_clk`), pin constraints, and the vendor or open-source build flow.
   `python hardware/fpga/build_fpga.py --target artix7 --with-wrapper` elaborates the wrapper
   around the exported card (port widths checked) and writes an out-of-context Vivado script;
   the board pin files (`qmtech_artix7_pcie.xdc`, `ecp5_versa.lpf`) are for the board top, not
   written yet, and their pin sites are unchecked. Without Vivado it tech-maps the card with
   Yosys (`results/fpga_card_wrapper_artix7_synth.json`: 3,330 logic LUTs + 205 LUT-RAM cells,
   3,553 FF, 9 DSP48E1, 5 block RAMs; no timing).

**Which board.** The open-source PCIe core LiteX offers (LitePCIe 2024.12) has PHYs for Xilinx
7-series and UltraScale(+) and Intel Cyclone V, **none for ECP5**; LiteDRAM does drive ECP5
DDR3. So the ECP5-85F, where the card is placed and routed, would need the vendor's PCIe IP
or another host link (Ethernet: LiteEth supports ECP5), and an open-source PCIe card is an
Artix-7 board. The exact card as placed and routed (`export --exact-card`), mapped with Yosys
`synth_xilinx` at 4 and 8 tiles (`research/artix7_card_fit.py`,
`results/artix7_card_fit.json`; SYNTHESIZED, no placement or timing, PCIe core and DRAM
controller not counted): **2,367 LUTs (LUT RAM included), 7.25 36 Kb block RAMs and 3 DSP
per tile**, 792 LUTs and 2 block RAMs besides. That is **18 tiles on an XC7A100T** (block
RAM bound) and **46 on an XC7A200T** (LUT bound, 85% usable) -- against 12 on the ECP5-85F.

**Placed and routed on the Acorn's part with open tools** (`research/artix7_card_pnr.py`:
Yosys `synth_xilinx`, openXC7's nextpnr-xilinx on the Project X-Ray database, XC7A200T-3
FBG484; the card in the P&R harness, both clocks from pins, no MMCM): the 4-tile exact card
routes with its core clock at **71.41 MHz** (75 targeted; host side 130.65 MHz): 14,560
LUTs, 5,960 FF, 31 RAMB18 + 14 RAMB36, 13 DSP48E1, P&R in 3 minutes
(`results/artix7_card_pnr_t4.json`). Before the exact Stage B's float conversion
took a fourth stage (CLM-60) it was 61.19 MHz (14,229 LUTs), its critical path that rounding (16.3 ns, 12.4 of it routing;
`results/artix7_card_pnr_t4_3stage.json`); now it is the coded-stream decoder's loop.
**12 tiles** (three decoder groups, registered route terms, the card as it is now) route too,
at **58.98 MHz**: 41,000 LUTs, 15,740 FF, 91 RAMB18 + 38 RAMB36 (~23% of the block RAM),
37 DSP48E1 -- a fraction of the part (`results/artix7_card_pnr_t12_cg3.json`). Here the
open-source placer decides the clock: at its default density two placements left local
hotspots the router could not resolve (42 and 5 overused wires); at density 0.25-0.3
(`NEXTPNR_PLACER_BETA`) the card routes but a tile's logic lands far from its block RAMs,
and 13-16 ns of the critical path is routing (`results/artix7_card_pnr_t12_attempts.json`:
every attempt, routed or not). nextpnr-xilinx's delays are an open-source model of the part,
not Vivado's sign-off timing, and its placer is not Vivado's: a first estimate of what the
board would run, to be confirmed with Vivado.

**The board top, for one such board** (`hardware/fpga/boards/railnet_acorn.py`; SQRL Acorn
CLE-215+, XC7A200T, PCIe x4, 1 GB DDR3; LiteX's `sqrl_acorn` target for clocks and pins).
It is what items 1-4 above describe, written: LitePCIe's endpoint with BAR0 on the SoC's CSR
region, the card's registers at **BAR0 + 0x10000** (an AXI-Lite slave, 12-bit addresses),
**DMA0** for activations in and results out (128-bit DMA words converted to and from the
card's 32-bit streams, the first 32-bit word of a transfer in bits [31:0]), **DMA1** for the
model load into DDR3 (converted to card-memory words of the card's stride and written from
the word in the `railnet_loader_base` CSR upward), the card's `w_req` / `w_resp` on a
LiteDRAM native read port as wide as that stride in the card's own clock domain (75 MHz by
default; LiteDRAM crosses the clocks), and the card's `irq` as an MSI next to the DMA ones.
`python -m hardware.fpga.boards.railnet_acorn --card-verilog <export --exact-card>` writes
the SoC's Verilog, XDC and Vivado script and has Yosys elaborate it with the card: every
module resolves (7-series primitives, the PCIe IP as a black box) and every card port is
connected at its own width (`tests/hardware/test_railnet_acorn.py`, which also simulates the
loader's address counter and word conversion). **Generated, not built**: no Vivado here, so
no timing, no bitstream, no board; LitePCIe's DMA word order above is checked in
simulation with its endpoint and DMA gateware (below), on the board still to be seen.

**Framing, for the stock LitePCIe driver.** The driver moves whole `DMA_BUFFER_SIZE` (8 KB)
buffers round a ring -- `write()` takes whole buffers only -- and its DMA engine reads ahead
of what the FPGA takes, so buffers the host has not written yet (old contents) reach the
FPGA; and the host sees results only a whole buffer at a time. So every transfer is a frame
(`railnet/runtime/litepcie_card.py: frame`): a few empty spacer buffers that absorb the
read-ahead, then at a buffer boundary a header word `0x524E0000 | seq`, a word count, the
words, and zeros to the end of the buffer. The board's `FrameGate` (on DMA0-in and on
DMA1) passes the words of the frame whose seq the host armed (CSR `railnet_act_gate_arm`
/ `railnet_load_gate_arm`), once, and drops padding, spacers, stale buffers and repeats;
unarmed at a buffer boundary it takes nothing, so the engine waits there. Results come back
the same way: the host arms `railnet_res_pad_count` and `railnet_res_pad_arm`, and
`FramePad` sends `0x524E8000 | seq`, the count, the results and zeros to a buffer's end
(the card's results wait until then). `LitePCIeCardTransport` does the host side (register
access by `LITEPCIE_IOCTL_REG`; the ioctl codes are the driver header's, compiled with gcc).
The kernel module must be built with `DMA_BUFFER_PER_IRQ 1`: with the default 32 the driver
learns of a finished buffer only every 32 buffers, and a one-buffer result frame would wait
for 31 more. Even then the driver counts a buffer only once the *next* one is done (it
reads the descriptor table's loop status, whose index restarts at 0 on the first
descriptor), so `FramePad` follows every frame with a **trailer** buffer of zeros (the host
reads it as a stale buffer before the next frame); and its `poll()` reports POLLIN only when
more than two buffers wait, so the transport waits for a result buffer on the driver's
counters (the DMA writer ioctl) instead. Each host -> card frame is **written whole, then its
gate armed**: unarmed, the gate holds the DMA engine at a buffer boundary, where it can have
read ahead only its FIFO's worth (fewer buffers than the spacers), so a slow host cannot be
overtaken; armed first, a host delayed between the arm and the write lost the frame. A
card-memory load goes in frames of at most 64 buffers (the driver writes at most half its
ring ahead of an engine held at the gate), each finished -- the loader's word count,
`railnet_loader_words` -- before the next is armed. Simulated: the gate and pad in Migen with stale, repeated
and multi-buffer frames, a whole layer through the transport onto the card RTL behind a
model of them (`tests/hardware/test_railnet_acorn.py`, `tests/unit/test_litepcie_card.py`),
and the whole path below.

**Simulated whole: the board top with the stock driver** (`hardware/fpga/board_sim.py`,
`tests/hardware/test_board_sim.py`, `research/board_dma_cosim.py`). The board top with the
parts that need a board replaced -- the PCIe hard IP by TLP-level ports, the DDR3 by the
card-memory model -- and the rest the same gateware: LitePCIe's endpoint (128-bit, as the
Acorn's x4 PHY), its BAR0 master, the two DMA engines with their descriptor tables,
buffering and loopback, the MSI block, the LiteX bus and CSR banks, `FrameGate` /
`FramePad` / the loader and the card (`add_railnet_card`, which the board top uses too),
compiled together with Verilator. On the host side: memory and a root complex at the TLP
level (completions split in 64-256-byte pieces and reordered across requests; LitePCIe's own
test model, `hardware/fpga/litepcie_model.py`) and a model of the stock kernel driver
(`main.c`: rings of `DMA_BUFFER_COUNT` buffers, the descriptor tables programmed in loop
mode, the interrupt handler's counters from the loop status, `read` / `write` / `poll` /
`ioctl` with their underflow, overflow and poll conditions). `LitePCIeCardTransport`,
`CardDmaBridge` and `RailNetPCIeDriver` run over it unchanged (the channel's system calls
are an object the simulation provides). Register access goes as TLPs through BAR0 (LiteX's
scratch register reads its reset value `0x12345678`; the card's capability registers decode
at BAR0 + 0x10000), and layers loaded into card memory and dispatched again and again round
the driver's real ring (256 buffers of 8 KB) come out exact. It found four bugs, all fixed:
the board top took DMA data from the reader's own `source` and gave results to the writer's
own `sink`, both already driven by the DMA's buffering/loopback chain (nothing would have
moved: the user streams are `dma.source` / `dma.sink`); LitePCIe's TLP packetizer (2024.12
and its master branch) picks the 3- or 4-dword header inserter from the TLP *waiting* at its
input, so with 64-bit DMA addresses, rings on both sides of 4 GB and traffic in both
directions at once, a 64-bit-address read request is sent inside a 32-bit-address write
still holding its last beat -- the board top now uses **32-bit DMA addresses** (all TLPs
3-dword); the trailer buffer and the counter wait above; and the frame order and load
completion above. Measured in it (`research/board_dma_cosim.py`,
`results/board_dma_cosim.json`): a dispatch of a small layer took **14,000 host cycles**
(140 us at 100 MHz) end to end, most of it the frames crossing the 32-bit gate and pad a word
a cycle (4 spacers + 1 frame buffer in, a frame + its trailer out); with the gates and the pad
on the DMA's own 128-bit words (`WideFrameGate` / `WideFramePad`, word for word what the
32-bit ones pass and send) it takes **6,085** (61 us), 3,171 with 3 spacers. 3 spacers are
needed (the DMA engine's read-ahead, fixed by its FIFOs), 4 are sent; with the host 1,000, 20,000 or 200,000 cycles slow before every DMA call the
layers stay exact (arming first, 20,000 loses the frame); 64-bit addresses across 4 GB with
a load streaming during the dispatches corrupt the TLP stream, 32-bit ones do not; without
the trailer the result never arrives. One Gemma3 1B layer on the 12-tile card through all of
it (`research/rtl_full_model_verilator.py --board`): logits 262,144 / 262,144 the card
model's. Not simulated: the PCIe link and hard IP, and the DDR3, which the board top now
brings up with a VexRiscv running LiteX's BIOS (`sdram_init`, read leveling, a memory test;
console on the crossover UART) -- the BIOS compiles, no board has run it.

### Aborting a dispatch

A host whose DMA stops part way, a process that dies before reading its results, a card
that stops answering: the card is left mid-layer. A write of CTRL bit 1 aborts it wherever
it is, and the card keeps its model and programmed layers (`RailNetPCIeDriver.abort()`):

* the core holds its pass FSM in reset; nothing else is reset but drains -- the
  broadcaster's pipeline in a few cycles, Stage A's last beats soon after, a Stage B walk
  after its rails, a gather after its results (dropped) -- and the abort waits until the
  tiles and the gather are idle (`grid_idle`; every accumulator bank counts as dirty, the
  next pass flushes it). A second reset net on the grid's, broadcaster's and gather's
  registers had stopped the 14-tile card routing;
* the resident top stops the layer sequencer and the weight fetch, takes and drops every
  activation beat that arrives, drops results, and discards the card-memory responses the
  aborted layer was still owed; once nothing is owed and no beat has arrived for
  `abort_quiet` (64) cycles it empties the fetch FIFOs, decoders and decoded beats, and the
  abort ends (CARD_STATE bit 3 clears);
* register writes are held until then, so the host's next layer never starts on a card still
  draining the last; reads (CARD_STATE) go through;
* a card memory that stops answering (a DRAM controller fault) cannot wedge the card: an
  abort, or the programming engine, that has had no response for `mem_limit` (65,536)
  cycles writes the owed responses off and sets CARD_STATE bit 11, and the driver's
  `CardTimeoutError` says the card's memory stopped answering;
* the card top drops the results already in its clock crossing, from the abort's write
  response until the response to the host's next write;
* on the board top, FrameGate drops the rest of an activation frame the card stopped
  taking when it is armed for the next, and FramePad pads a cut-off result frame out to its
  buffer's end before the next frame's header, which the transport finds past it
  (`LitePCIeCardTransport.stale_buffers`). The transport's DMA reads and writes are polled
  with a timeout: a card that stops cannot hang the host in `read()`.

The driver aborts on its own: a layer dispatch that times out raises `CardTimeoutError`
saying where the card stopped -- "stopped in output group 1 of 4 with 48 of 96 inputs
taken; [layer_running, group_pass_running, fetch_armed, weight_word_ready, activations:
record]; aborted, the card is idle, its model still loaded" -- and `load_resident` aborts
whatever a previous run left before a model's first layer. Before this, CTRL bit 1 stayed set
until the host's next CTRL write (which a card driven by its sequencer never makes, so the
core stayed in reset) and reset only the pass FSM: after a stalled layer the programming
engine waited for a fetch that never disarmed and no register write was accepted again --
the FPGA had to be reloaded (`tests/hardware/test_card_abort.py`,
`tests/hardware/test_railnet_acorn.py`, `tests/unit/test_litepcie_card.py`).

### First thing on a board: `railnet card-selftest`

```
python -m railnet.cli card-selftest --litepcie /dev/litepcie0 /dev/litepcie1 build/csr.csv
```

`railnet/runtime/card_selftest.py` drives the card through the driver inference uses and
needs no model files: it reads CARD_ID and the capability registers (a card without them,
or not an exact card, fails there), makes a layer shaped to what the card reports -- its
rails, lanes, codebook depth, three full output groups and a partial one -- loads it into
card memory with `load_resident`, dispatches random activation vectors over 20 binades and
compares every result with the golden model bit for bit, then on a batched card a whole
batch in one pass. The report (JSON) gives the verdict, the rows that differed, the load time
and the dispatch times the host saw; the exit code is 0 only on PASS. The same command runs
on the card's RTL (`--sim rtl | card-top | verilator`, a small card with every feature of the
one placed: codebook per pair, one rail memory, coded stream with two decoders, registered
terms and accumulator writes, overlap; `--batch B`), and `tests/hardware/test_card_selftest.py`
checks that it passes there, fails on a single flipped result bit, and refuses a card that is
not an exact card.

## 7. What has been verified, and how

| Claim | Evidence (all simulated or tool output; no board) |
|---|---|
| Driver → bytes → RTL exact, INT8 and BF16-weight, programs in card memory, two clocks | `tests/hardware/test_card_dma_bytes.py` |
| A transformer generates through this interface with every linear on the card RTL, bit-identical to the emulator | `tests/hardware/test_card_device.py`, `results/rtl_card_generation.json` (CLM-41) |
| Whole card image resident; 6 writes, 0 reads per layer | `tests/hardware/test_card_image_cosim.py` (CLM-39) |
| Card top across two unrelated clocks | `tests/hardware/test_card_top_cosim.py` (CLM-38) |
| Exported Verilog matches the wrapper's ports and widths | `tests/hardware/test_card_wrapper_verilog.py` |
| DRAM latency 1–200 cycles, half bandwidth: exact | `tests/hardware/test_dram_latency_cosim.py`, `results/dram_latency_sweep.json` (CLM-32) |
| Fits and routes with both clocks on ECP5-85F | `results/fpga_railnet_card4*_pnr.json` |
| The card reports its configuration; a contradicting driver configuration is refused | `tests/hardware/test_card_caps_rtl.py` (CLM-57) |
| Exact card fits 18 / 46 tiles on XC7A100T / XC7A200T (technology mapping only) | `results/artix7_card_fit.json` |
| The 4-tile exact card routes on the XC7A200T-3 (open-source timing: 71.41 MHz core) | `results/artix7_card_pnr_t4.json` |
| The 12-tile exact card routes on the XC7A200T-3 (58.98 MHz core; placement-bound) | `results/artix7_card_pnr_t12_cg3.json`, `..._t12_attempts.json` |
| The board top's PCIe path (LitePCIe endpoint, DMA, MSI, LiteX bus, framing, loader, card) with the stock driver's rings: registers through BAR0, layers exact round the ring | `tests/hardware/test_board_sim.py`, `results/board_dma_cosim.json` |
