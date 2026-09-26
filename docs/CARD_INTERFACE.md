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
70.69 / 134.93 MHz (CLM-38, CLM-39).

## 2. Registers (BAR0, 32-bit)

| Offset | Name | Use |
|---|---|---|
| 0x00 | CTRL | bit 0 start, 1 soft reset, 2 accumulate, 3 IRQ enable, 4 arm next bank, 5 auto swap, 6 manual swap |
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
| 0x54 | PLAYER_GO | [7:0] rails, [23:8] codebook entries, [31:24] rail exponent base (BF16 or FP16, per RAIL_EXP_BASE bit 8); starts the engine |
| 0x58 | SEQ_SHAPE | [15:0] output groups, [23:16] rows in the last group |
| 0x5C | SEQ_GO | runs every output group of the layer |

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
