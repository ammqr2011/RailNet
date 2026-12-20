# RailNet — Technical Brief (2026-09-25)

**RailNet stores a neural network's weights as combinations of a few shared values ("rails")
plus a routing table, losslessly, and executes them on a reprogrammable accelerator: a new
model is new data, not a new chip.** Fixed-function "weight-in-silicon" designs (e.g. Taalas)
bake one model into metal masks; RailNet keeps the same fabric and swaps rails + routes.

Every number below links to a result file in this repository and to an entry of the claim
matrix (`python scripts/verify_all_claims.py`), which also lists what does *not* hold. Evidence
tiers: **Measured** (run on real data, on a CPU), **Simulated** (cycle-accurate RTL simulation),
**Placed & routed** (FPGA tool timing, no board), **Modelled** (calculation on stated assumptions).

## 1. Proven on the real model (Gemma3 1B) — Measured

| Result | Evidence |
|---|---|
| All **697,761,792** compiled weights decode to the checkpoint's exact BF16 bits — 0 mismatches; reproduced by a second, independent compile (0 mismatches, 0 / 262,144 logit bits) | CLM-19, `results/compact_migration_verification.json`, `results/compiled_v2_verification.json` |
| Stronger: every weight's rail sum **equals** the weight in real arithmetic, not just after rounding — 0 of 697,761,792 differ, so the rail-factored product is the dense product | `results/route_value_exactness.json` |
| RailNet forward pass vs a dense reference of the same graph: **0 / 262,144 logit bits differ**, all 26 layers exact, identical greedy text — with both the numpy reference and the default C++ backend | CLM-23, `results/gemma_repro_auto.json` |
| Single-file model `.rnmodel`: linears at **0.80×** dense BF16 bytes, every section SHA-256 checked; opens in **0.06 s** (8 s with every hash checked), first token's logits **16 s** after the open (was 98.5 s before three loading fixes) | CLM-22, CLM-42 |
| INT8 card image: whole model in **0.70 GB** (0.50× dense BF16), every weight verified | CLM-30 |
| INT8 card arithmetic across the whole model (per-row int8 weights, int16 activations): greedy output identical to BF16 on 3 prompts, **but only on 14 of 24 in a wider sample** (606/768 tokens; a passage's next token 289/295) -- the exact card keeps all of them (CLM-36), which is why it is the default | CLM-29 |

## 2. The accelerator — Simulated and Placed & routed, not on a board

The hardware today is an **INT8 (W8A16) tile grid** in RTL (Amaranth), with the card-side
machinery a PCIe accelerator needs. It has been verified in simulation, including against the
real PCIe driver code:

| Result | Evidence |
|---|---|
| The real PCIe driver drives the RTL (not a model of it) and gets **exact** integer results; this co-simulation found and fixed 3 driver bugs a behavioural mock had hidden | CLM-24 |
| A **complete real Gemma3 1B projection** (1.18M weights) runs exactly through the whole card flow; the cycle count is within **0.23%** of the throughput model | CLM-28 |
| Weights resident on the card, an on-card programming engine and a layer sequencer: a whole layer costs the host **6 register writes, 0 reads** (down from 10,803 for the first design) | CLM-25, CLM-26 |
| Weight fetch through a DRAM-style port with prefetch: **exact at any latency tested (1–200 cycles)**; latency is paid once per layer | CLM-32 |
| Text generation end to end through the card's INT8 arithmetic (`railnet generate --card`), with an emulator checked integer-for-integer against the RTL | CLM-31 |
| 4-tile grid **placed & routed on a Lattice ECP5-85F at 93.0 MHz** (post-route); ~1,820 LUT4 per tile, so ~38 tiles fit | CLM-05, CLM-27 |
| A card that keeps the **exact BF16 weights** (32-bit fixed-point activations, exact integer arithmetic, one rounding at the end): through the real PCIe driver, real Gemma weights land **2.1×10⁻⁸** from the float64 product of the checkpoint weights — the INT8 card lands 1.9% on the same slice. The 4-tile grid routes at 65 MHz on ECP5 (~18 tiles fit) | CLM-34, CLM-35 |
| The **whole model** through that card's arithmetic (bit-exact emulation): greedy text identical to the exact CPU result on **24 prompts × 32 tokens (768/768)**, and on a 295-token passage every next-token prediction the same, perplexity equal to 8 digits (26.0839258 vs 26.0839259), mean KL 2×10⁻¹⁴ — the INT8 card's KL is 3.5×10⁻⁴ | CLM-36 |
| The **card top-level** a PCIe board integration instantiates: the whole accelerator in its own clock domain behind asynchronous FIFOs. The unchanged driver runs through it exactly with two unrelated clocks, and it is exported to Verilog with a board-facing wrapper. Placed & routed with both clocks on the ECP5-85F: **90 MHz core, 136 MHz PCIe side** (exact-weight card: 71 / 135 MHz). A whole model's per-layer rails and codebooks live in card DRAM next to the weights | CLM-38, CLM-39 |
| A **transformer generates on the card's RTL** through the whole host stack — runtime, PCIe driver, the card's byte-level interface, weights and programs in card DRAM, two clocks — with logits **bit-identical** to the CPU emulator that ran Gemma3 1B. On the **exact card**, the model's lossless compile gives logits on the same BF16 bits as the exact CPU path (small model, synthetic weights) | CLM-41 |
| **All of Gemma3 1B on the card's RTL**: every one of its 182 linears, with the checkpoint's own weights, on the 12-tile exact card as placed (compiled with Verilator, cycle-identical to the RTL simulation) — the forward pass's logits **bit-identical** to the card's software model (262,144 / 262,144), on the exact CPU path's BF16 bits for 262,105, same greedy token; 70.0 M card cycles per token | CLM-61 |
| Measured on real layers: with that datapath **3 of 317,952 outputs (0.0009%)** land on different BF16 bits than the exact CPU result; BF16 activations — in any accelerator, dense ones too — move **39%** | CLM-33 |
| **The exact card as it is now** (256 rails, 3 lanes, one codebook per pair of tiles, one rail memory for all tiles, the weight stream coded to 11.39 bits per weight): 4-tile card **placed & routed at 81.4–90.5 MHz** over three placement seeds (median 88.4; 73.5 before its float conversion took a fourth pipeline stage), 16,264 LUT4, 59 block RAMs; **256 real Gemma rows exact** on its RTL (256/256 on the CPU exact bits); a transformer generates on it with logits bit-identical to the emulator | CLM-55, CLM-58, CLM-59, CLM-60 |
| **The card describes itself**: capability registers tell the driver what it was built as, and a configuration that contradicts them is refused instead of computing wrong numbers | CLM-57 |
| **12 tiles fit, route and meet timing on the ECP5-85F** (57% LUT, 80% block RAM): **62.9 MHz** after routing (the first build reached 37.9 on a decoder chain since removed, the next 57.0) | CLM-56 |

## 3. Modelled — not measured

- **Throughput** (CLM-27): built from measured RTL cycles and FPGA resources plus assumed tile
  counts and memory bandwidth. INT8 Gemma3 1B at **~1.6 tokens/s** on an ECP5-85F dev board
  (memory-bound), **~7.3 tokens/s** with 64 tiles and **~25 tokens/s** with 256 tiles on larger
  FPGAs, with weight streaming overlapping compute as the RTL's prefetch does in simulation.
  The exact-weight card as it is now: **~1.0 tokens/s** on the ECP5-85F (the whole 14-tile
  card as placed and routed, at its 60.7 MHz), ~6.8 (64 tiles) and ~17.8 (256) on larger
  FPGAs counting the card's linears alone, for output that matches the exact result
  (CLM-37, CLM-55, CLM-56, CLM-58, CLM-64). **With the host's own work per token** --
  embedding, norms, attention and the 262,144-way LM head's token, measured at 26 ms on
  this repository's CPU (the token taken exactly from an int8 copy of the LM head, CLM-67)
  and sequential with the card in one sequence's decode -- that is **0.98**, **5.8** and
  **12.1** tokens/s: at 256 tiles the host's work is still about a third of each token. The 64- and 256-tile rows take the 4-tile card's clock and are claimed only once
  placed and routed themselves. Batched passes (CLM-62) serve a prompt's tokens or several
  sequences at up to 3.9x the rate per token.
- **Silicon cost vs Taalas** (CLM-13, CLM-15): a die-area / fleet-cost model. Its memory-density
  inputs come from the literature, and two of them were downgraded after review (CLM-01, CLM-04).
  Treat it as a model, not as evidence.

## 4. Honest limits

- **No physical card yet.** Every hardware result is simulation or FPGA tool output.
- **The exact-weight card needs big codebooks.** Each tile reads a layer's 2,700–4,800
  distinct routes (INT8: 256). Sharing a codebook between two tiles and one rail memory
  between all of them took the ECP5-85F from ~8 to 12 tiles (placed, routed and
  timing-clean at 62.9 MHz; its critical path is the coded-stream decoder serving all 12
  tiles, which one decoder per group of tiles -- built, exact in simulation -- takes off),
  against ~38 INT8 tiles.
- **The open-source PCIe core has no ECP5 PHY.** A PCIe card built with LitePCIe is an
  Artix-7 board. On that board's XC7A200T the exact card **places and routes with open
  tools**: 4 tiles at 71.4 MHz, 12 tiles at 59.0 MHz using ~31% of its LUTs and ~23% of its
  block RAM (nextpnr-xilinx timing, an open-source estimate, not Vivado sign-off; at 12 tiles
  the open placer's quality sets the clock). Its board top is written but not built: the PCIe
  core needs Vivado's IP.
- **The CPU runtime is a reference, not a product.** Its exact kernel is ~3× slower per decode
  token than an ordinary dense fp64 BLAS matmul (measured on a 4-vCPU cloud CPU, CLM-43), and it
  exists to prove exactness.
- **The ASIC flow is not clean.** sky130 DRC is down to 14 violations, but LVS still does not
  match (CLM-17).
- Model support proven end to end on real weights: **Gemma3 1B only.** Llama and Qwen run on
  synthetic test models.

## 5. What needs real hardware — next milestones

1. **Build the board top in Vivado** for an Artix-7 PCIe board (SQRL Acorn CLE-215+,
   XC7A200T): `hardware/fpga/boards/railnet_acorn.py` already puts the card behind LitePCIe
   (registers at BAR0 + 0x10000, framed DMA for the stock driver) and LiteDRAM, generates the
   SoC, and checks with Yosys that every card port is connected; the host transport
   (`railnet/runtime/litepcie_card.py`) drives a whole layer exactly through a model of it.
2. **Bring-up on the board:** run the existing co-simulation tests against the board, then
   measure real Fmax, tokens/s and power.
3. **Scale the grid** toward the FPGA's capacity (exact card: 46 tiles on an XC7A200T by
   technology mapping, 12 placed and routed there with open tools; 12 on an ECP5-85F).
4. **ASIC:** close sky130 LVS, then evaluate a production node.

## Reproduce

```bash
python demo/run_demo.py                  # a few minutes: the headline results, live
python scripts/verify_all_claims.py      # every claim, its evidence tier and status
```

`README.md` gives the overview; `CHANGELOG.md` and `docs/project/PROGRESS.md` record how each
result was reached, including the ones that were corrected.
