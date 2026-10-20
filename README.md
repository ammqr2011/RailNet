# RailNet — Lossless Topology-Driven Neural Execution

> **RailNet is an open-source research project for lossless topology-driven neural-network execution and a future PCIe-attached AI accelerator.**
>
> **Start here:** [`docs/INVESTOR_BRIEF.md`](docs/INVESTOR_BRIEF.md) — one-page status with every result tagged Measured / Simulated / Placed & routed / Modelled, and what still needs real hardware. Live demo on the real model: `python demo/run_demo.py` (`--quick` in ~1 min).
>
> 📌 **Detaylı proje eylem planı, Taalas karşılaştırması ve 4 aşamalı yol haritası için [MASTER_ACTION_PLAN.md](MASTER_ACTION_PLAN.md) belgesini inceleyin.**

RailNet replaces dense runtime weight arrays with **shared primitive rails + topology + routing** while preserving the exact same mathematical information (BF16-bitwise).

```
Model → RailNet Compiler → Model-specific RailNet Artifact → RailNet Runtime → CPU/GPU simulation → PCIe RailNet Accelerator → FPGA/ASIC
```

## Problem

A dense weight array bakes one model's numeric values directly into either DRAM traffic
(GPU/CPU) or, for an ASIC/PCIe accelerator, into fixed metal-mask ROM. Either way the
*hardware* ends up coupled to the *model*: a new model means new weights streamed at full
bandwidth, or — for a fixed-ROM accelerator like Taalas — a new mask set entirely. RailNet's
premise is that a model's weight values aren't actually that diverse: a BF16 tensor's values
cluster into a small set of shared primitives, so the hardware only needs to store and route
*combinations* of ~100 shared values instead of one value per weight. If true, the same
physical fabric (fixed rail-arithmetic hardware) can run different models by reprogramming
only the rail values and the routing table — a software/config load, not a new chip.

## What is RailNet?

Neural-network weights are not stored as dense `W[i,j]` arrays at runtime. Instead:

* **Rails** — shared BF16 primitives `R0 … R95` (e.g. `R0=+0.03149`)
* **Topology** — per-weight route `W = +R3 - R17 + R42` (signed rail indices, no per-weight coefficient)
* **Routing** — a compact per-tensor index `k → route` (`k` in `0…K-1`, `K` = distinct values
  the tensor uses), bit-packed at ⌈log₂K⌉ bits per weight — 12–13 bits on Gemma3 1B
* **Shared computation** — `Y[j] = Σ_r R_r · Σ_i sign(i,j,r)·X[i]` collapses many multiplies into one per rail

Same physical fabric can execute different models by reprogramming rail values + routing (model-specific artifact, hardware-rule-independent).

**How this differs from weight-only quantization** (AQLM, QuIP#, SqueezeLLM
— the closest published techniques, all storage/bandwidth compression for
GPUs): those methods also decompose a weight into a sum of codewords from
learned codebooks, but the codebooks hold *vectors* and get **dequantized
back to dense before the GPU's matmul runs** — the compute itself stays
dense. RailNet's rails are *scalars*, shared across an entire tensor, and
are used **directly as the multiplicands in the accumulation**
(`railnet/kernel.py: rail_linear`) — nothing is decompressed before
compute. The multiply reduction below (83 % at the default 256 rails) is a property of the compute
path, not a decompression side effect; none of AQLM/QuIP#/SqueezeLLM
measure or claim a multiply-count reduction because that axis doesn't
exist for a scheme that still ends in a dense GPU matmul. See
`docs/research/ENGINEERING_RESEARCH_2026-09-15.md` §3 for the full
comparison and citations.

```mermaid
flowchart LR
    A["Model weights\n(.safetensors)"] --> B["RailNet Compiler\n(learn/compile rail basis + routes)"]
    B --> C[".rnmodel artifact\nrails + routing table\n(model-specific, no dense weights)"]
    C --> D["RailNet Runtime\n(CPU simulator, NumPy)"]
    D --> E["Verification\nbit-exact vs dense reference"]
    D -.future.-> F["PCIe accelerator\n(driver runs against the RTL in simulation;\nno card yet)"]
    F -.research.-> G["FPGA / ASIC rail fabric\n(RTL simulated + partial sky130 P&R)"]
```

Solid arrows are exercised by the CLI today (`railnet compile` → `railnet verify` /
`railnet generate`). Dotted arrows are the accelerator direction this architecture is meant
to support — see "What is NOT claimed" below for exactly how far each one has actually gone.

## Verified Results (PROVEN)

### 1. Multi-Model Transformer Runtime (Step 1 Complete)
* **Llama-3 / 3.2, Qwen-2.5, and Gemma-3** graph semantics implemented in the unified runtime (`railnet/transformer.py`); Llama and Qwen are tested on **synthetic** miniature models (`tests/unit/test_transformer_multimodel.py`). **Gemma3 1B is the only model verified end to end on real weights.**
* **SwiGLU** activation (`silu(gate) * up -> down`), standard RMSNorm ($w$) and Gemma centered RMSNorm ($1+w$).
* **Meta Llama-3 RoPE frequency scaling** (`factor=32.0`, `high/low freq factors`) and Qwen QKV attention bias vectors.
* **Preallocated $O(1)$ `KVCache`** buffer eliminating $O(N^2)$ memory reallocation bottlenecks during generation.
* **878 unit/exactness/hardware tests passing, 0 failures, 0 errors** (`python -m pytest tests/ hardware/rtl/`: 811 + 67, 2026-09-26, fresh Linux clone with `pip install -e ".[dev,rtl]"`). 11 skipped there, each for an optional package not installed (numba: 10, tokenizers: 1); the previous count, 735 with 0 skipped, was on the author's desktop with those installed (2026-09-25).


### 2. Full-Model Exactness (Gemma3 1B)
* **Default since 2026-09-29: 256 rails, at most 3 route terms per weight** — chosen by
  measuring 96/128/256/512/1024 rails x 3/4 terms on every layer-0 linear (compile, terms,
  size, CPU decode and prefill, card cycles, FPGA area; [docs/RAILS.md](docs/RAILS.md),
  CLM-49, CLM-52). The whole model at the default: **182 / 182 linears lossless at 256
  rails, none escalated, in 708 s on 4 jobs** (96 rails: 1,141 s); 22% fewer route terms per
  weight (2.425 -> 1.881); every weight on the checkpoint's BF16 bits; 0 / 262,144 logit bits
  from the dense reference, 26 / 26 layers; exact decode 9.9% faster than the 96-rail compile
  (504.0 -> 454.1 ms per token, both in one process) with the same tokens
  (`results/gemma_repro_r256.json`, `results/verify_source_r256.json`,
  `results/rails_decode_ab_interleaved.json`). The records below were made on the 96-rail
  compile (now `compiled_r96/`).
* **182 / 182 linear tensors compiled lossless** via the rail-count escalation ladder
  (at the old default: most at 96 rails, ~7 need 128–192) — `railnet compile --resume`
* **26 / 26 layer hidden states + 262144 / 262144 logit bits identical between the RailNet
  rail path and a dense reference of the same graph**, greedy generation identical
  (`results/gemma_repro.json`, reproduced 2026-09-14 after the KV-cache fix in `34e068d`,
  and **reproduced again 2026-09-21 against the compact bit-packed artifact** — same result).
  See "What 'exact' means" in `docs/EXACTNESS.md`.
* **All 697,761,792 compiled weights decode from the on-disk artifact to the exact BF16 bit
  pattern in the checkpoint** — 0 mismatches, 182/182 tensors (`railnet verify-source`,
  `results/compact_migration_verification.json`, `CLM-19`). Routes are in fact exact in
  float64, not merely after BF16 rounding: every rail sum equals its weight, 0 of 697,761,792
  differ (`results/route_value_exactness.json`, `docs/EXACTNESS.md`).
* **Reproduced by a second, independent compile** (`compiled_v2`, rails learned afresh,
  2026-09-25): 182 / 182 linears, 0 of 697,761,792 weights off the checkpoint's bits, every
  rail sum exact, and its rail forward pass 0 / 262,144 logit bits from the dense reference,
  26 / 26 layers exact (`results/compiled_v2_verification.json`).
* **Loading:** `compiled_v2.rnmodel` (1.16 GB) opens in **0.06 s** without verification (8 s
  with every section and the embedding hashed), and gives the first token's logits **16 s**
  after the open, all 182 linears' route ids unpacked on the way (98.5 s before 2026-09-25;
  `results/model_loading_benchmark.json`, `docs/ARTIFACT.md`).
* **Every backend is exact at the default precision (fp64).** `railnet/kernel.py` defines one
  accumulation order — element-major Stage A, sequential Stage B, no fused multiply-add — and
  the numpy reference, its prepared fast path, the C++ SIMD kernel and the numba kernel all
  follow it, returning **bit-identical float64** results (`tests/unit/test_exact_backends.py`).
  So `--backend auto` (the default, C++ when available) inherits the results above rather than
  being a separate unproven path, as it was until 2026-09-22 (then: 3.15e-5 max absolute logit
  error at fp32, 8.70e-14 at fp64). `auto` accepts the C++ kernel only when the compiled
  library reports that order, so a stale build falls back instead of quietly using another one.
  Re-measured on the full model with `--backend auto` (C++ fp64, batched prefill): **0 / 262,144
  logit bits differ, 26 / 26 layers exact** (`results/gemma_repro_auto.json`, CLM-23).
  **`--precision fp32` is still not exact** (~3e-5 max absolute logit error), opt-in only --
  and on current Xeons **not faster either**: its AVX2 gathers are slow there (4.1 s per decode
  token against ~0.4 s for the exact kernel on a 4-vCPU cloud Xeon, 2026-09-26).
* Embedding: exact mmap row lookup (NOT compressed).
* Runtime dense linear weight arrays: **ABSENT**.
* Shared multiplication reduction: **83.2 % full model at the default 256 rails** -- one multiply per
  rail and output row, 117.6 M instead of 697.8 M a token, for ~1.88 additions a weight (it was
  ≥93.31 % at the earlier 96-rail default; ≈95.97 % on layer-0 global fabric).

### 3. RTL Hardware Synthesis & Timing (Amaranth 0.5 + Yosys + nextpnr)
* **Stage-A Gather uses 0 DSPs!** (Pure LUT gather + accumulation on Xilinx 7-series; 725 LUTs, 105 FFs).
* **Full 3-lane `RailNetFullTile` consumes only 2 DSPs** (`results/rtl_synth.json`).
* **Place & Route Timing on Lattice ECP5** (post-route static timing; until 2026-09-25 these
  figures were nextpnr's post-placement estimates, see the CHANGELOG):
  - Integer Stage-A: **198.41 MHz** (5.04 ns critical path).
  - BF16/FP32 Stage-A: **33.52 MHz** (29.83 ns on 40nm FPGA; a 400–600 MHz figure for 16nm/22nm ASIC is a *projection*, not measured).
    The whole float32-accumulating BF16 tile (`full_bf16_tile`, unpipelined) is slower:
    **13.65 MHz / 10,207 LUT4** (`results/rtl_timing.json`).
  - **Whole 4-tile INT8 grid (`RailNetTop`): places and routes on ECP5-85F at 93.01 MHz**
    (20 MHz target; 5,280 LUT4, 2,485 FF, 8 EBR, 8 DSP — 2 per tile, none pruned) through a
    pin-light harness (`hardware/fpga/pnr_harness.py` → `results/fpga_grid_harness_pnr.json`,
    CLM-05). Small test configuration (16 rails, codebook 32, route depth 64); nextpnr static
    timing, no physical board; the AXI/PCIe wrapper is not part of this run.
* **PCIe driver ↔ RTL co-simulation** (CLM-24): the driver's real hardware code path — CSR
  programming, AXI-Stream DMA, done polling — drives `RailNetTop` in the Amaranth simulator
  (`hardware/rtl/cosim.py`) and returns the **exact integer result** of an INT8 layer larger
  than the grid (output groups × Stage-A-accumulated input chunks;
  `tests/hardware/test_driver_rtl_cosim.py`) — including a slice of **real Gemma3 1B
  weights** (8×128 of layer-0 `gate_proj`, int8-compiled) with a real token embedding as
  input (`results/rtl_cosim_real_slice.json`). The tile grid is **INT8 W8A16**: the BF16
  Gemma3 1B model does not run on it, and the driver refuses BF16 rails rather than
  truncating them. No PCIe link, DMA engine or board is involved.
* **Weight streaming** (CLM-25): with `RailNetTop(weight_stream=True)` route ids ride on the
  activation stream, so the tiles hold no route table and per-weight CSR programming
  disappears — on the real Gemma slice 1,762 CSR writes instead of 5,469 (a per-layer
  constant instead of ~5.3 per weight), 3× fewer cycles, still exact; on ECP5 90.98 MHz,
  with the route-table block RAMs gone (the 4 EBR left hold the codebooks).
* **Resident weights** (CLM-26, `hardware/rtl/resident.py`): a card-side weight memory and
  fetch engine build those beats on the card. Route ids are loaded once per model, and an
  activation record/replay buffer means the host sends each activation vector once per
  layer. An on-card programming engine loads each layer's rails and codebook from card
  memory, and an on-card layer sequencer runs every output group from one command. On a
  real 16×128 Gemma slice: exact, 512 host→card bytes and **6 CSR writes, 0 reads** per
  inference, versus 2,048 bytes / 3,602 writes for the route-table flow. The memories are
  on-chip stand-ins; the card
  DRAM controller and PCIe DMA engine are **not designed** and depend on the board
  (`docs/HARDWARE.md`).
* **The card top-level** (CLM-38, `hardware/rtl/card.py`): the resident top in its own clock
  domain, with CSR, activation, model-load and result streams crossing to the PCIe clock
  through asynchronous FIFOs. The unchanged driver runs through it exactly with two unrelated
  clocks (core slower and faster than the host, INT8 and BF16-weight). It exports to Verilog
  with a board-facing wrapper (`hardware/fpga/railnet_card_wrapper.v`, width-checked in
  Yosys). With both clocks on the ECP5-85F, the INT8 card routes at **89.79 MHz core and
  135.78 MHz host**, the exact-weight card at 70.69 / 134.93 MHz
  (`results/fpga_railnet_card4*_pnr.json`). Every layer's rails and codebook live in card
  DRAM next to its weights (CLM-39) — an on-chip program memory could not hold a model
  (Gemma3 1B BF16: 704,773 entries, ~7× the FPGA's block RAM). The host interface is fixed at
  the byte level and the driver runs through those bytes into the RTL
  (`docs/CARD_INTERFACE.md`, CLM-40): the hand-off for a board integration. A small
  Gemma3-architecture model (synthetic weights) generates with every linear on the card top's
  RTL through that whole stack, logits bit-identical to the CPU emulator (`CardDevice`,
  `results/rtl_card_generation.json`, CLM-41) — and on the exact card, from its lossless compile,
  on the same BF16 bits as the exact CPU path (`ExactCardDevice`,
  `results/rtl_card_generation_bf16w.json`).
* **A complete real Gemma3 1B projection on the RTL** (CLM-28, `results/rtl_full_tensor.json`):
  layer-0 `q_proj` (1024×1152, 1.18M weights), int8-compiled, through the whole card flow in
  cycle-accurate simulation — resident load once, then one inference with the on-card
  engine and layer sequencer: **all 1,024 outputs exact, 6 CSR writes, 0 reads, 316,370
  cycles against 315,648 predicted** by the throughput model's per-pass formula (+0.23%).
* **The INT8 card path generates text end to end** (CLM-31): a software card emulator, checked
  integer for integer against the RTL, runs every linear through the card's arithmetic —
  `railnet generate model_data/model.safetensors --card gemma3_1b.rncard --prompt "The capital
  of France is"` → *" Paris.\n\nThe largest city in France is Paris."* (CPU emulation speed,
  not card speed).
* **INT8 card model file + quality** (CLM-29/30): `railnet pack-card` packs Gemma3 1B for
  the card into a 0.70 GB checksummed card image (one byte per weight plus codebooks and
  per-row scales), verified weight-for-weight against the checkpoint. Emulating the card's
  exact integer arithmetic across the whole model, per-row int8 weights with full-range int16
  activations kept the greedy output identical to BF16 on the 3 prompts first tried (KL
  0.00035) -- **but not on a wider sample**: 14 of 24 prompts × 32 tokens identical (606/768
  tokens), a 295-token passage's next token 289/295 (`results/card_quality_wide_int8.json`).
  The exact BF16-weight card: 24/24, 768/768, 295/295 (CLM-36). That gap is why the exact card
  is the default.
* **Card throughput — modelled, not measured** (CLM-27, `results/card_throughput_model.json`):
  from cycles read off the RTL's own counter (`in_features + 81` per pass), per-tile LUT and
  post-route Fmax from nextpnr (~1,820 LUT4 per tile; 97.9 → 84.8 MHz from 1 to 8 tiles), and
  stated assumptions, an INT8 Gemma3 1B card would do ~0.46 tok/s on an ECP5-85F with 4 tiles,
  ~1.6 with the 38 that fit, ~7.3 with 64 tiles and ~25 with 256 tiles, with weight streaming
  overlapping compute as the resident top's prefetch FIFO does in simulation (1.2 / 4.7 / 13
  if they ran one after the other). A small board is
  weight-memory-bound, a large grid compute-bound. The model's first run found per-tile
  CSR programming would cost 20 s per token at 256 tiles; broadcast + auto-increment
  programming (now in the RTL, co-simulated exact) removed that.
* **The BF16 path: what a card needs, measured, and a tile that keeps the exact weights**
  (CLM-33, CLM-34, `docs/HARDWARE.md`). On 317,952 outputs of 21 real Gemma3 1B linears, a
  card fed BF16 activations lands on different BF16 bits than the exact CPU result for
  **39.1%** of outputs whatever its accumulator — a dense BF16 matmul does the same — while
  32-bit block-fixed-point activations with exact integer arithmetic throughout stay at
  **3 of 317,952 (0.0009%)** (`results/bf16_datapath_study.json`). The rail sums equal the
  weights exactly for all 697,761,792 weights (`results/route_value_exactness.json`), so the
  representation adds nothing. `RailNetBf16wTile` implements that datapath with the model's
  own BF16 rails — an exact integer Stage B, one rounding at the end, four lanes for
  four-term routes: bit-exact to its golden model in simulation, including on real Gemma
  weights, and **70.9 MHz / 3,632 LUT4** on ECP5 (72.0 MHz / 4,005 LUT4 with four
  lanes). **Wired into the grid, top and PCIe driver** (`RailNetTop(datapath="bf16w")`,
  CLM-35): on the INT8 card's comparison slice of real Gemma weights, driver → RTL → driver
  lands **2.1×10⁻⁸** from the float64 product of the checkpoint weights where the INT8 card
  lands 1.9%, bit-exact to the golden model (`results/rtl_cosim_bf16w_slice.json`). The
  **whole model through the card's arithmetic** (bit-exact emulator, CLM-36): greedy text
  identical to the exact CPU path on 24 prompts × 32 tokens (768/768), and on a 295-token
  passage every position's top-1 the same, perplexity 26.0839258 against 26.0839259, mean KL
  2×10⁻¹⁴ (`results/card_quality_wide.json`). The 4-tile grid routes at 64.98 MHz / 40 EBR on
  ECP5 (~18 tiles fit). Found on the way: the RTL float32 multiplier truncated instead of
  rounding (half of all products 1 ULP low); fixed.
* **The exact card at the new default (2026-09-29; CLM-53, CLM-54, `docs/RAILS.md`)**: 256
  rails need 3 Stage A lanes instead of 4; Stage B clears the accumulators as it reads them
  (a pass costs in + rails + 21 cycles), overlapped passes hide the rails entirely (in + 8 per
  output group), and **two tiles share one codebook** through a true dual-port block RAM.
  Whole 4-tile card on ECP5-85F: **15,065 LUT4, 62 EBR, 73.27 MHz** (96 rails / 4 lanes: 16,982
  LUT4, 104 EBR). Real Gemma3 gate_proj rows (16 x 1,152 inputs) are exact on the resident card
  at 256 rails. Modelled: 12 tiles fit an ECP5-85F (8 before) for ~0.97 tok/s, bound by the
  board's card memory rather than compute; 6.3 tok/s at 64 tiles with overlap.
  **The weight stream is two-level coded** (CLM-55): 11.39 bits of card memory per weight
  instead of 13 over the whole model, decoded on the card at one beat per cycle (real rows
  exact, same dispatch cycles; 71.7-75.2 MHz over five placement seeds); modelled ~1.05
  tok/s on the ECP5-85F, 17.6 at 256 tiles. **One rail memory for every tile** (CLM-58):
  a block RAM per tile less. **12 tiles placed, routed and timing-clean on the ECP5-85F**
  (CLM-56) at 62.9 MHz (the 12-tile decoder is still the critical path): ~0.90 tok/s modelled.
  The 4-tile card runs at 94.2 MHz median over seeds since its float conversion took a fourth
  stage and its route terms a register (CLM-60). **On the Artix-7 PCIe board's XC7A200T**
  (Acorn CLE-215+) the card places and routes with open tools (openXC7 nextpnr-xilinx): 4 tiles
  71.4 MHz, 12 tiles 59.0 MHz -- ~0.85 tok/s modelled on that board's DDR3. **The card describes itself** (CLM-57): capability registers
  tell the driver what it was built as, and a contradicting configuration is refused.
  **All of Gemma3 1B on the card's RTL** (CLM-61): every one of its 182 linears, with the
  checkpoint's weights, on the 12-tile card as placed (compiled with Verilator,
  cycle-identical to the RTL simulation): logits bit-identical to the card's software model,
  same greedy token, 70.0 M card cycles per token. **Batched passes** (CLM-62): the card
  reads each weight word once for B tokens -- a prompt's tokens, or several sequences decoded
  together (`generate_batch`) -- every token exact; on a real layer 3.91x fewer cycles and 4x
  fewer card-memory reads per token at B = 4 with overlapped passes. The 12-tile card with
  B = 2 fits the ECP5-85F (207 / 208 EBR). **14 tiles on the ECP5-85F** at 60.67 MHz (CLM-64),
  and since 2026-10-06 with the abort engine too, timing-clean at 63.01 MHz: ~1.05 tok/s
  modelled. **A stuck dispatch is aborted by one register write** (CLM-66): a DMA
  cut part way, results never read, even a card memory that stops answering -- the card
  drains and drops what is left, says where it stopped (`REG_CARD_STATE`), and the next
  layer is exact with the model still loaded (before, the card took register writes no more
  until the FPGA was reloaded). **The host's LM head** gives greedy decoding's token from an
  int8 copy of its table and a proven per-row error bound (CLM-67): the full head's argmax,
  from half the bytes read (41.0 -> 25.6 ms per token on this CPU). With it, the host's whole
  work per token beside a card is 26.3 ms at 256 tokens of context (CLM-68: GELU's cube
  without numpy's per-element `pow()`, numpy's BLAS on one thread so a busy core no longer
  stalls attention -- 143 ms -> 30-38 ms at 1,024 tokens with one core taken). **The host's
  bits are the same on every machine** (CLM-69): exp, tanh, the rotary tables and the
  attention's products are `railnet/hostmath.py`'s, in a defined order -- numpy's own and
  OpenBLAS's changed the last bits of 98 % of Gemma3 1B's hidden states between this CPU
  and an emulated AVX2-only or SSE-only one; now one hash on all three.
* **A whole Gemma3 1B decode step run by the card RTL** (CLM-89, SIMULATED,
  `results/rtl_token_on_card_verilator.json`): the 12-tile exact card with its layer
  sequencer, dispatcher and top-8 unit in Verilator runs the step from its own 523-instruction
  program -- every float64 operation of the 26 layers, all 183 linears (LM head included) on its
  tiles, the final norm and the top-k. Two steps: the hidden state and the final norm's output
  the host's bits (1,152 / 1,152), the top-8 words the emulator's, the host's greedy token
  certified from them (1106, 607), nothing over the host interface during a step; 103.5 M
  cycles a step, 98.9 % in the linears on 12 tiles. Running it at full size found three faults
  the small models had not (the LM head's load overflowing host memory, a 16-bit instruction
  field, an attention counter sized by the cache instead of the head width), all fixed; and the
  layer math, measured per instruction, went from 42,782 to 29,155 cycles a layer with the same
  bits (`results/layer_seq_cycles.json`).
* **The layer unit eight wide, its attention grouped and on lanes** (CLM-92, SIMULATED): eight
  float64 values a cycle through the norms, rotary, GELU and adds, a key-value head's query
  heads run together, each head's keys and value columns split across attention lanes -- a
  Gemma3 1B layer's math 29,155 -> 4,859 cycles, the attention 268 -> 11.5 cycles a key, the
  host's bits. Modelled on 4,096 tiles: one sequence 347 -> 1,753 tok/s. And **a layer's
  codebook loaded under the layer before** (CLM-91, SIMULATED): two codebook banks, the
  programming engine beside the weight fetch -- the load leaves the time between layers.
* **Taalas vs RailNet PPA & TCO — a *model*, not a measurement** (inputs include literature
  memory densities, see `CLM-01`/`CLM-04`, both downgraded to modelled/unverified):
  - Modelled: RailNet ReRAM (Path B) fits Gemma3 1B on a single 169.3 mm² monolithic die at 0.28W.
  - Modelled: 78% net TCO savings ($33.9M on a 10,000-chip fleet across 5 models) versus Taalas's fixed metal ROM masks (`results/taalas_vs_railnet_ppa.json`).

### 4. sky130 ASIC Place & Route (partial — DRC nearly clean, LVS not clean)
* The route-table storage was originally flip-flop-based, which caused a **9.4× area
  blowup** and made global routing fail with congestion error `GRT-0119` — a 4-tile grid
  could not even place. Replacing it with a real `sky130_sram_1kbyte_1rw1r_8x1024_8`
  **SRAM macro** fixed that: a full OpenLane classic flow (synthesis → floorplan →
  placement → CTS → global routing → detailed routing → STA → GDSII) on a 1-tile design
  gives **TritonRoute 0 router-side DRC violations** and clean timing (no hold/setup
  violations).
* **Original sign-off run (2026-09-15) was not clean**: Magic post-layout DRC reported
  708,145 violations, LVS reported 3,831 errors ("netlists do not match"). Root causes,
  found from log forensics and the PDK's own `libs.tech/netgen/sky130A_setup.tcl`: Magic
  was checking the *foundry SRAM macro's own internal geometry* against generic digital
  rules instead of treating it as a verified black box, and the PDK's own filler-cell
  LVS-exclusion logic was gated behind a mode (`MAGIC_EXT_USE_GDS=1`) that hangs for
  ~1 hour extracting this macro transistor-by-transistor.
* **Fixed and re-run to completion (2026-09-23/24, `railnet_top_1tile_sram_signoff/`,
  flow reported `[SUCCESS]: Flow complete.`):** `MAGIC_DRC_USE_GDS=0` makes Magic read the
  macro through its maglef (abstract) view instead of its full GDS — standard practice for
  a vendor-verified hard macro. A project-local copy of the PDK's netgen setup applies its
  filler-cell exclusion unconditionally, without needing `MAGIC_EXT_USE_GDS=1`. Result:
  **Magic DRC 708,145 → 14 violations**, all one rule (`met3.3d`, a metal-3 spacing rule)
  at 2 places, both 0.22 µm inside the lower SRAM macro's left and right edges (this line
  used to say "unrelated to the macro"; the coordinates say otherwise —
  `results/sky130_signoff_root_cause.json`). **LVS device-count gap 593 → 30** (compared
  devices 149,689 → ~45,100, confirming filler cells are now genuinely excluded rather
  than merging asymmetrically) — **LVS still reports "netlists do not match"**, on a
  problem roughly 95% smaller than before. **The remaining gap is now explained** from the
  run's netgen log: 85 cells (antenna diodes, buffers) have an n-well tied to nothing,
  placed in the 10 µm band around the macros where no well taps are inserted
  (`PL_MACRO_HALO` was `0 0`). The fix, `config.signoff3.json` (`PL_MACRO_HALO 10 10`),
  is being run.
* **Still not a manufacturable chip**: LVS does not pass, and the 4-tile grid has never
  been attempted. See `results/sky130_signoff_1tile.json` (new, fixed run),
  `results/sky130_sram_1tile_pnr.json` (original run, kept for comparison), and `CLM-17`
  in `scripts/verify_all_claims.py`.

## What is NOT claimed

* "Exact" means rail path ≡ dense path of the *same* transformer graph. The graph itself is
  cross-checked against HuggingFace `transformers` Gemma3 (`research/crosscheck_hf.py`):
  argmax + greedy-sequence match, cosine 0.9999996 — behavioural, not bitwise (float64 vs bf16).
* Storage: BF16 tensors compile to a **compact, bit-packed per-tensor route index**
  (`railnet/artifacts/route_packing.py`) instead of the raw 16-bit BF16 pattern per weight.
  Measured on the real 182-tensor, 697.76M-weight Gemma3 1B artifact
  (`results/compact_migration_verification.json`, 2026-09-21), the honest number depends on
  what you count:

  | What is counted | vs dense BF16 |
  |---|---|
  | Per-weight route index alone (12 bits × 110 tensors, 13 bits × 72) | **0.801×** |
  | \+ routing table packed binary (1 B/term + 2 B/rail, **1.76 MB** for the whole model) | **0.803×** |
  | \+ routing table as the `indent=2` JSON actually on disk today (89.8 MB, 51× inflated) | 0.866× |

  The first two are the representation's cost; the third is the current *development* artifact
  format. Not "dramatic" compression — a real, measured, lossless ~20%. See `docs/MEMORY.md`
  for the earlier (now superseded) accounting.
* This encoding **is now re-verified at full scale on the real model**, which the previous
  revision of this README listed as the open next step. Every one of the **697,761,792**
  compiled weights was decoded from the on-disk artifact and matched the **exact BF16 bit
  pattern** in `model_data/model.safetensors` — **0 mismatches across 182/182 tensors**
  (`railnet verify-source`, `CLM-19`). **Scope, stated precisely:** the compact artifact was
  produced by *migrating* the existing one (`railnet migrate`), not by a fresh from-scratch
  recompile. Compaction only relabels an already-solved routing table, so the rail-basis
  search is deliberately not re-run — it costs ~31 min per tensor, i.e. days for 182. This
  therefore proves the **encoding** is lossless on real data at full scale; it does not
  re-derive the rail bases, so it is not a substitute for a full recompile if the
  basis-learning code itself changes.
* **The flagship forward-pass result was re-run against the migrated compact artifact**
  (2026-09-21, `--backend numpy`): **0 / 262,144 logit bits differ, 26 / 26 layers exact,
  8 / 8 greedy tokens identical** to the dense reference (`results/gemma_repro.json`). This is
  the second, independent confirmation the previous revision said was still missing.
* **A from-scratch recompile agrees with the migration.** One real tensor
  (`layers.0.self_attn.k_proj`, 294,912 weights) was recompiled with today's code and compared
  (`research/compare_fresh_vs_migrated.py` → `results/fresh_vs_migrated_comparison.json`):
  the rail basis differs (80 of 96 rails) and so do the routes, but the per-weight route ids
  are **identical** and every weight reconstructs to the **bit-identical float64 value**. The
  compiler is deterministic run-to-run, and git records no change to basis learning since the
  August compile, so the basis difference is not randomness and not a recorded code change —
  its cause (plausibly platform numerics; the artifact was compiled on another machine) is
  **not established**. What is established is that it is purely representational.
* No ASIC/FPGA throughput speedup claimed until built and measured.
* **The CPU runtime is not faster than dense inference.** Per decode token, the exact C++ rail
  kernel (v3, rail-major) is **2.3× slower** than an fp64 BLAS matmul with the weight already
  in RAM on the real Gemma3 1B shapes, measured on a 4-vCPU cloud Xeon
  (`benchmarks/benchmark_linear_vs_blas.py` → `results/linear_vs_blas_benchmark_xeon4.json`:
  201 vs 89 ms for 26 layers of linears; 16-token prefill 3.2×). In the same run v3 is 4.6×
  faster than the previous exact kernel (v2) and 19× faster than v1, all three giving the same
  bits (CLM-43); v2 on the author's 12-thread desktop measured 7.6× slower than BLAS
  (`results/linear_vs_blas_benchmark.json`). v3 needs a per-tensor plan built at first use,
  ~4 bytes per weight in RAM at 256 rails (2.76 GB for all linears; a `lean` model skips it
  and runs v2); a tensor's route ids are let go once its plan is built, so the whole process
  peaks at 3.9 GB (5.1 before; CLM-68, `results/host_memory.json`).
  On the whole model (a fresh compile of all 182 tensors, same VM) every linear runs v3 and the
  float64 logits equal v2's bit for bit (`research/v3_full_model_identity.py`); an exact decode
  token takes **~0.36 s** (2.82 tok/s: linears ~0.27 s, LM head ~0.03 s; it was 1.54 s at the
  start of 2026-09-26 — CLM-43, CLM-47, `benchmarks/benchmark_inference_speed.py`). The LM head
  sums every logit in a defined order (LM head order version 1, `railnet/embedding.py`), so the
  logits no longer depend on the BLAS build or thread count; logits recorded before that date
  used dgemv and differ in low-order bits (<1e-15 relative). Since 2026-10-06 the rest of the
  host's float64 work -- exp, tanh, the rotary tables, attention's products -- is
  `railnet/hostmath.py`'s, in a defined order too (CLM-69): numpy's own and OpenBLAS's
  depended on the CPU's instruction set and the C library, so the hidden states are now the
  same bits on every machine (checked with other CPUs emulated: one hash on three profiles,
  `results/host_cross_machine.json`).
  With another process keeping one core busy the same token takes ~0.53 s (it took ~1.4 s
  before the library bounded OpenMP's spin-wait, CLM-50).
  The first token comes after ~3.9 s once the exact kernel's plans are in the user's plan
  cache (CLM-71; the first run builds them in the background, 13.8 s, and keeps them).
  The CPU path is the exactness reference and a software model of the rail datapath. An
  earlier "2.4× faster than dense" figure compared against the `dense` *verification*
  backend, which re-decodes every weight on every call, and is withdrawn.
* 32B / 64B / 128B multi-chip capacities are **architectural goals**, not proven.
* **FP16 compiles losslessly but is EXPERIMENTAL** (2026-09-26): the rail learner, route
  search and repair run in the weights' own format through a rail codec
  (`railnet/rails/codec.py`), so an F16 checkpoint compiles with fp16 rails and every weight's
  route reconstructs its fp16 value exactly (`tests/unit/test_fp16_compile.py`: `compile_model`
  on an F16 checkpoint, verified bit for bit against the source; the kernels on a compiled fp16
  tensor), and an FP16 *model* runs end to end: norms, embedding, tied LM head and the dense
  reference are decoded in each tensor's own format, and the rail forward pass equals the dense
  one bit for bit, layer by layer, from a compiled directory or a `.rnmodel`
  (`tests/unit/test_fp16_model.py`, a synthetic Gemma3-architecture model with full fp16
  mantissas). No real FP16 checkpoint has been compiled — only Gemma3 1B weights rebuilt with
  full fp16 mantissas (`research/fp16_compile_study.py`: 13,799 distinct values lossless at 96
  rails). The exact card RTL, built with `fp16_rails=True`, runs such a model too, BF16 and
  FP16 layers on the same tiles (CLM-46, **simulation only**; that build is not placed and
  routed). FP32 compile is `PLANNED`
  (`compile_tensor` raises `NotImplementedError`). **BF16 PROVEN** end-to-end on Gemma3 1B, **INT8 exactness-checked**
  (`compile_tensor(..., dtype="int8", exact=True)` now verifies every route reconstructs its
  target value and raises otherwise — it did not before 2026-09-14) but via a separate
  integer-palette path, not the BF16 escalation ladder. A mixed-precision policy (MLP roles
  int8, attention bf16) exists and is tested (`tests/exactness/test_mixed_precision_runtime.py`)
  and is now reachable from the CLI too (`railnet compile ... --mixed-precision` — it was
  implemented and tested but had no CLI flag until 2026-09-15).
* The full Gemma3 1B forward pass **has now been re-run with `--backend auto`** (2026-09-24,
  C++ fp64 kernel, `results/gemma_repro_auto.json`): 0 / 262,144 logit bits differ from the
  dense reference, 26 / 26 layers exact, greedy tokens identical — CLM-23. Scope: one host,
  one 2-token prompt; exactness across other CPUs/compilers is by construction (fixed
  order, no FMA), not re-measured.
* **No card has run anything.** The INT8 and BF16-weight (exact) cards are RTL simulated
  through the real driver and placed & routed by nextpnr (static timing, no board). The
  whole-model results through each card's arithmetic (CLM-29, CLM-36) come from bit-exact
  CPU emulators checked against the RTL's golden models, not from the RTL running the whole
  model; every tokens-per-second figure is modelled (CLM-27, CLM-37). The exact-weight card
  needs per-tile codebooks of up to 4,780 routes, so only ~8 of its tiles fit an ECP5-85F.
* sky130 P&R sign-off is **NOT clean** for the 1-tile SRAM-macro design: DRC is down to 14
  violations of one unrelated metal-spacing rule, but **LVS still reports "netlists do not
  match"** (a ~30-device gap, down from 593), and a 4-tile grid has never been attempted
  with the SRAM macro route table — see "sky130 ASIC Place & Route" above.

## Installation

```bash
git clone https://github.com/Ammar2033/RailNet && cd RailNet
pip install -e ".[dev]"          # + [gemma] for the tokenizer-backed demo
```

Reproducing the Gemma path needs `model_data/model.safetensors` + `config.json`
+ `tokenizer.json` (not bundled). The test suite proves the full pipeline on a
synthetic model and needs none of that.

## Quick Demo

```bash
railnet inspect  model_data/model.safetensors --model gemma3
railnet compile  model_data/model.safetensors --out compiled --jobs 4   # 256 rails, 3 terms
railnet verify   compiled/manifest.json

# decode every compiled weight and check it against the source checkpoint's BF16 bits
railnet verify-source compiled --source model_data/model.safetensors

# artifact compiled before compact route indexing? re-encode it in place (minutes, not a recompile)
railnet migrate compiled --source model_data/model.safetensors
railnet generate compiled --prompt "Hello" --max-tokens 32     # needs [gemma] + tokenizer.json
# sampled instead of greedy: the same tokens on every machine for a seed (CLM-70)
railnet generate compiled --prompt "Hello" --temperature 0.8 --top-k 40 --top-p 0.95 --seed 1234
# an OpenAI-style API, several users at once, each request with the tokens it gets alone
# (docs/SERVING.md): continuous batching (Gemma3 1B: 6.6-11.6 tok/s for eight users on four
# vCPUs), a step budget so a long prompt does not stall the others, a prefix cache (a chat's
# next turn runs only what is new), logprobs / echo from the exact logits
railnet serve compiled --port 8000 --max-batch 8 --max-step-tokens 32 --prefix-cache-mb 1024
# the user's cache (~/.cache/railnet, RAILNET_CACHE_DIR): parsed artifacts and the exact
# kernel's plans (2.76 GB for Gemma3 1B; the first token in ~3.9 s instead of ~14, CLM-71)
railnet cache            # what it holds;  railnet cache --clear [plans]  empties it

# the default -- --backend auto --precision fp64 -- is exact: every kernel follows one
# accumulation order and returns bit-identical float64 (CLM-23)
railnet generate compiled --prompt "Hello" --backend numpy                  # the reference kernel (slow)
railnet generate compiled --prompt "Hello" --precision fp32                 # SIMD, NOT exact (~3e-5); slower than exact on current Xeons
```

`compile` is exhaustive and slow on a 1B model — use `--only` / `--limit` to
compile a subset while iterating. Measured on this host, the same `(256, 1152)` bf16 tensor
(`layers.0.self_attn.k_proj`, rails=96, terms=4, exact) took **31m16s** with the old
basis-learning loop (2026-09-15) and **524 s** with the current default (2026-09-22), at an
**identical** route cost: the old loop's "exact stop" tested greedy coverage and never fired,
so it always ran all 300 iterations (`docs/research/COMPILER_EXACT_STOP_2026-09-22.md`).
Larger MLP tensors take longer, and a tensor that is not exact at its rail count still runs
the full search before escalating. Since then the compiler's search runs natively and its
repair trials re-route only what they can change (CLM-45, CLM-48): the whole 1B model compiles
in **708 s on 4 jobs** at the default 256 rails / 3 terms (2026-09-29), 1,141 s at the old
96 / 4. `--exact-stop first` is faster still, at the cost of 1.6–20 % longer routes.

Python:

```python
from railnet.compiler.model import compile_model
from railnet.runtime import RailNetModel

compile_model("model_data/model.safetensors", out_dir="compiled")  # rails=256, max_terms=3

model = RailNetModel.load("compiled")
logits = model.forward([2, 133, 40])  # final-token logits, no dense weights
out = model.generate("Merhaba", max_new_tokens=64)
```

Single tensor:

```python
from railnet.compiler import RailNetCompiler

compiler = RailNetCompiler(model="gemma3")
tensor = compiler.compile_tensor(raw_bits, dtype="bf16", rails=256, max_terms=3)
```

## Benchmarks & Claim Verification

Every load-bearing claim in this README (and beyond it — hardware PPA, FPGA/ASIC
P&R, CDC RTL correctness, PCIe simulation) is registered as one entry in
`scripts/verify_all_claims.py`'s `CLAIMS_DATABASE`, each with its own
reproduction command, evidence tier, and honest actual-vs-expected result —
including the ones that don't hold up (e.g. `CLM-05`'s original FPGA-grid Fmax
figure, which had no completed P&R behind it until the 2026-09-24 harness run, and
`CLM-17`'s LVS failure). Run all of them and regenerate the matrix
with one command:

```bash
python scripts/verify_all_claims.py
```

This executes every reproduction command fresh, prints what each run actually
observed next to what was claimed, and writes the full matrix to
`results/claim_verification_matrix.json`. Individual benchmark scripts
(`benchmarks/benchmark_hardware_bottlenecks.py`, `benchmark_fpga_prototype.py`,
`benchmark_cpu_kernels.py`) can also be run standalone; `hardware/research/ppa_model.py`
backs the ReRAM/PPA/TCO claims specifically.

## Architecture

See `ARCHITECTURE.md` and `SPEC.md`.

* `railnet/dtypes/` — generic dtype abstraction (`RailDType`)
* `railnet/rails/` — rail + basis + learner
* `railnet/topology/` — routes + scheduler
* `railnet/compiler/` — model-independent compiler + Gemma/Llama/Qwen adapters
* `railnet/runtime/` — CPU simulator, KV cache, generation
* `railnet/artifacts/` — `.rnmodel` container (magic `RNET`, SHA-256, no dense weights)
* `railnet/hardware/` — PCIe card research model
* `research/experiments/` — preserved 01–16 scripts

## Limitations

* Current CPU runtime is correctness-first (NumPy), not optimized.
* Route-map storage: partially addressed (0.801× dense via compact bit-packed indexing,
  `railnet/artifacts/route_packing.py`) but not the end of the story — entropy coding could
  reach a theoretical ~0.65× (not implemented, poor fit for parallel hardware decode; see
  `docs/research/ENGINEERING_RESEARCH_2026-09-15.md` §1 and §6).
* The compiler's working directory (`compiled/`, what `--resume` continues) still stores each
  tensor's rails + routing table as `indent=2` JSON — **51× larger than the same table packed
  binary** (89.8 MB vs 1.76 MB across the model), which is why the directory measures 0.866×
  dense. The distribution artifact, the single-file `.rnmodel` (`railnet pack`,
  `railnet/artifacts/rnmodel.py`), stores them binary: 0.804× dense for the compiled linears,
  every section SHA-256-checked (`docs/ARTIFACT.md`).
* Embedding compression not claimed.
* Hardware is research / not yet built.
* Multi-chip scaling not yet implemented.

## Roadmap

`ROADMAP.md` — 16 phases from research proof (✅) → optimized runtime → PCIe → FPGA → ASIC → multi-chip.

## Contributing

See `CONTRIBUTING.md`. Every PR needs tests + docs + honest benchmarks.

## Citation

See `CITATION.cff`.

## License

Apache-2.0
