# How many rails? The default and the evidence for it

**Default: 256 rails per tensor, at most 3 route terms per weight**
(`railnet/compiler/compiler.py`: `DEFAULT_RAILS`, `DEFAULT_MAX_TERMS`; `railnet compile`
`--rails` / `--terms`). Until 2026-09-28 it was 96 rails and 4 terms.

Every weight of a tensor is a signed sum of a few of the tensor's rails; the compiler
learns the rails and each weight value's route (which rails, which signs) so that the sum
is the weight's exact BF16 / FP16 value. The rail count is the one free design parameter
the representation has, and it touches every part of the system. This page records what
each part costs at 96, 128, 256, 512 and 1024 rails, measured on Gemma3 1B, and why 256
with 3 terms is the default.

## What the rail count changes

| Part | More rails | Why |
|---|---|---|
| Terms per weight | fewer | more rails to choose from, so shorter routes reach each value |
| CPU exact kernel, Stage A (per weight) | less work | one add per route term |
| CPU exact kernel, Stage B (per output row) | more work | one multiply-add per rail |
| Card, Stage A lanes | fewer | a tile has one lane per route term it can take |
| Card, per pass | +1 cycle per rail (read-and-clear), ~0 (overlapped passes) | Stage B walks the rails once |
| Card, codebook word | wider rail field | `term_width(rails)`: 9 bits up to 128 rails, 10 up to 256, 11 up to 512 |
| Route ids, route map | unchanged | a route id names a distinct weight value, whatever its rails |
| Artifact JSON | smaller | shorter routes |
| Exactness | none | every configuration here is lossless: each weight reconstructs its exact bits |

## Measured: compile and CPU (Gemma3 1B, layer 0, all 7 linears)

`research/rails_tradeoff.py --parts cpu --rails 96,128,256,512,1024 --terms 4,3`
(`results/rails_tradeoff.json`). Every (rails, terms) variant of every tensor is compiled
with `compile_model(only=...)`, loaded as the runtime loads it, and its exact v3 kernel
result checked bit for bit against the numpy reference; then all variants of a tensor
are timed **interleaved** -- one call of each per round, the order rotating, 61 rounds for
a single token and 20 for 16 tokens -- so a slow stretch of the shared VM falls on every
variant alike. (Timing variants one after another gave differences of up to 30% between
two runs of the same configuration; interleaving is what made the numbers comparable.)
4-vCPU cloud Xeon, nothing else running.

Totals over the seven layer-0 linears (7.3 M weights; the MLP's three tensors are 90% of
the time):

| rails / max terms | lossless as asked | terms per weight | compile (1 job) | decode, 1 token | prefill, 16 tokens | v3 plan | artifact JSON |
|---|---|---|---|---|---|---|---|
| 96 / 4 (old default) | yes | 2.442 | 126 s | 9.77 ms | 40.6 ms | 5.17 B/weight | 3.06 MB |
| 96 / 3 | no: the MLP tensors escalate to 128 | 2.352 | 288 s | 9.23 ms | 39.4 ms | 4.98 | 2.97 |
| 128 / 4 | yes | 2.183 | 118 s | 8.80 ms | 37.0 ms | 4.65 | 2.87 |
| **256 / 3 (default)** | **yes** | **1.880** | **105 s** | **8.41 ms** | **39.3 ms** | **4.16** | **2.53** |
| 256 / 4 | yes | 1.866 | 121 s | 8.27 ms | 38.4 ms | 4.13 | 2.54 |
| 512 / 3 | yes | 1.756 | 120 s | 8.30 ms | 44.0 ms | 4.05 | 2.39 |
| 1024 / 3 | yes | 1.534 | 175 s | 8.82 ms | 56.8 ms | 3.78 | 2.20 |

What the numbers say:

* **Terms per weight fall 23%** from 96/4 to 256/3, and at 256 rails a third term is almost
  never needed: 183 of k_proj's 294,912 weights, 157,495 of down_proj's 7.96 M. Allowing a
  fourth term buys 0.7% (1.866 vs 1.880). At 96 rails, 3 terms are not enough for the MLP
  tensors -- the compiler escalates them to 128 rails, after 83 s per tensor instead of 20.
* **Decode (one token) is 14% faster** at 256/3 than at 96/4; 512 is no faster, 1024 is
  slower -- each output row's Stage B is a multiply-add per rail, and at 1024 rails that is
  most of a row's work (1,152 inputs x 1.5 terms against 1,024 rails).
* **Prefill (16 tokens) is flat from 96 to 256** and 12% / 40% slower at 512 / 1024: the
  batched kernel keeps rails x rows x tokens accumulators per block, which leave L1/L2 as
  the rail count grows.
* **Compile is fastest at 256/3** (105 s for the layer, one job).
* **Runtime memory**: the v3 plan -- built at load, never stored -- is 20% smaller at 256
  (4.16 vs 5.17 bytes per weight), ~0.7 GB less for the whole model. The route map (the
  bit-packed route ids, 12-13 bits per weight) is byte-for-byte the same size at every
  rail count; the JSON artifact shrinks 17%.

A kernel change was tried and rejected on this data: listing each block's never-written
accumulator slots in the plan and zeroing only those, instead of a memset of the block,
measured **slower** in an interleaved A/B in one process (gate_proj at 256 rails 2.33 ->
2.46 ms; 16 tokens at 1,024 rails 17.7 -> 25.9 ms): the lanes' scattered stores then miss
on cache lines the sequential memset had just brought in. The memset stays.

## The card

See [HARDWARE.md](HARDWARE.md) for the exact (BF16-weight) tile. Rails enter it in three
places:

* **Cycles per pass.** A pass streams its inputs (one per cycle), then Stage B walks the
  rails. With read-and-clear (Stage B zeroes each accumulator as it reads it; the driver
  sets it on a linear's last chunk and the on-card sequencer on every pass) the next pass
  skips the flush walk, so a steady pass costs **in_features + rails + 23** cycles instead
  of in_features + 2 x rails + 27 (21 and 25 before Stage B's start was registered in every
  tile, 20 and 24 before the float conversion took a fourth stage) (`tests/hardware/test_pass_cycles_rails.py`). With
  overlapped passes (`overlap=True`) the next output group streams into a second bank of
  accumulators while Stage B walks the first, and the rails cost about nothing per pass
  as long as a layer has more inputs than rails -- every Gemma3 1B linear has 1,024 or more.
* **Lanes.** A tile has one Stage A lane per route term. The old default needed four lanes
  (routes of up to 4 terms); at 256 rails / 3 terms every tile needs three.
* **Codebook words** are `lanes x term_width(rails)` bits: 4 x 9 = 36 at 96 rails / 4
  lanes, 3 x 10 = 30 at 256 rails / 3 lanes -- the same block RAM for an 8,192-entry
  codebook, and 17% narrower.

### Measured on the card

**Real Gemma3 1B rows on the card as deployed** (`research/rtl_cosim_bf16w_slice.py --resident
--rows 16 --cols 1152`, `results/rtl_cosim_bf16w_slice_resident*.json`): 16 whole rows of
layer-0 gate_proj -- full 1,152-input dot products -- from the 256-rail compile, on
`ResidentWeightTop` with 3 lanes: the weights in card memory, the 256 rails and the slice's
2,070 routes loaded by the on-card engine, the 4 output groups run by the layer sequencer.
Every output equals the golden model bit for bit, all 16 land on the exact CPU path's BF16
bits, and they are 2.4e-8 (relative L2) from the float64 product of the checkpoint's
weights. 8,327 simulated cycles per dispatch, 7,773 with overlapped passes.

**Cycles per layer** (`research/card_layer_cycles.py`, `results/card_layer_cycles.json`):
layers of 2, 4 and 6 output groups x 512 inputs on the resident card, every result golden,
fitted exactly (zero residual) to groups x (in_features + per group) + per layer:

| rails | overlap | per group beyond the inputs | per layer |
|---|---|---|---|
| 96 | no | 119 | 164 |
| 96 | yes | 8 | 275 |
| 256 | no | 279 | 324 |
| 256 | yes | 8 | 595 |

**The whole 4-tile card placed and routed** (`hardware/fpga/pnr_harness.py --card --datapath
bf16w --fp16-rails --codebook-depth 8192 --codebook-banks 1 --route-w 13`, ECP5-85F, one
seed, 62.5 MHz core / 100 MHz host constraints):

| configuration | core clock (post-route) | LUT4 | block RAM | DSP |
|---|---|---|---|---|
| 96 rails, 4 lanes | 72.87 MHz | 16,982 | 104 | 13 |
| **256 rails, 3 lanes** | **71.29 MHz** | **16,073** | **92** | 13 |
| 256 rails, 3 lanes, overlapped passes | 74.11 MHz | 18,295 | 116 | 13 |

The first 256-rail build missed the 62.5 MHz core clock (59.94 MHz): its critical path was
one exact-Stage-B cycle holding the rail significand's multiplexer, the DSP multiply of the
lane sum, the partial-product adders and a 60-bit negation. The rail is now decoded in the
cycle that reads it, with its sign on the 9/12-bit significand, so the next cycle is the
multiply alone (the same integers); every configuration above is on that RTL. (The 96/4 card
of 2026-09-26, before it: 65.99 MHz, 17,635 LUT4.)

**Tokens per second** (`research/card_throughput_model_bf16w.py`, MODELLED from the numbers
above; weights resident, streaming overlapped as the RTL does it; per-tile resources = the
4-tile card's / 4):

| setup | 96 rails, 4 lanes | 256 rails, 3 lanes | 256 / 3, overlap | 256 / 3, codebook per pair | 256 / 3, pair + overlap | 256 / 3, pair + coded stream | **..., + shared rails** |
|---|---|---|---|---|---|---|---|
| ECP5-85F, tiles that fit (block-RAM-bound) | 8 tiles, 0.77 tok/s | 9, 0.77 | 7, 0.73 | 12, 0.97 (memory-bound) | 8, 0.84 | 12, 1.05 | **12 placed & routed, 0.90** |
| 64 tiles, larger FPGA | 5.8 | 5.2 | 6.3 | 5.3 | 6.3 | 5.3 | **6.4** |
| 256 tiles, larger FPGA | 15.7 (memory-bound) | 15.7 | 15.7 | 15.7 | 15.7 | 17.6 | **17.8** |

**One codebook per pair of tiles** (`codebook_share=2`, 2026-09-29, CLM-54): every tile of a
resident layer holds the same route set, so two tiles read one codebook through the two
ports of a true dual-port block RAM (`RouteDecoderPair`). Synthesis keeps the pair on one
set of block RAMs only if the second port need not return the old value when the first
writes the same address (DP16KD does not order its ports); that port is declared
transparent to the write, which yosys emulates with a small bypass -- the grid never
writes while a pass reads. A pair's codebook: 15 block RAMs, as for one tile (30 without
the transparency). Whole card, 256 rails / 3 lanes: **92 -> 62 block RAMs**, 16,073 ->
15,065 LUT4, 73.27 MHz; with overlap 116 -> 86, 74.47 MHz. On the ECP5-85F 12 tiles fit
instead of 9, and the card becomes bound by its 1.1 GB/s card memory, not by compute
(941 ms of compute per token against 1,031 ms of weight streaming). The driver builds a
host pass's codebook per pair (the union of both rows' routes in the chunk); a driver that
ignores the sharing gets wrong results (`tests/hardware/test_shared_codebook.py`).

**A coded weight stream** (`route_code_short=10`, 2026-09-29, CLM-55; docs/HARDWARE.md): the
card now reads each route id as 11 bits (a flag and a 10-bit address among the layer's 1,024
most frequent routes, which the driver puts at the codebook's lowest addresses) or 14 (a
flag and the full address): **11.39 bits per weight over the whole 256-rail model instead of
13** (the order-0 entropy is 10.44). A decoder between the prefetch FIFO and the core
restores one beat per cycle: real Gemma3 rows exact, 4,608 -> 4,327 card-memory words in the
same 8,327 dispatch cycles; whole card 73.48 MHz, 16,668 LUT4 (+1,603), 62 block RAMs
(the current build, with capability registers: 71.68-75.19 MHz over five placement seeds,
median 73.22). Modelled at the median: the 12-tile ECP5-85F card is compute-bound again,
0.97 -> 1.05 tok/s; 256 tiles 15.7 -> 17.6. **One rail memory for every tile** (CLM-58) saves
a block RAM per tile (62 -> 59 on the 4-tile card; 69.70-78.57 MHz over three seeds, median
73.46; 81.39-90.51, median 88.37, with the exact Stage B's float conversion in four stages,
CLM-60). Its resources say 14 tiles fit the ECP5-85F; the whole 12-tile card, placed and
routed, reaches **62.89 MHz**, timing-clean (placed for 50 MHz; 56.96 placed for 62.5;
CLM-56: the decoder serving 12 tiles is still its critical path), so that row uses the
12-tile card at its own clock: modelled 0.90 tok/s, compute-bound
(every other ECP5 row is the 4-tile card's estimate, not placed at that size). 256 real gate_proj rows on that
card: 256 / 256 on the CPU exact path's bits (CLM-59).

So the default wins on the card too once its codebooks are shared: at 256 rails a lane
fewer and half the codebooks let 12 tiles fit where 8 did at 96 rails / 4 lanes. Overlap
wins on FPGAs with block RAM to spare.

## End to end at the default

The whole Gemma3 1B at 256 rails / 3 terms (`railnet compile`, 4 jobs):

* **182 / 182 linears lossless at 256 rails, none escalated**, in 708 s (the 96-rail compile:
  1,141 s, with 2 linears escalated to 128).
* **Terms per weight 2.425 -> 1.881** (-22.4%) over all 697,761,792 weights; 98.9% of weights
  use one or two terms (7.7 M use three; at 96 rails 328.7 M used three and 0.43 M four).
* Artifact JSON 81.5 -> 67.0 MB; route maps unchanged (1.118 GB, 12-13 bits per weight).
* **Every weight reconstructs the checkpoint's BF16 bits**, from the directory and from the
  packed 1.156 GB `.rnmodel`: 0 mismatches of 697,761,792 (`railnet verify-source`,
  `results/verify_source_r256.json`).
* **Rail forward vs the dense reference: 0 / 262,144 logit BF16 bits differ, 26 / 26 layers
  exact, greedy generation identical** (`research/reproduce_gemma.py --backend auto`,
  `results/gemma_repro_r256.json`); v3 and v2 kernels bit-identical on the whole model's
  float64 logits (`results/v3_full_model_identity_r256.json`).
* **Decode 9.9% faster**: 504.0 -> 454.1 ms per token (median of 40 steps each, both models
  in one process, steps alternated; `research/rails_decode_ab.py --interleaved`,
  `results/rails_decode_ab_interleaved.json`); the first prompt including building every v3
  plan 20.4 -> 14.2 s; the same 41 tokens. Separate processes on this VM drifted by up to
  25% between runs (`results/rails_decode_ab.json`: 475.1 vs 466.5 ms medians), which is why
  the in-process comparison is the one quoted.

## Scalability limits

* CPU v3 kernel: up to 8,191 rails (a plan block's store slots are 16-bit; larger tensors
  run the v2 kernel, same bits). In-features up to 32,767.
* Card: `REG_PLAYER_GO` carries up to 1,023 rails and 16,383 codebook entries per layer;
  the rail palette and accumulators are `rails` deep in block RAM.
* Compiler: if a tensor is not lossless at the requested rails and terms, it escalates
  through `RAIL_LADDER` (up to 512 rails) before failing.
