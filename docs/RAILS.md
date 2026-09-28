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
  skips the flush walk, so a steady pass costs **in_features + rails + 20** cycles instead
  of in_features + 2 x rails + 24 (`tests/hardware/test_pass_cycles_rails.py`). With
  overlapped passes (`overlap=True`) the next output group streams into a second bank of
  accumulators while Stage B walks the first, and the rails cost about nothing per pass
  as long as a layer has more inputs than rails -- every Gemma3 1B linear has 1,024 or more.
* **Lanes.** A tile has one Stage A lane per route term. The old default needed four lanes
  (routes of up to 4 terms); at 256 rails / 3 terms every tile needs three.
* **Codebook words** are `lanes x term_width(rails)` bits: 4 x 9 = 36 at 96 rails / 4
  lanes, 3 x 10 = 30 at 256 rails / 3 lanes -- the same block RAM for an 8,192-entry
  codebook, and 17% narrower.

Card measurements at the new default: in progress (this page is updated as they land).

## Scalability limits

* CPU v3 kernel: up to 8,191 rails (a plan block's store slots are 16-bit; larger tensors
  run the v2 kernel, same bits). In-features up to 32,767.
* Card: `REG_PLAYER_GO` carries up to 1,023 rails and 16,383 codebook entries per layer;
  the rail palette and accumulators are `rails` deep in block RAM.
* Compiler: if a tensor is not lossless at the requested rails and terms, it escalates
  through `RAIL_LADDER` (up to 512 rails) before failing.
