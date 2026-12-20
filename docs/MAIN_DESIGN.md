# The main card: a few thousand exact tiles

The cards built so far have 4 to 14 exact tiles on an FPGA and are modelled at about **one
Gemma3 1B token per second** (`results/card_throughput_model_bf16w.json`). This page asks
what a card of **thousands** of tiles does per token, what bounds it at each size, which
changes remove each bound and in what order, and what the tile itself should look like.

`research/main_design.py` -> `results/main_design.json`. **MODELLED**: the inputs are
measured (RTL cycles per pass, the model's shapes, routes and route terms, the host's
per-token work, the sky130 tile's area, power and clock); the clocks above sky130's, memory
bandwidths, the cost of a dispatch, the rate of an on-card layer unit and SRAM density at
other nodes are assumptions, listed in the result's `assumed`. Nothing here has been built
at this size.

## 1. What a token is made of (Gemma3 1B, measured)

| Part | Size | Source |
|---|---|---|
| 182 linears | 697.8 M weights; rows of 1,152, 1,024 or 6,912 inputs | `compiled/manifest.json` |
| LM head (tied embedding) | 302.0 M weights (262,144 x 1,152), **6,094 distinct values**: one codebook | `model_data/model.safetensors` |
| Route terms per weight | 1: 13.0 %, 2: 85.9 %, **3: 1.10 %** (mean 1.881) | every route id of the model |
| Weight stream | 11.39 bits a weight coded (entropy floor 10.44) | `results/route_id_entropy.json` |
| Card pass | `in + 8` cycles a group of output rows, Stage B `256 B + 12 + 5 B` (B tokens a pass), hidden under the next group | `results/card_batched_cycles.json` (RTL) |
| Host per token, context 256 | **26.3 ms**: 10.49 ms embedding, norms, rotary, attention, GELU + 15.81 ms LM head (exact int8 argmax) | `results/host_step_cost.json` |
| sky130 tile (3 lanes, SRAM accumulators) | 2.4 mm^2 die, 1.304 mm^2 of cells, **of which 1.144 mm^2 (88 %) the six accumulator macros**; 50 MHz at all nine corners; 20.5 mW | `results/sky130_exact_tile_sram.json` |

## 2. One sequence: what bounds a token, step by step

Single-stream tokens a second (B = 1) at 1 GHz (assumed), weights resident on the card or
streamed from one HBM3 stack (819 GB/s peak, 80 % usable). Each step keeps the ones before.

| Step | Card cycles a token at 4,096 tiles | 1,024 tiles | 4,096 tiles | 8,192 tiles | Streamed (any size) | Bound |
|---|---:|---:|---:|---:|---:|---|
| 1 as built | 1,567,218 (codebook loads 733,969) | 34.9 | 35.2 | 35.3 | 35.3 | host work |
| 2 + codebooks written 8 entries a cycle (**built**: `prog_entries`) | 925,074 (codebook loads 91,825) | 35.8 | 36.0 | 36.1 | 35.3 | host work |
| 3 + codebooks loaded under the previous linear (**built**: `prog_overlap`, CLM-91) | 833,249 | 35.9 | 36.1 | 36.2 | 35.3 | host work |
| 4 + linears sharing an input in one dispatch | 743,272 | 36.3 | 36.6 | 36.6 | 35.6 | host work |
| 5 + rows over 1,152 inputs split across tiles (K-split) | 608,572 | 36.5 | 36.7 | 36.8 | 35.6 | host work |
| 6 + LM head on the card | 871,285 | 84.0 | 85.6 | 85.9 | 77.1 | host work |
| 7 + the layer's own math on the card | 938,625 | 856 | 1,062 | 1,097 | 460 | card: results out, a word a cycle |
| 8 + results out of the tile array 8 words a cycle (**built**: `result_words`, CLM-93; 8 B for B tokens a pass) | 432,481 | 856 | **2,296** | **3,249** | 460 | card / weight memory |
| 9 + short passes (288 inputs, Stage B 4 rails a cycle, 4-word merge) | 385,165 | 889 | 2,576 | 3,759 | 460 | card / weight memory |

The tile array's results leave it a word a cycle as built (the gather, and the top-k unit's one
insertion a cycle): a pass of thousands of rows then takes thousands of cycles to empty --
longer than its 1,152 inputs. On 12 tiles that is 12 cycles a pass, nothing; from ~2,000 tiles
it is the card's bound (step 7), and a gather (and top-k) of 8 words a cycle (step 8) hides it
again. The model counted none of it before this term (section 2's and the paper's 2,296 then
needed it implicitly). Step 8 is now RTL (`result_words`): the gather sends 8 tiles' results a
beat, the top-k unit takes them in 8 lanes merged at the end, the dispatcher and the sequencer
take 8 a beat and write them into vmem the same cycle, and the host's path stays a word a beat
-- simulated with the host's bits on the two-layer model's card (CLM-93).

What the table says:

1. **The host is the wall, not the tiles.** As long as the host does 26.3 ms of work a token,
   no number of tiles gets one sequence past **38 tokens a second**. At 4,096 tiles the card's
   own part of a token is 1.57 ms as built and 0.61 ms after steps 2-5 -- the host's 26.3 ms
   is 17-43x that. The LM head (15.8 ms) and the layer math (10.5 ms) both have to leave the
   host for thousands of tiles to matter, and the results the tile array a pass (step 8);
   then one sequence runs at **~2,300 tokens a second at 4,096 tiles** (resident weights),
   **~3,250 at 8,192**.
2. **At a thousand tiles and up the codebook engine is the card's largest cost** as built: it
   loads each linear's rails and codebook (~3,800 entries) one entry a cycle *between*
   linears, 733,969 cycles a token -- 58 % of the card's time at 4,096 tiles. Writing 8
   entries a cycle (step 2, now in the RTL) takes that to 91,825 (2.0x on the card's part);
   a second codebook bank filled while the current linear runs hides the rest (step 3, now
   in the RTL too: `ResidentWeightTop(prog_overlap=True)` -- the engine writes the bank the
   tiles do not read, its card-memory reads beside the weight fetch, and the next linear's
   bank swap waits only for the load; simulated on a 4-tile card, a layer that took
   1,182-1,200 cycles with its codebook loaded between layers takes 864 whatever the load,
   the bits unchanged).
3. **Streaming the weights caps one sequence at ~460 tokens a second** from one HBM3 stack:
   a token reads all 1.0 G weights (1.42 GB at 11.39 bits). Faster single-stream needs the
   weights **resident** on the card -- 11.4 Gbit of SRAM -- or many sequences sharing each
   weight pass (section 3).
4. **Short passes** (step 8) buy little at B = 1 once the rest is done: the down projection's
   6,912-input rows are what K-split fixes (step 5); below ~1,152 inputs the merge chain and
   Stage B start to set the pace.

## 3. Many sequences: tokens a pass and the memory

With B sequences sharing each weight pass the weight stream is amortized, and the tile's
**Stage B** (256 rails x B tokens a group) and its **activation port** become the limits.
Aggregate tokens a second at 4,096 tiles, step 7, with the fastest tile of section 4 (Stage B
8 rails a cycle, the activation port B words wide; `memories_4096_tiles`):

| Memory (80 % of its peak) | B = 1 | B = 4 | B = 16 | B = 64 |
|---|---:|---:|---:|---:|
| DDR4-3200 x64 (25.6 GB/s) | 14 | 58 | 230 | 921 |
| LPDDR5X-8533 x128 (136.5 GB/s) | 77 | 307 | 1,227 | 4,909 |
| GDDR6 256-bit (512 GB/s) | 288 | 1,150 | 4,600 | 9,988 (card) |
| HBM3, one stack (819 GB/s) | 460 | 1,839 | 7,357 | 9,988 (card) |
| HBM3, four stacks | 1,832 | 5,312 (card) | 8,662 (card) | 9,988 (card) |

Up to the "(card)" entries the weight memory is the bound and tokens a second grow with B.
The ceiling of ~10,000 tokens a second is the card's: at B = 64, 4.3 M of its 6.4 M cycles a
pass are the on-card layer unit (an assumed 256 multiply-adds a cycle; attention over a
256-token context for each of the B sequences) -- **the layer unit has to grow with B** just
as the tiles' Stage B does.

### 3b. Layer units side by side (built: `LayerSeqArray`)

`hardware/rtl/layer_seq_array.py`: P sequencers of B / P sequences each behind one batched
sequencer's ports -- each its own vector memory, units and KV slots, the same program; they
meet at every linear (one beat of all B sequences' words) and run apart in between, the
results routed back by token (raw top-k words by count). With `kv_port` their caches share
the card-memory port (`CardMemory`, the batch's slots; round robin, an owner FIFO a side).
Each sequence's bits are one sequencer's (SIMULATED; CLM-108). Section `layer_units_4096_tiles`
(4,096 tiles, Stage B 4 rails a cycle, the layer unit as built on eight attention lanes, one
HBM3 stack; MODELLED from the sequencer's measured cycles a sequence):

| 64 sequences a pass | 1 unit | 2 | 4 | 8 | 16 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| context 256, weights resident | 4,551 | 8,067 | 13,146 | **19,185** | 24,905 | 32,003 (KV memory) |
| the same, results as built (8 a beat, token by token) | 3,332 | 4,894 | 6,393 | 7,548 | 8,299 | 8,967 |
| context 256, weights streamed | 4,551 | 8,067 | 13,146 | 15,342 (weights) | 15,342 | 15,342 |
| context 4,096, weights resident | 2,348 | 4,404 | **7,713 (KV memory)** | 7,713 | 7,713 | 7,713 |

**The rows above assume the results return eight words a cycle for every token at once (`result_words` 8 B) -- not built**: as built the card's gather sends 8 a beat, one token's after another's, and a pass of 4,096 rows for 64 tokens then takes 32,768 cycles to empty -- the "results as built" row (`aggregate_tok_s_results_as_built`): eight units give 2.3x, not 4.2x. A gather sending every token's results at once, each unit taking its own, is the next step.

One sequencer runs a batch's layer math a sequence after another, so past a few sequences it,
not the tiles, bounds a pass (87 % of the cycles at B = 64): 1 to 8 units is 4.2x at 256 keys;
at 4,096 keys four units reach the KV cache's bandwidth. A unit is 7.15 M LUT4 in ECP5
synthesis (the eight-wide sequencer, of which 5.15 M its attention): at a logic budget, units
of fewer attention lanes go further at short contexts -- the norms, rotary and GELU, two thirds
of a unit's cycles at 256 keys, run no faster on more lanes. The cheapest configuration
reaching half the most any gives (`layer_units_cheapest`): 8 units of 4 lanes at 256 keys
(17,054 tok/s, 39 M LUT4 -- the 4-lane unit's LUT4 interpolated between the synthesized 8 and 16),
2 units of 8 lanes at 4,096 (4,404). A prefill batch's tokens share the first
sequence's KV slots: across units they need the caches in card memory (`kv_port`; the slots
shared, each prefill attention started on every unit once all keys are written) -- a
4,096-token prompt's first token in 1,415 ms on one unit (64 tokens a pass) and 374 ms on
eight (`prefill_over_layer_units_4096_tiles`, MODELLED, with the same unbuilt result path). Units do not take a K-split card.

## 4. The tile

The sky130 tile is **88 % accumulator SRAM** (six OpenRAM macros: three lanes x 256 rails x
48 bits, two macros a lane). Options against that, at 4,096 tiles (sky130 areas from the
measured parts; aggregate from one HBM3 stack):

| Tile | Accumulator macros | Cells (mm^2, sky130) | Cycles a weight | Throughput per tile area |
|---|---:|---:|---:|---:|
| 3 lanes (today) | 6 (12 with overlap banks) | 2.45 (overlapped) | 1 | 1.00 |
| **2 lanes, a 3-term weight's third term deferred (built)** | 4 (8) | **1.67** | **1.001** (measured bubbles, 16-entry FIFO) | **1.47** |
| 3 lanes, Stage B 2 rails a cycle, B = 16 | 96 | 36.9 | 1 | 1.06 |
| 2 lanes, Stage B 2 rails a cycle, B = 16 | 64 | 24.6 | 1.011 | **1.59** (best per area) |

* **Two lanes -- built (`RailNetBf16wTile(lanes=3, acc_lanes=2)`).** 98.9 % of weights have
  at most two route terms. The two-lane tile adds a weight's first two terms at once and puts
  a third in a FIFO (16 entries); a later weight that leaves a lane free -- the 13 % with one
  term -- adds it. Integer addition in any order is the same sum, so the result is the
  three-lane tile's bit for bit, as long as the FIFO never overflows and is empty when the
  pass ends: the driver makes sure of both with **bubbles** (activation 0, an empty codebook
  entry) that it places when it loads a layer (`railnet/runtime/defer_plan.py`). Measured
  over every row of Gemma3 1B (`research/two_lane_tile.py` -> `results/two_lane_tile.json`):
  with 16 entries two linears need bubbles inside their rows (at most 16), the rest only at
  the end (at most 8); all bubbles together are **0.137 % of the pass cycles on 12 tiles,
  0.094 % on 4,096**. Exact against the three-lane golden model in RTL simulation
  (`hardware/rtl/test_bf16w_tile.py`, also batched, with registered terms and accumulator
  writes, on the SRAM macro's model) and through the driver on a resident card, also on real
  Gemma3 1B weights (`tests/hardware/test_bf16w_card_cosim.py`); a pass that overflowed would
  set REG_STATUS bit 5. One lane fewer is a third less accumulator memory, the largest part of
  the tile: 1.47x the throughput per tile area.
* **Stage B rate grows with tokens a pass.** One rail a cycle is right for B = 1 (Stage B is
  busy 24 % of a 1,152-input pass); B = 4 fills it; past that Stage B needs 2-8 rails a
  cycle (copies of the multiplier and shifter; the float conversion is shared).
* **Codebook.** 8,192 entries x 30 bits, one per pair of tiles (dual-port), two banks for
  step 2: 246 kbit a pair -- at thousands of tiles more than the accumulators. Sizing it to
  the model (Gemma3 1B's largest linear has 4,780 distinct routes, the LM head 6,094) is
  worth ~25 %; one copy per four tiles at twice the clock would halve it again.

## 5. Resident weights: where they can live

| Storage | 11.39 Gbit (the whole model, coded) |
|---|---:|
| per tile at 4,096 tiles | 2.78 Mbit |
| sky130, OpenRAM 1 KB macros | 265,000 mm^2 -- not a chip |
| N28 SRAM (0.127 um^2 cell, 60 % macro efficiency, assumed) | ~2,400 mm^2 (3+ dies) |
| N7 (0.027 um^2) | ~510 mm^2 |
| N5 (0.021 um^2) | ~400 mm^2 |

The resident main card is a **modern-node, multi-die** part: four ~100-130 mm^2 N5/N7 dies of
1,024-2,048 tiles each, every die holding a quarter of every layer's rows (so every linear
uses every die), joined by a token-wide link. sky130 stays the node the tile is *proven* on
(DRC/LVS-clean, timing met; `hardware/asic/ol2/`), not the node a main card is built in.

## 5b. The layer unit: the host's float64 math on the card, the same bits

Steps 6-7 take the host's per-token work off the host. It cannot be done in another
arithmetic without changing results: the host's math is float64 in a defined order
(`railnet/hostmath.py`, `HOST_MATH_VERSION`). But that order is made only of IEEE-754
operations -- add, multiply, divide, square root, round-to-integer, compare -- each rounded
to nearest even, so hardware that does the same operations in the same order gives the same
bits. Built and verified so far (`hardware/rtl/fp64.py`, `hardware/rtl/layer_unit.py`):

| Block | What it is | Verified against | sky130 cells (synthesized) |
|---|---|---|---:|
| `Fp64Add` | a +/- b, 3 stages, subnormals, signed zeros, inf, NaN | numpy, 15,169 operand pairs | 0.024 mm^2 |
| `Fp64Mul` | a x b, 3 stages | numpy, 15,169 pairs | 0.116 mm^2 |
| `Fp64Div` | a / b, restoring division, 5 quotient bits a stage, one a cycle | numpy, ~3,800 pairs | -- |
| `Fp64Sqrt` | sqrt(a), bit-by-bit root, one a cycle | numpy, 569 values | -- |
| `Fp64Rint` | numpy.rint | numpy | -- |
| `Fp64Exp` | `hostmath.exp_reference`: ln 2 reduction, degree-13 Horner, 2^k scaling; 17 multipliers, 15 adders, one a cycle | its bits on 416 inputs (softmax's range, the whole range, boundaries, inf, NaN) | -- |
| `Softmax` | a row's max, exp(x - max), the eight-lane sum (one lane adder for all eight lanes), a divide per entry | `hostmath.softmax_reference`, rows of 1-256 values with masked keys | -- |
| `RmsNorm` | numpy's pairwise sum of squares (8-lane leaves, a balanced tree), / n, + eps, sqrt, 1 / s, (x * inv) * (1 + w) | `rms_norm`, Gemma3's widths 256 and 1,152 | -- |
| `AttnDot8` | attention scores in the host's eight-lane order: 8 multipliers, 8 lane adders (three dot products interleaved through the adders' pipelines), the 7-adder tree; 8 multiply-adds a cycle | `hostmath.attn_scores_reference` (a sequential sum differs in 5 of 6 test keys) | 1.28 mm^2 (0.16 per multiply-add a cycle) |
| `AttnMix8` | the attention's weighted sum of values: each column from +0.0 in increasing key order, 8 columns a cycle (8 multipliers, 8 lane adders, three column groups interleaved) | `hostmath.attn_mix_reference`, 5-64 keys, 24-64 columns, a masked key | -- |
| `AttnHead` | one query head's decode-step attention composed from the units above: keys, values and the query in on-chip memory, scores (`AttnDot8`) times the query scale, a sliding window's keys masked, `Softmax`, the mix (`AttnMix8`) | the host's `attend` steps (`attn_scores`, `* q_scale`, `causal_mask`, `softmax_last`, `attn_mix`) at head widths 24-256, 4-40 keys, a window | -- |
| `GeluTanh` | the tanh GELU in PyTorch's order times the up projection: x*x*x*0.044715 + x, * sqrt(2/pi), tanh = expm1(2t) / (expm1(2t) + 2) (saturating at 22), 0.5 x (tanh + 1) * up; a fixed pipeline, one a cycle | `hostmath.gelu_tanh_reference`, 291 inputs (the MLP's range, tiny, past saturation) | -- |
| `Rope` | `qh * cos + rotate_half(qh) * sin`: the partner's sign flipped in the first half, two products, a sum; one a cycle | the host's expression at head widths 64 and 256, positions 0-32,767 | -- |

With these, every float64 step of a Gemma3 layer has a unit that returns the host's bits:
the norms (`RmsNorm`, per head for q/k), rotary (`Rope`; its sine and cosine depend on the
position only, a table the host fills), the scores (`AttnDot8`, then one multiply by the
query scale), `Softmax`, the mix (`AttnMix8`), `GeluTanh`, and the residual adds (`Fp64Add`).
`AttnHead` already composes the attention's units into one decode step, the host's bits:
measured in simulation, a 256-wide head over 64 keys takes 4,506 cycles for 4,096 cycles' worth
of multiply-adds at eight a cycle (91 %; 79 % at 16 keys -- the softmax's exp and divide
pipelines are the fixed part, so a 512-key window is close to 99 %).

**The sequencer** (`hardware/rtl/layer_seq.py: LayerSeq`) runs the layers from a small
program (`gemma3_program`: NORM, LIN, ROPE, KVW, ATTN, GELU, ADD -- 20 instructions a
layer, `GemmaContext.forward_block` for one token): a float64 vector memory for the
layer's vectors and the position's rotary tables, a memory of every norm's scale, each
layer's keys and values in `AttnHead`'s cache (a slot per layer and key-value head), and a
port in the tile grid's own format -- the input as 32-bit block-fixed integers and one power
of two, computed on the card (`block_fixed`'s: the largest magnitude, each value shifted and
rounded to nearest even), the results as the exact Stage B's float32 values, scaled back by
the driver's two powers of two (a table of each linear's exponent offset) -- the tile grid's
job in between.
Simulated on a two-layer Gemma3 (a local layer with a 3-key sliding window and its own
rotary base, a global one; two query heads on one key-value head), six tokens one after
another with the card's exact integer sums (`exact_linear_f32`, bit-exact to the tile RTL)
answering the port: the hidden state after
both layers is the host's `run_layers(..., backend="card")` bit for bit at every token
(`hardware/rtl/test_layer_seq.py`). ~2,300 cycles a layer at width 16, the instructions
one after the other and RMSNorm's scalar steps serial -- not yet fast.
**The port on the tile grid** (`hardware/rtl/layer_card.py`, CLM-87): `LinDispatch` replays, for
each linear, the driver's own register writes for that layer (`resident_dispatch`), streams the
activations with the two-lane tiles' bubbles and passes the results back; `LayerCardTop` is the
resident top with the sequencer and the dispatcher. The same two-layer model with its 14 linears
loaded resident on a 4-tile two-lane card: the host's hidden state bit for bit at each token,
nothing over the host interface during a token, ~8,600 cycles a token
(`tests/hardware/test_layer_card.py`). **The rest of the step** (CLM-88): the program ends with
the final norm and the LM head through the top-k unit, its words left raw with their power of
two; the host takes its own greedy token from them (CardArgmax) -- certified at every step,
~9,200 cycles a token for the small model. **A Gemma3 1B decode step on this path** (CLM-89,
`research/rtl_token_on_card_verilator.py`): the 12-tile exact card as placed, all 183 linears
resident, the 523-instruction program -- the hidden state and the final norm's output the host's
bits, the top-8 words the emulator's, the host's token certified, nothing over the host interface
during the step; 103.5 M cycles a step, 98.9 % of them in the linears on 12 tiles. **Where the
layer math's cycles go** (`research/layer_seq_cycles.py`, one Gemma3 1B layer, linears answered at
once): 42,782 cycles a layer, 62 % in RMSNorm (each copied its scale into the unit first and
summed the squares only after the row was in); now 29,155 -- the scale read from wmem as needed,
the squares summed as the row arrives (a 1,152-wide row in under 2 n + 300 cycles), the bits
unchanged. That was one element a cycle: NORM 13,031, GELU 7,054, ATTN 3,463, ROPE 2,582, ADD
2,317 a layer. **Now eight** (commit 77cd909): vmem and wmem are eight banks (word a in bank
a % 8), so a row of eight float64 values moves a cycle; `RmsNorm8` (the host's pairwise sum of
squares eight lanes a cycle) for the hidden and head widths, eight adders, GELU and rotary units:
NORM 2,623, GELU 1,006, ROPE 342, ADD 301, KVW 68 -- **4,859 cycles of layer math a layer, from
29,155**, the host's bits. And the attention: `AttnHead(heads=P)` runs a key-value head's P query
heads together (each its own dot product, softmax and mix, every key and value read shared), and
`AttnHead(lanes=D)` splits a head's keys and value columns between D dot products and D mixes, each
lane on its own cache bank, the scores reaching the softmax in key order. Measured on a Gemma3 1B
layer (`results/layer_seq_cycles_context.json`, positions 0 and 255):

| attention | cycles a key a layer | at 256 keys |
|---|---:|---:|
| one head at a time, one lane (before) | 268 | 70,963 |
| the four heads together, one lane | 65.7 (66.6 in rounds of three) | 17,256 |
| four lanes | 17.7 (18.6) | 5,030 |
| eight lanes | 9.8 (11.5) | 3,026 |

A lane's cost a key is (chunks + column groups) / D + ~1.6 for the softmax. The mix interleaves a
lane's column groups to hide its adders' three cycles; in rounds of three a 256-wide head's 32
chunks were 48 groups on eight lanes, a third of the mix's slots padding (a host-order sum cannot
be split across lanes). `AttnMix8(interleave)` takes rounds of four or five too (a sum waits a
cycle on its way back to its adder), and `AttnHead` picks the round that pads least: four, 32
groups, 9.8 cycles a key on eight lanes. Eight lanes
on four heads are 256 multiply-adds a cycle in the dot products and again in the mixes -- the
assumed unit's rate. The sequencer's own side of a linear -- the input's largest magnitude, the input out,
the results back, a word a cycle each -- was another 41,636 cycles a layer; the magnitude now
comes from the vector's writes (31,388), and at thousands of tiles the port wants to be wider.
**The layer unit as built in the model** (`research/main_design.py`, section `layer_unit_as_built`,
MODELLED on the measured cycles of `results/layer_seq_cycles_context.json`): the rest of the layer
math 4,342 cycles a layer, the attention 511 + 9.8 a key on eight lanes (451 + 65.7 on one), so
at 256 tokens of context a token's layer math is **192 k cycles** (562 k on one lane; 2.51 M one
element a cycle) against the 67 k the assumed unit takes. One sequence on 4,096 tiles with
resident weights: **1,787 tokens a second as built** (1,075 on one lane; 1,753 with the mix in
rounds of three; 347 before; 2,296 with the assumed unit), 2,315 on 8,192 tiles; streamed from one
HBM3 stack the memory bounds it at 460 again. These rows take section 2's step 8, the results out
of the tile array 8 words a cycle -- now built (`result_words`, CLM-93); with one a cycle the
card's results bound it first (section 2, step 7). The sequencer's own linear port
moves a word a cycle each way too (31,388 cycles of a Gemma3 1B layer with the linears answered
at once): the input streams into the first pass as it is sent, the results need the same width.

Cost as built (`results/layer_seq_synth_ecp5.json`, Yosys for an ECP5, SYNTHESIZED): the
sequencer with its units at Gemma3 1B's widths is 253,973 LUT4, 108,682 flip-flops, 571 18x18
multipliers and 325 block RAMs (its 32,768-word vector memory alone ~128) -- three times an
ECP5-85F, ~4.8x the 12-tile card's logic: on the FPGA boards the host keeps the layer math.

Cost: a layer unit of 256 multiply-adds a cycle (the model's assumption) is 32 `AttnDot8`s,
~41 mm^2 of sky130 cells -- a modern node's logic is roughly two orders of magnitude denser,
under 1 mm^2 -- small against the main card's 400-500 mm^2 of weight SRAM.

## 5c. The LM head on the card, the host's token

The host's greedy token is the argmax of its float64 LM head logits in a defined order
(CLM-67). The card's logits are another function -- the normed hidden state quantized to
32-bit block fixed point, each logit's exact sum rounded once to float32 -- so the card's
argmax is not, by itself, the host's token. But the difference has a bound
(`railnet/runtime/card_lm_head.py`):

    |a_v - t_v| <= delta ||E[v]||_1 + 2^-23 |a_v| + slack

(delta the activations' quantization step, 2^-23 |a_v| the float32 rounding of an exact
integer sum, slack the host's own float64 rounding with a wide margin). The card keeps its
k largest logits as they leave Stage B (`hardware/rtl/topk.py`: k comparators, one insertion
a cycle) and returns 2k words instead of 262,144 values (`REG_TOPK`, one layer;
`RailNetPCIeDriver.dispatch_linear_topk`). If the k-th largest is below the largest by more
than both bounds, no other row can be the host's maximum; the few returned rows within the
bound of the largest -- every row that could tie it -- are computed exactly on the host
(1,152 multiply-adds each) and the first largest is the token. Otherwise the step is not
certified and the host computes its token as before. The token is the host's either way;
only who does the work changes. `RailNetModel.attach_card(card, lm_head=True)` runs greedy
decoding this way: the same tokens as the host's LM head (a tiny model with values on a
coarse grid, many ties; `tests/unit/test_card_lm_head.py`), the unit simulated against the
emulator's `card_topk` and through the driver on the resident card
(`tests/hardware/test_bf16w_card_cosim.py`). `railnet compile --lm-head` compiles the LM
head to rails and routes with the model; `ExactCardDevice` loads it when the card has a
top-k unit, and a model generating on the card top's RTL (two clocks, card DRAM, the
byte-level DMA interface) with its LM head there gives the host's greedy tokens
(`tests/hardware/test_card_device.py`). On Gemma3 1B (`research/card_lm_head.py` -> `results/card_lm_head.json`; every linear on
the emulated exact card, 24 prompts x 16 greedy steps): the card's argmax is the host's
token at **384 / 384** steps, and the bound certifies **384 / 384** already with k = 4,
each with a single candidate to compute exactly (the smallest top-2 gap 0.0065, the
median 2.6; the bound is ~1e-6 of the logits). So the LM head leaves the host: per token
it computes one row of 1,152 multiply-adds instead of 262,144.

## 6. The main design

Two products from one tile:

* **RailNet Main-S (streamed, many sequences):** 4,096 two-lane tiles, Stage B 2 rails a
  cycle, 16 tokens a pass, one HBM3 stack: ~7,400 tokens a second in aggregate (modelled;
  ~10,000 with a wider layer unit and more tokens a pass), ~460 for one sequence.
* **RailNet Main-R (resident, one sequence fast):** 4,096-8,192 tiles across four dies with
  the weights in on-die SRAM: ~2,300-3,250 tokens a second for one sequence (modelled).

Both need, in this order (each is a step of section 2, and each removes the bound the step
before leaves):

| # | Change | Gain where it binds | State |
|---|---|---|---|
| 1 | LM head on the card (one codebook of 6,094 values; argmax on the card) | host 26.3 -> 10.5 ms | **built, simulated**: the card's top-k unit on its results (`REG_TOPK`), the driver's `dispatch_linear_topk`, the host's exact token from the top-k and an error bound (section 5c); the LM head compiled with the model (`railnet compile --lm-head`) and run on the card top's RTL -- the host's greedy tokens |
| 2 | Layer math on the card (norms, rotary, attention, GELU): one dispatch a token | host 10.5 ms -> 0; 104 -> 1 round trip | **built, simulated on Gemma3 1B**: every float64 step in RTL with the host's bits, `LayerSeq` runs the layers from a program with the KV cache on the card, dispatching every linear on the card's own tiles, then the final norm and the LM head -- a whole Gemma3 1B decode step on the card RTL, the host's bits and token (CLM-89, section 5b); 29,155 cycles of layer math a layer (42,782 before), one element a cycle: wider and overlapped still to come |
| 3 | Codebooks written 8 entries a cycle | card 2.0x at 4,096 tiles | **done** (RTL, engine, driver; simulated) |
| 3b | ... and loaded under the previous linear (a second codebook bank) | card 1.18x more | to do |
| 4 | Linears that share an input in one dispatch | card 1.23x | to do |
| 5 | K-split rows with an exact accumulator merge | card 1.46x | to do |
| 6 | Two-lane tile | 1.47x throughput per tile area; 0.1 % more cycles (measured) | **done** (RTL, driver; sky130 run below) |
| 7 | Stage B rails a cycle and activation port width with B | aggregate with many sequences | to do |

Until 1 and 2 are done, the host's own work bounds one sequence at ~38 tokens a second,
whatever the card; a faster host (fused native host steps) moves that wall but does not
remove it.

## 7. A 32B model (Qwen2.5-32B): the speeds it would reach -- MODELLED

`research/scale_32b.py` -> `results/scale_32b.json`. No 32B checkpoint has been compiled or run
(none is reachable offline; its coded indices alone, 45.5 GB, are three times this machine's
memory). The model is Qwen2.5-32B's shape -- also QwQ-32B's and DeepSeek-R1-Distill-Qwen-32B's:
64 layers, hidden 5,120, intermediate 27,648, 40 query heads on 8 key-value heads of 128, an
untied 152,064 x 5,120 LM head; 32.76 G parameters, 31.98 G weights read a token. Carried over,
measured: 256 rails and the route-term shares of the compiled Qwen2.5-0.5B (12.8 / 86.4 / 0.81 %,
the same family; `results/qwen2_5_0_5b_linear_stats.json`), the coded stream's 11.39 bits a
weight, the codebook's growth with a linear's size (~874 distinct routes a decade, fitted on 21
measured linears and the 302 M-weight LM head: the largest 32B codebook 6,514, under the 8,192
entries), the card's pass and dispatch cycles, and the layer unit's instruction costs (eight wide,
the attention's 5 query heads of a key-value head together on eight lanes, rescaled from Gemma3
1B's measured instructions). The same code on Gemma3 1B's shapes gives section 2's numbers
(2,296.3 and 1,786.2 against 1,786.6 tok/s).

One sequence, 1 GHz, 4,096 tiles, 1,024 tokens of context:

| card | weights from | tok/s | bound |
|---|---|---|---|
| layer unit as built (eight wide, grouped attention on eight lanes) | one HBM3 stack (655 GB/s usable) | 14.4 | weight memory (45.5 GB a token) |
| | four HBM3 stacks (2.6 TB/s) | 57.6 | weight memory |
| | four stacks, 8,192 of context | 25.6 | layer unit (attention) |
| main design's assumed layer unit (256 multiply-adds a cycle) | one / four stacks | 14.4 / 57.6 | weight memory |
| | four stacks, 8,192 of context | 32.8 | layer unit |
| before (an element a cycle, one head at a time) | any | 9.9 (1.4 at 8,192) | layer unit |

The attention a key here is Gemma3 1B's measured one scaled by the unit's own cycles at the two
head shapes (`research/attn_head_cycles.py`: AttnHead alone, 6.75 cycles a key at Qwen2.5-32B's
128-wide heads with five query heads, 9.25 at Gemma3 1B's; SIMULATED): a 128-wide head's 16
chunks on eight lanes pad the mix to 24 groups (its adders' three cycles a lane), so the 32B unit
gains nothing from the mix in rounds of four. Splitting the cost into scores, mix and softmax
instead had put 27.7 here (and 34.2 for a day, its padding still the rounds of three).

Many sequences (B tokens a weight pass, a layer unit per sequence): 115 tok/s at B = 8 from one
stack (memory), 422 at B = 32 as built (432 with the assumed unit; the tiles); 8,192 tiles and four
stacks 775 at B = 32. With one shared layer unit the aggregate stays at ~146 as built (~195 assumed;
~10 before): the layer math of every sequence runs on it in turn.

What it says: at 32B the tiles are not the problem -- 4,096 of them take a token's 32 G weights
in ~11 ms -- the weight memory is for one sequence (14-58 tok/s; BF16 weights would read 64 GB a
token, 1.4x more), and the layer unit is as soon as the context grows or several sequences
share it. The unit one element a cycle capped a 32B model at ~10 tok/s at 1 k of context; eight
wide with its attention grouped and on eight lanes (section 5b) it no longer bounds one sequence
below 8 k of context -- the weight memory does.
Resident weights are out of reach on one die (373 Gbit: ~12,700 mm^2 of SRAM at N5). The FPGA
cards cannot hold it (at most 1 GB of DDR3, and the layer unit does not fit them); their 14 tiles
would take ~36 s a token. The CPU exact path ran Gemma3 1B's linears at 3.5 G weights a second
on this 4-vCPU host: a 32B token would be ~9 s of its compute, but its plan (5.5 bytes a weight,
176 GB) does not fit here; on a server it is memory-bound, ~0.9 / 0.4 / 0.2 s a token at
200 / 400 / 800 GB/s.
