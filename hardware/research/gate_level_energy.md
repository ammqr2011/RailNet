# What one weight costs: dense multiply-accumulate against RailNet, at the gate level

`research/gate_level_energy_ab.py` → `results/gate_level_energy_ab.json` (CLM-112).

RailNet trades multiplies for adds: a row of K inputs costs R multiplies (Stage B, one a rail)
and about K·t + R adds (Stage A, t route terms a weight), against a dense unit's K multiplies
and K adds. With t ≈ 1.9 the adds roughly double. This note answers what that trade is worth
in the arithmetic. It uses gates synthesized from our own RTL widths and real data, not
per-operation energies from the literature.

## Method

Four combinational datapaths are written in Amaranth at the RTL's own widths and synthesized
by Yosys 0.33 to static CMOS gates (`synth -flatten; abc -g cmos3`: NAND, NOR, AOI3, OAI3, NOT):

| Datapath | What it does | Transistors |
|---|---|---|
| `dense_bf16` | BF16 activation × BF16 weight, the product added into an FP32 accumulator: a typical accelerator's MAC, **not exact** | 15,914 |
| `dense_exact` | 32-bit block-fixed activation × BF16 weight, shifted by the weight's exponent, added into a 101-bit integer accumulator: a dense MAC **as exact as RailNet** | 21,076 |
| `rail_a` | RailNet Stage A, one route term: acc ± x (48-bit accumulator, 32-bit activation), as in `StageALaneBatched` | **3,084** |
| `rail_b` | RailNet Stage B, one rail: s = G0 + G1 + G2, s × (± significand), shifted, added into the 115-bit accumulator, as in `StageBExact` | 38,032 |

A newer Yosys (YoWASP's build, as in CI) maps the same RTL to 3,136 transistors for `rail_a` and
20,818 for `dense_exact`: the counts move by about 2 % between versions.

Each netlist is then simulated gate by gate on the operand stream that real rows produce.
The data are Gemma 3 1B layer 0's `q_proj` (K = 1,152) and `down_proj` (K = 6,912): their
real BF16 weights, their real 256-rail routes from the compiler, and real activations (the
layer's inputs for a short English prompt, from transformers in fp32, its last four positions).
Twenty-four rows of each tensor were simulated, 110,592 and 663,552 weights.

Each gate output's toggles are counted and weighted by the capacitance it switches: 2 units
for each gate input it drives, plus its driver's drains. This is a zero-delay
switched-capacitance proxy. Per weight, a dense unit does 1 operation. RailNet does t Stage A
operations, where t is the measured route terms per weight (1.84 and 1.90), plus R / K
Stage B operations.

**Every netlist's output matched its Python golden model on every simulated operation** (0
mismatches in 3.06 M operations). That includes the FP32 adder, which matches numpy's float32
rounding.

## Results

| | q_proj, K = 1,152 | down_proj, K = 6,912 |
|---|---|---|
| switched capacitance / op: dense BF16 | 7,299 | 7,244 |
| dense exact | 12,015 | 12,233 |
| RailNet Stage A (one term) | 2,218 | 2,278 |
| RailNet Stage B (one rail) | 15,550 | 17,900 |
| **per weight: RailNet** (Stage A + Stage B) | 7,527 (4,072 + 3,456) | 4,991 (4,328 + 663) |
| **RailNet / dense exact** | **0.63** | **0.41** |
| **RailNet / dense BF16** | **1.03** | **0.69** |
| logic for one weight a cycle: RailNet / dense exact | 0.84 | 0.51 |
| RailNet / dense BF16 | 1.11 | 0.67 |

- **The gain is real, and it is in the adder.** A Stage A term costs about a fifth of an exact
  dense MAC and less than a third of a BF16 MAC. Two of them per weight still cost less than
  one dense operation.
- **Stage B is the expensive operation.** One rail's multiply-add costs 7 to 8 Stage A terms. It
  is cheap per weight only because a row needs R of them, not K. On the short row it is
  46 % of RailNet's arithmetic; on the long row it is 13 %.
- **Against a BF16 MAC that is not exact,** RailNet is level on short rows and about 30 % lower on
  long rows, while being bit-exact.

### Rails, by energy rather than by adds

The rail sweep (`results/rail_count_sweep.json`) counted adds: on the long row they keep
falling up to 1,024 rails. Weighted by the energies above (t(R) Stage A terms + R / K Stage B
rails a weight):

| rails | q_proj: / dense exact | down_proj: / dense exact |
|---|---|---|
| 128 | **0.536** | 0.472 |
| 256 | 0.627 | **0.408** |
| 512 | 0.894 | 0.441 |
| 1,024 | 1.448 | 0.505 |

The energy optimum is at fewer rails than the add optimum: 128 for the short row, 256 for the
long one. On the long row, 1,024 rails cost 24 % more than 256. **This corrects the earlier
reading of the sweep** (CHANGELOG, the story pages' Questions) that 30B-scale rows should use
1,024 rails. That holds for add counts, not for energy. Choosing rails per tensor by energy
(128 for short rows) is the design step this suggests.

### Whole models (MODELLED)

The per-weight Stage B rate of a model is 1 minus its multiply saving (`results/mul_reduction_by_model.json`).
With t = 1.886, the campaign's mean route terms (1.928 at most), and the per-op energies above:

| model | RailNet / dense exact | RailNet / dense BF16 |
|---|---|---|
| SmolLM2-135M | 0.87 | 1.45 |
| Gemma 3 270M | 0.79 | 1.31 |
| Qwen2.5-0.5B | 0.65 | 1.08 |
| Gemma 3 1B | 0.58 | 0.97 |
| Gemma 3 4B | 0.46 | 0.77 |
| Mistral 7B | 0.42 | 0.70 |
| Qwen2.5-32B | 0.40 | 0.67 |
| Llama 3.1 70B | 0.38 | 0.64 |

RailNet always needs less arithmetic energy than a dense unit of the same exactness. Against an
inexact BF16 unit it breaks even around 1B parameters and costs more below that, because short
rows make Stage B frequent. Below that size, 128 rails would help.

## What this does not count

- **Memory.** RailNet's Stage A reads and writes a 48-bit rail accumulator for every term:
  about 1.9 × 96 bits a weight per token, in SRAM next to the adder. A dense unit keeps its
  accumulator in one register. Both read their weights: 16 bits a weight, or RailNet's
  11.39-bit coded routes, once for a batch of tokens. Those accumulators are 3 × 256 × 48 =
  36,864 bits a lane group; in 6-transistor cells that is 221,184 transistors, ten times the
  dense MAC. This is the cost a full power analysis (sky130, with the SRAM macros) has to
  weigh against the arithmetic gain. It is the open question.
- **Glitches.** Zero-delay simulation misses them, and they are largest in multipliers. The
  dense designs, and Stage B, are undercounted more than Stage A's adder.
- **The clock and the registers,** and anything outside the four datapaths.

Evidence tier: gate counts MEASURED (synthesis); switching SIMULATED (zero-delay, real
operands); energy per weight MODELLED (switched capacitance, not a power analysis with a PDK's
cell library); whole-model rows MODELLED from shapes.

## Rails per tensor, by energy (CLM-113)

`research/rail_choice_energy.py` → `results/rail_choice_energy.json`. The per-op energies
above make the rail count a per-tensor choice:

    E(R) = t(R) · E_a + (R / K) · E_b

Halving the rails adds terms a weight (t grows) and halves the Stage B rails a row. The two
costs meet at

    K* = 128 · E_b / ((t(128) − t(256)) · E_a)

The script compiles the first, middle and last layer's seven linears of three models
(SmolLM2-135M, Gemma 3 270M, Qwen3-0.6B: 63 tensors) at 128 and 256 rails.

- **All 63 are lossless at 128 rails** in at most 3 terms. t rises by 0.26 / 0.30 / 0.36 terms
  a weight (SmolLM2 / Gemma / Qwen3).
- **128 rails cost less energy for 62 of the 63.** The 63rd (Qwen3-0.6B layer 14 down_proj,
  K = 3,072) is a tie: 5,666 against 5,646, 0.3 %.
- **K\* is 3,175 (median), 1,748 to 6,751 across tensors.** The rule "128 rails when K <
  3,000" picks the same energy as the per-tensor optimum on these tensors. Near the tie it
  keeps 256 rails, which means fewer accumulator read-modify-writes, the cost not counted here.

| model (the sampled tensors) | all at 256 rails: / BF16 MAC | energy policy: / BF16 MAC | / exact dense MAC |
|---|---|---|---|
| SmolLM2-135M | 1.44 | **1.09** | 0.86 → 0.66 |
| Gemma 3 270M | 1.31 | **1.05** | 0.78 → 0.63 |
| Qwen3-0.6B | 1.04 | **0.92** | 0.62 → 0.55 |

The trade on the rest of the tile is as follows. A 128-rail tensor needs half the rail
accumulators (18,432 bits a lane group instead of 36,864) and a Stage B walk of 128 rails a
row instead of 256. It costs 18 % more Stage A terms (2.18 against 1.87 a weight), and so
more accumulator read-modify-writes. Those accesses are to a memory half the size, which
makes each one cheaper. The card needs no change: it programs each layer's rail count
(`REG_PLAYER_GO`'s `n_rails`, up to the 256 it holds), and term words keep their width.

`railnet compile --rails-policy energy` (`compile_model(rails_policy="energy")`) applies the
rule. Tensors with rows shorter than 3,000 inputs start at 128 rails; the others start at
the requested count. Either escalates as before if a tensor is not lossless.

## With the accumulators (CLM-114)

`research/gate_level_memory_ab.py` → `results/gate_level_memory_ab.json`. Everything above
is arithmetic only. Stage A also reads and writes a 48-bit rail accumulator for every route
term. Stage B reads, and clears, every rail of each lane once a row. A dense MAC keeps its
one accumulator in a register.

Each lane's accumulators are built here as a standard-cell register file and simulated with
the same method and data:

- **Read port:** the address decoded to word lines, each word ANDed with its line, and the
  words ORed together. It takes 100,362 transistors at 256 words and 50,042 at 128.
  Yosys's own binary multiplexer tree takes 303,030 at 256 words, and there every address
  bit drives a whole tree level: about 40 times the read energy. It was measured once and
  dropped.
- **Write decoder:** synthesized and simulated the same way.
- **Flip-flops:** stated constants. A written word's 48 flip-flops (clock-gated per word) cost
  16 units each for the clock and 12 for each bit that changes. The dense MACs' registers
  (32 bits BF16, 101 bits exact) are clocked every operation, with the same constants.

| per weight (switched capacitance) | q_proj 256 | q_proj 128 | down_proj 256 | down_proj 128 |
|---|---|---|---|---|
| RailNet arithmetic | 7,523 | 6,453 | 4,999 | 5,777 |
| RailNet accumulators | 7,974 | 7,453 | 7,444 | 7,598 |
| **RailNet total** | **15,496** | **13,906** | **12,443** | **13,376** |
| dense exact MAC + register | 13,838 | 13,838 | 14,029 | 14,029 |
| dense BF16 MAC + register | 7,922 | 7,922 | 7,852 | 7,852 |
| **RailNet / dense exact** | **1.12** | **1.00** | **0.89** | **0.95** |
| **RailNet / dense BF16** | **1.96** | **1.76** | **1.59** | **1.70** |

Halving or doubling the flip-flop constants moves these ratios by at most 0.13.

**What this means.** One Stage A term costs about 3,650 units with its accumulator: a read
of about 2,250-2,430, a decode of about 440, the clock 768, and the changed bits about 190.
That is 1.6 times the adder itself. The accumulators are 51-60 % of RailNet's energy.
With them counted, RailNet's arithmetic advantage over a dense MAC of the same exactness
mostly disappears (0.89-1.12×), and it costs 1.6-2.0× an inexact BF16 MAC. The energy
policy still holds: 128 rails cut a short row's total by 10 % and would raise a long row's
by 7 %, so the 3,000-input threshold stands.

**Not counted, and in RailNet's favour.** Weight memory traffic is left out: a dense unit
reads 16 bits a weight, RailNet's coded route stream 11.39 (29 % fewer). When weights come
from DRAM or HBM, that read costs far more than any of the above. RailNet's codebook lookup
a weight is not counted either.

**The lever this points to: fewer accumulator accesses.** Integer addition is exact in any
order, so a row's terms can be taken grouped by rail. Each rail's sum then builds in a
register and touches the accumulator once. Measured on Gemma 3 1B layer 0 (compiled
routes, 64 rows each), the accesses a row would fall from 2,117 terms to about 251
(lane, rail) pairs on q_proj, 8.4× fewer. On down_proj they fall from 13,128 to about 303,
43× fewer. The cost is that activations then arrive in each row's own order, from an
activation buffer read a term. Whether that read is cheaper than the accumulator's is the
next measurement.

Rail use is also skewed. The 16 most used rails take 43-49 % of the terms, and the 64 most
used take 80-86 %. A small register file for the busiest rails would make most reads
cheaper.

## Rail-grouped Stage A: the accumulators removed, the read moved (CLM-115)

`research/gate_level_gather_ab.py` → `results/gate_level_gather_ab.json`. A row's terms are
taken in rail order. Each rail's sum builds in one 48-bit register and goes straight to
Stage B: there are no rail accumulators. Each term then reads its activation from the
row's activation buffer at a random address. The buffer is built in banks of 1,152 words of
32 bits; a read runs its own bank's one-hot AND-OR port (304,736 transistors), and the other
banks hold their addresses. The port is simulated on the real address streams. The route
stream must then name each term's input: its size is measured as the entropy of the real
gaps between inputs within a rail's group, plus a sign a term and a rail id with a count
per group.

| | q_proj 256 | q_proj 128 | down_proj 256 | down_proj 128 |
|---|---|---|---|---|
| per term: activation read | 2,580 | 2,289 | 2,587 | 2,201 |
| per term: adder + register | 3,175 | 3,168 | 3,197 | 3,192 |
| Stage B, rail groups a row | 150 | 90 | 175 | 85 |
| **energy / the streaming form (CLM-114)** | **0.81** | **0.92** | **0.92** | **0.98** |
| / dense exact MAC | 0.91 | 0.93 | 0.82 | 0.94 |
| / dense BF16 MAC | 1.59 | 1.62 | 1.46 | 1.67 |
| route stream, bits a weight (coded stream today: 11.39) | 17.2 | 16.9 | 16.0 | 16.5 |

**A negative result.** Removing the accumulators saves 2-19 % of the energy, because the
activation read that takes their place costs about as much as the accumulator read did.
The route stream grows 40-51 %. When weights come from outside the chip, that growth is
likely to cost more than the 2-19 % saves. Stage B gets cheaper, since a row visits only
the rails it uses (85-175 instead of 128-256), but Stage B was never the dominant cost.

**What the two forms share is the floor.** In either form a route term costs a random read
of a wide word (about 2,200-2,600 units), an adder (about 2,250) and a clocked register
(about 900-1,200). Beating an inexact BF16 MAC (about 7,900 units a weight with its
register) at 1.9 terms a weight needs about 4,150 units a term: roughly 30 % less than now.
These levers act on that floor:
- **narrower words.** 48-bit accumulators and 32-bit activations set the read, adder and
  register widths. Exactness against the card's golden model holds at any width the sums
  fit, so the width is a choice that the BF16 datapath study measures in output mismatches.
- **a small register file for the busiest rails.** The 16 busiest rails take 43-49 % of
  the terms, and a 16-word read is far cheaper than a 256-word one.
- **flip-flop clocking.** 768 units a term go to clocking a 48-bit word; latch-based
  register files or a held clock between same-rail terms cut this.

## A register file for the busiest rails (CLM-116)

`research/gate_level_memory_ab.py --hot N` → `results/gate_level_memory_hot{16,32,64}.json`.
Each lane keeps its N busiest rails (counted over the whole tensor) in a separate N-word
register file. The compiler can number those rails 0 to N−1, so telling hot from cold is a
single compare. The other rails stay in the main file. Both files are simulated on the real
streams, as in CLM-114. The read ports take 6,090 transistors (16 words), 12,386 (32) and
24,942 (64), against 100,362 for 256.

| RailNet total a weight (/ exact dense MAC, / BF16 MAC) | no hot file | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|
| q_proj, 256 rails | 15,496 (1.12, 1.96) | 14,176 (1.02, 1.79) | 13,997 (1.01, 1.77) | 13,987 (1.01, 1.77) |
| q_proj, 128 rails | 13,906 (1.00, 1.76) | 12,588 (0.91, 1.59) | **12,515 (0.90, 1.58)** | 12,903 (0.93, 1.63) |
| down_proj, 256 rails | 12,443 (0.89, 1.59) | 10,866 (0.78, 1.38) | **10,666 (0.76, 1.36)** | 10,657 (0.76, 1.36) |
| down_proj, 128 rails | 13,376 (0.95, 1.70) | 11,500 (0.82, 1.47) | 11,657 (0.83, 1.49) | 12,133 (0.87, 1.55) |

The hot file takes 50-76 % of the terms at N = 16 and 66-94 % at N = 32. It cuts the total
by 9-15 %. The gain stops at N = 16-32, because a larger hot file reads more expensively.
Combined with the energy rail policy (128 rails on short rows) the best case is **0.76-0.90x
a dense MAC as exact, and 1.36-1.58x an inexact BF16 MAC**.

What remains a term, with a 32-word hot file, in switched-capacitance units:

| part | units |
|---|---|
| the adder | about 2,250 |
| the read | about 1,450-1,700 |
| the clock of a 48-bit word | 768 |
| the decode and the changed bits | about 480 |

Matching the BF16 MAC (about 7,900 units a weight, at 1.9 terms) needs a term near 4,150.
Within today's 48-bit word the levers left are clocking (latches; holding the clock between
terms of the same rail) and the accumulator width (sized from each tensor's largest rail
sum rather than a fixed 48 bits). Below those sits the number of terms a weight.

## A decoded token, memory included (CLM-117, MODELLED)

`research/energy_per_token.py` → `results/energy_per_token.json`. The sections above stop at
the chip. In decoding, each weight is read once a pass and shared by the B tokens of a
batch. RailNet reads fewer bits a weight (its coded route stream, 11.39 bits for Gemma 3 1B,
against BF16's 16). It also reads a codebook entry a weight: three 10-bit terms from an
on-chip table. Per decoded token and linear weight:

    E = (weight bits × E_bit(memory) + codebook bits × E_bit(table)) / B + compute

- **Compute** is the gate-level energy a weight from CLM-114/116, with the accumulators and
  the best RailNet form, turned into pJ with one anchor. The BF16 MAC netlist's 7,300 units
  are set equal to 2.0 pJ, a 45 nm FP16 multiply plus FP32 add (Horowitz, ISSCC 2014).
  That gives a dense BF16 MAC 2.16 pJ, a dense exact MAC 3.82 pJ, and RailNet 3.43 pJ on
  short rows and 2.92 pJ on long rows.
- **Memory** is a literature range in pJ a bit: on-chip SRAM 0.5-1.6 (Horowitz: 1 MB),
  HBM 3.0-7.0 (O'Connor et al., MICRO 2017: HBM2 about 3.9), DDR 20-40 (Horowitz). The
  codebook costs 0.16-0.31 pJ a bit (Horowitz: 8-32 KB SRAM), that is 4.8-9.3 pJ a weight.

RailNet against a dense BF16 MAC, per token (Mistral 7B; Gemma 3 1B and Llama 3.1 70B
within 0.04):

| weights in | B = 1 | B = 8 | B = 64 |
|---|---|---|---|
| DDR | **0.73** | 0.74-0.76 | 0.84-0.92 |
| HBM | **0.81-0.84** | 0.87-0.96 | 1.10-1.21 |
| on-chip SRAM | 1.10-1.32 | 1.19-1.34 | 1.31-1.35 |

Against a dense MAC of the same exactness, the HBM B = 1 case is 0.79-0.82×, and HBM at
B = 64 is 0.77-0.85×.

**The answer to "what does RailNet gain?" in energy.** It gains where decoding is
memory-bound: weights off-chip and few tokens a pass, the usual case for serving a single
user. There it saves 16-27 % against even an inexact BF16 accelerator, because 29 % fewer
weight bits outweigh the codebook lookup and the dearer compute. Where weights sit on the
chip, or a large batch shares each weight read, the codebook lookup (4.8-9.3 pJ a weight a
pass) and the compute make it 10-35 % dearer than BF16. Against a dense design of the same
exactness it is cheaper in every off-chip case. Cheaper codebook reads (a smaller table,
fewer bits an entry) are the lever this adds.

## Narrower accumulators: what every compiled tensor needs (CLM-118)

`research/accumulator_width.py` → `results/accumulator_width.json`. Lane t of a row's
rail r adds one activation for every weight of the row whose route has its t-th term on r.
With 32-bit signed activations, the accumulator therefore never needs more than
32 + ceil(log2 n) bits, where n is the largest such count. n is fixed by the compiled
routes alone, so the bound holds for any activations. The script counts n for every row,
lane and rail of every compiled tensor:

| model | tensors | widest needed | its tensor (K, terms on one rail of one row) |
|---|---|---|---|
| SmolLM2-135M | 211 | 41 | down_proj (1,536, 456) |
| SmolLM2-360M | 225 | 42 | down_proj (2,560, 587) |
| Gemma 3 270M | 127 | 41 | down_proj (2,048, 496) |
| Gemma 3 1B | 183 | 43 | down_proj (6,912, 1,415) |
| Gemma 3 4B | 239 | 44 | down_proj (10,240, 2,091) |
| Qwen2.5-0.5B | 169 | 42 | down_proj (4,864, 1,018) |
| Qwen2.5-1.5B | 197 | 43 | down_proj (8,960, 1,883) |
| Qwen3-0.6B | 197 | 42 | down_proj (3,072, 775) |
| Qwen3-1.7B | 197 | 43 | down_proj (6,144, 1,387) |
| TinyLlama 1.1B | 155 | 43 | down_proj (5,632, 1,267) |
| Mistral 7B | 225 | 44 | down_proj (14,336, 2,990) |

**44 bits cover all 2,125 tensors of the 11 models, LM heads included**; the RTL builds 48.
Most tensors need 40-42. The 128-rail compiles do not need more: SmolLM2-135M at 128 rails
needs 41 (its busiest rail holds 383 terms of a row, against 456 at 256 rails).
`compile_model` now records `acc_bits` for each tensor and `acc_bits_max` in the manifest
(`railnet/compiler/acc_width.py`; `tests/unit/test_acc_width.py` checks the bound against a
brute-force sum). A card built with narrower accumulators can then be checked against a
model when it is compiled.

**The energy at 44 bits** (`RAILNET_ACC_W=44`: the adder, the register-file words, the
flip-flops and Stage B narrow with it; every netlist still matched its golden model). The
Stage A adder takes 2,926 transistors instead of 3,084. With the accumulators and a
32-word hot file:

| per weight | 48 bits | 44 bits | / exact dense MAC | / BF16 MAC |
|---|---|---|---|---|
| q_proj, 128 rails | 12,515 | 11,704 | 0.85 | 1.48 |
| down_proj, 256 rails | 10,666 | 10,020 | **0.71** | **1.28** |

That is 6-7 % less. Gemma 3 1B alone needs only 43 bits, which would give 0.83 / 1.45 and
0.70 / 1.25.

**A decoded token with everything so far** (`research/energy_per_token.py --hot
results/gate_level_memory_hot32_acc44.json --layout two` → `results/energy_per_token_improved.json`).
This combines 44-bit accumulators, the 32-word hot file, the energy rail policy, and
codebook entries of two terms and a flag (21 bits, against 30) with a side table for the
0.3-3.4 % of weights that have three terms. RailNet against a dense BF16 accelerator, per
token, Mistral 7B:

| weights in | B = 1 | B = 8 | B = 64 |
|---|---|---|---|
| DDR | **0.72** | 0.73-0.75 | 0.82-0.89 |
| HBM | **0.78-0.80** | 0.84-0.91 | 1.05-1.15 |
| on-chip SRAM | 0.99-1.17 | 1.09-1.23 | 1.22-1.26 |

Against a dense design of the same exactness it is 0.72-0.83× in every case but one: on
chip at B = 1 it is 0.94-1.00×.

## Two-term codebook words, built (CLM-120)

CLM-117/118 modelled a codebook entry of two terms with a side table for the rare third
terms. It is now in the RTL, the driver and the card's capability registers:

* **Decoder** (`hardware/rtl/bf16w_tile.py`, `RouteDecoderN` / `RouteDecoderPair(side=S)`):
  a codebook word holds a route's first two terms (20 bits at 256 rails, against 30); the
  third terms sit in an S-entry side table, read only for a route that has one. The
  programming words are unchanged (whole three-term entries): the decoder splits them.
* **Where the three-term routes are.** The driver writes each layer's codebook as three
  blocks: the three-term routes among the coded stream's 2^10 most frequent (a start
  block), every route without a third term, the other three-term routes (an end block),
  each block whole program words. The decoder learns both bounds from the programming
  writes (`_SideBlocks`, no register to set): start-block entry e reads side slot e,
  end-block entry e slot e - (base - m1).
* **Why two blocks.** The first version put every three-term route last. The study
  (`research/codebook_two_term.py` -> `results/codebook_two_term.json`, all 2,533
  compiled tensors of 13 compiles) showed what that costs the coded weight stream: frequent
  three-term routes lose their short addresses. On 256-rail compiles that is 0.002-0.033
  bits a weight. On the 128-rail energy-policy compiles, where 16-24 % of weights have a
  third term, it is **0.26-0.42 bits a weight (up to 1.0 on one tensor)**. Two blocks
  only move routes within the short or within the long addresses: **0.000 bits a weight
  on every tensor**.
* **Size.** The most three-term routes one tensor uses: 1,618 (Mistral 7B, 256 rails) and
  2,690 (SmolLM2-135M's embedding at 128 rails). A 4,096-entry side table holds every
  tensor; 2,048 holds 2,528 of 2,533. Per tile at 8,192 entries that is 204,800 codebook
  bits against 245,760 (-17 %), and a weight reads 20 bits plus 10 when it has a third
  term (20.3 bits a weight for Mistral 7B, 22-22.4 at 128 rails, against 30).
* **The card reports it** (`cb_side`, CAPS7 0xA8 [26:31]); the driver refuses a layer
  whose blocks need more side entries than the card has, and a driver configured for a
  different layout than the card's.
* **On the FPGA** (`pnr_harness.py --cb-side 4096 --acc-w 44`, the 4-tile card, seeds 1-3,
  `results/fpga_railnet_card4_bf16w_fp16_cbshare_code10_railshare_treg_acc44_side4096_r256_l3_seeds_pnr.json`):
  **55 EBR against 59**, 16,951 LUT4 (+641, the block bounds and the side addresses), 8,221
  DFF (+74), core 82.95 / 90.96 / 91.32 MHz (all met; 86.2-87.7 without the side table).

Verified (SIMULATED): the decoders against the three-term entries on layers programmed one
after another into the same bank and into both banks, one, two and four entries a write,
layers with no three-term route, only three-term routes, only a start or an end block,
and empty entries (`tests/hardware/test_codebook_side.py`, 7 passed); the driver and card
RTL end to end, two layers back to back and the first again, every output the three-lane
golden model's, with one-tile and shared codebooks, double-banked codebooks, two-lane
tiles (their empty entry in the middle block), wide programming and a coded stream
(`tests/hardware/test_bf16w_card_cosim.py -k two_term`, 6 passed, a real Gemma 3 1B slice
included). A test showed why the blocks must be whole words: the program word's zero
padding after the end block moved the learnt base past it.

The token-energy model now uses the built layout (20 + 10 x share bits, no stream cost;
`results/energy_per_token_two_term.json`): Mistral 7B, HBM, B = 1 0.78-0.80x a dense
BF16 design, on chip 0.98-1.15x.

## In a real cell library: sky130 with OpenSTA (CLM-121)

Every energy above was switched capacitance in generic CMOS gates, turned into picojoules
by one 45 nm anchor, with stated flip-flop constants. With the user's approval the open
tools are now installed (micromamba; OpenROAD 2.0-12381 with OpenSTA from the litex-hub
channel; the SkyWater 130 nm high-density library's liberty files streamed out of the
open_pdks package). `research/sky130_power.py`:

1. Yosys maps each design to `sky130_fd_sc_hd` cells (`abc -liberty`, tie cells, buffers
   for port aliases);
2. the netlist is simulated on the same real streams with each cell's Boolean function
   read from the liberty file (a precedence-correct parser, unit-tested), counting every
   net's toggles and high time;
3. OpenSTA prices those activities with the library's internal-power tables, pin
   capacitances, the "Small" wire-load model and leakage (`report_power`); the input
   ports' nets, which OpenSTA leaves to their (absent) drivers, are added as 1/2 C V^2 a
   toggle from the pin capacitances (checked by hand against OpenSTA's own switching
   power on the internal nets: 1.14 against 1.18 pJ an operation).

Flip-flop and clock-gate energies come from the library the same way
(`ff_energies`: a dfxtp_1 clocked through a dlclkp_1): **46.5 fJ a clocked cycle, 24.4 fJ
a data toggle, 46.2 fJ an enabled clock gate, 26.5 fJ a disabled one**; a dlxtp_1 latch
33.0 fJ a write, 27.5 fJ a toggle.

**The arithmetic** (`gate_level_energy_ab.py --liberty`, 44-bit accumulators,
`results/sky130_energy_ab_acc44.json`; every netlist matched its golden model on all
operations):

| sky130 tt, pJ | cells / um2 | a weight, q_proj (K 1,152) | a weight, down_proj (K 6,912) |
|---|---|---|---|
| dense BF16 MAC | 1,815 / 11,466 | 10.6 | 10.3 |
| dense exact MAC | 2,301 / 16,103 | 18.0 | 18.3 |
| RailNet (Stage A + B) | 279 + 3,391 / 1,892 + 24,204 | **9.2** (4.9 + 4.3) | **6.1** (5.3 + 0.8) |
| RailNet / exact, / BF16 | | 0.51, 0.87 | 0.33, 0.59 |

A dense BF16 MAC costs 3.7-3.9 Stage A adds and an exact one 6.6-6.7 (the generic-gate
proxy said 3.4-3.5 and 5.7): the cell library is a little kinder to RailNet's adds than
the proxy was. Area for a weight a cycle: 11,055 um2 for RailNet at K = 1,152 and 6,572 at
6,912, against 11,466 (BF16) and 16,103 (exact).

**With the accumulators** (`gate_level_memory_ab.py --liberty --hot 32`,
`results/sky130_memory_hot32_acc44.json`): each lane's rails in a standard-cell register
file of flip-flops (the one-hot read port 7,198 cells at 256 words), a write clocking one
word through one clock gate, the dense MACs' accumulators in flip-flop registers.

| sky130, pJ a weight | RailNet | of it memory | dense exact | dense BF16 | RailNet / exact, / BF16 |
|---|---|---|---|---|---|
| q_proj, 128 rails (energy policy) | 21.8 | 14.0 | 23.1 | 12.3 | 0.95, 1.78 |
| q_proj, 256 rails | 23.9 | 14.7 | 23.1 | 12.3 | 1.03, 1.94 |
| down_proj, 256 rails (energy policy) | 18.8 | 12.7 | 23.4 | 12.0 | **0.80, 1.57** |
| down_proj, 128 rails | 20.4 | 13.4 | 23.4 | 12.0 | 0.87, 1.70 |

The library confirms CLM-114's finding and sharpens it: with the accumulators RailNet is
level with an exact dense MAC on short rows and 20 % below it on long ones, and 1.6-1.8x a
BF16 MAC, because the accumulators are two thirds of its energy. A term costs about 5.9 pJ
of memory against a 2.7 pJ add: the read 3.1 (the one-hot port and the stored bits it
loads), the write's clock 2.1 (44 flip-flops and a gate), the decode 0.4, the data 0.4.

**What lowers the accumulators' cost** (sky130, OpenSTA, the same rows; pJ a weight under
the energy policy, q_proj at 128 rails / down_proj at 256):

| register files | q_proj | down_proj | vs exact dense | vs BF16 dense |
|---|---|---|---|---|
| flip-flops, one wide accumulator (as above) | 21.6 | 18.6 | 0.94 / 0.80 | 1.76 / 1.55 |
| + bit-group clock gating (8 or 11 bits) | 22.2 | 18.6 | 1.05 / 0.88 | 1.80 / 1.57 |
| latches (dlxtp_1) | 20.2 | 17.5 | 0.88 / 0.75 | 1.65 / 1.46 |
| **split accumulator**, flip-flops | 19.0 | 16.0 | 0.82 / 0.68 | 1.55 / 1.33 |
| **split accumulator, latches** | **18.0** | **15.1** | **0.78 / 0.65** | **1.46 / 1.26** |

* **Bit-group clock gating does not pay** (`gate_level_memory_ab.py --clock-groups`,
  `results/sky130_memory_hot32_groups_acc44.json`; the enables synthesized and simulated on
  the real writes, the dense registers gated the same way). A Stage A write changes 3.1 of
  a word's four 11-bit groups (4.2 of six 8-bit ones): a 32-bit activation moves the low 32
  bits every time. RailNet saves 1 % and the dense registers 8 %, so the ratios get worse.
* **Latches** (`--storage latch`, `results/sky130_memory_hot32_latch_acc44.json`): a
  latch-based standard-cell memory writes for 33.0 fJ a bit against a flip-flop's 46.5;
  6 % off RailNet's weight.
* **The split accumulator** (`research/split_accumulator_ab.py`,
  `results/sky130_split_accumulator{,_latch}.json`): the low 32 bits of each rail's sum in
  one register file, read, added (`LowAdd`, 268 cells) and written every term; the high 12
  in another, read, stepped by the carry or borrow (`HighStep`, 56 cells) and written only
  when the low add carries or borrows -- **13.3 % of terms on q_proj, 5.1 % on down_proj**.
  The adder's own carry is the enable: nothing to compare. {high, low} is the one wide
  two's-complement sum bit for bit (every netlist matched its golden model on every
  operation), so Stage B and the result are unchanged. A term's memory falls from 5.9 to
  4.8 pJ on q_proj (read 3.06 -> 2.42, write clock 2.09 -> 1.62) and its add from 2.58 to
  2.33: **-12 % / -14 % a weight**, and with latches -17 % / -19 %.

With both, RailNet's weight costs 0.65-0.78x an exact dense MAC's and 1.26-1.46x a BF16
MAC's with every accumulator and register counted.

**In the RTL** (`StageALaneBatched(split_low)`, a card's `acc_split=32`): the high part's
memory is read at the low stage when a token's low add carries or borrows, stepped and
written a stage later, with one-deep forwarding for back-to-back carries on a rail;
Stage B reads both memories. The lane matches golden sums with 8-bit low parts (a carry
on most terms) on four rails, one and two tokens a term, with and without the registered
write, and on two banks with Stage B reading one while Stage A fills the other (11
tests; without the forwarding 5 fail); the driver and card RTL at `acc_split=32` are
exact with and without `rmw_reg` and overlap, and on a real Gemma 3 1B slice with a
two-term codebook (4 tests). What is left is the read (2.3-2.6 pJ a
term, the one-hot port and the stored bits it loads) and Stage B's rail on short rows.
Not counted: the clock tree, wires after placement, glitches. An SRAM macro was not
priced: the open_pdks package here carries no SRAM macro libraries.
