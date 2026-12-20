# Shared activation sums: compiling Stage A's additions

## The idea

With weights as signed sums of at most three rails, Stage A has no weight multiplications:
output *j*'s partial sum for rail *r* is G<sub>jr</sub> = Σ<sub>i</sub> c<sub>ijr</sub> x<sub>i</sub>
with every c<sub>ijr</sub> ∈ {−1, 0, +1}. The x<sub>i</sub> are 32-bit block-fixed integers,
so the sum is associative: any grouping gives the same G<sub>jr</sub>, bit for bit. When a pair
of terms (x<sub>a</sub>, s·x<sub>b</sub>) occurs in many (row, rail) groups, the pair sum
v = x<sub>a</sub> + s·x<sub>b</sub> (a *virtual input*) can be formed once per token and used
in each of those groups in place of two terms. Pairs of virtual inputs pair again (levels).
A floating-point runtime cannot regroup its sums like this without changing its rounding.

Stage B and every G<sub>jr</sub> are unchanged, so the accumulators need no extra width: each
still sums the same multiset of activations.

| Piece | File |
|---|---|
| Compiler pass (greedy matching, levels, pair budget), exact int64 reference | `railnet/compiler/shared_sums.py` |
| Native kernel (virtual inputs, Stage A over a CSR of groups, exact 128-bit Stage B) | `railnet/csrc/shared_sums.c`, `railnet/runtime/shared_sums_kernel.py` |
| Tests: same G as the plain terms and as a dense integer matrix, same bits as `exact_tile_row`, extreme activations, budgets, native = reference | `tests/unit/test_shared_sums.py` (15 tests) |
| Counts on real tensors | `research/shared_sums_study.py` → `results/shared_sums_qwen2_5_0_5b_layer0_attn.json` |
| Timing | `research/shared_sums_kernel_bench.py` → `results/shared_sums_kernel_qwen2_5_0_5b_layer0.json` |

## Additions counted (MEASURED as operation counts)

Qwen2.5-0.5B, layer 0, the attention projections. Additions per token: one per accumulator term
plus one per virtual input. In every case, the shared program's G and the float32 outputs were
identical to the plain terms' on random activations.

| Tensor | Shape | Adds/weight before | After | Reduction | Virtual inputs | 10 % / 20 % / 40 % of them |
|---|---|---|---|---|---|---|
| q_proj | 896 × 896 | 1.881 | 1.154 | 38.6 % | 124,347 | 20.1 / 26.7 / 32.3 % |
| k_proj | 128 × 896 | 1.828 | 1.292 | 29.3 % | 25,383 | 11.4 / 16.2 / 20.5 % |
| v_proj | 128 × 896 | 1.807 | 1.305 | 27.8 % | 24,435 | 10.2 / 14.9 / 19.4 % |
| o_proj | 896 × 896 | 1.873 | 1.159 | 38.1 % | 127,730 | 19.6 / 26.1 / 31.5 % |
| **All four** | | **1.869** | **1.174** | **37.2 %** | | |

## Time on a CPU (MEASURED), and size

The same C kernel runs both programs on one core (Xeon @ 2.30 GHz, L1d 48 KB, L2 2 MB per
core). Stage A of the four tensors, with the speedup of the shared program over the plain terms.
A single-threaded test run used another core during these measurements, and the unbudgeted program's
figure at 8 tokens was 1.21× in one run and 1.00× in another.

| Virtual inputs per tensor | Adds removed | 1 token | 8 tokens | 32 tokens |
|---|---|---|---|---|
| 1,000 | 3.9 % | 1.01× | 1.04× | 1.06× |
| 4,000 | 10.8 % | 1.02× | 1.12× | 1.04× |
| 16,000 | 22.4 % | 1.03× | 1.16× | 0.91× |
| all (~125 k for q/o) | 37.2 % | 0.82–0.86× | 1.00–1.21× | 0.60× |

The CPU does not get faster with fewer additions: the plain loop gathers from 896 inputs that sit
in L1, while the shared one gathers from up to ~125 k items (1 MB per token, 32 MB at 32 tokens).
The time follows the working set, not the add count.

The program is also larger than what the card stores today. In a packed form (per term an item
index and a sign, per group its rail and count, per virtual input two indices and a sign), the four
tensors need 6.0 MB as shared programs and 5.3 MB as plain term lists. The route-id map the card
uses needs 2.9 MB. Either way the card holds its weights, the larger program costs:

- **Streamed weights:** a 2.07× larger weight stream costs more than the 37 % of additions it saves.
- **Resident weights (the paper's design point):** each tile's weight SRAM, already 400–510 mm² at
  5–7 nm for the whole card, would grow by about the same factor, and long contexts are bound by the
  layer unit's attention cycles there (34 / 52 / 81 % of a token's cycles at 256 / 4,096 / 32,768
  keys), not by Stage A.

## Where it stands

- **Shown:** exact regrouping of Stage A with 37 % fewer additions on real tensors, in a tested
  compiler pass and kernel.
- **Not shown:** a speedup. It is not a CPU win, and not a win for a card that streams its weights
  or holds them in SRAM at the program's size. It could pay only with a small pair budget that fits
  next to the route-id map (a few thousand virtual inputs per tensor remove 4-11 % of the
  additions), in a tile whose Stage A additions dominate its energy. That case needs a term-stream
  tile in RTL, and no such tile has been built.
