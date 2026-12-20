# Results since the submitted paper (2026-12-05)

The submitted paper (`paper/earlier/railnet_ieee_v2.tex`) ends with the whole Gemma 3 1B decode step
on the 12-tile card, the eight-wide layer unit and Qwen2.5-0.5B's linears. Since then the
following has been built and checked. Every line names its evidence tier and its claim in
`scripts/verify_all_claims.py`; none of it is in the paper. Nothing here has run on silicon or
a board.

## Built and checked bit for bit (SIMULATED)

| Result | Numbers | Claim |
|---|---|---|
| **A whole model with its KV cache in card memory.** Qwen2.5-0.5B-Instruct on the 12-tile card RTL, every key and value written to card memory and read back through the weights' one port (`CardMemory`) | two decode steps: hidden state and final norm 896 / 896 bits, top-8 and certified tokens the host's; 52,089,664 cycles a step against 52,079,728 with the cache on chip (+0.02 %) | CLM-109 |
| **Qwen3-0.6B wholly on the card RTL** (the Qwen3 layer program: SiLU, query / key head norms), KV cache in card memory | two decode steps: hidden state and final norm 1,024 / 1,024 bits, top-8 and certified tokens (15846, 315) the host's; 61.8 M cycles a step | CLM-111 |
| **One card-memory port for weights and KV cache**, the attention's reads first | Gemma 3 1B's attention over 512 keys: 1.016x its on-chip cycles with a beat-wide word and 64 beats asked ahead; a weight fetch asking every cycle costs it nothing | CLM-107 |
| **A local layer's attention walks only its window**, and its keys live in a ring in card memory | the host's bits at every length, the ring wrapped several times; MODELLED: one 24 GB HBM3 stack holds 47 sequences' caches at 32,768 tokens instead of 8 | CLM-102 (lanes / long context), CHANGELOG |
| **Prefill on the card**: a prompt's tokens B a weight pass | every position the host's token-by-token decode; MODELLED: time to first token of a 1,024-token prompt 6.2x shorter on the 12-tile card | CLM-105 |
| **K-split**: a long row summed in parts by several tiles, rounded once | one tile's bits at 2-4 parts; a whole token on a K-split layer card the host's | CLM-106 |
| **Layer units side by side** (`LayerSeqArray`): a batch's layer math not run one sequence after another; a prompt spread over the units | B = 2 on two units: the host's bits on the layer card (Amaranth, and Verilator with both units' caches in card memory); a prompt prefilled over two units | CLM-108 |

## Synthesized

| Result | Numbers | Claim |
|---|---|---|
| The attention unit on 16 lanes | 9.68 M LUT4 against 5.15 M on 8 lanes (1.88x) for 1.43x the keys a cycle | CLM-104 |
| **One weight's arithmetic, gate level** (Yosys CMOS gates, simulated on Gemma 3 1B's real weights, routes and activations; energy MODELLED as switched capacitance) | a Stage A term 3,084 transistors against 21,076 for a dense MAC as exact; per weight 0.41-0.63x that MAC's energy and 0.69-1.03x an inexact BF16 MAC's; by energy the best rail count is 128 on short rows, 256 on long ones. Memory not counted | CLM-112 |
| **A weight's energy with the rail accumulators** (standard-cell register file, read port and decoder simulated on real streams; flip-flops as constants) | 0.89-1.12x a dense MAC as exact, 1.6-2.0x an inexact BF16 MAC: the accumulators (51-60 % of the energy) take back the arithmetic gain. Weight memory traffic not counted | CLM-114 |
| **Accumulator width every compiled tensor needs** (an exact bound from the routes) | 44 bits cover all 2,125 tensors of the 11 models (the RTL builds 48); at 44 bits a weight's energy falls 6-7 %; a token in HBM at B = 1 0.78-0.80x a BF16 accelerator with two-term codebook entries | CLM-118 |
| **A decoded token's energy with memory** (MODELLED: gate-level compute + literature memory costs + RailNet's codebook lookups) | against an inexact BF16 accelerator: 0.73x with weights in DDR and 0.81-0.84x in HBM at B = 1; 1.10-1.35x with weights on chip or a batch of 64 | CLM-117 |
| **A small register file for each lane's busiest rails** (16-32 words beside the 256-word file) | 9-15 % less energy a weight; best 0.76-0.90x a dense MAC as exact, 1.36-1.58x an inexact BF16 MAC | CLM-116 |
| **A rail-grouped Stage A** (terms in rail order, no rail accumulators, activations gathered from a banked buffer) -- a negative result | 2-19 % less energy than the streaming form (the activation read costs what the accumulator read did), route stream +40-51 % (16.0-17.2 bits a weight) | CLM-115 |
| **Rails per tensor by energy** (`railnet compile --rails-policy energy`: 128 rails below 3,000 inputs a row) | 63 real tensors of three models lossless at 128 rails; SmolLM2-135M whole at 128 rails bit for bit end to end; arithmetic energy 1.43x -> 1.09x an inexact BF16 MAC, rail accumulators halved | CLM-113 |

## Modelled (4,096 tiles, 1 GHz assumed, one HBM3 stack)

| Result | Numbers | Source |
|---|---|---|
| Layer units, 64 sequences a pass, 256 keys | 1 unit 4,551 tok/s; 8 units **19,185** (4.2x); 16 units 24,905; at 4,096 keys four units reach the KV cache's bandwidth (7,713) -- **assuming every token's results return at once (8 words a cycle each), not built**; with the gather as built (8 a beat, token by token) 3,332 -> 7,548 (2.3x) | `results/main_design.json` `layer_units_4096_tiles` |
| A 4,096-token prompt's first token | 1,415 ms on one unit, 374 ms on eight (the same unbuilt result path) | `prefill_over_layer_units_4096_tiles` |
| Units at a logic budget | units of four attention lanes go further at 256 keys (8 x 4 lanes: 17,054 tok/s in 39 M LUT4; the 4-lane LUT4 interpolated, not synthesized; the same unbuilt result path) | `layer_units_cheapest` |

## Faults found and fixed on the way

- `CardMemory`'s expander passed a beat every other cycle (half the port's rate): found by
  measuring, a rate test now guards it (CLM-107).
- `LayerSeqArray` copied its ports without their initial values (`res_keep` started at 0): its
  own tests hung; the card, which drives the signal, had hidden it (CLM-108 notes).

## Still open

Gemma 3 1B's whole step with the cache in card memory (its checkpoint is an LFS object behind
the repository's move); the K-split card's FPGA timing; the 4-lane attention unit's synthesis;
two sequences of Qwen on two units at full scale (queued).
