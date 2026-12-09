# RailNet hardware research

Status: **RESEARCH / no silicon.** Nothing here is a decision. The point of
this directory is to answer, with measurements, whether the FPGA program
(`RailNet-256HX`, roadmap Phase 8+) is worth starting.

## What is measured (Gemma3 1B, real compile)

| Question | Tool | Result |
|---|---|---|
| Does the route map compress? | `railnet.analysis.route_compression` / `routing_storage.md` | **No meaningful win.** Best lossless ≈ 0.79× dense; per-block palette and RLE are *worse* than dense. The route map is ~`log2(unique_routes)` ≈ 12 bits of real entropy per element with little spatial structure. |
| Does the compute drop? | `railnet.analysis.compute_cost` / `compute_throughput.md` | **Multiplies −(1 − 256/K) per row of K inputs: −61 % to −76 % on the small models measured, −83 % Gemma 3 1B, −95 to −97.5 % at 7B-70B (`results/mul_reduction_by_model.json`); adds ~2.1-2.5×, weight memory ×1.0.** The older "−93.6 %" does not match the current 256-rail Gemma 3 1B. RailNet turns a balanced mul/add workload into a mostly-add one. Not a speedup by itself. |
| What is the trade worth in energy? | `research/gate_level_energy_ab.py` / `gate_level_energy.md` (CLM-112) | **Arithmetic energy a weight, gate level (Yosys CMOS gates, simulated on real Gemma 3 1B weights, routes and activations): 0.41-0.63× a dense MAC as exact as RailNet, 0.69-1.03× an inexact BF16 MAC** (long / short row). A Stage A term is 3,084 transistors against 21,076 for the exact MAC; one Stage B rail costs 7-8 terms, so by energy the best rail count is 128 on short rows and 256 on long ones (not 1,024). MODELLED: whole models 0.38-0.87× the exact MAC; against BF16 above 1× below ~1B parameters. Not counted: the Stage A accumulator SRAM traffic (~1.9 × 96 bits a weight). |
| And with the accumulators? | `research/gate_level_memory_ab.py` / `gate_level_energy.md` (CLM-114) | **Level with an exact dense MAC, not below it.** Stage A's rail accumulators as a standard-cell register file (read port and decoder simulated on real streams, flip-flops as constants): a term costs 1.6x its adder with the accumulator; per weight 0.89-1.12x the exact dense MAC, 1.6-2.0x an inexact BF16 MAC; accumulators 51-60 % of the energy. Weight memory traffic (11.39 against 16 bits) is not counted. Lever: grouping a row's terms by rail, 8-43x fewer accumulator accesses. |
| Can the accumulators be removed? | `research/gate_level_gather_ab.py` / `gate_level_energy.md` (CLM-115) | **Yes, but it does not pay.** Terms in rail order need no rail accumulators, but each term then reads its activation at a random address, which costs as much: 2-19 % less energy, and the route stream grows 40-51 % (16.0-17.2 bits a weight). The per-term floor (wide random read + adder + clocked register) is what has to come down. |
| How wide must the accumulators be? | `research/accumulator_width.py` / `gate_level_energy.md` (CLM-118) | **44 bits for every tensor of the 11 models** (the RTL builds 48; an exact bound from the routes). At 44 bits a weight's energy falls 6-7 %: down_proj 0.71x an exact dense MAC, 1.28x BF16. With two-term codebook entries, a token in HBM at B = 1 is 0.78-0.80x a BF16 accelerator, on chip 0.99-1.17x. The compiler records each tensor's width. |
| And a whole token, memory included? | `research/energy_per_token.py` / `gate_level_energy.md` (CLM-117, MODELLED) | **Cheaper where decoding is memory-bound.** With weight reads (16 / 11.39 bits) and RailNet's 30-bit codebook lookup a weight counted at literature costs: 0.73x a BF16 accelerator with weights in DDR and 0.81-0.84x in HBM at B = 1; 1.10-1.35x with weights on chip or B = 64. Cheaper than a dense design as exact in every off-chip case. |
| A small file for the busiest rails? | `research/gate_level_memory_ab.py --hot N` / `gate_level_energy.md` (CLM-116) | **9-15 % less.** Each lane's 16-32 busiest rails in a separate small register file take 50-94 % of the terms. Best: 0.76-0.90x a dense MAC as exact, 1.36-1.58x an inexact BF16 MAC. Saturates at N = 16-32. |
| How many rails a tensor, by energy? | `research/rail_choice_energy.py` / `gate_level_energy.md` (CLM-113) | **128 rails below ~3,000 inputs a row.** 63 real tensors of three models all lossless at 128 rails, 128 the cheaper for 62. `railnet compile --rails-policy energy`: SmolLM2-135M whole at 128 rails runs bit for bit, energy 0.86x -> 0.65x the exact dense MAC (1.43x -> 1.09x BF16), rail accumulators halved, terms a weight 1.85 -> 2.13. |
| Does the FPGA datapath favour it? | `railnet.analysis.fpga` / `fpga_resource_model.md` | At matched throughput: **~12× fewer DSPs, ~2.4× more LUT** (analytical). Favourable on a DSP-bound device — *if* stage A's gather is cheap (unmodelled). |
| Is the graph correct? | `research/crosscheck_hf.py` | RailNet dense path matches HuggingFace Gemma3 (argmax + greedy identical, cosine 0.99999996). rail ≡ dense is separately proven. |

## The FPGA case, stated honestly

RailNet does **not** win on weight storage and does **not** win on total
arithmetic or memory bandwidth. The only lever is:

> On an FPGA, hard multipliers (DSP48) are a scarce fixed resource and adders
> are cheap LUT fabric. Trading ~15× fewer multiplies for ~2.5× more adds could
> fit many more linears per device — *if* the routing/gather fabric is cheap.

That "if" is open problem #3 and it needs RTL, not analysis:

- routing fabric area/power/latency vs a dense MAC array (`routing_storage.md`
  shows the *bits* are ~dense, so the fabric must earn its place on PPA)
- accumulator width + reduction-tree depth + the deterministic-order constraint
  (`accumulator.md`)
- gather / index-decode cost for the sign-weighted accumulation (unmodelled)
- rail-value storage + the routing-table lookup (`rail_primitive.md`)
- shared-multiplier count sweep 8/16/32/64/128/256 + time-mux (§22, §54)

## Decision (ADR 0001): path B

Route-map compression is **dead** for normally-trained weights — a 16×16 block
touches 56–67 of 96 rails (no locality); structured routing costs ≈ 2× dense.
So the route-id map is stored **dense in rewritable NVM**, and RailNet's value
is entirely the ~12× smaller compute tile.

## Recommended next steps

1. **RTL sketch of stage A** for one small tile (64×64) — the sign-weighted
   gather is the one unmodelled cost and the gate for the whole ASIC path. Real
   LUT / FF / Fmax, verified against `railnet.verification`. If it is not
   clearly cheaper than a dense MAC array → fall back to option C.
2. **ReRAM / MRAM density + endurance scan** — size the route-id NVM for a 1B
   model (`reprogrammable_weight_in_silicon.md`).
3. **Parallel research: train in the rail basis** — the only route back to a
   storage win (`docs/adr/0001`, parallel bet). nanoGPT-class prototype:
   constrain weights to `Σ sign·rail` during training + a route-map
   compressibility regulariser; measure natural route-map entropy vs baseline.
4. Then a full Phase-1 RTL block (`rail_bank` + stage A + stage B) for one tile.

Still do **not** pick a board, write PCIe/DMA, or open GDSII discussions before
step 1 gives a real gather cost.
