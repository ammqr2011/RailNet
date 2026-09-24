# Compiler exact-stop: finding, fix and policy selection

**Date:** 2026-09-22 · **Scope:** `railnet/rails/_optimize.py: learn_basis` (BF16 rail-basis
learning) · **Experiments:** `research/experiments/18_*`, `19_*`, `20_*`

## Summary

* **Bug.** `learn_basis` has a loop exit labelled *"Full exact stop"*, meant to end basis
  learning once the basis is exact. It tested **greedy** route coverage, which on real Gemma3 1B
  tensors sits near half (e.g. 1,269 / 2,774 after 20 iterations) while the **exhaustive**
  search — the one `compile_tensor` actually enforces — is already complete. The exit never
  fired, so every compile ran all 300 iterations.
* **Fix.** At power-of-two iterations the best-so-far basis is finalized (on a copy) and
  checked with the exhaustive search. The default policy, `exact_stop="best"`, keeps the exact
  basis with the fewest route terms per weight within a **64-iteration refinement budget**;
  if nothing is exact by then it keeps searching up to `max_iters` (300) exactly as before.
  The budget bounds *refinement*, never the search for exactness, so **a rail count can never
  come out worse than with the old loop** (`exact_stop=False`, still available as
  `railnet compile --exact-stop off`).
* **Measured effect** (validation table below): never more rails than before, route cost
  within −5.3 % … +0.4 % of this host's own 300-iteration result, at a fraction of the time — e.g.
  `layers.0.self_attn.k_proj` in 524 s against the 31 m 16 s (1,876 s) measured for the same
  tensor with the old loop on this host, with **identical** route cost.
* **A hypothesis that did not survive.** Seven shipped tensors were compiled at 128 or 192
  rails. The obvious reading — that the loop drifted out of exactness and forced a needless
  escalation — is **refuted on this host**: the old loop compiles both tensors checked
  (`layers.3.self_attn.q_proj`, `layers.8.mlp.down_proj`) exactly at 96 rails here. The
  shipped escalations came from the machine the August artifact was compiled on; their cause
  is not established.

## How it was found — measure first

1. **First hypothesis, refuted.** Reading `_compile.py` suggested the route search was the
   bottleneck: `_route_value` re-converts the whole rail array to float64 on every call, and
   the 4-term search is ~87 M Python-loop iterations in the worst case. Measured on a real
   tensor with its learned basis, the route search takes **0.1 s** — every value finds a route
   early. Not the bottleneck.
2. **Profile of `learn_basis`** (20 iterations, `layers.0.self_attn.k_proj`): 75 % in
   `try_residual_repairs` (~230 greedy passes every second iteration), 22 % in the final
   exhaustive repair, the rest negligible. So cost scales with iteration count.
3. **How many iterations are needed?** A single iteration (3.3 s) already yields an
   exhaustively exact basis at 96 rails for that tensor. That exposed the greedy-vs-exhaustive
   mismatch in the loop's exit.

## Why the fastest policy is not the default

`exact_stop="first"` (return the first exact checkpoint) is by far the fastest — 0.6–4.3 % of
the old loop's time on the traced curves, i.e. roughly 20–170×; `k_proj`: 4.4 s against
1,876 s — but it costs route length. On the 8 sampled tensors compiled at the same rail
count as the shipped artifact, first-mode routes were **+1.6 … +20.0 % longer per weight**
(`results/learn_basis_exact_stop_first.json`) — i.e. that many more accumulate operations in
`rail_linear` and in a Stage-A gather. (On the 6 compiled at fewer rails than shipped the gap
is +10.7 … +35.9 %, but that mixes in the rail-count difference.) That is a throughput
regression, not an acceptable silent default. `first` stays available for fast iteration.

## Policy selection from traced curves (experiments 19 and 20)

Experiment 19 re-runs the **old** loop (`exact_stop=False`, 300 iterations) with a trace hook
that finalizes and records every power-of-two checkpoint without changing the result — so one
run gives both the old path's outcome on this host and the curve any stopping rule would pick
from. Experiment 20 replays candidate policies against the same recorded curves.

Route cost (terms per weight) and time as a share of the full traced run:

| policy | `0.down_proj` | `0.q_proj` | `8.down_proj` |
|---|---|---|---|
| old (all 300 iterations) | 2.434 · 100 % | 2.181 · 100 % | 2.598 · 100 % |
| first exact checkpoint | 2.539 · 4.3 % | 2.784 · 0.6 % | 2.639 · 2.2 % |
| best, patience 1 | 2.433 · 30 % | 2.784 · 1.4 % | 2.622 · 6.2 % |
| best, patience 2 | 2.433 · 57 % | 2.181 · 100 % | 2.460 · 52 % |
| best within 32 iterations | 2.433 · 18 % | 2.262 · 9.8 % | 2.460 · 14 % |
| **best within 64 iterations** | **2.433 · 30 %** | **2.191 · 14 %** | **2.460 · 24 %** |
| best over the whole run | 2.433 · 100 % | 2.181 · 100 % | 2.460 · 100 % |

Observations that drove the choice:

* **The curve flattens.** For `0.q_proj` the finalized basis is identical at 128, 256 and 300
  iterations; for `0.down_proj` from 64 on. Past that point the loop's best-so-far state stops
  changing, so the remaining iterations are pure cost.
* **The end state is not the best state.** `8.down_proj` reaches 2.460 at iteration 32 and
  ends at 2.598 — the old loop returns whatever it ends on. Keeping the best checkpoint is a
  quality gain (−5.3 %), independent of speed.
* **Exactness oscillates on hard tensors.** `8.down_proj` is exact at 2 and 4, not at 8, exact
  again from 16. A policy must never trade an exact checkpoint for a later non-exact one.
* **Patience rules are fragile**: patience 1 stops too early on `q_proj` (a plateau between
  iterations 1 and 2 precedes the real gains); patience 2 runs `q_proj` to the end. A fixed
  refinement budget is predictable and, at 64, is within 0.5 % of the best-over-everything
  result on all three curves.

## Validation of the default (experiment 18, `--mode best`)

Compiled through the real rail-escalation ladder that `compile_model` uses, sequentially on
this host; every result verified by decoding every weight against the checkpoint.
Baseline columns: the shipped (August, other-machine) artifact, and — where measured — this
host's own 300-iteration result.

<!-- VALIDATION_TABLE -->

## Hard tensors: the budget never limits exactness

`layers.17.mlp.gate_proj` is not exact at 96 rails at any checkpoint or at the end of 300
iterations, with either loop; it compiles at 128. Under the default policy it therefore runs
the full 300-iteration search at 96 — the same as before plus the checkpoint finalizations —
and escalates exactly as the old loop does. The refinement budget only applies once a basis
is exact.

## Equivalences pinned by tests

`tests/unit/test_route_exactness_properties.py`:

* a checkpoint result equals `learn_basis(max_iters=k, exact_stop=False)` for its checkpoint
  `k` (checkpoints leave no trace in the loop);
* a basis that never becomes exact is learned bit-identically to the old loop;
* `best` never has longer routes than `first`; a budget of 1 makes `best` equal `first`;
* the trace hook never changes the result.

## What is not claimed

* **14 of 182 tensors** were compiled with the new default — every layer-0 role plus all seven
  shipped-escalated tensors. The full model has not been recompiled with it.
* Timings are single-host and not from an isolated machine. The relative times in the policy
  table come from traced runs that shared the CPU with other jobs and include finalizations the
  old loop does not perform, so they somewhat **overstate** the old loop's cost; the validation
  table's absolute times are upper bounds (see its footnotes).
* The cause of the shipped artifact's rail escalations (platform numerics, library versions,
  or pre-cleanup code on the compiling machine) is unknown.
