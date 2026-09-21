# MEMORY AND STORAGE IN RAILNET

> **UPDATE 2026-09-15:** The "Route Map Compression" directive below is
> partially done. `railnet/artifacts/route_packing.py` replaces the
> `uint16`-per-weight route map (this doc's original claim, below) with a
> **compact per-tensor index bit-packed at `ceil(log2(unique_values))`
> bits/weight** — measured ~0.80× dense on the full Gemma3 1B checkpoint
> (was ~1.00×). This is **not** the RLE/low-rank/block-coherence ideas
> listed below — those target the route map's `O(N×M)` *spatial*
> structure and remain unimplemented; the shipped fix instead shrinks the
> *per-element bit-width* within that same `O(N×M)` layout. See
> `docs/research/ENGINEERING_RESEARCH_2026-09-15.md` §1 for the full
> measurement and decision record. The rest of this document (below)
> describes the state *before* that change and is kept for the historical
> reasoning behind the original bottleneck.

The defining characteristic of RailNet is the absolute removal of standard dense weight tensors from the runtime memory footprint.

## Storage Hierarchy

A conventional neural network stores an `(out_features, in_features)` matrix of parameters (e.g., in BF16 or FP32).
A compiled RailNet tensor abandons this entirely. Instead, the storage is partitioned into two components:

1. **The Shared Rails (O(1))**
   - A highly compressed dictionary of canonical weight values.
   - For a standard Gemma 1B dense layer, the RailNet configuration typically extracts exactly $N=96$ shared rails.
   - Storage Cost: 96 $\times$ 16 bits = 192 bytes.
   - This pool is completely disconnected from the dimensions of the layer.

2. **The Route Map (Topology)**
   - Replaces the dense matrix with an integer mapping.
   - For every element $(i, j)$ in the dense matrix, RailNet stores the *index* of the route that corresponds to the linear combination of rails required to reconstruct that parameter.
   - **Superseded (2026-09-21):** route IDs used to be the raw `uint16` BF16 bit pattern, which is why the map cost a flat 16 bits/weight and did not compress. They are now a **compact per-tensor index** (`0..K-1`, `K` = distinct values the tensor actually uses) **bit-packed at $\lceil \log_2 K \rceil$ bits/weight** — measured on the real Gemma3 1B artifact: 12 bits for 110 of 182 tensors, 13 bits for the other 72 (`railnet/artifacts/route_packing.py`).

## The Primary Bottleneck: Route Map Dominance

The topology/routing map still dominates, but it is now measured rather than estimated. Across the full 182-tensor Gemma3 1B artifact (`results/compact_migration_verification.json`):

| Component | Bytes | Share |
|---|---:|---:|
| Route maps (bit-packed indices) | 1,118,306,304 | 92.6% |
| Rails + routing tables, as `indent=2` JSON on disk | 89,755,920 | 7.4% |
| *…the same routing tables packed binary* | *1,758,186* | *0.2%* |
| Dense BF16 tensors this replaces | 1,395,523,584 | — |

So the map is **0.801×** dense on its own, **0.803×** with a binary routing table, and **0.866×** as the directory physically exists today. The earlier ">99%" figure was of the right order but was never measured; the JSON overhead it ignored is the difference between 0.803× and 0.866×.

Because RailNet still maps dense matrices to per-element index maps, the complexity of a compiled tensor remains $O(N \times M)$ — compaction lowered the constant (16 bits/weight → 12–13), not the exponent. The *unique values* (the model's entropy) are condensed into 96 rails; the *spatial distribution* is not.

### Active Research Directives

1. **Route Map Compression**: the $O(N \times M)$ map is still the ceiling. Entropy coding would reach a theoretical **0.654×** but decodes poorly in parallel hardware (see `docs/research/ENGINEERING_RESEARCH_2026-09-15.md` §1, §6). Other strategies:
   - Run-length encoding (RLE) for repeated routes.
   - Low-rank factorization of the routing table.
   - Spatially coherent block assignment.
2. **Artifact Serialization**: moving the rails + routing table from `JSON` to `.rnmodel` binary is now a **quantified** win, not a hunch: **89.8 MB → 1.76 MB, a 51× reduction**, taking the on-disk artifact from 0.866× to 0.803× dense. The route maps are already binary `.npy`, so this is the only remaining stringified-integer overhead.

## Runtime Memory Footprint (Honest Reporting)

RailNet implements strict `MemoryBudget` checking to assert the reality of its memory consumption:

```python
from railnet.storage.memory import MemoryBudget

budget = MemoryBudget(out_features, in_features)
budget.assert_compliance(dense_active=False, route_map_type="uint16", rails=96)
# Returns honest structural byte counts for the compiled artifact
report = budget.get_honest_report()
```

If the dense parameters are accidentally materialized in the runtime execution path, the `MemoryBudget` assertion will fail, preventing false claims about RailNet's memory efficiency.
