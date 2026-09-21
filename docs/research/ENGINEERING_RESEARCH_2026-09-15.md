# RailNet — Research & Technical Development Pass (2026-09-15)

Research-engineer pass toward RailNet's long-term goal: a configurable AI
accelerator where hardware rules stay fixed and per-model rail values +
routing are software-loaded. Method: `Inspect → Research → Evaluate →
Prototype → Benchmark → Document`. Every claim below is either (a) measured
on the real Gemma3 1B checkpoint / real code in this repo, or (b) cited to
a real, checked source. Nothing is invented.

---

## 0. Current state (verified against code, not docs)

- **Representation**: BF16 weight → shared "rails" (≤96 per tensor, scalar
  BF16 values) + a per-weight signed route (≤4 rail indices with signs),
  looked up by the weight's own 16-bit BF16 bit pattern
  (`railnet/compiler/compiler.py`: `route_ids=bits_raw`).
- **Proven exact** end-to-end on the real Gemma3 1B checkpoint: 182/182
  tensors, 262,144/262,144 logit bits, `--backend numpy` (float64
  reference). `results/gemma_repro.json`.
- **Compute reduction**: ≥93.31% of multiplications collapse into shared
  per-rail accumulation (`railnet/analysis`).
- **Storage**: measured today at parity with dense (`current_vs_dense_ratio
  = 1.003` over the full 182-tensor, 697.76M-weight model — see §1 below).
  The route table is keyed by the *raw* 16-bit pattern, so every weight
  costs a full 16 bits regardless of how many distinct values the tensor
  actually uses. This is the single biggest open gap in the "efficient
  representation" claim, and the primary target of this research pass.
- **Hardware**: RTL simulated (Amaranth), 462/462 tests pass. One real
  sky130 ASIC P&R run (1-tile, SRAM-macro route table) completed
  end-to-end: routing-congestion hypothesis confirmed (0 TritonRoute
  violations), DRC/LVS not yet clean (`CLM-17`, `results/sky130_sram_1tile_pnr.json`).
  No FPGA/ASIC has been fabricated; all hardware evidence is simulation or
  EDA-tool P&R output.
- **Runtime**: `auto` backend (fp32, default) has a real, now-quantified
  precision gap vs the fp64 reference (`CLM-18`); `--backend cpp --precision
  fp64` closes it to ~1 ULP and is reachable from the CLI.

---

## 1. Flagship finding: route-table storage is uncompressed by construction, and this is fixable losslessly

### Research result

- **Fikir/teknoloji**: Compact per-tensor route indexing (bit-packed
  local codebook index instead of the global 16-bit BF16 pattern).
- **Kaynak**: Classical vector-quantization compression pipeline — Han,
  Mao, Dally, *"Deep Compression: Compressing Deep Neural Networks with
  Pruning, Trained Quantization and Huffman Coding,"* ICLR 2016
  ([arXiv:1510.00149](https://arxiv.org/abs/1510.00149)) — pruning +
  quantization + entropy-coded codebook indices, 35-49× compression with
  no accuracy loss on AlexNet/VGG. RailNet already has the "quantization"
  step (rail decomposition); it was missing the "compact index" step.
- **Ne problemi çözüyor?**: RailNet's `route_ids` stores the tensor's raw
  16-bit BF16 bit pattern per weight, because the routing table is keyed
  by that same pattern (`term_rail[route_ids[i]]` indexing directly into a
  hardcoded 65,536-row table, `railnet/kernel.py: rows = 65_536`). A real
  tensor uses far fewer distinct values than 65,536.
- **RailNet ile ilişkisi**: Direct architectural completion, not a new
  idea bolted on — RailNet already computes the exact information needed
  (the routing table); it just isn't using a compact index into it.
- **Mevcut mimariye etkisi**: Isolated to the artifact write/read path.
  The hot-path kernels (`rail_linear`, `cpp_rail_linear`, `numba_rail_linear`)
  index `term_rail[route_ids[i]]` today and would do the *exact same thing*
  against a smaller table — no kernel-logic change needed, only smaller
  arrays.
- **Teknik avantajı**: Real, **lossless** compression (measured below),
  *and* a runtime-memory win: the term tables are currently always
  allocated at 65,536 rows regardless of how many routes a tensor actually
  uses (`self.term_rail = np.zeros((65_536, mt), ...)` unconditionally) —
  compact indexing shrinks this to the tensor's real route count too.
- **Teknik dezavantajı**: Unpacking costs real time at model-load time
  (measured below: ~1.2s for the model's single largest tensor). This is a
  one-time cost per load, not per-inference, but it is not free and needs
  profiling across the whole model before being made the default.
- **Uygulama zorluğu**: Low-to-moderate. Compiler side: remap + pack
  (isolated, done — see below). Loader side: unpack + size the term
  tables to the tensor's real route count instead of 65,536 (not yet
  wired in). C++/Numba kernels: **unchanged** — they just receive a
  smaller `term_rail` array and the same `route_ids` semantics
  (an index into that array).
- **Donanım açısından etkisi**: Positive on both counts that matter for
  the accelerator vision — smaller per-weight route index (fewer SRAM
  bits per entry in the route-table macro already being prototyped in
  `hardware/asic/`) and a smaller total table size to place.
- **Yazılım açısından etkisi**: New compiler pass (build compact table +
  pack), and the artifact reader needs a small extra unpack step. Backward
  compatible in principle (old un-packed artifacts can still be read by
  keeping the existing path as a fallback).
- **Gerçekten değer katıyor mu?**: Yes — it is the only concrete route to
  storage compression RailNet currently lacks, it is provably lossless,
  and the real end-to-end measurement below is large.

### Karar: **Implement Now** — **shipped.** Wired into `compile_model()`/`CompiledTensor`/`RailNetModel` this pass (see §1a below); `main`'s BF16 compile path now produces compact-encoded artifacts by default.

### Real measurement (not projected)

`research/experiments/17_compact_route_indexing.py`, run against the real
compiled Gemma3 1B artifact (`compiled/`, 182/182 PASS tensors,
697,761,792 weights), output saved to
`results/route_compression_experiment.json`:

| Scheme | Bytes | Ratio vs dense |
|---|---:|---:|
| Dense BF16 (baseline) | 1,395,523,584 | 1.000× |
| RailNet today (raw 16-bit key per weight) | 1,399,647,927 | 1.003× |
| **Compact bit-packed index (lossless)** | **1,121,056,621** | **0.803×** |
| Entropy-coded lower bound (Huffman-style, theoretical) | 913,132,136 | 0.654× |

Compact indexing alone: **19.9% smaller than RailNet's current scheme,
19.7% smaller than dense** — the first time this architecture would
actually beat dense storage, not just match it. The entropy-coded bound
(not implemented — route usage is measurably non-uniform, e.g. down_proj:
4,756 unique values but entropy of only ~11.4 bits vs the 13-bit compact
index) shows real headroom for a second pass if this is prioritized later.

### Prototype built and tested this pass

`railnet/artifacts/route_packing.py` — vectorized (numpy, no per-element
Python loop) bit-pack/unpack for compact route indices, with
`tests/unit/test_route_packing.py` (15 tests, all passing): round-trip
exactness across bit widths 1-16, rejection of out-of-range values, empty
arrays, and an end-to-end test asserting the measured ~19% savings
direction holds. Measured on the model's single largest tensor
(`down_proj`, 7,962,624 weights): remap 3.3s, pack 1.9s, unpack 1.2s,
18.7% real savings — consistent with the full-model figure above.

### §1a. Full pipeline integration — done

Wired into the real production path on `feature/compact-route-indexing`:

- `railnet/compiler/model.py`: `compile_model()` now compact-remaps and
  bit-packs every BF16 tensor's routes before writing (`_compact_route_encoding`,
  `pack_route_ids`); the per-tensor manifest entry records the actual
  `route_bit_width` used. `--resume` and `verify_compiled()` both updated
  to validate the packed format correctly (a bare `np.load(...).shape ==
  tensor_shape` check, which is what both used before, is meaningless
  against a 1-D packed-byte array).
- `railnet/kernel.py`: `CompiledTensor` sizes its `term_rail`/`term_sign`/
  `term_active` tables to the tensor's real route count (detected via
  `metadata.route_encoding == "compact"`) instead of always allocating
  65,536 rows regardless of how many are used — a second, independent win
  this integration surfaces: **runtime memory for the route tables also
  shrinks**, not just on-disk artifact size.
- `railnet/runtime/transformer.py`: `RailNetModel._load_layer_linears`
  unpacks via the new shared `railnet.artifacts.route_packing.load_route_ids()`
  helper before constructing each `CompiledTensor`.
- Three consumers that read `.routeids.npy` directly and would otherwise
  have silently misread packed bytes as raw route ids were found and fixed
  to use the same shared loader: `railnet/analysis/compute.py` (`railnet
  cost`'s compute-cost model), `railnet/analysis/fpga.py` (the FPGA
  resource-sizing model — this one had a stale 2-argument call to the
  now-3-argument `_avg_terms` that would have crashed outright), and
  `railnet/analysis/route_compression.py` (the route-map compression study
  script). `railnet/analysis/cost.py`'s `tensor_cost()` — the function
  behind the README's own "~1.23× dense" honesty claim — updated to report
  the *actual* stored width per tensor instead of assuming a fixed 16 bits;
  its docstring and the `representation_cost()` note text updated to match.
- **Decisive correctness proof**: `tests/unit/test_compact_route_encoding.py::test_compact_encoding_is_bit_identical_to_legacy_encoding`
  compiles the same tensor two ways — through `compile_model()` (compact)
  and directly through `RailNetCompiler.compile_tensor()` (legacy raw-bit-
  pattern routes, bypassing compaction) — and asserts `rail_linear()`
  gives bit-identical output both ways (`np.testing.assert_array_equal`,
  no tolerance). This isolates the compaction from the unrelated
  BLAS-vs-bincount summation-order noise (~1e-16) that a naive
  rail-vs-dense comparison would otherwise show and could be mistaken for
  a real discrepancy.
- 471+ tests pass on the feature branch (full suite + 8 new integration
  tests + 1 new compute-cost unit test), including every existing
  exactness test un-modified except one (`test_representation_cost_is_honest`,
  updated because it explicitly asserted the *old*, now-fixed "no
  compression" behavior as a fact — see its updated docstring in
  `tests/exactness/test_end_to_end_runtime.py`).
- **Not yet done**: profiling total model-load unpack-time overhead across
  a full real 182-tensor model (measured so far only per-tensor, e.g.
  ~1.2s for the single largest tensor, `down_proj`, 7.96M weights) — worth
  doing before this is presented as "no user-visible cost," though it is a
  one-time-per-load cost, not a per-inference one.

---

## 2. RailNet-specific design questions (Section B) — answered from real measured data, not speculation

**Rail count vs. model capacity**: Already measured this session (not new
to this pass) — 89/182 tensors need >96 rails at BF16 (escalates to
128-192), confirming rail count is a per-tensor exactness knob, not a
fixed architectural constant. This pass's new data point: 96 rails cover
enough of the ~2,700-4,800-unique-value space per tensor that ≤4-term
signed combinations reach exact coverage for most tensors — i.e. the
*combinatorial* capacity (`C(96,≤4)` × 2 signs ≈ tens of millions of
representable combinations) is never the bottleneck; *which* combinations
get learned is.

**Weight → rail mapping algorithm**: Currently coordinate-descent
per-tensor (`railnet/rails/_optimize.py`). The session's own prior
negative result stands and is directly relevant here: a *joint*
optimization across the whole model's pooled unique-value set performed
*worse* (56.7% coverage) than reusing one tensor's already-learned basis
on others (99.1-100%). Combined with this pass's AQLM comparison (§3
below), the likely explanation is that RailNet's per-tensor basis is
already closer to a local optimum than a naively-pooled global search
can find with plain coordinate descent — a global basis is still an open,
worthwhile problem, but it needs a smarter optimizer (e.g. the AQLM paper's
own learned-codebook procedure), not just more pooled data.

**Multiple rails used together**: Already the core mechanism (≤4-term
signed sums). No change recommended — this is RailNet's actual point of
differentiation from single-codeword quantization (see §3).

**Layer/block-specific rail topology**: Not implemented. Real opportunity,
low risk: MLP tensors (`gate/up/down_proj`) and attention tensors
(`q/k/v/o_proj`) already show visibly different unique-value counts and
rail requirements in the manifest — a per-role (not just per-tensor) rail
budget could reduce compile time and rail-table size without touching
exactness. **Prototype First** — cheap to test (bucket the existing
per-tensor stats by role, no new math).

**Shared codebook + sparse residual**: This *is* what RailNet already is,
described in the vocabulary of §3's literature — worth stating explicitly
in the architecture docs as the formal name for what's being done (helps
outside readers place RailNet against known techniques instantly).

---

## 3. How RailNet differs from AQLM/QuIP#/SqueezeLLM — the actual technical differentiator

Research result:

- **Fikir/teknoloji**: AQLM (Additive Quantization of LLM Weights) —
  Egiazarian et al., *"Extreme Compression of Large Language Models via
  Additive Quantization,"* ICML 2024
  ([arXiv:2401.06118](https://arxiv.org/abs/2401.06118)); QuIP# (lattice
  codebooks, [arXiv:2402.04396](https://arxiv.org/pdf/2402.04396));
  SqueezeLLM (Fisher-weighted k-means,
  [arXiv:2306.07629](https://arxiv.org/pdf/2306.07629)).
- **Ne problemi çözüyor?**: Same surface problem as RailNet — represent
  each weight as a sum of a small number of codewords drawn from learned
  codebooks (AQLM: "the weight matrix is split into groups... each group
  approximated by the sum of M vectors, each selected from a learned
  codebook"). This is structurally the closest published work to RailNet's
  rail+routing scheme found in this search.
- **RailNet ile ilişkisi / farkı**: AQLM's codebooks hold **vectors**
  (8-dimensional groups of weights, up to 1MiB per codebook — too large
  for a GPU's L1 cache per the search results above) and are optimized to
  minimize a GPU dequantize-then-matmul objective; the compressed form is
  decompressed back to dense before any real arithmetic happens. RailNet's
  rails are **scalars**, shared across the *entire* tensor (not per-group
  codebooks), and the routing is not decompressed before compute — the
  shared rail values are the actual multiplicands in the accumulation
  (`railnet/kernel.py: rail_linear`). This is the real, defensible
  differentiator: **AQLM/QuIP#/SqueezeLLM are storage/bandwidth
  compression schemes for GPUs that still do dense floating-point matmul
  after dequantization. RailNet restructures the compute itself** — the
  ≥93% multiply reduction is a compute-hardware property, not a
  storage-decompression side effect. Neither AQLM nor QuIP# claims or
  measures a multiply-count reduction; that axis doesn't exist for them
  because their target is a GPU tensor core, not a custom shared-multiply
  fabric.
- **Mevcut mimariye etkisi**: None required — this is a positioning/
  differentiation finding, not an implementation change. It directly
  answers the user's question "RailNet'i sıradan weight sharing /
  quantization yaklaşımından teknik olarak nasıl ayırabiliriz?" (§8, Q2)
  with a citable, specific answer instead of a vague one.
- **Karar**: N/A (analysis, not an implementation candidate) — but
  **the vocabulary should be adopted**: RailNet's own docs should describe
  it explicitly as "scalar, compute-fused additive quantization" so a
  reader who knows AQLM/QuIP# immediately understands both the similarity
  and the one sentence that matters (compute-fused, not just storage).

---

## 4. Accelerator/hardware architecture landscape (Section C/E) — what transfers, what doesn't

| Architecture | Source | Relevant idea | RailNet fit |
|---|---|---|---|
| **Groq LPU** | [Architecture write-up](https://blog.codingconfessions.com/p/groq-lpu-design), [Groq blog](https://groq.com/blog/the-groq-lpu-explained) | Fully static, compiler-scheduled dataflow — "no branch predictors, no cache controllers, no out-of-order execution logic," every cycle is scheduled at compile time. | **Directly validates RailNet's existing direction.** RailNet's routing metadata is *already* fully static/compile-time. The concrete, missing abstraction this suggests (answers §8 Q6): a cycle-accurate static schedule generated by the compiler for how rail values move to compute units — RailNet has the static *data* (routes) but not yet a static *schedule* for the hardware pipeline. **Research Track** — valuable, but needs the RTL pipeline to mature further first. |
| **d-Matrix Corsair** | [Hot Chips 2025 deck](https://www.d-matrix.ai/wp-content/uploads/2025/10/hc2025.dmatrix.SudeepBhoja.v01.pdf), [announcement](https://www.d-matrix.ai/announcements/d-matrix-unveils-corsair-the-worlds-most-efficient-ai-computing-platform-for-inference-in-datacenters/) | Digital in-memory computing — multiplier integrated directly into the SRAM bit cell, 2GB on-chip SRAM at ~150TB/s. | Interesting long-term direction for RailNet's rail-storage SRAM macros (compute-in-memory instead of separate SRAM + ALU), but this is custom bit-cell design — a foundry-level undertaking far beyond RailNet's current stage. **Reject for now / Research Track for the 10+-year horizon**, not a near-term item. |
| **Sparse/structured-sparsity accelerators** | [Survey, 2025](https://arxiv.org/html/2512.23914) | Hardware-software co-design for sparsity: "compilers that perform fusion and layout transformations, kernels and dataflows that exploit tensorization, tiling, and locality." | RailNet's routing (≤4-of-96 rails per weight) *is* a form of extreme structured sparsity in "rail-selection space." The survey's finding that unstructured sparsity reaches higher ratios but structured sparsity is what's actually hardware-efficient directly supports RailNet's existing scalar/structured design choice over a more "flexible" but hardware-hostile alternative. Confirms the current direction is right; no action needed. |
| **CGRA (coarse-grained reconfigurable arrays)** | [CGRA overview, EmergentMind](https://www.emergentmind.com/topics/coarse-grained-reconfigurable-arrays-cgras); [Canal interconnect generator, arXiv](https://arxiv.org/pdf/2211.17207) | "A CGRA is essentially an array of word-level processing elements connected via on-chip interconnect, where both the processing elements and the interconnect can be reconfigured per cycle" — explicitly positioned in the literature as bridging "efficient but inflexible domain-specific accelerators and flexible but inefficient general-purpose processors." | **This is the closest published hardware *category* to RailNet's own stated goal** (fixed hardware rules, per-model software-loaded configuration) — closer in spirit than any of the fixed-dataflow accelerators above. The concrete transferable idea: CGRAs configure *per-cycle* interconnect from on-chip configuration memory — RailNet's routing table is architecturally the same kind of object (a per-weight configuration read from on-chip memory that steers which rail feeds which accumulator), just not yet framed or generalized as a CGRA-style reconfigurable interconnect. **Research Track** — real conceptual fit, but adopting CGRA-style per-cycle reconfigurable interconnect is a bigger hardware redesign than RailNet's current RTL maturity justifies; worth revisiting once the 1-tile ASIC signoff work (CLM-17) is closed out. |

---

## 5. Compiler/runtime abstractions (Section D)

Answering §8 Q7 directly (which abstractions are missing for the
simulator→FPGA/ASIC path): the compiler already has the right *artifact*
abstraction (`manifest.json` + per-tensor rails/routes, hardware-rule-
independent). What's missing, in priority order:

1. **A static execution schedule**, per the Groq comparison above — not
   yet needed at the current RTL maturity, but will be the actual blocker
   once multi-tile timing needs to be compiler-generated rather than
   hand-written in `hardware/rtl/`.
2. **A route-table memory layout abstraction** that the compact-indexing
   work (§1) starts to require: today the compiler assumes a fixed
   65,536-row table 1:1 with hardware; a compact table needs the compiler
   to also emit *how large* the hardware route memory must be per tensor,
   which doesn't exist as a concept yet.
3. **Nothing found that looks like a wrong decision that would lock out
   future hardware** (answering §8 Q7's second half) — the biggest latent
   risk is exactly the fixed-65,536-row assumption in `railnet/kernel.py`,
   which this pass's prototype (§1) already shows is both a storage *and*
   a hardware sizing problem with the same fix.

---

## 6. Rejected / out-of-scope ideas, with reasons

Per the instruction to be critical rather than exhaustively "interesting":

- **Low-rank / tensor decomposition (Tucker, CP) of weight matrices**:
  Rejected for RailNet's core representation. These techniques trade
  matmul for a *sequence* of smaller matmuls — this conflicts with
  RailNet's actual hardware advantage (a single shared-multiply
  accumulation step) rather than complementing it. Could be relevant for
  *activation*-side compute, which is out of RailNet's current scope
  (static weights only).
- **Learned/dynamic per-inference sparsity**: Rejected. RailNet's static,
  compile-time routing is the property that makes the "software simulator
  → hardware-oriented prototype" journey coherent (matches the Groq
  comparison in §4). Dynamic sparsity would reintroduce exactly the
  runtime unpredictability RailNet's whole architecture is designed to
  avoid.
- **Full Huffman/arithmetic entropy coding of route indices** (the
  0.654× theoretical bound in §1): Not rejected outright, but explicitly
  **not** recommended as the *next* step — variable-length codes are hard
  to decode in parallel hardware, which is the wrong trade for a design
  whose whole point is a hardware-friendly memory layout. The
  fixed-width compact index (§1) captures most of the real win (19.9%
  of the current scheme, ~65% of the theoretical entropy bound) with
  none of this cost. **Research Track** if the fixed-width version proves
  insufficient later.

---

## 7. Priority-ranked next steps

1. ✅ **Wire compact route indexing into `compile_model`/`CompiledTensor`**
   (§1, §1a) — done, 471+ tests pass including a decisive bit-exact
   isolation proof.
   ✅ **Verified at full scale on the real model (2026-09-21).** Rather than
   recompiling (the rail-basis search is ~31 min/tensor, i.e. days for 182),
   the existing artifact was *migrated* — compaction only relabels an
   already-solved routing table (`railnet migrate`,
   `railnet/artifacts/migrate.py`). Result on the real Gemma3 1B artifact:
   182/182 tensors migrated, route maps 1,395,523,584 → 1,118,306,304 bytes
   (**0.8014×**, matching this document's predicted 0.803×), bit widths 12×110
   and 13×72 tensors. Then every one of the **697,761,792** weights was decoded
   from the on-disk artifact and matched the exact BF16 bit pattern in the
   checkpoint — **0 mismatches** (`railnet verify-source`,
   `results/compact_migration_verification.json`, `CLM-19`).
   **Storage accounting corrected:** the 0.80× figure counts the per-weight
   index only. Adding the routing table gives **0.803×** packed binary
   (1.76 MB for the whole model) but **0.866×** as the `indent=2` JSON actually
   on disk today (89.8 MB — 51× inflated). The representation is as cheap as
   claimed; the *development* artifact format is not.
   Remaining: total model-load unpack-time profiling across a full real
   182-tensor model (only measured per-tensor so far).
2. **Adopt "scalar compute-fused additive quantization" as RailNet's
   stated technical positioning** (§3) in `ARCHITECTURE.md`/`README.md` —
   zero implementation cost, immediately strengthens how the project is
   described to anyone who knows the AQLM/QuIP# literature.
3. **Per-role (MLP vs attention) rail budgeting prototype** (§2) — cheap,
   uses data already sitting in existing manifests, no new math.
4. ✅ **CGRA landscape research** (§4) — done this pass: CGRAs are the
   closest published hardware *category* to RailNet's own "fixed rules +
   reconfigurable per-model loading" goal. Marked **Research Track**, to
   revisit once the 1-tile ASIC signoff work is closed out.
5. Continue the in-flight sky130 DRC/LVS work (CLM-17, separate thread,
   `run6` in progress at time of writing) — unrelated to this research
   pass but still the other open technical thread this session.

---

## 8. The ten questions, answered directly

1. **RailNet'in mevcut yaklaşımını gerçekten özgün ve güçlü yapan şey ne?**
   Scalar rails shared across an entire tensor, used as the literal
   multiplicands in a shared accumulation — not a per-group vector
   codebook that gets dequantized before compute. See §3.
2. **Sıradan weight sharing / quantization'dan nasıl ayrılır?** It's
   compute-fused, not just storage-compressed (§3) — the closest published
   analog (AQLM) still does dense GPU matmul after decompression; RailNet
   doesn't decompress at all before computing.
3. **Rail sayısı, kombinasyonlar, routing metadata nasıl tasarlanmalı?**
   Current per-tensor design is sound (§2); the real open item is a
   *compact* table representation (§1), not the combinatorial design
   itself, which was never the bottleneck.
4. **Model başına compile edilen artifact ne içermeli?** Today: rails +
   routes + shape + checksum. Missing (§5): hardware route-table sizing
   metadata, which falls directly out of implementing §1.
5. **Aynı donanımla farklı modelleri çalıştırmayı nasıl gerçekçi hale
   getiririz?** This is already the architecture's design (rails+routing
   are the only per-model state); the real remaining question is sizing
   the shared hardware's route memory for the *worst-case* model, which
   again needs the table-sizing abstraction from §1/§5.
6. **Simulator→FPGA/ASIC geçişini kolaylaştıracak eksik abstraction'lar?**
   A static execution schedule (Groq comparison, §4) and route-table
   sizing metadata (§5) — in that priority order.
7. **Donanım tasarımını kilitleyebilecek yanlış kararlar var mı?** One
   found: the hardcoded 65,536-row table assumption in
   `railnet/kernel.py` — not yet "locked in" anywhere in the RTL (checked:
   `hardware/rtl/` route-table modules are already macro/SRAM-sized
   independently), but would have become a real problem if hardware
   sizing had been derived from it before this pass's finding.
8. **En büyük teknik riskler / showstopper'lar?** (a) DRC/LVS not clean on
   real sky130 P&R (separate, in-progress thread, CLM-17); (b) the
   universal-basis-learning negative result (§2) — if no smarter optimizer
   is found, "one hardware, many models" still requires per-model rail
   *values*, not just routing, which is a heavier reconfiguration story
   than the ideal case.
9. **Hangi araştırmalar gerçek patent/akademik/farklılaşma potansiyeli
   taşıyor?** The compute-fused scalar-additive-quantization framing (§3)
   is the most defensible technical differentiation found — it is not
   what any of AQLM/QuIP#/SqueezeLLM do, and ties directly to RailNet's
   hardware thesis rather than being a software-only trick.
10. **Hangi fikirler teoride güzel ama pratikte başarısız olabilir?**
    Full entropy coding of route indices (§6) — real theoretical upside
    (0.654× vs 0.803×) but the wrong trade for hardware decode
    parallelism; the pooled/global basis-learning idea already failed in
    practice this session (§2) despite being theoretically appealing.

---

## Sources

- [Deep Compression (Han, Mao, Dally, ICLR 2016)](https://arxiv.org/abs/1510.00149)
- [AQLM: Extreme Compression of LLMs via Additive Quantization (Egiazarian et al., ICML 2024)](https://arxiv.org/abs/2401.06118)
- [The AQLM Quantization Algorithm, Explained](https://towardsdatascience.com/the-aqlm-quantization-algorithm-explained-8cf33e4a783e/)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/pdf/2402.04396)
- [SqueezeLLM: Dense-and-Sparse Quantization](https://arxiv.org/pdf/2306.07629)
- [Groq's Deterministic Architecture](https://blog.codingconfessions.com/p/groq-lpu-design)
- [The Groq LPU Explained](https://groq.com/blog/the-groq-lpu-explained)
- [d-Matrix Corsair, Hot Chips 2025](https://www.d-matrix.ai/wp-content/uploads/2025/10/hc2025.dmatrix.SudeepBhoja.v01.pdf)
- [d-Matrix Corsair announcement](https://www.d-matrix.ai/announcements/d-matrix-unveils-corsair-the-worlds-most-efficient-ai-computing-platform-for-inference-in-datacenters/)
- [Hardware Acceleration for Neural Networks: A Comprehensive Survey (2025)](https://arxiv.org/html/2512.23914)
- [Coarse-Grained Reconfigurable Arrays (CGRAs) overview](https://www.emergentmind.com/topics/coarse-grained-reconfigurable-arrays-cgras)
- [Canal: A Flexible Interconnect Generator for CGRAs](https://arxiv.org/pdf/2211.17207)
