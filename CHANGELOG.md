# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **The 4-tile grid places and routes on ECP5 (`hardware/fpga/pnr_harness.py`, CLM-05)**: `RailNetTop`'s ~190 AXI/programming signals are internal interfaces to the PCIe wrapper, so a pinned P&R of the bare top stopped at the first unconstrained one and the grid had never been placed. The harness drives every input bit from an LFSR and folds every output into a registered signature on four LEDs (so synthesis can prune nothing — checked in simulation by `tests/unit/test_fpga_pnr_harness.py`), leaving clock, reset and LEDs as the only pins. nextpnr-ecp5, LFE5U-85F: **85.57 MHz** against a 20 MHz target, 6,166 LUT4 / 2,404 FF / 4 EBR / 8 DSP (2 per tile). Small test configuration, static timing, no board. `synth_and_pnr_ecp5` takes an explicit `lpf=`.
- **Lazy layer loading (`_LazyLinearsList`)**: `RailNetModel.__init__` no longer unpacks all 182 tensors' bit-packed route IDs at load time; layers are decoded on first access and then cached. `RailNetModel.load()` and the `cls(...)` constructor both accept `lazy=True` (default) / `lazy=False`; a `preload()` convenience method triggers eager loading when needed. Opening a model drops from ~52 s to ~2.2 s for `.rnmodel` and from ~57 s to ~0.55 s for the compiled directory, and startup RAM by ~2.7 GB — but the unpacking is deferred, not removed: a full forward pass still unpacks every layer, so time to first token is not shorter. The gain is for tools that inspect, verify or use part of a model. `is_fully_compiled` no longer triggers a full load — it reads the manifest directly.
- **`benchmarks/benchmark_loading_times.py`**: isolated subprocess benchmark measuring load time and RAM delta across `.rnmodel` (lazy / verified), compiled directory (lazy), and `model.safetensors` (dense reference).
- **`benchmarks/benchmark_inference_speed.py`**: end-to-end generation benchmark measuring TTFT, per-token decode latency, and throughput in tokens/s across C++ AVX2 fp32, C++ AVX2 fp64, and the `dense` verification backend. Results saved to `results/inference_speed_benchmark.json`. The `dense` backend is a reference that re-decodes each weight to float64 on every call, **not** a speed baseline — see `benchmark_linear_vs_blas.py` below.
- **`benchmarks/benchmark_linear_vs_blas.py`** (`results/linear_vs_blas_benchmark.json`): the fair CPU comparison — each real Gemma3 1B linear shape through the C++ rail kernel versus a dense BLAS matmul with the weight already decoded in RAM. The exact rail kernel is **~14× slower** than fp64 BLAS per decode token (~27× at fp32). The CPU runtime is the exactness reference and a software model of the rail datapath; it is not, and is not claimed to be, faster than dense inference on a CPU.

### Performance
- **Exact prompt prefill ~9× faster, bit-identical** (`railnet_linear_fp64_batch`, `railnet.runtime.linear.rail_linear_batch`): the C++ fp64 kernel now takes a block of tokens and decodes each weight's route once per 16 tokens instead of once per token; each token's accumulators still receive the same additions in the same order, so the result is bit-identical to one call per token (pinned across block boundaries by `tests/unit/test_exact_backends.py`). On the real Gemma3 1B layer-0 linears: 16 tokens 3.79 s → 0.42 s (9.1×), 64 tokens 15.4 s → 1.9 s (8.0×), every output bit identical. The runtime uses it for every multi-token rail linear at fp64; decode (one token) is unchanged.
- **LM head 1.7× faster, bit-identical** (`railnet.embedding.tied_logits`): the tied-embedding product decodes each 32,768-row chunk into two buffers reused across chunks instead of allocating three temporaries per chunk; ~3.6 s → ~2.1 s per token on Gemma3 1B, with every logit bit unchanged. The chunk size is pinned (`LOGITS_CHUNK_ROWS`): BLAS `dgemv` results depend on the row count it is given, so a different chunk size changes low-order logit bits (measured).
- `generate()` preloads layers and warms the kernel only for the rail backend, at the model's own backend and precision (it previously preloaded ~2.8 GB of route ids for the dense reference too, and warmed the fp32 kernel for fp64 runs).
- **`benchmarks/profile_inference.py`**: per-layer inference profiler; records embed, per-block, and final-norm/lm_head timing into `results/inference_profile.json` to locate TTFT bottlenecks.
- **Parallel compiler pool recovery (`POOL_RESTARTS = 3`)**: when a worker process dies mid-run (OOM, manual kill) the pool is rebuilt and the remaining tensors are compiled from where they left off, up to 3 restarts before raising with a `--resume` hint. Two new tests in `tests/unit/test_compile_parallel.py` cover the die-once-recover and always-die-give-up scenarios.

- **sky130 DRC/LVS: root-cause fixes applied and run to completion** (`hardware/asic/openlane/railnet_top_1tile_sram_signoff/`, run `signoff2`, `[SUCCESS]: Flow complete.`): `MAGIC_DRC_USE_GDS=0` treats the foundry SRAM macro as a verified black box during DRC instead of checking its internal geometry against generic digital rules; a project-local copy of the PDK's own netgen setup applies its filler-cell LVS exclusion unconditionally instead of only in the `MAGIC_EXT_USE_GDS=1` mode that hangs on this design. Result: Magic DRC 708,145 → **14 violations** (one unrelated metal-spacing rule, 2 locations); LVS compared-device count 149,689 → ~45,100 and the device/net gap 593 → **30/72** — LVS still reports "netlists do not match", ~95% smaller than before but not fixed. `results/sky130_signoff_1tile.json` (`research/collect_sky130_signoff.py`); `CLM-17` updated.
- **Single-file `.rnmodel` container, format v2 (`railnet.artifacts.rnmodel`, `railnet pack`)**: a runnable binary artifact — memory-mapped sections with per-section SHA-256 under a self-checksummed header, the routing table as binary arrays instead of JSON, norms/config/tokenizer embedded, and the embedding either referenced (hash-pinned, checked at load) or packed in (`--include-embedding`) for a file that needs nothing else. `RailNetModel.load("x.rnmodel")` runs it; `railnet verify` / `verify-source` check it. On the real Gemma3 1B artifact the compiled linears are **0.804× dense** in the file versus 0.866× as a directory (`results/rnmodel_verification.json`), and every tensor rebuilt from the file is identical to the one rebuilt from the directory. This closes the "OPEN DESIGN ITEM" in `docs/ARTIFACT.md`.
- **`railnet compile --exact-stop {best,first,off}` and `--refine-iters`**: control when rail-basis learning stops (see *Fixed* below). `best` (default) keeps the exact basis with the fewest route terms per weight within a 64-iteration refinement budget and searches for exactness up to `--max-iters` exactly as before; `first` returns the first exact basis (fastest, 1.6–20 % longer routes); `off` restores the old always-300-iterations loop.
- **Stopping-policy research tooling**: `learn_basis(trace=[...])` records every checkpoint without changing the result; `research/experiments/19_learn_basis_checkpoint_curves.py` traces the old loop on a real tensor and `20_stop_policy_simulation.py` replays candidate policies against the recorded curves. Write-up: `docs/research/COMPILER_EXACT_STOP_2026-09-22.md`.
- **`railnet migrate` (`railnet.artifacts.migrate`)**: re-encodes an artifact directory compiled before compact route indexing (raw 16-bit BF16 pattern per weight) into the compact bit-packed encoding, **in place and without recompiling** — compaction only relabels an already-solved routing table, while the rail-basis search a recompile would redo costs ~31 min per tensor. Every tensor is verified before anything is written (legacy-vs-compact reconstruction bit-identical as float64, bit-pack round trip exact, and optionally every weight still decoding to its source BF16 bits); any failure raises instead of writing a partial artifact. Idempotent, with `--dry-run`.
- **`railnet verify-source` (`railnet.verification.source`)**: decodes every weight from the on-disk artifact and requires the exact BF16 bit pattern from the source checkpoint — Tier 1 weight exactness checked against what a runtime actually loads (post compaction, bit-packing, serialization and checksum round-trips), not the in-memory values the compiler just solved for. Encoding-agnostic, needs no forward pass or tokenizer, exits non-zero on mismatch.
- **Full real-model verification of compact route indexing** (`research/verify_compact_migration.py` → `results/compact_migration_verification.json`, `CLM-19`): 182/182 tensors of the real Gemma3 1B artifact migrated, and **all 697,761,792 weights decode to the exact checkpoint BF16 bits — 0 mismatches**. Route maps 1,395,523,584 → 1,118,306,304 bytes (0.801×). This closes the re-verification step README and PROGRESS.md had listed as open; it proves the *encoding* is lossless at full scale, and does not re-derive the rail bases.
- **Forward-pass reproduction re-run on the compact artifact**: `research/reproduce_gemma.py --backend numpy` against the migrated directory — 0 / 262,144 logit bits differ, 26 / 26 layers exact, 8 / 8 greedy tokens identical.
- **Fresh-recompile comparison** (`research/compare_fresh_vs_migrated.py`, `CLM-20`): one real tensor recompiled from scratch has a different rail basis (80 of 96 rails) and routing table, but identical per-weight route ids and bit-identical float64 reconstruction of all 294,912 weights. Every route in both compiles reconstructs its target's *exact* float64 value — stronger than the documented rounds-to-BF16 criterion, and now pinned by `tests/unit/test_route_exactness_properties.py` (with a fixture that forces multi-term routes, plus a compiler-determinism test).
- **Hardware Abstraction Layer (`railnet.hardware`)**: Implemented software emulations of routing and compute fabrics to simulate physical spatial constraints of a theoretical ASIC/FPGA design.
- **Model Adapter Registry (`railnet.models`)**: Expandable adapter architecture for handling different model families (Gemma, LLaMA, Qwen).
- **Core Abstractions (`railnet.core`)**: Formal `RailTensor` and `RailGraph` classes to act as primary memory and representation data structures.
- **Exactness Tests (`railnet.verification`)**: test suite validating compilation determinism, routing correctness, and bit-level math equality.
- **Bulk model compiler (`railnet.compiler.model.compile_model`)**: compiles every dense linear of a safetensors model into a RailNet artifact directory (`manifest.json` + per-layer rail tables + route-id maps).
- **Working CPU runtime (`railnet.runtime.RailNetModel`)**: `forward()` / `generate()` now execute a real exact forward through the rail kernel — no dense weight array — with norms + tied embedding streamed from the source safetensors. Covered by `tests/exactness/test_end_to_end_runtime.py` (synthetic model, BF16-bitwise logit equality vs a dense reference).
- **Verification hierarchy in code (`railnet.verification`)**: `rail_oracle` / `dense_oracle` (Fraction-exact linear), `verify_forward` (rail path vs dense reference of the same graph, BF16-bitwise, full vocab + per layer), `verify_generation` (greedy tokens), `verify_compiled` (structural check of a compiled directory). `RailNetModel` gained a `dense` linear backend used only as the reference. `railnet verify compiled/` now validates a directory.
- **Reproduction scripts**: `research/reproduce_gemma.py` (compile → verify → generate) and `research/crosscheck_hf.py` (whole graph vs `transformers` Gemma3, `[hf]` extra).
- **Expanded Documentation**: New guides detailing exactly how memory compression (`MEMORY.md`), hardware mapping (`HARDWARE.md`), and mathematical exactness (`EXACTNESS.md`) behave.

### Changed
- **Compiler Rewrite (`railnet.compiler`)**: Re-architected compiler to produce type-safe `RailTensor` artifacts rather than raw unstructured dictionaries.
- **Dtype Management (`railnet.dtypes`)**: Moved hardcoded type comparisons into a robust registry-based generic DType wrapper.
- **Project Structure (`railnet.rails`)**: The monolithic prototype compiler was extracted into formal submodules (`_analysis.py`, `_compile.py`, `_repair.py`, `_optimize.py`), reformatted with `ruff format`, and the tree is now clean under `ruff check` and `mypy`.
- **Runtime Modularity (`railnet.runtime`)**: Removed the remaining `importlib.util` dynamic-import shims (`runtime/linear.py`, `runtime/generation.py`, `compiler/model.py`); modules now use plain imports and explicit `GemmaContext`.

### Fixed
- **The `auto` backend is now exact.** `railnet/kernel.py` defines one accumulation order (element-major Stage A, sequential Stage B, no fused multiply-add) and the numpy reference, its prepared fast path, the C++ fp64 kernel and the numba fp64 kernel all follow it, so they return **bit-identical float64** results — `auto` therefore inherits every exactness result measured with the reference instead of being a separate unproven path (it previously differed by ~3e-5 at fp32, ~9e-14 at fp64). Default precision is now fp64; fp32 remains opt-in for speed. `auto` uses the C++ kernel only when the loaded library reports the exact order (`railnet_exact_order_version`), and the builder now rebuilds the library when its source changes (a stale build was silently reused before). Pinned by `tests/unit/test_exact_backends.py`.
- **Rail-basis learning never stopped early.** `learn_basis`'s *"Full exact stop"* tested *greedy* route coverage, which on real Gemma3 1B tensors sits near half while the *exhaustive* search that `compile_tensor` enforces is already complete — so every compile ran all 300 iterations. It now checks exhaustive exactness at power-of-two checkpoints. On real tensors the default matches the old loop's route cost (`layers.0.self_attn.k_proj`: identical, 2.1691 terms/weight) or beats it (`layers.8.mlp.down_proj`: −5.3 %, because the old loop returns whatever it ends on, not its best state), at a fraction of the time (`k_proj`: 524 s vs 1,876 s). The budget never limits the search for exactness, so rail counts cannot get worse. Pinned by `tests/unit/test_route_exactness_properties.py`.
- **Signed zero was lost when reconstructing a weight from its route.** A route encoding `-0.0`
  is a single `+1` term on a rail whose own value is `-0.0`; summing its terms into a `0.0` seed
  silently flipped the sign (IEEE-754: `0.0 + -0.0 == +0.0`), so BF16 pattern `0x8000` tested as
  if it were `0x0000`. `railnet.rails._compile._route_value` and
  `railnet.verification.exact.reconstruct_value` now initialize the accumulator from the first
  term — identical arithmetic for every other route. Gemma3 1B was never affected: it contains
  **0 signed zeros across all 697,761,792 compiled weights** (measured, not assumed), and
  `rail_linear` never materializes a weight at all.
- **Cross-machine source-checkpoint resolution**: `manifest["source_model"]` is an absolute path
  recorded on the compiling machine (the real Gemma3 1B artifact records a macOS `/Volumes/...`
  path), so checkpoint-backed verification was silently skipped anywhere else.
  `resolve_source_model()` now falls back to `model_data/<name>` beside the compiled directory,
  and `--source` overrides it.
- **`railnet` CLI swallowed command exit codes**: `main()` discarded each command's return value,
  so a failed verification exited 0 and would have passed a CI step.
- **Gemma3 decoder-layer norm order**: `block_forward` added the attention residual *before*
  `post_attention_layernorm`; Gemma normalizes the attention branch first, then adds the
  residual (the "sandwich" norm). Rail ≡ dense held throughout since both paths shared the
  bug — it only surfaced against a reference implementation.
- `block_forward` now models per-layer local/global RoPE base, the sliding-window mask, the
  BF16 `sqrt(hidden)` embedding normalizer, and optional Gemma2 logit softcapping.
- `railnet verify <manifest.json>` crashed with `ModuleNotFoundError: railnet.artifact`; added `railnet.artifacts.verify_checksum`.
- `railnet.validation` and `railnet.runtime.attention` raised `ImportError` on import (stale module paths).
- `verify_block` was calling `block_forward` without the required `ctx`; `verification.oracle.rail_oracle` was a non-functional stub.
- `NameError: REPAIR_COMPILE_BUDGET` in `railnet.rails._repair`; missing `numpy` import in `railnet.rails.learner`.
- `EmbeddingMMap` leaked the backing file descriptor on `close()`.

### Removed
- Legacy root-level monolith modules superseded by the internal `railnet/` package.
- Duplicate root-level copies of the `research/experiments/` scripts, `main.py`, and loose scratch/log files.

## [0.1.0] - 2026-08-25
### Added
- Initial Stage 15b Gemma3 1B Proof of Concept.
- Lossless BF16 compilation proving a 96-rail fabric is capable of representing the continuous LLM parameter space.
- Experimental Oracle verification using integer fractions.
