# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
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
