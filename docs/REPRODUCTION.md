# Reproducing RailNet Results

RailNet is built on strict determinism. This guide will walk you through compiling a tensor into the RailNet spatial format and verifying its exactness.

## Prerequisites
- Download a sample model like `gemma3-1b` into `model_data/` (or run a mock test using random data).

## Running the Compiler

The `RailNetCompiler` is responsible for generating the shared rails and the routing table from dense matrices.
You can run the compiler programmatically:

```python
from railnet.compiler import RailNetCompiler
import numpy as np

# A sample dense weight tensor in bf16
raw = np.random.normal(0, 1, (1024, 1024)).astype(np.float32)

compiler = RailNetCompiler(model="gemma3", default_dtype="bf16")

# Compile with 96 shared rails
compiled_tensor = compiler.compile_tensor(raw, dtype="bf16", rails=96)

# Access the generated RailNet structures
rails = compiled_tensor.rails
routes = compiled_tensor.route_ids
```

## Compiling a whole model

```python
from railnet.compiler.model import compile_model

compile_model("model_data/model.safetensors", out_dir="compiled", rails=96, max_terms=4)
```

This writes `compiled/manifest.json` plus per-layer rail tables and route-id
maps. `--only` / `--limit` (CLI) or the same kwargs (Python) restrict the run
to a subset while iterating; `max_iters` caps the basis-learning loop.

Basis learning stops as soon as it is useful to. `exact_stop="best"` (the default) checks
exhaustive exactness at power-of-two iterations, spends up to `refine_iters` (64) iterations
shortening routes once the basis is exact, and searches for exactness up to `max_iters` only
when it is not exact yet. `exact_stop="first"` returns the first exact basis (fastest, longer
routes); `exact_stop=False` (`--exact-stop off`) is the old run-every-iteration loop. Every
mode produces an exact artifact or fails loudly, so the choice only trades compile time
against route length — see `docs/research/COMPILER_EXACT_STOP_2026-09-22.md`.

## Running the runtime

```python
from railnet.runtime import RailNetModel

model = RailNetModel.load("compiled")
logits = model.forward([2, 133, 40])  # rail path, no dense weight array
ref = model.forward_dense([2, 133, 40])  # dense reference, same graph
```

## Full Gemma reproduction

```bash
git lfs pull                       # fetch model_data/model.safetensors (~2 GB)
python research/reproduce_gemma.py  # compile -> verify_compiled -> verify_forward -> verify_generation
```

Writes `results/gemma_repro.json`. The `PASS` verdict means the rail path is BF16-bitwise
identical to the dense computation of the same transformer graph (full vocab + per layer +
greedy tokens). Use `--limit N` / `--only SUBSTR` / `--max-iters` to iterate on a subset;
`--skip-compile` reuses an existing `compiled/`.

## Verifying a compiled artifact against its checkpoint

```bash
railnet verify-source compiled --source model_data/model.safetensors
```

Decodes **every** weight from `rails + routes + route_ids` exactly as stored on disk and
requires it to round to the same BF16 bit pattern as the source safetensors — Tier 1 weight
exactness (see `docs/EXACTNESS.md`) re-checked on the real artifact after compaction,
bit-packing, JSON serialization and checksum round-trips, rather than on the in-memory values
the compiler just solved for. It needs no forward pass, no tokenizer and no reference
implementation, and exits non-zero on any mismatch.

The encoding does not matter: route ids are read through
`railnet.artifacts.route_packing.load_route_ids`, so a legacy raw-bit-pattern directory and a
compact bit-packed one are both checked by the same code. `research/verify_compact_migration.py`
wraps this together with the structural check and storage accounting, writing
`results/compact_migration_verification.json` (claim `CLM-19`).

## Migrating a legacy artifact

Directories compiled before compact route indexing store one raw 16-bit BF16 pattern per
weight. Re-encoding them does **not** require a recompile — compaction is a relabeling of an
already-solved routing table, while the expensive part of `compile` is the rail-basis search
(measured on one `(256, 1152)` tensor: 31m16s with the old loop, 524 s with the current
default — still many hours for 182 tensors, versus minutes for a migration):

```bash
railnet migrate compiled --dry-run --source model_data/model.safetensors   # report, write nothing
railnet migrate compiled --source model_data/model.safetensors             # re-encode in place
```

Each tensor is verified before anything is written: the weights reconstructed from the legacy
table and from the compact table must be bit-identical as float64, the bit-pack round trip must
recover the index array exactly, and (when the checkpoint is reachable) every weight must still
decode to its source BF16 bits. Any failure raises instead of writing a partially-migrated
artifact, and the migration is idempotent, so re-running it is safe.

Pass `--source` explicitly: the manifest records the absolute checkpoint path from the machine
that ran the compile, which is usually wrong anywhere else. Without a resolvable checkpoint the
migration still runs its internal checks but prints that it skipped the source re-verification.

## Cross-check against HuggingFace

```bash
pip install -e ".[hf]"
python research/crosscheck_hf.py --prompt "The capital of France is"
```

Compares RailNet (rail and dense) against `transformers` Gemma3 on the same prompt: argmax,
top-k overlap, logit delta, and an identical greedy continuation. RailNet runs float64 and HF
runs bfloat16 (or `--hf-fp32`), so logits are close but not bitwise; the bar is behavioural.
This is what promotes "rail ≡ our dense reference" to "the whole graph matches a reference
implementation". Writes `results/crosscheck_hf.json`.

## Running the exactness tests

```bash
python -m pytest tests/exactness/ -v
```

`test_exact_tensor.py` checks weight-reconstruction exactness on random matrices.
`test_end_to_end_runtime.py` builds a synthetic Gemma-shaped model, compiles every linear,
and runs the full verification hierarchy (Fraction oracle → kernel → forward → generation),
BF16-bitwise, with no model weights required — this is the CI-sized version of
`reproduce_gemma.py`.

## Research history

`research/experiments/` holds the original 01–16 scripts. They target a pre-refactor API and
are kept for provenance only — see `research/experiments/README.md` for the current equivalents.
This script acts as the final stage runner, evaluating weight exactness, math exactness (Fraction Oracle), and output exactness.
