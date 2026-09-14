# RailNet — Lossless Topology-Driven Neural Execution

> **RailNet is an open-source research project for lossless topology-driven neural-network execution and a future PCIe-attached AI accelerator.**
>
> 📌 **Detaylı proje eylem planı, Taalas karşılaştırması ve 4 aşamalı yol haritası için [MASTER_ACTION_PLAN.md](MASTER_ACTION_PLAN.md) belgesini inceleyin.**

RailNet replaces dense runtime weight arrays with **shared primitive rails + topology + routing** while preserving the exact same mathematical information (BF16-bitwise).

```
Model → RailNet Compiler → Model-specific RailNet Artifact → RailNet Runtime → CPU/GPU simulation → PCIe RailNet Accelerator → FPGA/ASIC
```

## What is RailNet?

Neural-network weights are not stored as dense `W[i,j]` arrays at runtime. Instead:

* **Rails** — shared BF16 primitives `R0 … R95` (e.g. `R0=+0.03149`)
* **Topology** — per-weight route `W = +R3 - R17 + R42` (signed rail indices, no per-weight coefficient)
* **Routing** — bit-pattern indexed: `bf16_bits → route`
* **Shared computation** — `Y[j] = Σ_r R_r · Σ_i sign(i,j,r)·X[i]` collapses many multiplies into one per rail

Same physical fabric can execute different models by reprogramming rail values + routing (model-specific artifact, hardware-rule-independent).

## Verified Results (PROVEN)

### 1. Multi-Model Transformer Runtime (Step 1 Complete)
* **Llama-3 / 3.2, Qwen-2.5, and Gemma-3** fully supported in the unified polymorphic runtime (`railnet/transformer.py`).
* **SwiGLU** activation (`silu(gate) * up -> down`), standard RMSNorm ($w$) and Gemma centered RMSNorm ($1+w$).
* **Meta Llama-3 RoPE frequency scaling** (`factor=32.0`, `high/low freq factors`) and Qwen QKV attention bias vectors.
* **Preallocated $O(1)$ `KVCache`** buffer eliminating $O(N^2)$ memory reallocation bottlenecks during generation.
* **366 unit/exactness/hardware tests passing** (`py -3 -m pytest tests/`).

### 2. Full-Model Exactness (Gemma3 1B)
* **182 / 182 linear tensors compiled lossless** via the rail-count escalation ladder
  (most at 96 rails, ~7 need 128–192) — `railnet compile --resume`
* **26 / 26 layer hidden states + 262144 / 262144 logit bits identical between the RailNet
  rail path and a dense reference of the same graph**, greedy generation identical
  (`results/gemma_repro.json`, reproduced 2026-09-14 after the KV-cache fix in `34e068d`).
  See "What 'exact' means" in `docs/EXACTNESS.md`.
* **This exactness result requires `--backend numpy`** (the float64 reference kernel). The
  default runtime backend (`auto`, the C++ SIMD kernel at float32) is faster but is a
  *different* numeric path that has not been proven bit-exact — measured at 42 hidden-bit
  mismatches on a synthetic model. Use `--backend numpy` for any exactness claim; `auto` is
  a performance path, not (yet) a verified one.
* Embedding: exact mmap row lookup (NOT compressed).
* Runtime dense linear weight arrays: **ABSENT**.
* Shared multiplication reduction: **≥93.31% full model** (≈95.97% on layer-0 global fabric).

### 3. RTL Hardware Synthesis & Timing (Amaranth 0.5 + Yosys + nextpnr)
* **Stage-A Gather uses 0 DSPs!** (Pure LUT gather + accumulation on Xilinx 7-series; 725 LUTs, 105 FFs).
* **Full 3-lane `RailNetFullTile` consumes only 2 DSPs** (`results/rtl_synth.json`).
* **Place & Route Timing on Lattice ECP5:**
  - Integer Stage-A: **178.95 MHz** (5.58 ns critical path).
  - BF16/FP32 Stage-A: **34.49 MHz** (28.99 ns on 40nm FPGA, projecting to **400–600 MHz in 16nm/22nm ASIC**).
* **Taalas vs RailNet PPA & TCO Model:**
  - RailNet ReRAM (Path B) fits Gemma3 1B on a **single 169.3 mm² monolithic die** at 0.28W.
  - **78% net TCO savings ($33.9M reduction on a 10,000-chip fleet across 5 models)** compared to Taalas's fixed metal ROM masks (`results/taalas_vs_railnet_ppa.json`).

## What is NOT claimed

* "Exact" means rail path ≡ dense path of the *same* transformer graph. The graph itself is
  cross-checked against HuggingFace `transformers` Gemma3 (`research/crosscheck_hf.py`):
  argmax + greedy-sequence match, cosine 0.9999996 — behavioural, not bitwise (float64 vs bf16).
* No dramatic total bit-storage compression yet — route-map cost is ~dense storage (honest ≈1.23× on layer-0). See `docs/MEMORY.md`.
* No ASIC/FPGA throughput speedup claimed until built and measured.
* 32B / 64B / 128B multi-chip capacities are **architectural goals**, not proven.
* FP16/FP32 compilers are `READY/PLANNED` (dtype interface exists, `compile_tensor` raises
  `NotImplementedError`); **BF16 PROVEN** end-to-end on Gemma3 1B, **INT8 exactness-checked**
  (`compile_tensor(..., dtype="int8", exact=True)` now verifies every route reconstructs its
  target value and raises otherwise — it did not before 2026-09-14) but via a separate
  integer-palette path, not the BF16 escalation ladder.
* The default runtime backend (`auto`) is not the backend the exactness claims above were
  measured with — see "Full-Model Exactness" above.

## Installation

```bash
git clone https://github.com/Ammar2033/RailNet && cd RailNet
pip install -e ".[dev]"          # + [gemma] for the tokenizer-backed demo
```

Reproducing the Gemma path needs `model_data/model.safetensors` + `config.json`
+ `tokenizer.json` (not bundled). The test suite proves the full pipeline on a
synthetic model and needs none of that.

## Quick Demo

```bash
railnet inspect  model_data/model.safetensors --model gemma3
railnet compile  model_data/model.safetensors --dtype bf16 --rails 96 --terms 4 --out compiled
railnet verify   compiled/manifest.json
railnet generate compiled --prompt "Hello" --max-tokens 32     # needs [gemma] + tokenizer.json
```

`compile` is exhaustive and slow on a 1B model — use `--only` / `--limit` to
compile a subset while iterating.

Python:

```python
from railnet.compiler.model import compile_model
from railnet.runtime import RailNetModel

compile_model("model_data/model.safetensors", out_dir="compiled", rails=96, max_terms=4)

model = RailNetModel.load("compiled")
logits = model.forward([2, 133, 40])  # final-token logits, no dense weights
out = model.generate("Merhaba", max_new_tokens=64)
```

Single tensor:

```python
from railnet.compiler import RailNetCompiler

compiler = RailNetCompiler(model="gemma3")
tensor = compiler.compile_tensor(raw_bits, dtype="bf16", rails=96, max_terms=4)
```

## Architecture

See `ARCHITECTURE.md` and `SPEC.md`.

* `railnet/dtypes/` — generic dtype abstraction (`RailDType`)
* `railnet/rails/` — rail + basis + learner
* `railnet/topology/` — routes + scheduler
* `railnet/compiler/` — model-independent compiler + Gemma/Llama/Qwen adapters
* `railnet/runtime/` — CPU simulator, KV cache, generation
* `railnet/artifacts/` — `.rnmodel` container (magic `RNET`, SHA-256, no dense weights)
* `railnet/hardware/` — PCIe card research model
* `research/experiments/` — preserved 01–16 scripts

## Limitations

* Current CPU runtime is correctness-first (NumPy), not optimized.
* Route-map storage remains the main open problem (`railnet/topology_compression/`).
* Embedding compression not claimed.
* Hardware is research / not yet built.
* Multi-chip scaling not yet implemented.

## Roadmap

`ROADMAP.md` — 16 phases from research proof (✅) → optimized runtime → PCIe → FPGA → ASIC → multi-chip.

## Contributing

See `CONTRIBUTING.md`. Every PR needs tests + docs + honest benchmarks.

## Citation

See `CITATION.cff`.

## License

Apache-2.0
"# RailNet" 
"# RailNet" 
