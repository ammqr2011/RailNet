# EXACTNESS IN RAILNET

RailNet achieves **bit-level exactness** for pre-trained neural networks. This is not a "low-loss" or "high-fidelity" quantization. It is fundamentally mathematically exact, reconstructing the original dense bits flawlessly under the RailNet sparse representation.

## Core Properties

1. **Lossless Recovery**: Given a tensor $W$, the RailNet compiler guarantees that the reconstructed tensor $W_{rec}$ will satisfy $W = W_{rec}$ at the exact bit-level for every element (e.g., matching the `uint16` representation of BF16 identically).
2. **Deterministic Route Mapping**: Each distinct raw parameter value is assigned to a fixed combination of shared rails. If two parameters in a tensor share the exact same value, they are mapped to the exact same route.

## Validation Tiers

The RailNet evaluation pipeline strictly categorizes exactness into three tiers (see `railnet.verification` and Stage 12 Linear Runner):

### Tier 1: Weight Exactness (Mandatory)
Verifies that the compiled route map and shared rails exactly reconstruct the original bit-pattern of every unique weight value in the target tensor.
- **Criteria**: The `uint16` bit pattern reconstructed from $\sum_{t} \pm R_t$ matches the original `uint16` bit pattern.
- **Enforcement**: Fails compilation if a single parameter lacks a mathematically exact route.

#### Measured: routes are exact in float64, not just after BF16 rounding

The Tier 1 criterion only requires a route's sum to *round* to the target's BF16 pattern. The
compiler actually delivers something stronger: every route reconstructs the target's **exact
float64 value**. This holds by construction — `_build_pair_sum_table` keys candidate routes by
their exact float64 sum, and the search looks up the target's exact float64 value, so a route
is only ever found when the sum equals the target to the last bit. `_exact_bf16_equal` is a
redundant safety check on top of that.

Measured on the real Gemma3 1B tensor `model.layers.0.self_attn.k_proj.weight`: **2774 / 2774
routes exact in float64, 0 that merely round** in *each* of two independent compiles, over
2,600 of them two-, three- or four-term routes where the property is non-trivial
(`results/fresh_vs_migrated_comparison.json`). This is why two compiles with **different rail bases** (80 of 96 rails differ) still reconstruct every
weight to the bit-identical float64 value. Pinned by
`tests/unit/test_route_exactness_properties.py`, whose fixture forces multi-term routes so the
test cannot pass trivially on single-term ones.

**Whole model (2026-09-25):** `research/route_value_exactness.py` compares every compiled
weight's rail sum with the checkpoint weight in float64 — an exact comparison here, since a
float64 sum of at most four BF16 values is exact — for all 182 linears: **0 of 697,761,792
differ** (`results/route_value_exactness.json`). So the rail-factored product
`Σ_r R_r · Σ_i sign·x_i` is the dense product `Σ_i W_i · x_i` in real arithmetic, and any
difference a backend shows comes from its arithmetic, not from the representation.

#### Signed zero (known edge case, fixed 2026-09-21)

A route that encodes **-0.0** is a single `+1` term on a rail whose own value is
`-0.0`. Reconstructing such a route by adding its terms into a `0.0` seed
silently loses the sign, because IEEE-754 defines `0.0 + (-0.0) == +0.0` — so
the route for BF16 pattern `0x8000` tested as if it encoded `0x0000`.
`railnet/rails/_compile.py: _route_value` now initializes the accumulator from
the *first* term instead of from `0.0`. For every other route this is the
identical arithmetic (`0.0 + x == x` for all non-zero `x`), so nothing else
changes.

This never affected the Gemma3 1B result: that checkpoint contains **0 signed
zeros (and 0 zeros of either sign) across all 697,761,792 compiled weights** —
measured, not assumed. It also never affected any computed output, since
`rail_linear` accumulates `rail · x` contributions and never materializes a
weight. The predicate is fixed so it is correct on its own terms rather than
correct by luck of one checkpoint. Regression:
`tests/unit/test_artifact_migration.py::test_signed_zero_weights_survive_reconstruction`.

### Tier 2: Mathematical Output Exactness (Mandatory)
Verifies that the linear operations against the RailNet topology produce mathematically identical results to the standard dense matrix multiplication.
- **Criteria**: Evaluated using the `Fraction` Oracle (no floating-point rounding errors). The rational number computed via the sparse accumulation matches the rational number computed via dense multiplication.
- **Enforcement**: Must pass for a tensor execution to be marked as "Proven".

### Tier 3: FP64/BF16 Rounded Diagnostic (Diagnostic Only)
Measures the differences caused strictly by floating-point accumulation order.
- Because `(a + b) + c` is not always exactly equal to `a + (b + c)` in standard floating-point representation, the *order* in which the sparse kernel accumulates terms compared to dense dot-products will result in minute differences.
- **Criteria**: This is a diagnostic metric only. It does not indicate a loss of exactness, merely the reality of floating-point arithmetic ordering.

## What "exact" means at the model level

The whole-model guarantee is **rail path ≡ dense path of the identical graph**: RailNet's
runtime and a dense reference run the *same* transformer ops (RMSNorm, RoPE, attention, GELU,
the same streamed embedding and final norm) and differ only in the linear backend. `verify_forward`
asserts BF16-bitwise equality of the logits (full vocab) and of every layer's hidden state between
those two paths. This proves the rail representation + kernel lose no information relative to the
dense computation.

Separately, `railnet.transformer` is written to the Gemma3 spec — sandwich norm order (each
sub-block normalized *before* the residual add), BF16 `sqrt(hidden)` embedding normalizer,
per-layer local/global RoPE base, sliding-window mask on local layers, optional Gemma2 logit
softcapping.

```bash
python research/reproduce_gemma.py     # rail ≡ our dense reference
python research/crosscheck_hf.py       # our graph vs transformers Gemma3  ([hf] extra)
```

**Cross-check result (Gemma3 1B, HF float32, prompt "The capital of France is"):** RailNet's
dense path vs `transformers` — argmax match, top-5 overlap 5/5, cosine 0.9999996, max logit
Δ 0.030 (bf16↔f64 rounding), greedy sequence identical (`" Paris.\n\n"`). **The transformer
graph is faithful to Gemma3.** The rail-path-vs-HF leg needs the full compile; the rail ≡ dense
guarantee already covers it once compiled.

## Validation tiers in code

| Tier | Function | Checks |
|---|---|---|
| Weight | `verification.verify_tensor_exact` | every unique BF16 value has an exact rail route |
| Weight (on disk) | `railnet verify-source` / `verification.verify_against_source` | every weight decoded from the stored artifact equals the checkpoint's BF16 bits |
| Kernel (Fraction) | `verification.rail_oracle` vs `dense_oracle` | exact linear result, no FP rounding |
| Kernel (BF16) | `verification.kernel.verify_kernel` | `rail_linear` == dense linear, BF16-bitwise |
| Block | `verification.transformer.verify_block` | one decoder layer, rail vs dense |
| Model | `verification.verify_forward` | full forward + per-layer hidden, rail vs dense |
| Generation | `verification.verify_generation` | greedy token sequence, rail vs dense |
| Reference | `research/crosscheck_hf.py` | whole graph vs `transformers` Gemma3 (behavioural) |

## Verification API

```python
from railnet.verification.exact import verify_tensor_exact

# Verifies that every unique uint16 value maps exactly
# to its target route combination:
results = verify_tensor_exact(unique_bits, route_table, rails_array)

if results["lossless"]:
    print("Exact reconstruction proven.")
```

## Known Constraints
- The `repair_missing_values` loop in the compiler will fall back to allocating exact rails for stubborn missing values, bounded by `MAX_RAIL_REPAIRS_PER_ITER`. If an exact mapping cannot be found within the `rail_count` limit, the compilation will fail explicitly rather than quietly degrade.
