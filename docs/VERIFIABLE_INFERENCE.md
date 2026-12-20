# Verifiable inference: receipts of exact generation

RailNet's exact path computes every linear layer's output as **one rounding of an exact integer**:

    S_j = sum_i W_ij q_i            (W_ij the BF16 weight as an integer at the tensor's scale,
                                     q_i the 32-bit block-fixed activation, |S_j| < 2^127)
    y_j = round_to_float32(S_j) * 2^(e0 - rail_scale_exp) * scale_x

Because S is an exact integer before its one rounding, a random linear combination of a
layer's outputs can be checked against the same combination of its inputs with **equality**,
not a tolerance (Freivalds' check, as in [`EXACT_CHECKSUMS.md`](EXACT_CHECKSUMS.md)). A float
accelerator cannot do this: its outputs carry rounding that depends on summation order.

This turns the exact path into **verifiable inference**: a prover runs a generation and
records every exact sum (a *receipt*); a verifier replays the generation without computing a
single matrix product and either accepts it, bit for bit, or names the call, token and prime
where it fails.

Code: `railnet/verification/receipts.py`, native kernels in `railnet/csrc/rail_kernel.cpp`
(`railnet_exact_linear_s128`, `railnet_s128_to_f32_bits`, `railnet_freivalds_key`), tests in
`tests/unit/test_receipts.py`, measurement in `research/receipts_qwen.py`.

## Protocol

**Prover** (`prove`, `railnet prove`): greedy generation on the exact card emulator
(`ProvingCard`, the same arithmetic as `Bf16wCardEmulator` and the RTL), recording each linear
call's exact sums S as 128-bit integers. The receipt holds the header (model SHA-256, prompt,
tokens, the calls in order) and the sums, byte-shuffled and zlib-compressed. Its commitment is
SHA-256 over the header and every sum.

**Verifier** (`verify`, `railnet check-receipt`) replays the generation. At each linear call:

1. it quantizes **its own** activations x to q (the host code; bit-defined across machines by
   `railnet/hostmath.py`), so the prover never chooses the inputs it is checked on;
2. it takes the next claimed S, checks the range |S| < 2^(b-1) (b from the tensor's weights:
   the largest row sum of |W| times the largest |q|), and checks, per prime p and token,

       sum_j u_j S_j == sum_i w_i q_i  (mod p),      w_i = sum_j u_j W_ij (mod p);

3. it derives y = round_to_float32(S) itself (the card's rounding) and continues with its own
   norms, attention, activations and argmax.

At the end its own tokens must be the receipt's, and every recorded call must have been used.

Per token and linear the checks cost O((n + m) P) operations instead of the product's n m. The
verifier needs no weight matrix: per tensor and prime it holds w (n numbers) and the seed of u.

### Two modes

| Mode | u from | Who can verify | Cost |
|---|---|---|---|
| Designated verifier | a secret seed | whoever holds the key (seed and w; both secret: w alone can determine u) | one pass over the weights to make the key, then per receipt only the replay |
| Public (Fiat-Shamir) | SHA-256 of the receipt's commitment | anyone with the weights | one pass over the weights per receipt, then the replay |

### Soundness

Let a receipt claim S' where the true sum is S, so e = S' - S != 0. Both pass the range check,
so |e_j| <= 2^b. For one prime p and u uniform in [1, p)^m, the check passes with probability
at most 1/(p - 1), unless every e_j is a multiple of p. A nonzero error divisible by a product
of primes needs that product <= 2^b, so at most k primes can be beaten that way. With
independent u per prime, the others pass together with probability at most
(p_min - 1)^-(P - k). This is `soundness_bits`.

The range check closes the blind spot of the two-prime hardware checksum: an error that is a
multiple of p1 p2 (~2^62) is out of range or caught by the other primes
(`test_a_sum_off_by_the_product_of_primes_is_out_of_range`).

- **Designated, 4 primes:** 2^-62 on Qwen2.5-0.5B (b <= 81, so k = 2).
- **Public, 6 primes:** 2^-124. The prover can grind (try many receipts until one passes), so
  public mode needs the margin.
- **Designated keys and rejections:** a prover that sees verdicts can learn about u from
  rejections, so make a new key after a rejection.

## Measured on Qwen2.5-0.5B

`research/receipts_qwen.py` → `results/receipts_qwen2_5_0_5b.json`.

Setup:
- **MEASURED**, wall clock, one process alone on a 4-thread container.
- Prompt "The capital of France is" (5 tokens), 8 greedy tokens: " Paris. It is the largest city in".
- Prefill plus 7 decode steps: 1,352 linear calls, 4,865,024 exact sums.

| | Seconds | Note |
|---|---|---|
| Generation on the exact card emulator (no receipt) | 2.82 | weights cached |
| Prover (the same, recording every S) | 3.69 | 1.31x the generation |
| Encoding the receipt (byte shuffle + zlib 6) | 4.55 | not optimized |
| Designated verifier: key (4 primes, once per model) | 10.6 | one pass over 494 M weights; key 7.9 MB |
| **Designated verifier: verification** | **0.81** | 0.73 s of it in the checks |
| Public verifier (6 primes), key included | 12.1 | key 10.9 s, replay 1.1 s |
| Re-execution: the whole sequence again in one teacher-forced pass | 1.28 | the baseline a receipt replaces |

| Receipt | Value |
|---|---|
| Sums | 4,865,024 (16 bytes each raw: 77.8 MB) |
| Compressed | 38.3 MB, 7.87 bytes a sum (~3.4 MB per decoded token) |
| Widest sum seen | 73 bits (range bound per tensor: 65-81 bits) |
| Peak memory (whole script) | 2.7 GB |

Forgeries. Each of the following was rejected, at the call where it was made:

| Forgery | Rejected at |
|---|---|
| One flipped bit of one sum (layer 12 `down_proj`) | that call, prime 2^31 - 1 |
| A sum off by exactly one prime (2^31 - 1) | that call, by the next prime |
| A prover that ran **one weight one ulp off** (layer 5 `q_proj`) while claiming the model's digest | that call. Its tokens were **the same** as the honest ones: the receipt binds the exact weights, not only plausible output |
| A changed last token | the replay's tokens differ |

Reading the numbers:

- **Designated mode.** The verifier holds 7.9 MB instead of 988 MB of weights. It checks the
  generation in 0.81 s, 0.63x of re-executing it in one batched pass and 0.29x of generating
  it. Most of that time goes to the modular checks: numpy, exact through float64 products of
  16-bit limbs.
- **Public mode.** The key pass (10.9 s) costs more than re-execution of 8 tokens. Public mode
  pays off only for long generations, or once the key pass is faster (below).
- **Receipt size.** About 0.35 % of the weights per decoded token. The sums' low bits are close
  to random, so the compressed size is near their entropy.

## What a receipt proves, and what it does not

**What it proves.** Accepted means these tokens are this model file's greedy output for this
prompt, on RailNet's exact path, for the host math version both sides run. The checked linear
layers include the LM head.

**What it does not cover:**
- Everything outside the linear layers. The verifier recomputes it itself: norms, attention
  (its products and softmax), activations and embedding lookups. Their cost grows with context
  length and is not reduced.
- The embedding table. The verifier reads the norms, the biases and its tokens' embedding rows
  from the model file. A Merkle root over the embedding rows would remove that need (next
  steps).
- Sampled decoding. Greedy only, for now.
- The physical card. The receipts here come from the emulator. The card's own exact sums (the
  RTL's `y_wide`) are the same integers, but are not recorded from hardware.

## Next steps

1. Native modular checks and a decode-based key builder (128-bit accumulators, no table
   gathers). These should bring the designated verification and the public key pass well under
   re-execution.
2. A Merkle commitment to the embedding rows, so that a designated verifier needs only its key
   and the small vectors.
3. Receipts recorded on the card or the RTL simulation (`y_wide`), and sampled decoding with
   the seed in the header.
