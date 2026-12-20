#ifndef RAILNET_KERNEL_H
#define RAILNET_KERNEL_H

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef RAILNET_EXPORTS
    #define RAILNET_API __declspec(dllexport)
  #else
    #define RAILNET_API __declspec(dllimport)
  #endif
#else
  #if __GNUC__ >= 4
    #define RAILNET_API __attribute__((visibility("default")))
  #else
    #define RAILNET_API
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Check CPU instruction set capabilities at runtime.
 */
RAILNET_API int railnet_exact_order_version(void);
RAILNET_API int railnet_has_avx2(void);
RAILNET_API int railnet_has_avx512(void);
/* The batched v3 kernel's eight-token blocks with AVX-512 (the same bits as AVX2):
 * mode 0 off, 1 on if the CPU and the OS have it, -1 query; returns whether it is used.
 * By default on where supported, unless the environment sets RAILNET_AVX512=0. */
RAILNET_API int railnet_v3_avx512(int mode);
/* Bytes of token tables the batched v3 kernel holds per pass over a tensor's rows: bytes > 0
 * sets it, 0 restores the default (half the core's L2, 512 KB if unknown, or
 * RAILNET_TABLE_BUDGET_KB), < 0 queries. The bits do not depend on it. */
RAILNET_API int64_t railnet_v3_table_budget(int64_t bytes);

/**
 * Thread management.
 */
RAILNET_API int railnet_get_num_threads(void);
RAILNET_API void railnet_set_num_threads(int n);

/**
 * RailNet high-speed linear layer inference (FP32).
 *
 * Computes:
 *   For each neuron j in [0, out_features):
 *     acc[r] = sum_{i=0}^{in_features-1} sum_{t=0}^{max_terms-1} sign[g, t] * x[i]  where g = route_ids[j * in_features + i], r = term_rail[g, t]
 *     y[j] = sum_{r=0}^{rail_count-1} acc[r] * rails[r]
 *
 * @param x Input activation vector [in_features]
 * @param route_ids Flattened route IDs matrix [out_features * in_features]
 * @param term_rail Rail lookup table [65536 * max_terms]
 * @param term_sign Sign lookup table [65536 * max_terms] (+1, -1, or 0)
 * @param rails Shared rail values [rail_count]
 * @param y Output vector [out_features]
 * @param out_features Number of output features (neurons)
 * @param in_features Number of input features
 * @param rail_count Number of shared rails (e.g. 96, 128, 192)
 * @param max_terms Max active terms per route (e.g. 2, 3, 4)
 * @param num_threads Number of OpenMP threads (<=0 for default/all cores)
 */
RAILNET_API int railnet_linear_fp32(
    const float* x,
    const int32_t* route_ids,
    const int32_t* term_rail,
    const int8_t* term_sign,
    const float* rails,
    float* y,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int32_t num_threads
);

/**
 * RailNet high-speed linear layer inference (FP64 bit-exact mode).
 */
RAILNET_API int railnet_linear_fp64(
    const double* x,
    const int32_t* route_ids,
    const int32_t* term_rail,
    const int8_t* term_sign,
    const double* rails,
    double* y,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int32_t num_threads
);

/**
 * Batched FP64 linear for prompt prefill: x is [n_tokens, in_features] and y
 * is [n_tokens, out_features], row-major. Bit-identical to n_tokens calls of
 * railnet_linear_fp64; each route is decoded once per block of tokens.
 * Returns -3 if a work buffer cannot be allocated.
 */
RAILNET_API int railnet_linear_fp64_batch(
    const double* x,
    const int32_t* route_ids,
    const int32_t* term_rail,
    const int8_t* term_sign,
    const double* rails,
    double* y,
    int64_t n_tokens,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int32_t num_threads
);

/**
 * Branch-free exact FP64 linear (v2): bit-identical to railnet_linear_fp64
 * (exact order version 1). route_ids are route_bytes wide (2: uint16, 4:
 * int32) and index a term table of n_routes * max_terms entries.
 * Returns -1 for a null pointer; -2 for a non-positive size, route_bytes other
 * than 2 or 4, or rail_count above 65,527 (accumulator indices are 16-bit); -3
 * if a work buffer cannot be allocated.
 */
RAILNET_API int railnet_linear_fp64_v2(
    const double* x,
    const void* route_ids,
    int32_t route_bytes,
    const int32_t* term_rail,
    const int8_t* term_sign,
    int64_t n_routes,
    const double* rails,
    double* y,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int32_t num_threads
);

/** Batched v2, bit-identical to railnet_linear_fp64_batch (and so to n_tokens v1 calls). */
RAILNET_API int railnet_linear_fp64_batch_v2(
    const double* x,
    const void* route_ids,
    int32_t route_bytes,
    const int32_t* term_rail,
    const int8_t* term_sign,
    int64_t n_routes,
    const double* rails,
    double* y,
    int64_t n_tokens,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int32_t num_threads
);

/**
 * Plan for the rail-major exact FP64 kernel (v3): for every row, each rail's
 * signed input indices in exact-order-version-1 order, 8 rails interleaved.
 * Call twice. With plan == NULL it fills row_offsets (out_features + 1 words
 * offsets) and returns the plan size in uint16 words; with a plan buffer of
 * that size and the same row_offsets it fills the plan and returns its size.
 * Returns -1 for a null pointer; -2 for a non-positive size, route_bytes other
 * than 2 or 4, in_features above 32,767, rail_count above 65,535 or a route id
 * outside [0, n_routes); -3 if a work buffer cannot be allocated; -4 if one
 * rail's list in a row exceeds 65,535 terms; -5 if plan_words does not match
 * row_offsets.
 */
RAILNET_API int64_t railnet_fp64_v3_plan(
    const void* route_ids,
    int32_t route_bytes,
    const int32_t* term_rail,
    const int8_t* term_sign,
    int64_t n_routes,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int64_t* row_offsets,
    uint16_t* plan,
    int64_t plan_words,
    int32_t num_threads
);

/**
 * Rail-major exact FP64 linear (v3): bit-identical to railnet_linear_fp64
 * (exact order version 1) for the tensor the plan was built from. The plan is
 * trusted (built by railnet_fp64_v3_plan with the same shape and rail_count).
 * Returns -1 for a null pointer; -2 for a size out of range; -3 if a work
 * buffer cannot be allocated.
 */
RAILNET_API int railnet_linear_fp64_v3(
    const double* x,
    const uint16_t* plan,
    const int64_t* row_offsets,
    const double* rails,
    double* y,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t num_threads
);

/** Batched v3 ([n_tokens, in] -> [n_tokens, out]), bit-identical to one v3 call per token. */
RAILNET_API int railnet_linear_fp64_batch_v3(
    const double* x,
    const uint16_t* plan,
    const int64_t* row_offsets,
    const double* rails,
    double* y,
    int64_t n_tokens,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t num_threads
);

/**
 * Greedy sparse routing of the rail-basis learner (railnet/rails/_compile.py:
 * greedy_routes), bit-identical to its numpy form for finite inputs. routes and
 * signs are [n, max_terms] (rail id + 1, 0 = no term; +1 / -1 / 0), residual and
 * active_terms [n]. Returns -1 for a null pointer, -2 for sizes out of range,
 * -3 if a work buffer cannot be allocated.
 */
RAILNET_API int railnet_greedy_routes(
    const double* targets,
    int64_t n,
    const double* rail_values,
    int32_t rail_count,
    int32_t max_terms,
    int16_t* routes,
    int8_t* signs,
    double* residual,
    int8_t* active_terms
);

/**
 * Exhaustive exact route search of the rail compiler (railnet/rails/_compile.py:
 * compile_exact_routes_exhaustive, stages 2-4), same order and first-found
 * result. codec 0 = BF16, 1 = FP16. routed[t] != 0 skips a target the one-term
 * stage already routed. Per target: stage (0 = not found, else 2/3/4), route_len
 * and up to 4 terms in route_rail / route_sign ([n_targets, 4]).
 * Returns -1 for a null pointer, -2 for arguments out of range.
 */
RAILNET_API int railnet_exhaustive_routes(
    int32_t codec,
    const uint16_t* target_bits,
    const uint8_t* routed,
    int64_t n_targets,
    const uint16_t* rail_bits,
    int32_t rail_count,
    int32_t max_terms,
    int8_t* stage,
    int32_t* route_rail,
    int8_t* route_sign,
    int8_t* route_len
);

/**
 * dst[i] = lut[src[i]] for i < n: 16-bit float patterns to float64 through a
 * caller-built 65,536-entry table (so the result is the caller's decoder's, bit
 * for bit). Multithreaded. Returns -1 for a null pointer (n > 0), -2 for n < 0.
 */
RAILNET_API int railnet_u16_to_f64_lut(
    const uint16_t* src,
    int64_t n,
    const double* lut,
    double* dst,
    int32_t num_threads
);

/**
 * Unpacks `count` bit-packed route ids of `width` bits (1-25, MSB first; the
 * format of railnet/artifacts/route_packing.py) from `nbytes` bytes into `out`
 * as uint16 (out_bytes 2, width <= 16), int32 (4) or int64 (8). Multithreaded.
 * Returns -1 for a null pointer, -2 for arguments out of range.
 */
RAILNET_API int railnet_unpack_route_ids(
    const uint8_t* packed,
    int64_t nbytes,
    int32_t width,
    int64_t count,
    int32_t out_bytes,
    void* out,
    int32_t num_threads
);

/**
 * LM head in a defined order (version 1): out[v] = sum_i E[v, i] * h[i] for a
 * (vocab, hidden) row-major table of 16-bit float patterns, as eight partial sums
 * over i mod 8 (each from +0.0, in increasing i, product and sum rounded
 * separately) combined as ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)).
 * fmt 0 = BF16 (decoded inline), 1 = through `table` (65,536 doubles). The result
 * does not depend on the thread count. Returns -1 for a null pointer, -2 for
 * arguments out of range.
 */
RAILNET_API int railnet_lm_head_order_version(void);
/**
 * The LM head for n hidden vectors at once (h: n x hidden, out: n x vocab), each
 * logit exactly railnet_lm_head_fp64's: the table streams once per call.
 */
RAILNET_API int railnet_lm_head_fp64_batch(
    const uint16_t* rows,
    int64_t vocab,
    int64_t hidden,
    int32_t fmt,
    const double* table,
    const double* h,
    int64_t n,
    double* out,
    int32_t num_threads
);
RAILNET_API int railnet_lm_head_fp64(
    const uint16_t* rows,
    int64_t vocab,
    int64_t hidden,
    int32_t fmt,
    const double* table,
    const double* h,
    double* out,
    int32_t num_threads
);

/* An int8 copy of a 16-bit LM head table, for its argmax (railnet/embedding.py:
 * Q8ArgmaxHead): per row the scale, the int8 values, the residual norm, the row norm and
 * scale * ||q||_1. */
RAILNET_API int railnet_lm_head_q8_build(
    const uint16_t* rows, int64_t vocab, int64_t hidden, int32_t fmt, const double* table,
    int8_t* q, double* scale, double* resid, double* norm, double* l1, int32_t num_threads);

/* out[j, v] = scale[v] * g_scale[j] * (q[v] . g[j]) for n <= 16 int16 vectors, exactly. */
RAILNET_API int railnet_lm_head_q8_approx(
    const int8_t* q, const double* scale, int64_t vocab, int64_t hidden, const int16_t* g,
    const double* g_scale, int64_t n, double* out, int32_t num_threads);

/**
 * RailNet INT8 inference with float activations (W8A_Float).
 * Dequantizes on-the-fly via scale factor: y = scale * sum(G[r] * rails[r]).
 */
RAILNET_API int railnet_linear_int8_w8a_float(
    const float* x,
    const int32_t* route_ids,
    const int32_t* term_rail,
    const int8_t* term_sign,
    const int32_t* rails,
    float* y,
    float scale,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int32_t num_threads
);

/**
 * RailNet INT8 exact integer inference (W8A16 mode matching hardware RTL).
 * Input: signed 16-bit integer activations. Output: signed 32-bit integer.
 */
RAILNET_API int railnet_linear_int8_w8a16(
    const int16_t* x,
    const int32_t* route_ids,
    const int32_t* term_rail,
    const int8_t* term_sign,
    const int32_t* rails,
    int32_t* y,
    int64_t out_features,
    int64_t in_features,
    int32_t rail_count,
    int32_t max_terms,
    int32_t num_threads
);

/**
 * The exact-weight card's linear, exactly: out[t, o] = float32 bits of the one
 * round-to-nearest-even rounding of sum_i sig[W[o, i]] * q[i, t] * 2^(eeff[W[o, i]] - e0)
 * (W: (out_f, in_f) 16-bit patterns; q: (in_f, tokens) integers, |q| < 2^31; sig 0 for a
 * dead pattern; every live pattern's eeff - e0 in [0, span)). Integers are rounded as
 * railnet.runtime.bf16_tile_model.int_to_f32_bits does (2^128 and up: infinity).
 * in_f <= 8192. Returns -1 for a null pointer, -2 for arguments out of range.
 */
RAILNET_API int railnet_exact_linear_f32(
    const uint16_t* w,
    int64_t out_f,
    int64_t in_f,
    const int64_t* q,
    int64_t tokens,
    const int32_t* sig,
    const int32_t* eeff,
    int32_t e0,
    int32_t span,
    uint32_t* out,
    int32_t num_threads
);

/**
 * railnet_exact_linear_f32 that also returns each exact sum as a 128-bit two's-complement
 * integer, s_lo[t, o] + s_hi[t, o] * 2^64 (what a receipt records:
 * railnet/verification/receipts.py). Returns -3 if a sum does not fit in 128 bits.
 */
RAILNET_API int railnet_exact_linear_s128(
    const uint16_t* w,
    int64_t out_f,
    int64_t in_f,
    const int64_t* q,
    int64_t tokens,
    const int32_t* sig,
    const int32_t* eeff,
    int32_t e0,
    int32_t span,
    uint32_t* out,
    uint64_t* s_lo,
    int64_t* s_hi,
    int32_t num_threads
);

/**
 * A receipt verifier's key for one weight tensor: per prime p,
 * out_w[p, i] = sum_j u[p, j] * W[j, i] mod primes[p], W the 16-bit patterns decoded as
 * integers +/- sig << (eeff - e0) (mant / expb: the format's mantissa and exponent bits), and
 * the largest row sum of |W| as a 128-bit integer l1_max[0] + l1_max[1] * 2^64.
 */
RAILNET_API int railnet_freivalds_key(
    const uint16_t* w,
    int64_t out_f,
    int64_t in_f,
    int32_t mant,
    int32_t expb,
    int32_t e0,
    const int64_t* u,
    const int64_t* primes,
    int32_t num_primes,
    int64_t* out_w,
    uint64_t* l1_max,
    int32_t num_threads
);

/** out[p, t] = sum_j u[p, j] * (s_lo[t, j] + s_hi[t, j] * 2^64) mod primes[p], exactly. */
RAILNET_API int railnet_receipt_sum_residues(
    const uint64_t* s_lo,
    const int64_t* s_hi,
    int64_t tokens,
    int64_t m,
    const int64_t* u,
    const int64_t* primes,
    int32_t num_primes,
    int64_t* out,
    int32_t num_threads
);

/** n 128-bit integers s_lo[j] + s_hi[j] * 2^64 rounded once to float32 bits (nearest even). */
RAILNET_API int railnet_s128_to_f32_bits(
    const uint64_t* s_lo, const int64_t* s_hi, int64_t n, uint32_t* out
);

/* The host's float64 math in a defined order (railnet/hostmath.py, version 1): the same
 * elementwise IEEE operations in the same order as its numpy reference, so the same bits
 * on every machine. exp and tanh elementwise over n values; the attention's products for
 * G groups of R rows: scores out[g, r, t] = q[g, r, :] . k[g, t, :], each dot in eight
 * lanes (index mod 8, increasing) combined as ((l0 + l1) + (l2 + l3)) + ((l4 + l5) +
 * (l6 + l7)), and mix out[g, r, :] = sum_t p[g, r, t] v[g, t, :], each column's sum from
 * +0.0 in increasing t. The inputs'
 * rows are contiguous; *_gs and *_rs are their group and row strides in values; out is
 * contiguous. Return -1 for a null pointer, -2 for arguments out of range. */
RAILNET_API int railnet_host_math_version(void);
RAILNET_API int railnet_host_exp(const double* x, int64_t n, double* out);
RAILNET_API int railnet_host_tanh(const double* x, int64_t n, double* out);
/* softmax of rows of n values: exp(x - max), the sum in eight lanes (hostmath.softmax). */
RAILNET_API int railnet_host_softmax_rows(const double* x, int64_t rows, int64_t n, double* out);
/* GELU, tanh form, as railnet/transformer.py's gelu_tanh's steps (c = sqrt(2 / pi)), times
 * mul[i] when mul is not null. */
RAILNET_API int railnet_host_gelu_tanh(const double* x, const double* mul, int64_t n, double c,
                                       double* out);
RAILNET_API int railnet_host_attn_scores(
    const double* q, int64_t q_gs, int64_t q_rs, const double* k, int64_t k_gs, int64_t k_rs,
    int64_t groups, int64_t rows, int64_t keys, int64_t dim, double* out);
RAILNET_API int railnet_host_attn_mix(
    const double* p, int64_t p_gs, int64_t p_rs, const double* v, int64_t v_gs, int64_t v_rs,
    int64_t groups, int64_t rows, int64_t keys, int64_t dim, double* out);

#ifdef __cplusplus
}
#endif

#endif /* RAILNET_KERNEL_H */

