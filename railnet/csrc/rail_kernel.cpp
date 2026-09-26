#define RAILNET_EXPORTS
#include "rail_kernel.h"

#include <algorithm>
#include <vector>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#if defined(_OPENMP)
  #include <omp.h>
#endif

#if defined(_MSC_VER)
  #include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
  #include <cpuid.h>
  #include <immintrin.h>
#endif

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    __m128 v128 = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(v128);
    __m128 sums = _mm_add_ps(v128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline double hsum256_pd(__m256d v) {
    __m128d vlow = _mm256_castpd256_pd128(v);
    __m128d vhigh = _mm256_extractf128_pd(v, 1);
    __m128d sum128 = _mm_add_pd(vlow, vhigh);
    __m128d shuf = _mm_unpackhi_pd(sum128, sum128);
    return _mm_cvtsd_f64(_mm_add_sd(sum128, shuf));
}
#endif

// Version of the exact fp64 accumulation order implemented by
// railnet_linear_fp64 (see railnet/kernel.py). The Python side uses the C++
// fp64 kernel as an exact backend only when the loaded library reports the
// version it expects, so a stale build can never pass for an exact one.
RAILNET_API int railnet_exact_order_version(void) {
    return 1;
}

RAILNET_API int railnet_has_avx2(void) {
#if defined(_MSC_VER)
    int cpuInfo[4];
    __cpuid(cpuInfo, 0);
    if (cpuInfo[0] >= 7) {
        __cpuidex(cpuInfo, 7, 0);
        return (cpuInfo[1] & (1 << 5)) != 0; // EBX bit 5: AVX2
    }
    return 0;
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, NULL) >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        return (ebx & (1 << 5)) != 0;
    }
    return 0;
#else
    return 0;
#endif
}

RAILNET_API int railnet_has_avx512(void) {
#if defined(_MSC_VER)
    int cpuInfo[4];
    __cpuid(cpuInfo, 0);
    if (cpuInfo[0] >= 7) {
        __cpuidex(cpuInfo, 7, 0);
        return (cpuInfo[1] & (1 << 16)) != 0; // EBX bit 16: AVX512F
    }
    return 0;
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, NULL) >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        return (ebx & (1 << 16)) != 0;
    }
    return 0;
#else
    return 0;
#endif
}

RAILNET_API int railnet_get_num_threads(void) {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

RAILNET_API void railnet_set_num_threads(int n) {
#if defined(_OPENMP)
    if (n > 0) {
        omp_set_num_threads(n);
    }
#else
    (void)n;
#endif
}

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
) {
    if (!x || !route_ids || !term_rail || !term_sign || !rails || !y) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || rail_count <= 0 || max_terms <= 0) {
        return -2;
    }

#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif

    const int STACK_LIMIT = 512;

    #pragma omp parallel
    {
        float stack_acc[STACK_LIMIT];
        float* acc = (rail_count <= STACK_LIMIT) ? stack_acc : (float*)malloc(rail_count * sizeof(float));

        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            // Zero-out local rail accumulator
            memset(acc, 0, rail_count * sizeof(float));

            const int32_t* row_routes = route_ids + j * in_features;

            // Stage-A: Gather input activations into shared rails (ZERO Multiplications!)
            for (int64_t i = 0; i < in_features; ++i) {
                int32_t g = row_routes[i];
                const int32_t* r_ptr = term_rail + g * max_terms;
                const int8_t* s_ptr = term_sign + g * max_terms;
                float xi = x[i];

                for (int32_t t = 0; t < max_terms; ++t) {
                    int8_t s = s_ptr[t];
                    if (s != 0) {
                        int32_t r = r_ptr[t];
                        if (r >= 0 && r < rail_count) {
                            acc[r] += (s > 0) ? xi : -xi;
                        }
                    }
                }
            }

            // Stage-B: Rail accumulation (SIMD dot-product)
            float sum = 0.0f;
#if defined(__AVX2__)
            __m256 y_vec = _mm256_setzero_ps();
            int32_t r = 0;
            for (; r + 8 <= rail_count; r += 8) {
                __m256 a = _mm256_loadu_ps(acc + r);
                __m256 b = _mm256_loadu_ps(rails + r);
#if defined(__FMA__)
                y_vec = _mm256_fmadd_ps(a, b, y_vec);
#else
                y_vec = _mm256_add_ps(y_vec, _mm256_mul_ps(a, b));
#endif
            }
            sum = hsum256_ps(y_vec);
            for (; r < rail_count; ++r) {
                sum += acc[r] * rails[r];
            }
#else
            for (int32_t r = 0; r < rail_count; ++r) {
                sum += acc[r] * rails[r];
            }
#endif
            y[j] = sum;
        }

        if (rail_count > STACK_LIMIT && acc) {
            free(acc);
        }
    }

#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif

    return 0;
}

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
) {
    if (!x || !route_ids || !term_rail || !term_sign || !rails || !y) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || rail_count <= 0 || max_terms <= 0) {
        return -2;
    }

#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif

    const int STACK_LIMIT = 512;

    #pragma omp parallel
    {
        double stack_acc[STACK_LIMIT];
        double* acc = (rail_count <= STACK_LIMIT) ? stack_acc : (double*)malloc(rail_count * sizeof(double));

        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            memset(acc, 0, rail_count * sizeof(double));

            const int32_t* row_routes = route_ids + j * in_features;

            // Stage-A: Gather input activations into shared rails
            for (int64_t i = 0; i < in_features; ++i) {
                int32_t g = row_routes[i];
                const int32_t* r_ptr = term_rail + g * max_terms;
                const int8_t* s_ptr = term_sign + g * max_terms;
                double xi = x[i];

                for (int32_t t = 0; t < max_terms; ++t) {
                    int8_t s = s_ptr[t];
                    if (s != 0) {
                        int32_t r = r_ptr[t];
                        if (r >= 0 && r < rail_count) {
                            acc[r] += (s > 0) ? xi : -xi;
                        }
                    }
                }
            }

            // Stage-B: Rail accumulation, in the exact order shared with the
            // numpy reference (railnet/kernel.py): the first product initializes,
            // then products are added one rail at a time, each rounded before
            // the add. No SIMD horizontal reduction and no fused multiply-add:
            // either would change the rounding sequence. Stage-B is ~rail_count
            // operations per output against in_features * terms for Stage-A,
            // so this costs little.
            double sum = acc[0] * rails[0];
            for (int32_t r = 1; r < rail_count; ++r) {
                volatile double prod = acc[r] * rails[r];  // keep mul and add separate
                sum += prod;
            }
            y[j] = sum;
        }

        if (rail_count > STACK_LIMIT && acc) {
            free(acc);
        }
    }

#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif

    return 0;
}

// Tokens processed together by railnet_linear_fp64_batch. Each weight's route
// is decoded once per block instead of once per token, and one output's rail
// accumulators for a whole block (rail_count * TOKEN_BLOCK doubles, 12 KB at
// 96 rails) stay in L1.
#define RAILNET_TOKEN_BLOCK 16

// Batched fp64 linear for prompt prefill, bit-identical to calling
// railnet_linear_fp64 once per token: each token's accumulators receive the
// same additions in the same order (element-major Stage A, sequential Stage B,
// no FMA). Only the loop nest changes. x is [n_tokens, in_features] and y is
// [n_tokens, out_features], both row-major.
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
) {
    if (!x || !route_ids || !term_rail || !term_sign || !rails || !y) {
        return -1;
    }
    if (n_tokens <= 0 || out_features <= 0 || in_features <= 0 || rail_count <= 0 ||
        max_terms <= 0) {
        return -2;
    }
    const int64_t TB = RAILNET_TOKEN_BLOCK;
    const int64_t n_blocks = (n_tokens + TB - 1) / TB;

    // x transposed per token block: xt[(blk * in + i) * TB + b] = x[blk*TB + b][i],
    // so one weight's update touches TB contiguous doubles. Padding lanes are 0
    // and never written back.
    double* xt = (double*)malloc((size_t)(n_blocks * in_features * TB) * sizeof(double));
    if (!xt) {
        return -3;
    }
    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        double* dst = xt + blk * in_features * TB;
        for (int64_t i = 0; i < in_features; ++i) {
            for (int64_t b = 0; b < TB; ++b) {
                int64_t tok = blk * TB + b;
                dst[i * TB + b] = tok < n_tokens ? x[tok * in_features + i] : 0.0;
            }
        }
    }

#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif

    int status = 0;
    #pragma omp parallel
    {
        double* acc = (double*)malloc((size_t)(rail_count * TB) * sizeof(double));
        if (!acc) {
            #pragma omp atomic write
            status = -3;
        }

        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            if (!acc) {
                continue;
            }
            const int32_t* row_routes = route_ids + j * in_features;
            for (int64_t blk = 0; blk < n_blocks; ++blk) {
                const double* xb = xt + blk * in_features * TB;
                memset(acc, 0, (size_t)(rail_count * TB) * sizeof(double));

                // Stage-A, element-major exactly as railnet_linear_fp64.
                for (int64_t i = 0; i < in_features; ++i) {
                    int32_t g = row_routes[i];
                    const int32_t* r_ptr = term_rail + g * max_terms;
                    const int8_t* s_ptr = term_sign + g * max_terms;
                    const double* xi = xb + i * TB;
                    for (int32_t t = 0; t < max_terms; ++t) {
                        int8_t s = s_ptr[t];
                        if (s == 0) {
                            continue;
                        }
                        int32_t r = r_ptr[t];
                        if (r < 0 || r >= rail_count) {
                            continue;
                        }
                        double* a = acc + (int64_t)r * TB;
                        if (s > 0) {
                            for (int64_t b = 0; b < TB; ++b) a[b] += xi[b];
                        } else {
                            for (int64_t b = 0; b < TB; ++b) a[b] += -xi[b];
                        }
                    }
                }

                // Stage-B per token, the same sequential order as the
                // single-token kernel.
                int64_t nb = n_tokens - blk * TB;
                if (nb > TB) {
                    nb = TB;
                }
                for (int64_t b = 0; b < nb; ++b) {
                    double sum = acc[b] * rails[0];
                    for (int32_t r = 1; r < rail_count; ++r) {
                        volatile double prod = acc[(int64_t)r * TB + b] * rails[r];
                        sum += prod;
                    }
                    y[(blk * TB + b) * out_features + j] = sum;
                }
            }
        }
        free(acc);
    }

#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif

    free(xt);
    return status;
}

// ---------------------------------------------------------------------------
// Branch-free exact fp64 kernels (v2)
//
// Bit-identical to railnet_linear_fp64 / railnet_linear_fp64_batch (exact order
// version 1): every real rail accumulator receives the same additions in the
// same order -- increasing input i, then term t -- and Stage B is the same
// sequential sum. What changes is how Stage A gets there. v1 tests every term
// (s == 0? rail in range?) and picks +x or -x with a branch; the term count per
// route varies (1..max_terms), so those branches mispredict on most weights.
// v2 builds, once per call, a table with exactly max_terms entries per route:
// an inactive or out-of-range term points at a sink accumulator that Stage B
// never reads, and a negative term carries the sign bit, which is XORed into x
// -- exact IEEE negation, the same value as -x. There are RN_SINKS sink slots
// (index rail_count + (i mod RN_SINKS)): with ~1.5 inactive terms per weight, a
// single sink would chain every weight's Stage A through one memory location.
// Route ids may be 2-byte (routes < 65536, the common case) or 4-byte.
// Like v1, route ids are trusted to be < n_routes.
// ---------------------------------------------------------------------------

static const uint64_t RN_SIGN_BIT = 0x8000000000000000ULL;
#define RN_SINKS 8  // power of two

// trail: accumulator index (a sink block's base for inactive terms); tsink:
// RN_SINKS - 1 for inactive terms, 0 otherwise, so trail + (tsink & i) spreads
// the sink additions over RN_SINKS slots.
static int rn_term_tables(const int32_t* term_rail, const int8_t* term_sign, int64_t n_routes,
                          int32_t max_terms, int32_t rail_count, uint16_t** trail_out,
                          uint16_t** tsink_out, uint64_t** tmask_out) {
    if (n_routes <= 0 || rail_count > 65535 - RN_SINKS) {
        return -2;
    }
    size_t n = (size_t)n_routes * (size_t)max_terms;
    uint16_t* trail = (uint16_t*)malloc(n * sizeof(uint16_t));
    uint16_t* tsink = (uint16_t*)malloc(n * sizeof(uint16_t));
    uint64_t* tmask = (uint64_t*)malloc(n * sizeof(uint64_t));
    if (!trail || !tsink || !tmask) {
        free(trail);
        free(tsink);
        free(tmask);
        return -3;
    }
    for (size_t k = 0; k < n; ++k) {
        int8_t s = term_sign[k];
        int32_t r = term_rail[k];
        if (s == 0 || r < 0 || r >= rail_count) {
            trail[k] = (uint16_t)rail_count;  // the sink block
            tsink[k] = RN_SINKS - 1;
            tmask[k] = 0;
        } else {
            trail[k] = (uint16_t)r;
            tsink[k] = 0;
            tmask[k] = s > 0 ? 0 : RN_SIGN_BIT;
        }
    }
    *trail_out = trail;
    *tsink_out = tsink;
    *tmask_out = tmask;
    return 0;
}

static inline double rn_flip(double x, uint64_t mask) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    b ^= mask;
    memcpy(&x, &b, sizeof x);
    return x;
}

// Stage A of one output row for one token. T > 0: compile-time term count.
template <int T, typename R>
static inline void rn_stage_a(const R* row, int64_t in_features, const double* x,
                              const uint16_t* trail, const uint16_t* tsink, const uint64_t* tmask,
                              int32_t max_terms, double* acc) {
    const int32_t nt = T > 0 ? T : max_terms;
    for (int64_t i = 0; i < in_features; ++i) {
        const size_t base = (size_t)row[i] * (size_t)nt;
        const double xi = x[i];
        const uint16_t spread = (uint16_t)i;
        for (int32_t t = 0; t < nt; ++t) {
            acc[trail[base + t] + (tsink[base + t] & spread)] += rn_flip(xi, tmask[base + t]);
        }
    }
}

// Stage A of RN_ROWS output rows at once, each into its own accumulators. A row's
// additions are the single-row sequence exactly; the rows are independent, so the
// out-of-order core overlaps their dependency chains (a hot rail's accumulator is
// otherwise a serial chain of load-add-store through memory).
#define RN_ROWS 4

template <int T, typename R>
static inline void rn_stage_a_rows(const R* const* rows, int64_t in_features, const double* x,
                                   const uint16_t* trail, const uint16_t* tsink,
                                   const uint64_t* tmask, int32_t max_terms, double* const* acc) {
    const int32_t nt = T > 0 ? T : max_terms;
    for (int64_t i = 0; i < in_features; ++i) {
        const double xi = x[i];
        const uint16_t spread = (uint16_t)i;
        for (int k = 0; k < RN_ROWS; ++k) {
            const size_t base = (size_t)rows[k][i] * (size_t)nt;
            double* a = acc[k];
            for (int32_t t = 0; t < nt; ++t) {
                a[trail[base + t] + (tsink[base + t] & spread)] += rn_flip(xi, tmask[base + t]);
            }
        }
    }
}

static inline double rn_stage_b(const double* acc, const double* rails, int32_t rail_count,
                                int64_t stride) {
    double sum = acc[0] * rails[0];
    for (int32_t r = 1; r < rail_count; ++r) {
        volatile double prod = acc[(int64_t)r * stride] * rails[r];  // keep mul and add separate
        sum += prod;
    }
    return sum;
}

template <int T, typename R>
static void rn_fp64_rows(const double* x, const R* routes, const uint16_t* trail,
                         const uint16_t* tsink, const uint64_t* tmask, const double* rails, double* y,
                         int64_t out_features, int64_t in_features, int32_t rail_count,
                         int32_t max_terms, int* status) {
    const int64_t width = rail_count + RN_SINKS;
    const int64_t n_groups = (out_features + RN_ROWS - 1) / RN_ROWS;
    #pragma omp parallel
    {
        double* acc = (double*)malloc((size_t)(width * RN_ROWS) * sizeof(double));
        if (!acc) {
            #pragma omp atomic write
            *status = -3;
        }
        #pragma omp for schedule(static)
        for (int64_t grp = 0; grp < n_groups; ++grp) {
            if (!acc) {
                continue;
            }
            const int64_t j0 = grp * RN_ROWS;
            if (j0 + RN_ROWS <= out_features) {
                const R* rows[RN_ROWS];
                double* accs[RN_ROWS];
                for (int k = 0; k < RN_ROWS; ++k) {
                    rows[k] = routes + (j0 + k) * in_features;
                    accs[k] = acc + k * width;
                }
                memset(acc, 0, (size_t)(width * RN_ROWS) * sizeof(double));
                rn_stage_a_rows<T, R>(rows, in_features, x, trail, tsink, tmask, max_terms, accs);
                for (int k = 0; k < RN_ROWS; ++k) {
                    y[j0 + k] = rn_stage_b(accs[k], rails, rail_count, 1);
                }
            } else {
                for (int64_t j = j0; j < out_features; ++j) {  // the last, partial group
                    memset(acc, 0, (size_t)width * sizeof(double));
                    rn_stage_a<T, R>(routes + j * in_features, in_features, x, trail, tsink, tmask,
                                     max_terms, acc);
                    y[j] = rn_stage_b(acc, rails, rail_count, 1);
                }
            }
        }
        free(acc);
    }
}

template <typename R>
static void rn_fp64_dispatch(const double* x, const R* routes, const uint16_t* trail,
                             const uint16_t* tsink, const uint64_t* tmask, const double* rails, double* y,
                             int64_t out_features, int64_t in_features, int32_t rail_count,
                             int32_t max_terms, int* status) {
    switch (max_terms) {
        case 1: rn_fp64_rows<1, R>(x, routes, trail, tsink, tmask, rails, y, out_features, in_features, rail_count, max_terms, status); break;
        case 2: rn_fp64_rows<2, R>(x, routes, trail, tsink, tmask, rails, y, out_features, in_features, rail_count, max_terms, status); break;
        case 3: rn_fp64_rows<3, R>(x, routes, trail, tsink, tmask, rails, y, out_features, in_features, rail_count, max_terms, status); break;
        case 4: rn_fp64_rows<4, R>(x, routes, trail, tsink, tmask, rails, y, out_features, in_features, rail_count, max_terms, status); break;
        default: rn_fp64_rows<0, R>(x, routes, trail, tsink, tmask, rails, y, out_features, in_features, rail_count, max_terms, status); break;
    }
}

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
) {
    if (!x || !route_ids || !term_rail || !term_sign || !rails || !y) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || rail_count <= 0 || max_terms <= 0 ||
        (route_bytes != 2 && route_bytes != 4)) {
        return -2;
    }
    uint16_t* trail = NULL;
    uint16_t* tsink = NULL;
    uint64_t* tmask = NULL;
    int status = rn_term_tables(term_rail, term_sign, n_routes, max_terms, rail_count, &trail, &tsink,
                                &tmask);
    if (status != 0) {
        return status;
    }
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    if (route_bytes == 2) {
        rn_fp64_dispatch<uint16_t>(x, (const uint16_t*)route_ids, trail, tsink, tmask, rails, y, out_features,
                                   in_features, rail_count, max_terms, &status);
    } else {
        rn_fp64_dispatch<int32_t>(x, (const int32_t*)route_ids, trail, tsink, tmask, rails, y, out_features,
                                  in_features, rail_count, max_terms, &status);
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    free(trail);
    free(tsink);
    free(tmask);
    return status;
}

// Batched v2: TB tokens per route decode, as railnet_linear_fp64_batch; the
// sign flip and the add run over the TB lanes with AVX2 (lane-wise add, no FMA:
// each lane is exactly the scalar sequence).
template <typename R>
static void rn_fp64_batch_rows(const double* xt, const R* routes, const uint16_t* trail,
                               const uint16_t* tsink, const uint64_t* tmask, const double* rails, double* y,
                               int64_t n_tokens, int64_t n_blocks, int64_t out_features,
                               int64_t in_features, int32_t rail_count, int32_t max_terms,
                               int* status) {
    const int64_t TB = RAILNET_TOKEN_BLOCK;
    #pragma omp parallel
    {
        double* acc = (double*)malloc((size_t)((rail_count + RN_SINKS) * TB) * sizeof(double));
        if (!acc) {
            #pragma omp atomic write
            *status = -3;
        }
        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            if (!acc) {
                continue;
            }
            const R* row = routes + j * in_features;
            for (int64_t blk = 0; blk < n_blocks; ++blk) {
                const double* xb = xt + blk * in_features * TB;
                memset(acc, 0, (size_t)((rail_count + RN_SINKS) * TB) * sizeof(double));
                for (int64_t i = 0; i < in_features; ++i) {
                    const size_t base = (size_t)row[i] * (size_t)max_terms;
                    const double* xi = xb + i * TB;
                    const uint16_t spread = (uint16_t)i;
                    for (int32_t t = 0; t < max_terms; ++t) {
                        double* a = acc + (int64_t)(trail[base + t] + (tsink[base + t] & spread)) * TB;
                        const uint64_t m = tmask[base + t];
#if defined(__AVX2__)
                        const __m256d mv = _mm256_castsi256_pd(_mm256_set1_epi64x((long long)m));
                        for (int64_t b = 0; b < TB; b += 4) {
                            __m256d v = _mm256_xor_pd(_mm256_loadu_pd(xi + b), mv);
                            _mm256_storeu_pd(a + b, _mm256_add_pd(_mm256_loadu_pd(a + b), v));
                        }
#else
                        for (int64_t b = 0; b < TB; ++b) a[b] += rn_flip(xi[b], m);
#endif
                    }
                }
                int64_t nb = n_tokens - blk * TB;
                if (nb > TB) {
                    nb = TB;
                }
                for (int64_t b = 0; b < nb; ++b) {
                    y[(blk * TB + b) * out_features + j] = rn_stage_b(acc + b, rails, rail_count, TB);
                }
            }
        }
        free(acc);
    }
}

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
) {
    if (!x || !route_ids || !term_rail || !term_sign || !rails || !y) {
        return -1;
    }
    if (n_tokens <= 0 || out_features <= 0 || in_features <= 0 || rail_count <= 0 ||
        max_terms <= 0 || (route_bytes != 2 && route_bytes != 4)) {
        return -2;
    }
    uint16_t* trail = NULL;
    uint16_t* tsink = NULL;
    uint64_t* tmask = NULL;
    int status = rn_term_tables(term_rail, term_sign, n_routes, max_terms, rail_count, &trail, &tsink,
                                &tmask);
    if (status != 0) {
        return status;
    }
    const int64_t TB = RAILNET_TOKEN_BLOCK;
    const int64_t n_blocks = (n_tokens + TB - 1) / TB;
    double* xt = (double*)malloc((size_t)(n_blocks * in_features * TB) * sizeof(double));
    if (!xt) {
        free(trail);
        free(tsink);
        free(tmask);
        return -3;
    }
    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        double* dst = xt + blk * in_features * TB;
        for (int64_t i = 0; i < in_features; ++i) {
            for (int64_t b = 0; b < TB; ++b) {
                int64_t tok = blk * TB + b;
                dst[i * TB + b] = tok < n_tokens ? x[tok * in_features + i] : 0.0;
            }
        }
    }
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    if (route_bytes == 2) {
        rn_fp64_batch_rows<uint16_t>(xt, (const uint16_t*)route_ids, trail, tsink, tmask, rails, y, n_tokens,
                                     n_blocks, out_features, in_features, rail_count, max_terms, &status);
    } else {
        rn_fp64_batch_rows<int32_t>(xt, (const int32_t*)route_ids, trail, tsink, tmask, rails, y, n_tokens,
                                    n_blocks, out_features, in_features, rail_count, max_terms, &status);
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    free(xt);
    free(trail);
    free(tsink);
    free(tmask);
    return status;
}

// ---------------------------------------------------------------------------
// Rail-major exact fp64 kernel (v3)
//
// Bit-identical to v1 and v2 (exact order version 1). In both, rail r's
// accumulator receives the terms that use r, in increasing input i (then term
// t), and Stage A gets there element-major: it walks a row's weights and
// scatters each term into acc[] in memory, so a busy rail is a serial
// load-add-store chain through the store buffer.
//
// v3 walks the row rail-major. A plan, built once per tensor, lists for every
// row and rail the signed input indices that rail receives, in exactly that
// (i, t) order. Summing one rail's list left to right is the same sequence of
// additions as v1, so acc[r] is the same double. The lists of RN3_LANES rails
// are interleaved step by step and summed in registers, one independent chain
// per lane: no memory round trip, and the lanes overlap in the pipeline.
//
// An entry indexes xx = [x_0 .. x_{n-1}, +0.0, -x_0 .. -x_{n-1}] (n = in_features):
// i for a positive term, n + 1 + i for a negative one. -x is exact IEEE negation
// (the same double as v1's -xi), so each term is one load and one add.
//
// Lists are padded with entry n, the +0.0 slot. An accumulator starts at +0.0,
// and a round-to-nearest sum is -0.0 only when both addends are -0.0, so no
// accumulator is ever -0.0 and adding +0.0 leaves it unchanged (Inf and NaN
// included) wherever the padding sits. Rails are grouped by descending list
// length, which keeps the padding small -- except that a row's longest rail is
// often several times longer than the next (the rail most routes share), and
// it would pad its whole group to its length. So the longest RN3_COMP rails do
// not join a group: each runs in a companion lane that takes one entry per step
// across all of the row's groups.
//
// Plan layout for row j, in uint16 words from row_offsets[j]:
//   n_groups, RN3_COMP companion rail ids,
//   per group: len, RN3_LANES lane rail ids, len steps of (RN3_LANES + RN3_COMP) entries.
// A rail id of rail_count marks an unused lane; its sum goes to a slot Stage B
// never reads. Stage B is unchanged.
// ---------------------------------------------------------------------------

#define RN3_LANES 8
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error "the v3 kernel reads plan entries four to a little-endian 64-bit word"
#endif
#ifndef RN3_COMP  // overridable to measure: 0, 2 and 3 pad more on Gemma3 1B and run no faster
#define RN3_COMP 1
#endif
#define RN3_STEP (RN3_LANES + RN3_COMP)
#define RN3_MAX_IN 32767   // entries index 2 * in_features + 1 doubles with 16 bits
#define RN3_MAX_LEN 65535  // a group's step count is stored in one word

template <typename R>
static int rn3_count(const R* row, const int32_t* term_rail, const int8_t* term_sign, int64_t n_routes,
                     int64_t in_features, int32_t rail_count, int32_t max_terms, int32_t* counts) {
    memset(counts, 0, (size_t)rail_count * sizeof(int32_t));
    for (int64_t i = 0; i < in_features; ++i) {
        const int64_t g = (int64_t)row[i];
        if (g < 0 || g >= n_routes) {
            return -2;
        }
        for (int32_t t = 0; t < max_terms; ++t) {
            const int32_t r = term_rail[g * max_terms + t];
            if (term_sign[g * max_terms + t] != 0 && r >= 0 && r < rail_count) {
                ++counts[r];
            }
        }
    }
    return 0;
}

// How a row is laid out: which rails run in companion lanes, how the rest are grouped.
struct Rn3Row {
    int32_t nz;         // rails with a non-empty list
    int32_t n_comp;     // companion lanes in use (<= RN3_COMP)
    int32_t n_regular;  // rails in groups
    int32_t n_groups;   // including a padding-only group when a companion outlasts the rest
    int64_t steps;      // total steps over all groups
    int64_t words;
};

// order: rails with a non-empty list, longest first (ties by rail id: the plan is
// deterministic). The first n_comp are the companions.
static int rn3_layout(const int32_t* counts, int32_t rail_count, int32_t* order, Rn3Row* L) {
    int32_t nz = 0;
    for (int32_t r = 0; r < rail_count; ++r) {
        if (counts[r] > 0) {
            order[nz++] = r;
        }
    }
    std::stable_sort(order, order + nz, [counts](int32_t a, int32_t b) { return counts[a] > counts[b]; });
    L->nz = nz;
    L->n_comp = nz < RN3_COMP ? nz : RN3_COMP;
    L->n_regular = nz - L->n_comp;
    L->n_groups = (L->n_regular + RN3_LANES - 1) / RN3_LANES;
    int64_t steps = 0;
    for (int32_t g0 = L->n_comp; g0 < nz; g0 += RN3_LANES) {
        steps += counts[order[g0]];
    }
    const int64_t comp_len = L->n_comp > 0 ? counts[order[0]] : 0;
    if (comp_len > steps) {  // the companion outlasts the groups: one more, padding-only group
        L->n_groups += 1;
        if (comp_len - steps > RN3_MAX_LEN) {
            return -4;
        }
        steps = comp_len;
    }
    if (L->n_groups > RN3_MAX_LEN) {
        return -4;
    }
    for (int32_t g0 = L->n_comp; g0 < nz; g0 += RN3_LANES) {
        if (counts[order[g0]] > RN3_MAX_LEN) {
            return -4;
        }
    }
    L->steps = steps;
    L->words = 1 + RN3_COMP + (int64_t)L->n_groups * (1 + RN3_LANES) + steps * RN3_STEP;
    return 0;
}

template <typename R>
static void rn3_fill_row(const R* row, const int32_t* term_rail, const int8_t* term_sign,
                         int64_t in_features, int32_t rail_count, int32_t max_terms,
                         const int32_t* counts, const int32_t* order, const Rn3Row* L,
                         int64_t* slot, int64_t* stride, int64_t* step_pos, uint16_t* w) {
    const uint16_t pad = (uint16_t)in_features;  // the +0.0 slot
    w[0] = (uint16_t)L->n_groups;
    for (int32_t c = 0; c < RN3_COMP; ++c) {
        w[1 + c] = (uint16_t)(c < L->n_comp ? order[c] : rail_count);
    }
    // Group headers; step_pos[s] is the word where step s's entries start.
    int64_t pos = 1 + RN3_COMP, s = 0;
    for (int32_t g = 0; g < L->n_groups; ++g) {
        const int32_t g0 = L->n_comp + g * RN3_LANES;
        const int32_t len = g0 < L->nz ? counts[order[g0]] : (int32_t)(L->steps - s);
        w[pos] = (uint16_t)len;
        const int64_t first = pos + 1 + RN3_LANES;
        for (int32_t k = 0; k < RN3_LANES; ++k) {
            const int32_t idx = g0 + k;
            const int32_t r = idx < L->nz ? order[idx] : rail_count;
            w[pos + 1 + k] = (uint16_t)r;
            if (idx < L->nz) {
                slot[r] = first + k;  // step 0 of lane k
                stride[r] = RN3_STEP;
            }
        }
        for (int32_t t = 0; t < len; ++t) {
            step_pos[s + t] = first + (int64_t)t * RN3_STEP;
        }
        for (int64_t e = first; e < first + (int64_t)len * RN3_STEP; ++e) {
            w[e] = pad;
        }
        s += len;
        pos = first + (int64_t)len * RN3_STEP;
    }
    // A companion's k-th entry sits in step k, wherever that step's group is.
    int64_t comp_next[RN3_COMP > 0 ? RN3_COMP : 1] = {0};
    for (int64_t i = 0; i < in_features; ++i) {
        const int64_t g = (int64_t)row[i];
        for (int32_t t = 0; t < max_terms; ++t) {
            const int32_t r = term_rail[g * max_terms + t];
            const int8_t sg = term_sign[g * max_terms + t];
            if (sg == 0 || r < 0 || r >= rail_count) {
                continue;
            }
            const uint16_t e = (uint16_t)(sg < 0 ? in_features + 1 + i : i);
            int32_t c = 0;
            while (c < L->n_comp && order[c] != r) {
                ++c;
            }
            if (c < L->n_comp) {
                w[step_pos[comp_next[c]++] + RN3_LANES + c] = e;
            } else {
                w[slot[r]] = e;
                slot[r] += stride[r];
            }
        }
    }
}

template <typename R>
static int64_t rn3_plan(const R* routes, const int32_t* term_rail, const int8_t* term_sign,
                        int64_t n_routes, int64_t out_features, int64_t in_features,
                        int32_t rail_count, int32_t max_terms, int64_t* row_offsets, uint16_t* plan) {
    int status = 0;
    #pragma omp parallel
    {
        const size_t rc = (size_t)rail_count;
        int32_t* counts = (int32_t*)malloc(rc * sizeof(int32_t));
        int32_t* order = (int32_t*)malloc(rc * sizeof(int32_t));
        int64_t* slot = (int64_t*)malloc(rc * sizeof(int64_t));
        int64_t* stride = (int64_t*)malloc(rc * sizeof(int64_t));
        // a row has at most in_features * max_terms entries, so at most that many steps
        int64_t* step_pos = (int64_t*)malloc((size_t)(in_features * max_terms + 1) * sizeof(int64_t));
        const bool ok = counts && order && slot && stride && step_pos;
        if (!ok) {
            #pragma omp atomic write
            status = -3;
        }
        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            if (!ok) {
                continue;
            }
            const R* row = routes + j * in_features;
            Rn3Row L;
            int st = rn3_count(row, term_rail, term_sign, n_routes, in_features, rail_count, max_terms,
                               counts);
            if (st == 0) {
                st = rn3_layout(counts, rail_count, order, &L);
            }
            if (st != 0) {
                #pragma omp atomic write
                status = st;
                continue;
            }
            if (plan == NULL) {
                row_offsets[j + 1] = L.words;  // sizes; prefix sum below
            } else {
                rn3_fill_row(row, term_rail, term_sign, in_features, rail_count, max_terms, counts,
                             order, &L, slot, stride, step_pos, plan + row_offsets[j]);
            }
        }
        free(counts);
        free(order);
        free(slot);
        free(stride);
        free(step_pos);
    }
    if (status != 0) {
        return status;
    }
    if (plan == NULL) {
        row_offsets[0] = 0;
        for (int64_t j = 0; j < out_features; ++j) {
            row_offsets[j + 1] += row_offsets[j];
        }
    }
    return row_offsets[out_features];
}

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
) {
    if (!route_ids || !term_rail || !term_sign || !row_offsets) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || in_features > RN3_MAX_IN || n_routes <= 0 ||
        rail_count <= 0 || rail_count > 65535 || max_terms <= 0 ||
        (route_bytes != 2 && route_bytes != 4)) {
        return -2;
    }
    if (plan != NULL && (plan_words != row_offsets[out_features] || row_offsets[0] != 0)) {
        return -5;
    }
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    int64_t words;
    if (route_bytes == 2) {
        words = rn3_plan<uint16_t>((const uint16_t*)route_ids, term_rail, term_sign, n_routes,
                                   out_features, in_features, rail_count, max_terms, row_offsets, plan);
    } else {
        words = rn3_plan<int32_t>((const int32_t*)route_ids, term_rail, term_sign, n_routes,
                                  out_features, in_features, rail_count, max_terms, row_offsets, plan);
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    return words;
}

// One row: every lane's accumulator ends as the sum of its rail's list, stored to acc.
static inline void rn3_row(const uint16_t* p, const double* xx, double* acc) {
    const int32_t n_groups = *p++;
    const uint16_t* comp = p;
    p += RN3_COMP;
    double c[RN3_COMP > 0 ? RN3_COMP : 1] = {0.0};
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t len = *p++;
        const uint16_t* lanes = p;
        p += RN3_LANES;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
        static_assert(RN3_LANES == 8, "eight named lane accumulators");
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            // The eight lane entries as two 64-bit loads (little-endian: entry k is
            // bits 16k..16k+15), unpacked by shifts: 3 loads for the step's entries
            // instead of 9, the loads that bound this loop. ~10-18% on Gemma3 1B.
            uint64_t w0, w1;
            memcpy(&w0, p, 8);
            memcpy(&w1, p + 4, 8);
            a0 += xx[w0 & 0xFFFF];
            a1 += xx[(w0 >> 16) & 0xFFFF];
            a2 += xx[(w0 >> 32) & 0xFFFF];
            a3 += xx[w0 >> 48];
            a4 += xx[w1 & 0xFFFF];
            a5 += xx[(w1 >> 16) & 0xFFFF];
            a6 += xx[(w1 >> 32) & 0xFFFF];
            a7 += xx[w1 >> 48];
            for (int k = 0; k < RN3_COMP; ++k) {
                c[k] += xx[p[RN3_LANES + k]];
            }
        }
        acc[lanes[0]] = a0;  // rail_count: an unused lane
        acc[lanes[1]] = a1;
        acc[lanes[2]] = a2;
        acc[lanes[3]] = a3;
        acc[lanes[4]] = a4;
        acc[lanes[5]] = a5;
        acc[lanes[6]] = a6;
        acc[lanes[7]] = a7;
    }
    for (int k = 0; k < RN3_COMP; ++k) {
        acc[comp[k]] = c[k];
    }
}

// xx = [x, +0.0, -x]: the table plan entries index.
static void rn3_signed_table(const double* x, int64_t in_features, double* xx) {
    memcpy(xx, x, (size_t)in_features * sizeof(double));
    xx[in_features] = 0.0;
    for (int64_t i = 0; i < in_features; ++i) {
        xx[in_features + 1 + i] = -x[i];
    }
}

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
) {
    if (!x || !plan || !row_offsets || !rails || !y) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || in_features > RN3_MAX_IN || rail_count <= 0 ||
        rail_count > 65535) {
        return -2;
    }
    double* xx = (double*)malloc((size_t)(2 * in_features + 1) * sizeof(double));
    if (!xx) {
        return -3;
    }
    rn3_signed_table(x, in_features, xx);
    int status = 0;
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    #pragma omp parallel
    {
        double* acc = (double*)malloc((size_t)(rail_count + 1) * sizeof(double));
        if (!acc) {
            #pragma omp atomic write
            status = -3;
        }
        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            if (!acc) {
                continue;
            }
            memset(acc, 0, (size_t)(rail_count + 1) * sizeof(double));
            rn3_row(plan + row_offsets[j], xx, acc);
            y[j] = rn_stage_b(acc, rails, rail_count, 1);
        }
        free(acc);
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    free(xx);
    return status;
}

// Batched v3: RN3_TB tokens at a time, each lane's accumulator a vector over the
// block's tokens. Lane-wise vector adds (no FMA) are the scalar sequence for every
// token, so each token's result is bit-identical to a railnet_linear_fp64_v3 call.
// A row's plan is read once per block while it is still in cache.
#define RN3_TB 4
#define RN3_TABLE_BUDGET (512 * 1024)  // bytes of token tables per pass over the rows

// xxb[e * RN3_TB + b] = entry e of token b's signed table.
static void rn3_row_block(const uint16_t* p, const double* xxb, double* acc) {
    const int32_t n_groups = *p++;
    const uint16_t* comp = p;
    p += RN3_COMP;
#if defined(__AVX2__)
    static_assert(RN3_TB == 4, "one AVX2 register per lane");
    __m256d c[RN3_COMP > 0 ? RN3_COMP : 1];
    for (int k = 0; k < RN3_COMP; ++k) {
        c[k] = _mm256_setzero_pd();
    }
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t len = *p++;
        const uint16_t* lanes = p;
        p += RN3_LANES;
        __m256d a[RN3_LANES];
        for (int k = 0; k < RN3_LANES; ++k) {
            a[k] = _mm256_setzero_pd();
        }
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            uint64_t w[2];  // the eight lane entries in two loads, as in rn3_row
            memcpy(w, p, 16);
            for (int k = 0; k < RN3_LANES; ++k) {
                const size_t e = (size_t)((w[k >> 2] >> (16 * (k & 3))) & 0xFFFF);
                // aligned: the table is 64-byte aligned and an entry is 32 bytes
                a[k] = _mm256_add_pd(a[k], _mm256_load_pd(xxb + e * RN3_TB));
            }
            for (int k = 0; k < RN3_COMP; ++k) {
                c[k] = _mm256_add_pd(c[k], _mm256_loadu_pd(xxb + (size_t)p[RN3_LANES + k] * RN3_TB));
            }
        }
        for (int k = 0; k < RN3_LANES; ++k) {
            _mm256_storeu_pd(acc + (size_t)lanes[k] * RN3_TB, a[k]);
        }
    }
    for (int k = 0; k < RN3_COMP; ++k) {
        _mm256_storeu_pd(acc + (size_t)comp[k] * RN3_TB, c[k]);
    }
#else
    double c[RN3_COMP > 0 ? RN3_COMP : 1][RN3_TB] = {{0.0}};
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t len = *p++;
        const uint16_t* lanes = p;
        p += RN3_LANES;
        double a[RN3_LANES][RN3_TB] = {{0.0}};
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            for (int k = 0; k < RN3_LANES; ++k) {
                for (int b = 0; b < RN3_TB; ++b) {
                    a[k][b] += xxb[(size_t)p[k] * RN3_TB + b];
                }
            }
            for (int k = 0; k < RN3_COMP; ++k) {
                for (int b = 0; b < RN3_TB; ++b) {
                    c[k][b] += xxb[(size_t)p[RN3_LANES + k] * RN3_TB + b];
                }
            }
        }
        for (int k = 0; k < RN3_LANES; ++k) {
            memcpy(acc + (size_t)lanes[k] * RN3_TB, a[k], sizeof a[k]);
        }
    }
    for (int k = 0; k < RN3_COMP; ++k) {
        memcpy(acc + (size_t)comp[k] * RN3_TB, c[k], sizeof c[k]);
    }
#endif
}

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
) {
    if (!x || !plan || !row_offsets || !rails || !y) {
        return -1;
    }
    if (n_tokens <= 0 || out_features <= 0 || in_features <= 0 || in_features > RN3_MAX_IN ||
        rail_count <= 0 || rail_count > 65535) {
        return -2;
    }
    const int64_t n_blocks = (n_tokens + RN3_TB - 1) / RN3_TB;
    const int64_t table = 2 * in_features + 1;
    // Per block: the signed tables of its tokens, interleaved token-minor. Aligned to
    // a cache line, so no entry's RN3_TB doubles straddle two lines.
    void* xxb_mem = malloc((size_t)(n_blocks * table * RN3_TB) * sizeof(double) + 64);
    if (!xxb_mem) {
        return -3;
    }
    double* xxb = (double*)(((uintptr_t)xxb_mem + 63) & ~(uintptr_t)63);
    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        double* dst = xxb + blk * table * RN3_TB;
        for (int64_t b = 0; b < RN3_TB; ++b) {
            const int64_t tok = blk * RN3_TB + b;
            for (int64_t i = 0; i < in_features; ++i) {
                const double v = tok < n_tokens ? x[tok * in_features + i] : 0.0;
                dst[i * RN3_TB + b] = v;
                dst[(in_features + 1 + i) * RN3_TB + b] = -v;
            }
            dst[in_features * RN3_TB + b] = 0.0;
        }
    }
    int status = 0;
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    // Blocks go in groups whose tables fit in about half a core's L2 (the entries
    // hit them at random): within a group every row runs all its blocks while the
    // row's plan is in L1, and the plan is streamed once per group.
    const int64_t block_bytes = table * RN3_TB * (int64_t)sizeof(double);
    int64_t group = RN3_TABLE_BUDGET / block_bytes;
    if (group < 1) {
        group = 1;
    }
    #pragma omp parallel
    {
        double* acc = (double*)malloc((size_t)((rail_count + 1) * RN3_TB) * sizeof(double));
        if (!acc) {
            #pragma omp atomic write
            status = -3;
        }
        for (int64_t b0 = 0; b0 < n_blocks; b0 += group) {
            const int64_t b1 = b0 + group < n_blocks ? b0 + group : n_blocks;
            #pragma omp for schedule(static)
            for (int64_t j = 0; j < out_features; ++j) {
                if (!acc) {
                    continue;
                }
                for (int64_t blk = b0; blk < b1; ++blk) {
                    memset(acc, 0, (size_t)((rail_count + 1) * RN3_TB) * sizeof(double));
                    rn3_row_block(plan + row_offsets[j], xxb + blk * table * RN3_TB, acc);
                    int64_t nb = n_tokens - blk * RN3_TB;
                    if (nb > RN3_TB) {
                        nb = RN3_TB;
                    }
                    for (int64_t b = 0; b < nb; ++b) {
                        y[(blk * RN3_TB + b) * out_features + j] =
                            rn_stage_b(acc + b, rails, rail_count, RN3_TB);
                    }
                }
            }
        }
        free(acc);
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    free(xxb_mem);
    return status;
}

// ---------------------------------------------------------------------------
// Greedy sparse routing for the rail-basis learner
//
// railnet/rails/_compile.py: greedy_routes, bit-identical to its numpy form
// (kept there as the reference). Each target takes, term by term, the unused
// rail and sign that minimise |residual -/+ rail| (first rail on ties; + when
// |r - v| <= |r + v|), and stops at the first term that does not cut |residual|
// by more than 1e-12. The numpy form computes the whole (targets x rails) error
// matrix per term and breaks when no target improves; targets are independent
// and a target that does not improve is left unchanged, so running each target
// to its own stop gives the same result. It is the learner's inner loop (about
// 15,000 calls per tensor, ~68% of compile time in numpy).
// Finite inputs only: the Python wrapper keeps NaN / Inf on the numpy path,
// whose argmin treats NaN differently.
// ---------------------------------------------------------------------------
// Index of the first rail with the smallest error min(|res - v|, |res + v|) + pen
// (pen is 0 for a free rail, +inf for one the target already uses): np.argmin over
// the error row. Errors are >= 0, so max(err, pen) excludes a used rail exactly.
static inline int32_t rn_greedy_best(double res, const double* rv, const double* pen,
                                     int32_t rail_count, double* best_err_out) {
    int32_t r = 0;
    double best = HUGE_VAL;
    int32_t best_r = -1;
#if defined(__AVX2__)
    if (rail_count >= 4) {
        const __m256d vres = _mm256_set1_pd(res);
        const __m256d absmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        __m256d lbest = _mm256_set1_pd(HUGE_VAL);
        __m256i lidx = _mm256_set1_epi64x(-1);
        __m256i cur = _mm256_set_epi64x(3, 2, 1, 0);
        const __m256i four = _mm256_set1_epi64x(4);
        for (; r + 4 <= rail_count; r += 4) {
            const __m256d v = _mm256_loadu_pd(rv + r);
            const __m256d pe = _mm256_and_pd(_mm256_sub_pd(vres, v), absmask);
            const __m256d ne = _mm256_and_pd(_mm256_add_pd(vres, v), absmask);
            const __m256d err = _mm256_max_pd(_mm256_min_pd(pe, ne), _mm256_loadu_pd(pen + r));
            const __m256d lt = _mm256_cmp_pd(err, lbest, _CMP_LT_OQ);  // strict: keeps the first
            lbest = _mm256_blendv_pd(lbest, err, lt);
            lidx = _mm256_castpd_si256(
                _mm256_blendv_pd(_mm256_castsi256_pd(lidx), _mm256_castsi256_pd(cur), lt));
            cur = _mm256_add_epi64(cur, four);
        }
        double lb[4];
        long long li[4];
        _mm256_storeu_pd(lb, lbest);
        _mm256_storeu_si256((__m256i*)li, lidx);
        for (int k = 0; k < 4; ++k) {  // smallest error; the smallest index among equals
            if (li[k] < 0) {
                continue;
            }
            if (lb[k] < best || (lb[k] == best && (best_r < 0 || li[k] < best_r))) {
                best = lb[k];
                best_r = (int32_t)li[k];
            }
        }
    }
#endif
    for (; r < rail_count; ++r) {  // the tail: later indices, so only a smaller error wins
        const double pe = fabs(res - rv[r]);
        const double ne = fabs(res + rv[r]);
        double err = pe < ne ? pe : ne;
        if (pen[r] > err) {
            err = pen[r];
        }
        if (best_r < 0 ? err < HUGE_VAL || r == 0 : err < best) {
            best = err;
            best_r = r;
        }
    }
    if (best_r < 0) {  // every error +inf: np.argmin gives 0, and the term is invalid anyway
        best_r = 0;
        best = HUGE_VAL;
    }
    *best_err_out = best;
    return best_r;
}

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
) {
    if (!targets || !rail_values || !routes || !signs || !residual || !active_terms) {
        return -1;
    }
    if (n < 0 || rail_count <= 0 || rail_count > 32767 || max_terms <= 0 || max_terms > 127) {
        return -2;  // routes hold rail + 1 in int16; active_terms is int8
    }
    double* pen = (double*)calloc((size_t)rail_count, sizeof(double));  // 0.0: free rail
    if (!pen) {
        return -3;
    }
    for (int64_t i = 0; i < n; ++i) {
        int16_t* route = routes + i * max_terms;
        int8_t* sign = signs + i * max_terms;
        memset(route, 0, (size_t)max_terms * sizeof(int16_t));
        memset(sign, 0, (size_t)max_terms);
        double res = targets[i];
        int8_t act = 0;
        for (int32_t term = 0; term < max_terms; ++term) {
            double best_err;
            const int32_t best = rn_greedy_best(res, rail_values, pen, rail_count, &best_err);
            if (!(best_err < HUGE_VAL)) {  // np.isfinite(best_error)
                break;
            }
            if (!(best_err < fabs(res) - 1e-12)) {  // no strict improvement
                break;
            }
            const double v = rail_values[best];
            const int8_t sg = fabs(res - v) <= fabs(res + v) ? 1 : -1;
            route[term] = (int16_t)(best + 1);
            sign[term] = sg;
            res -= (double)sg * v;
            pen[best] = HUGE_VAL;
            ++act;
        }
        for (int32_t t = 0; t < max_terms; ++t) {
            if (route[t] > 0) {
                pen[route[t] - 1] = 0.0;
            }
        }
        residual[i] = res;
        active_terms[i] = act;
    }
    free(pen);
    return 0;
}

// ---------------------------------------------------------------------------
// Exhaustive exact route search (railnet/rails/_compile.py:
// compile_exact_routes_exhaustive), for targets the one-term stage left open.
//
// Same search, same order, same first-found result as the Python reference:
// a table of every value one or two signed rails make (first insertion wins,
// the empty route for 0.0 first, then +-v_i, then v_i +- v_j over i < j), keyed
// by float64 equality as a Python dict is (0.0 and -0.0 are one key); then per
// target, stage 2 (the target is a table value), stage 3 (rail r then the table,
// + before - for each r in order) and stage 4 (two table entries, the first in
// insertion order whose complement is in the table). A candidate is kept only
// if its rails are distinct and its float64 value -- terms summed in route
// order, the first initialising -- is exact for the target in the codec's rule:
// BF16 (codec 0): the value's float32 truncated to 16 bits equals the target;
// FP16 (codec 1): the value equals the target's value, sign included, finite.
// Output per target: the stage that found it (0: none) and its route terms.
// ---------------------------------------------------------------------------

static inline double rn_bf16_value(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return (double)f;
}

static inline double rn_fp16_value(uint16_t bits) {
    const int sign = bits >> 15, exp = (bits >> 10) & 0x1F, mant = bits & 0x3FF;
    double v;
    if (exp == 0) {
        v = ldexp((double)mant, -24);
    } else if (exp == 31) {
        v = mant ? NAN : HUGE_VAL;
    } else {
        v = ldexp((double)(mant | 0x400), exp - 25);
    }
    return sign ? -v : v;
}

static inline double rn_codec_value(int codec, uint16_t bits) {
    return codec == 0 ? rn_bf16_value(bits) : rn_fp16_value(bits);
}

static inline bool rn_codec_exact(int codec, uint16_t bits, double value) {
    if (codec == 0) {
        const float f = (float)value;  // round to nearest, then truncate: float32_to_bf16_bits
        uint32_t u;
        memcpy(&u, &f, sizeof u);
        return (uint16_t)(u >> 16) == bits;
    }
    const double t = rn_fp16_value(bits);
    return isfinite(value) && value == t && (signbit(value) != 0) == (signbit(t) != 0);
}

// Open-addressing table: canonical double bits -> index of the first entry with that value.
struct RnPairTable {
    std::vector<uint64_t> keys;
    std::vector<int32_t> slots;  // -1 empty
    uint64_t mask = 0;

    static uint64_t canon(double v) {
        if (v == 0.0) {
            v = 0.0;  // -0.0 and 0.0 are one key, as in a Python dict
        }
        uint64_t u;
        memcpy(&u, &v, sizeof u);
        return u;
    }
    static uint64_t mix(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }
    void reserve(size_t n) {
        size_t cap = 16;
        while (cap < 2 * n) {
            cap <<= 1;
        }
        keys.assign(cap, 0);
        slots.assign(cap, -1);
        mask = cap - 1;
    }
    // index of the entry with this value, or -1
    int32_t find(double v) const {
        const uint64_t k = canon(v);
        for (uint64_t h = mix(k) & mask;; h = (h + 1) & mask) {
            if (slots[h] < 0) {
                return -1;
            }
            if (keys[h] == k) {
                return slots[h];
            }
        }
    }
    // insert unless present (first insertion wins); returns whether it was inserted
    bool add(double v, int32_t idx) {
        const uint64_t k = canon(v);
        for (uint64_t h = mix(k) & mask;; h = (h + 1) & mask) {
            if (slots[h] < 0) {
                keys[h] = k;
                slots[h] = idx;
                return true;
            }
            if (keys[h] == k) {
                return false;
            }
        }
    }
};

struct RnPair {
    double value;
    int8_t len;  // 0, 1 or 2 terms
    int32_t rail[2];
    int8_t sign[2];
};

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
) {
    if (!target_bits || !routed || !rail_bits || !stage || !route_rail || !route_sign || !route_len) {
        return -1;
    }
    if ((codec != 0 && codec != 1) || n_targets < 0 || rail_count <= 0 || max_terms <= 0) {
        return -2;
    }
    std::vector<double> rv((size_t)rail_count);
    for (int32_t i = 0; i < rail_count; ++i) {
        rv[(size_t)i] = rn_codec_value(codec, rail_bits[i]);
    }
    // the pair-sum table, in _build_pair_sum_table's insertion order
    std::vector<RnPair> pairs;
    RnPairTable table;
    const size_t cap = 1 + 2 * (size_t)rail_count + 2 * (size_t)rail_count * (size_t)(rail_count - 1);
    pairs.reserve(cap);
    table.reserve(cap);
    auto add = [&](double v, int8_t len, int32_t r0, int8_t s0, int32_t r1, int8_t s1) {
        if (table.add(v, (int32_t)pairs.size())) {
            pairs.push_back(RnPair{v, len, {r0, r1}, {s0, s1}});
        }
    };
    add(0.0, 0, -1, 0, -1, 0);
    for (int32_t i = 0; i < rail_count; ++i) {
        add(rv[(size_t)i], 1, i, 1, -1, 0);
        add(-rv[(size_t)i], 1, i, -1, -1, 0);
    }
    for (int32_t i = 0; i < rail_count; ++i) {
        const double vi = rv[(size_t)i];
        for (int32_t j = i + 1; j < rail_count; ++j) {
            const double vj = rv[(size_t)j];
            add(vi + vj, 2, i, 1, j, 1);
            add(vi - vj, 2, i, 1, j, -1);
            add(-vi + vj, 2, i, -1, j, 1);
            add(-vi - vj, 2, i, -1, j, -1);
        }
    }

    int32_t cr[4];
    int8_t cs[4];
    // value of the candidate cr/cs[0..n), summed in route order, if its rails are distinct
    auto distinct = [&](int n) {
        for (int a = 0; a < n; ++a) {
            for (int b = a + 1; b < n; ++b) {
                if (cr[a] == cr[b]) {
                    return false;
                }
            }
        }
        return true;
    };
    auto value = [&](int n) {
        if (n == 0) {
            return 0.0;
        }
        double total = (double)cs[0] * rv[(size_t)cr[0]];
        for (int a = 1; a < n; ++a) {
            total += (double)cs[a] * rv[(size_t)cr[a]];
        }
        return total;
    };
    auto load = [&](const RnPair& p, int at) {
        for (int a = 0; a < p.len; ++a) {
            cr[at + a] = p.rail[a];
            cs[at + a] = p.sign[a];
        }
        return at + p.len;
    };
    auto emit = [&](int64_t t, int8_t st, int n) {
        stage[t] = st;
        route_len[t] = (int8_t)n;
        for (int a = 0; a < n; ++a) {
            route_rail[t * 4 + a] = cr[a];
            route_sign[t * 4 + a] = cs[a];
        }
    };

    for (int64_t t = 0; t < n_targets; ++t) {
        stage[t] = 0;
        route_len[t] = 0;
    }
    // stage 2: the target is a table value
    if (max_terms >= 2) {
        for (int64_t t = 0; t < n_targets; ++t) {
            if (routed[t]) {
                continue;
            }
            const uint16_t bits = target_bits[t];
            const int32_t k = table.find(rn_codec_value(codec, bits));
            if (k < 0) {
                continue;
            }
            const int n = load(pairs[(size_t)k], 0);
            if (distinct(n) && rn_codec_exact(codec, bits, value(n))) {
                emit(t, 2, n);
            }
        }
    }
    // stage 3: one rail, then the table
    if (max_terms >= 3) {
        for (int64_t t = 0; t < n_targets; ++t) {
            if (routed[t] || stage[t]) {
                continue;
            }
            const uint16_t bits = target_bits[t];
            const double tgt = rn_codec_value(codec, bits);
            for (int32_t r = 0; r < rail_count; ++r) {
                const double v = rv[(size_t)r];
                bool found = false;
                for (int sg = 1; sg >= -1; sg -= 2) {
                    const int32_t k = table.find(sg > 0 ? tgt - v : tgt + v);
                    if (k < 0) {
                        continue;
                    }
                    int n = load(pairs[(size_t)k], 0);
                    cr[n] = r;
                    cs[n] = (int8_t)sg;
                    ++n;
                    if (distinct(n) && rn_codec_exact(codec, bits, value(n))) {
                        emit(t, 3, n);
                        found = true;
                        break;
                    }
                }
                if (found) {
                    break;
                }
            }
        }
    }
    // stage 4: two table entries, the first (insertion order) whose complement is a table value
    if (max_terms >= 4) {
        for (int64_t t = 0; t < n_targets; ++t) {
            if (routed[t] || stage[t]) {
                continue;
            }
            const uint16_t bits = target_bits[t];
            const double tgt = rn_codec_value(codec, bits);
            for (size_t a = 0; a < pairs.size(); ++a) {
                const int32_t k = table.find(tgt - pairs[a].value);
                if (k < 0) {
                    continue;
                }
                int n = load(pairs[a], 0);
                n = load(pairs[(size_t)k], n);
                if (n == 0 || n > max_terms) {
                    continue;
                }
                if (distinct(n) && rn_codec_exact(codec, bits, value(n))) {
                    emit(t, 4, n);
                    break;
                }
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 16-bit float patterns to float64 through a 65,536-entry table
//
// dst[i] = lut[src[i]]. The caller builds lut with its own reference decoder
// (railnet/embedding.py: numpy, BF16 or FP16), so the result is that decoder's,
// bit for bit, for every pattern -- NaN payloads included -- and no ISA detail
// (F16C, sNaN quieting) can make it differ. It exists for the tied LM head,
// which decodes the whole (vocab, hidden) embedding every token: numpy does it on
// one core through a uint32 temporary; this is one read and one write per value
// on every core. The table is 512 KB, and a model's values use a small part of it.
// ---------------------------------------------------------------------------

RAILNET_API int railnet_u16_to_f64_lut(
    const uint16_t* src,
    int64_t n,
    const double* lut,
    double* dst,
    int32_t num_threads
) {
    if (n < 0) {
        return -2;
    }
    if (n == 0) {
        return 0;
    }
    if (!src || !lut || !dst) {
        return -1;
    }
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    const int64_t block = 1 << 14;
    const int64_t n_blocks = (n + block - 1) / block;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t i1 = (b + 1) * block < n ? (b + 1) * block : n;
        for (int64_t i = b * block; i < i1; ++i) {
            dst[i] = lut[src[i]];
        }
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    return 0;
}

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
) {
    if (!x || !route_ids || !term_rail || !term_sign || !rails || !y) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || rail_count <= 0 || max_terms <= 0) {
        return -2;
    }

#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif

    const int STACK_LIMIT = 512;

    #pragma omp parallel
    {
        float stack_acc[STACK_LIMIT];
        float* acc = (rail_count <= STACK_LIMIT) ? stack_acc : (float*)malloc(rail_count * sizeof(float));

        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            memset(acc, 0, rail_count * sizeof(float));
            const int32_t* row_routes = route_ids + j * in_features;

            for (int64_t i = 0; i < in_features; ++i) {
                int32_t g = row_routes[i];
                const int32_t* r_ptr = term_rail + g * max_terms;
                const int8_t* s_ptr = term_sign + g * max_terms;
                float xi = x[i];

                for (int32_t t = 0; t < max_terms; ++t) {
                    int8_t s = s_ptr[t];
                    if (s != 0) {
                        int32_t r = r_ptr[t];
                        if (r >= 0 && r < rail_count) {
                            acc[r] += (s > 0) ? xi : -xi;
                        }
                    }
                }
            }

            float sum = 0.0f;
#if defined(__AVX2__)
            __m256 y_vec = _mm256_setzero_ps();
            int32_t r = 0;
            for (; r + 8 <= rail_count; r += 8) {
                __m256 a = _mm256_loadu_ps(acc + r);
                __m256i r_i = _mm256_loadu_si256((const __m256i*)(rails + r));
                __m256 b = _mm256_cvtepi32_ps(r_i);
#if defined(__FMA__)
                y_vec = _mm256_fmadd_ps(a, b, y_vec);
#else
                y_vec = _mm256_add_ps(y_vec, _mm256_mul_ps(a, b));
#endif
            }
            sum = hsum256_ps(y_vec);
            for (; r < rail_count; ++r) {
                sum += acc[r] * (float)rails[r];
            }
#else
            for (int32_t r = 0; r < rail_count; ++r) {
                sum += acc[r] * (float)rails[r];
            }
#endif
            y[j] = sum * scale;
        }

        if (rail_count > STACK_LIMIT && acc) {
            free(acc);
        }
    }

#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif

    return 0;
}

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
) {
    if (!x || !route_ids || !term_rail || !term_sign || !rails || !y) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || rail_count <= 0 || max_terms <= 0) {
        return -2;
    }

#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif

    const int STACK_LIMIT = 512;

    #pragma omp parallel
    {
        int32_t stack_acc[STACK_LIMIT];
        int32_t* acc = (rail_count <= STACK_LIMIT) ? stack_acc : (int32_t*)malloc(rail_count * sizeof(int32_t));

        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_features; ++j) {
            memset(acc, 0, rail_count * sizeof(int32_t));
            const int32_t* row_routes = route_ids + j * in_features;

            for (int64_t i = 0; i < in_features; ++i) {
                int32_t g = row_routes[i];
                const int32_t* r_ptr = term_rail + g * max_terms;
                const int8_t* s_ptr = term_sign + g * max_terms;
                int32_t xi = (int32_t)x[i];

                for (int32_t t = 0; t < max_terms; ++t) {
                    int8_t s = s_ptr[t];
                    if (s != 0) {
                        int32_t r = r_ptr[t];
                        if (r >= 0 && r < rail_count) {
                            acc[r] += (s > 0) ? xi : -xi;
                        }
                    }
                }
            }

            int32_t sum = 0;
            for (int32_t r = 0; r < rail_count; ++r) {
                sum += acc[r] * rails[r];
            }
            y[j] = sum;
        }

        if (rail_count > STACK_LIMIT && acc) {
            free(acc);
        }
    }

#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif

    return 0;
}

