#define RAILNET_EXPORTS
#include "rail_kernel.h"

#include <algorithm>
#include <vector>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#if !defined(_MSC_VER)
  #include <unistd.h>
#endif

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

        #pragma omp for schedule(guided)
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

        #pragma omp for schedule(guided)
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

        #pragma omp for schedule(guided)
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
        #pragma omp for schedule(guided)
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
        #pragma omp for schedule(guided)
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
// v3 walks rows rail-major. A plan, built once per tensor, lists for every rail
// of a row the signed input indices it receives, in exactly that (i, t) order.
// Summing one rail's list left to right is the same sequence of additions as
// v1, so the rail's accumulator is the same double. RN3_STEP lists run at a
// time, one per lane, interleaved step by step and summed in registers: one
// independent chain per lane, no memory round trip, the lanes overlapping in
// the pipeline.
//
// An entry indexes xx = [x_0 .. x_{n-1}, +0.0, -x_0 .. -x_{n-1}] (n = in_features):
// i for a positive term, n + 1 + i for a negative one. -x is exact IEEE negation
// (the same double as v1's -xi), so each term is one load and one add.
//
// Lanes are scheduled, not grouped. The plan is a sequence of groups, each a
// number of steps, and a lane runs its rails one after another across them. At
// the end of a group every lane stores its accumulator -- to its rail's slot if
// the rail ends there, else to a scratch slot -- and is ANDed with an all-zeros
// mask (the rail ended: the next one starts from +0.0) or all-ones (it goes on,
// its bits untouched, NaN included). A rail that ends inside a group is padded
// to the group's end with entry n, the +0.0 slot: an accumulator starts at +0.0
// and a round-to-nearest sum is -0.0 only when both addends are -0.0, so no
// accumulator is ever -0.0 and adding +0.0 leaves it unchanged (Inf and NaN
// included).
//
// The schedule is list scheduling, longest rail first, onto the lanes. A group
// ends when the lane with the least left finishes and takes along every lane
// within RN3_SNAP_NUM / RN3_SNAP_DEN of that (their rails padded): fewer, longer
// groups for a little padding. Rows go RN3_ROWS (eight) to a block: at 96 rails one
// rail often takes about 1/7 of a row's terms -- a chain longer than a ninth of the
// row would idle the other lanes -- and beside other rows' rails it no longer does;
// and Stage B then runs the block's rows as two AVX2 vectors.
//
// Plan layout of a block (rows j0 .. j0 + RN3_ROWS - 1), in uint16 words:
//   n_groups (two words, low first),
//   per group: len, keep mask (bit k: lane k's rail goes on), RN3_STEP store
//   slots, len steps of RN3_STEP entries.
// A slot is rail * RN3_ROWS + row_in_block: the block's accumulators rail-major,
// so Stage B reads one rail of every row as one vector. A lane whose rail goes on,
// or an idle one, stores to slot rail_count * RN3_ROWS, which Stage B never reads.
// row_offsets[j] is the first word of row j's block; row_offsets[out] the total.
// Stage B is v1's per row -- each rail's product added in rail order, rounded once
// each -- with the block's rows as vector lanes (rn3_stage_b_rows).
// ---------------------------------------------------------------------------

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error "the v3 kernel reads plan entries four to a little-endian 64-bit word"
#endif
#define RN3_STEP 9           // lanes: eight read as two 64-bit words, and one more
#define RN3_ROWS 8           // rows per plan block (Stage B: two AVX2 vectors of rows)
#define RN3_HDR (2 + RN3_STEP)  // group header: len, keep mask, store slots
#define RN3_MAX_IN 32767     // entries index 2 * in_features + 1 doubles with 16 bits
#define RN3_MAX_LEN 65535    // a group's step count is stored in one word
#define RN3_MAX_RAILS (65535 / RN3_ROWS)  // every slot of a block, scratch included, fits 16 bits
#ifndef RN3_SNAP_NUM         // a group takes along lanes within 3/2 of the shortest
#define RN3_SNAP_NUM 3
#define RN3_SNAP_DEN 2
#endif

// A route's active terms, once per tensor: the planner visits ~2.4 terms per weight
// instead of max_terms slots with their range and sign checks. code = rail * 2 + neg.
struct Rn3Terms {
    std::vector<uint8_t> n;       // [n_routes]: active terms
    std::vector<int32_t> code;    // [n_routes * max_terms]: the first n[g] in term order
    int32_t max_terms = 0;
};

static void rn3_terms(const int32_t* term_rail, const int8_t* term_sign, int64_t n_routes,
                      int32_t rail_count, int32_t max_terms, Rn3Terms& T) {
    T.max_terms = max_terms;
    T.n.assign((size_t)n_routes, 0);
    T.code.assign((size_t)(n_routes * max_terms), 0);
    for (int64_t g = 0; g < n_routes; ++g) {
        uint8_t k = 0;
        for (int32_t t = 0; t < max_terms; ++t) {
            const int32_t r = term_rail[g * max_terms + t];
            const int8_t sg = term_sign[g * max_terms + t];
            if (sg != 0 && r >= 0 && r < rail_count) {
                T.code[(size_t)(g * max_terms + k++)] = r * 2 + (sg < 0 ? 1 : 0);
            }
        }
        T.n[(size_t)g] = k;
    }
}

template <typename R>
static int rn3_count(const R* row, const Rn3Terms& T, int64_t n_routes, int64_t in_features,
                     int32_t rail_count, int32_t* counts) {
    memset(counts, 0, (size_t)rail_count * sizeof(int32_t));
    const int32_t mt = T.max_terms;
    for (int64_t i = 0; i < in_features; ++i) {
        const int64_t g = (int64_t)row[i];
        if (g < 0 || g >= n_routes) {
            return -2;
        }
        const int32_t* code = T.code.data() + g * mt;
        for (int k = 0; k < T.n[(size_t)g]; ++k) {
            ++counts[code[k] >> 1];
        }
    }
    return 0;
}

struct Rn3Group {
    int32_t len;
    uint16_t keep;
    uint16_t slot[RN3_STEP];
};

// One thread's scratch for planning blocks (reused block to block).
struct Rn3Work {
    std::vector<int32_t> counts;     // [RN3_ROWS * rail_count]
    std::vector<int32_t> len;        // per rail with a non-empty list: its length
    std::vector<int32_t> slot;       //   its store slot
    std::vector<int32_t> order;      //   indices, longest first
    std::vector<int32_t> item_of;    // [RN3_ROWS * rail_count]: item index, or -1
    std::vector<int32_t> lane;       // per item: its lane
    std::vector<int64_t> next;       // per item: the step of its next entry
    std::vector<Rn3Group> groups;
    std::vector<int64_t> step_pos;   // per step: the word its entries start at
    int64_t steps = 0;
};

// Counts, orders and schedules one block's rails; returns its plan words (< 0: error).
template <typename R>
static int64_t rn3_schedule(const R* routes, const Rn3Terms& T, int64_t n_routes,
                            int64_t in_features, int32_t rail_count, int64_t j0, int nb,
                            Rn3Work& W) {
    const size_t rc = (size_t)rail_count;
    W.len.clear();
    W.slot.clear();
    for (int b = 0; b < nb; ++b) {
        int32_t* counts = W.counts.data() + b * rc;
        const int st =
            rn3_count(routes + (j0 + b) * in_features, T, n_routes, in_features, rail_count, counts);
        if (st != 0) {
            return st;
        }
        for (int32_t r = 0; r < rail_count; ++r) {
            if (counts[r] > 0) {
                W.len.push_back(counts[r]);
                W.slot.push_back(r * RN3_ROWS + b);
            }
        }
    }
    const int32_t n_items = (int32_t)W.len.size();
    W.order.resize((size_t)n_items);
    for (int32_t q = 0; q < n_items; ++q) {
        W.order[(size_t)q] = q;
    }
    // longest first; ties in slot order, so the plan is deterministic
    const int32_t* len = W.len.data();
    std::stable_sort(W.order.begin(), W.order.end(),
                     [len](int32_t a, int32_t b) { return len[a] > len[b]; });
    W.lane.assign((size_t)n_items, 0);
    W.next.assign((size_t)n_items, 0);
    W.groups.clear();

    int32_t lane_item[RN3_STEP];
    int64_t rem[RN3_STEP];
    for (int k = 0; k < RN3_STEP; ++k) {
        lane_item[k] = -1;
        rem[k] = 0;
    }
    int64_t steps = 0;
    int32_t q = 0;
    for (;;) {
        for (int k = 0; k < RN3_STEP; ++k) {
            if (lane_item[k] < 0 && q < n_items) {
                const int32_t it = W.order[(size_t)q++];
                lane_item[k] = it;
                rem[k] = len[it];
                W.lane[(size_t)it] = k;
                W.next[(size_t)it] = steps;  // its first entry's step
            }
        }
        int64_t rmin = -1;
        for (int k = 0; k < RN3_STEP; ++k) {
            if (lane_item[k] >= 0 && (rmin < 0 || rem[k] < rmin)) {
                rmin = rem[k];
            }
        }
        if (rmin < 0) {
            break;  // every rail placed and finished
        }
        int64_t glen = rmin;
        for (int k = 0; k < RN3_STEP; ++k) {
            if (lane_item[k] >= 0 && rem[k] * RN3_SNAP_DEN <= rmin * RN3_SNAP_NUM && rem[k] > glen) {
                glen = rem[k];
            }
        }
        if (glen > RN3_MAX_LEN) {
            glen = RN3_MAX_LEN;
        }
        Rn3Group g;
        g.len = (int32_t)glen;
        g.keep = 0;
        for (int k = 0; k < RN3_STEP; ++k) {
            g.slot[k] = (uint16_t)(rail_count * RN3_ROWS);  // scratch
            if (lane_item[k] < 0) {
                continue;  // idle: pads only
            }
            if (rem[k] <= glen) {
                g.slot[k] = (uint16_t)W.slot[(size_t)lane_item[k]];
                lane_item[k] = -1;
            } else {
                rem[k] -= glen;
                g.keep |= (uint16_t)(1u << k);
            }
        }
        W.groups.push_back(g);
        steps += glen;
    }
    if (W.groups.size() > 0xFFFFFFFFu) {
        return -4;
    }
    W.steps = steps;
    return 2 + (int64_t)W.groups.size() * RN3_HDR + steps * RN3_STEP;
}

// Writes the block scheduled in W to w.
template <typename R>
static void rn3_fill(const R* routes, const Rn3Terms& T, int64_t in_features, int32_t rail_count,
                     int64_t j0, int nb, Rn3Work& W, uint16_t* w) {
    const uint16_t pad = (uint16_t)in_features;  // the +0.0 slot
    const uint32_t n_groups = (uint32_t)W.groups.size();
    w[0] = (uint16_t)(n_groups & 0xFFFF);
    w[1] = (uint16_t)(n_groups >> 16);
    W.step_pos.resize((size_t)W.steps);
    int64_t pos = 2, s = 0;
    for (const Rn3Group& g : W.groups) {
        w[pos] = (uint16_t)g.len;
        w[pos + 1] = g.keep;
        for (int k = 0; k < RN3_STEP; ++k) {
            w[pos + 2 + k] = g.slot[k];
        }
        const int64_t first = pos + RN3_HDR;
        for (int32_t t = 0; t < g.len; ++t) {
            W.step_pos[(size_t)(s + t)] = first + (int64_t)t * RN3_STEP;
        }
        for (int64_t e = first; e < first + (int64_t)g.len * RN3_STEP; ++e) {
            w[e] = pad;
        }
        s += g.len;
        pos = first + (int64_t)g.len * RN3_STEP;
    }
    // item of (row in block, rail)
    const size_t rc = (size_t)rail_count;
    std::fill(W.item_of.begin(), W.item_of.begin() + (size_t)nb * rc, -1);
    for (size_t it = 0; it < W.slot.size(); ++it) {
        const int32_t sl = W.slot[it];
        const int32_t b = sl % RN3_ROWS, r = sl / RN3_ROWS;
        W.item_of[(size_t)b * rc + (size_t)r] = (int32_t)it;
    }
    const int32_t mt = T.max_terms;
    const int64_t* step_pos = W.step_pos.data();
    int64_t* next = W.next.data();
    const int32_t* lane = W.lane.data();
    for (int b = 0; b < nb; ++b) {
        const R* row = routes + (j0 + b) * in_features;
        const int32_t* item_of = W.item_of.data() + (size_t)b * rc;
        for (int64_t i = 0; i < in_features; ++i) {
            const int64_t gid = (int64_t)row[i];
            const int32_t* code = T.code.data() + gid * mt;
            for (int k = 0; k < T.n[(size_t)gid]; ++k) {
                const int32_t it = item_of[code[k] >> 1];
                w[step_pos[next[it]++] + lane[it]] =
                    (uint16_t)((code[k] & 1) ? in_features + 1 + i : i);
            }
        }
    }
}

template <typename R>
static int64_t rn3_plan(const R* routes, const int32_t* term_rail, const int8_t* term_sign,
                        int64_t n_routes, int64_t out_features, int64_t in_features,
                        int32_t rail_count, int32_t max_terms, int64_t* row_offsets, uint16_t* plan) {
    const int64_t n_blocks = (out_features + RN3_ROWS - 1) / RN3_ROWS;
    Rn3Terms T;
    try {
        rn3_terms(term_rail, term_sign, n_routes, rail_count, max_terms, T);
    } catch (...) {
        return -3;
    }
    int status = 0;
    #pragma omp parallel
    {
        Rn3Work W;
        bool ok = true;
        try {
            W.counts.resize((size_t)RN3_ROWS * (size_t)rail_count);
            W.item_of.resize((size_t)RN3_ROWS * (size_t)rail_count);
        } catch (...) {
            ok = false;
            #pragma omp atomic write
            status = -3;
        }
        #pragma omp for schedule(dynamic, 8)
        for (int64_t blk = 0; blk < n_blocks; ++blk) {
            if (!ok) {
                continue;
            }
            const int64_t j0 = blk * RN3_ROWS;
            const int nb = (int)(out_features - j0 < RN3_ROWS ? out_features - j0 : RN3_ROWS);
            int64_t words;
            try {
                words = rn3_schedule(routes, T, n_routes, in_features, rail_count, j0, nb, W);
                if (words > 0 && plan != NULL) {
                    rn3_fill(routes, T, in_features, rail_count, j0, nb, W, plan + row_offsets[j0]);
                }
            } catch (...) {
                words = -3;
            }
            if (words < 0) {
                #pragma omp atomic write
                status = (int)words;
                continue;
            }
            if (plan == NULL) {
                row_offsets[j0 + 1] = words;  // sizes; prefix sum below (j0 + 1 <= out)
            }
        }
    }
    if (status != 0) {
        return status;
    }
    if (plan == NULL) {
        int64_t total = 0;
        for (int64_t blk = 0; blk < n_blocks; ++blk) {
            const int64_t j0 = blk * RN3_ROWS;
            const int64_t words = row_offsets[j0 + 1];
            for (int64_t j = j0; j < j0 + RN3_ROWS && j < out_features; ++j) {
                row_offsets[j] = total;
            }
            total += words;
        }
        row_offsets[out_features] = total;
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
        rail_count <= 0 || rail_count > RN3_MAX_RAILS || max_terms <= 0 ||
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

// a with its bits kept (lane k's bit set in keep) or cleared to +0.0: exact either way.
static inline double rn3_keep(double a, unsigned keep, int k) {
    uint64_t u;
    memcpy(&u, &a, sizeof u);
    u &= (uint64_t)0 - (uint64_t)((keep >> k) & 1u);
    memcpy(&a, &u, sizeof u);
    return a;
}

// One block: every rail's accumulator ends as the sum of its list, stored to its slot.
static inline void rn3_block(const uint16_t* p, const double* xx, double* acc) {
    const uint32_t n_groups = (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    p += 2;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0,
           a8 = 0.0;
    static_assert(RN3_STEP == 9, "nine named lane accumulators");
    for (uint32_t g = 0; g < n_groups; ++g) {
        const int32_t len = p[0];
        const unsigned keep = p[1];
        const uint16_t* slot = p + 2;
        p += RN3_HDR;
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            // Lanes 0-7 as two 64-bit loads (little-endian: entry k is bits
            // 16k..16k+15), unpacked by shifts: the loads bound this loop.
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
            a8 += xx[p[8]];
        }
        acc[slot[0]] = a0;
        acc[slot[1]] = a1;
        acc[slot[2]] = a2;
        acc[slot[3]] = a3;
        acc[slot[4]] = a4;
        acc[slot[5]] = a5;
        acc[slot[6]] = a6;
        acc[slot[7]] = a7;
        acc[slot[8]] = a8;
        a0 = rn3_keep(a0, keep, 0);
        a1 = rn3_keep(a1, keep, 1);
        a2 = rn3_keep(a2, keep, 2);
        a3 = rn3_keep(a3, keep, 3);
        a4 = rn3_keep(a4, keep, 4);
        a5 = rn3_keep(a5, keep, 5);
        a6 = rn3_keep(a6, keep, 6);
        a7 = rn3_keep(a7, keep, 7);
        a8 = rn3_keep(a8, keep, 8);
    }
}

// Stage B of a block's nb rows: y[b] = rn_stage_b of row b -- the first product, then
// each next one added, a multiply and an add per rail -- with the rows as vector lanes
// (acc is rail-major, acc[r * RN3_ROWS + b]): per row the same operations in the same
// order, but eight rows as two independent chains instead of one latency-bound chain.
static inline void rn3_stage_b_rows(const double* acc, const double* rails, int32_t rail_count,
                                    int nb, double* y) {
#if defined(__AVX2__)
    static_assert(RN3_ROWS == 8, "Stage B holds a block's rows in two AVX2 vectors");
    const __m256d r0 = _mm256_set1_pd(rails[0]);
    __m256d s0 = _mm256_mul_pd(_mm256_loadu_pd(acc), r0);
    __m256d s1 = _mm256_mul_pd(_mm256_loadu_pd(acc + 4), r0);
    for (int32_t r = 1; r < rail_count; ++r) {
        const __m256d rv = _mm256_set1_pd(rails[r]);
        const double* a = acc + (int64_t)r * RN3_ROWS;
        // a separate multiply and add (the library is built without contraction)
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_loadu_pd(a), rv));
        s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_loadu_pd(a + 4), rv));
    }
    double out[RN3_ROWS];
    _mm256_storeu_pd(out, s0);
    _mm256_storeu_pd(out + 4, s1);
    for (int b = 0; b < nb; ++b) {
        y[b] = out[b];
    }
#else
    for (int b = 0; b < nb; ++b) {
        y[b] = rn_stage_b(acc + b, rails, rail_count, RN3_ROWS);
    }
#endif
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
        rail_count > RN3_MAX_RAILS) {
        return -2;
    }
    double* xx = (double*)malloc((size_t)(2 * in_features + 1) * sizeof(double));
    if (!xx) {
        return -3;
    }
    rn3_signed_table(x, in_features, xx);
    const int64_t n_blocks = (out_features + RN3_ROWS - 1) / RN3_ROWS;
    const int64_t width = rail_count + 1;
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
        double* acc = (double*)malloc((size_t)(RN3_ROWS * width) * sizeof(double));
        if (!acc) {
            #pragma omp atomic write
            status = -3;
        }
        #pragma omp for schedule(guided)
        for (int64_t blk = 0; blk < n_blocks; ++blk) {
            if (!acc) {
                continue;
            }
            const int64_t j0 = blk * RN3_ROWS;
            const int nb = (int)(out_features - j0 < RN3_ROWS ? out_features - j0 : RN3_ROWS);
            // a rail no term of a row uses is never stored: Stage B reads its +0.0 from
            // here. (Zeroing only those slots, listed in the plan, measured slower: the
            // lanes' scattered stores then miss on lines this sequential fill has in L1.)
            memset(acc, 0, (size_t)(RN3_ROWS * width) * sizeof(double));
            rn3_block(plan + row_offsets[j0], xx, acc);
            rn3_stage_b_rows(acc, rails, rail_count, nb, y + j0);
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
// token, and the keep mask is the same bitwise AND on every token, so each token's
// result is bit-identical to a railnet_linear_fp64_v3 call. A block's plan is read
// once per token block while it is still in cache.
#define RN3_TB 4
#define RN3_TABLE_BUDGET (512 * 1024)  // bytes of token tables per pass, without an L2 size

// Bytes of token tables a pass over the rows may hold: half the core's L2 (the entries hit
// them at random; the plan streams past them), 512 KB where the L2's size is unknown.
// RAILNET_TABLE_BUDGET_KB overrides it. Only the order of the token blocks changes with
// it -- each token's adds are the same -- so the bits do not.
static int64_t rn3_budget = 0;

static int64_t rn3_table_budget(void) {
    if (rn3_budget > 0) {
        return rn3_budget;
    }
    int64_t b = RN3_TABLE_BUDGET;
    const char* env = getenv("RAILNET_TABLE_BUDGET_KB");
    if (env && atol(env) > 0) {
        b = (int64_t)atol(env) * 1024;
    } else {
#if defined(_SC_LEVEL2_CACHE_SIZE)
        const long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (l2 >= 256 * 1024) {
            b = l2 / 2;
        }
#endif
    }
    rn3_budget = b;
    return b;
}

RAILNET_API int64_t railnet_v3_table_budget(int64_t bytes) {
    if (bytes > 0) {
        rn3_budget = bytes;
    } else if (bytes == 0) {
        rn3_budget = 0;  // back to the default (the L2's half, or the environment's)
    }
    return rn3_table_budget();
}

// xxb[e * RN3_TB + b] = entry e of token b's signed table; acc[slot * RN3_TB + b].
static void rn3_block_tb(const uint16_t* p, const double* xxb, double* acc) {
    const uint32_t n_groups = (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    p += 2;
#if defined(__AVX2__)
    static_assert(RN3_TB == 4, "one AVX2 register per lane");
    __m256d a[RN3_STEP];
    for (int k = 0; k < RN3_STEP; ++k) {
        a[k] = _mm256_setzero_pd();
    }
    for (uint32_t g = 0; g < n_groups; ++g) {
        const int32_t len = p[0];
        const unsigned keep = p[1];
        const uint16_t* slot = p + 2;
        p += RN3_HDR;
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            uint64_t w[2];  // lanes 0-7 in two loads, as in rn3_block
            memcpy(w, p, 16);
            for (int k = 0; k < 8; ++k) {
                const size_t e = (size_t)((w[k >> 2] >> (16 * (k & 3))) & 0xFFFF);
                // aligned: the table is 64-byte aligned and an entry is 32 bytes
                a[k] = _mm256_add_pd(a[k], _mm256_load_pd(xxb + e * RN3_TB));
            }
            a[8] = _mm256_add_pd(a[8], _mm256_load_pd(xxb + (size_t)p[8] * RN3_TB));
        }
        for (int k = 0; k < RN3_STEP; ++k) {
            _mm256_storeu_pd(acc + (size_t)slot[k] * RN3_TB, a[k]);
            const __m256d m =
                _mm256_castsi256_pd(_mm256_set1_epi64x(-(int64_t)((keep >> k) & 1u)));
            a[k] = _mm256_and_pd(a[k], m);
        }
    }
#else
    double a[RN3_STEP][RN3_TB] = {{0.0}};
    for (uint32_t g = 0; g < n_groups; ++g) {
        const int32_t len = p[0];
        const unsigned keep = p[1];
        const uint16_t* slot = p + 2;
        p += RN3_HDR;
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            for (int k = 0; k < RN3_STEP; ++k) {
                for (int b = 0; b < RN3_TB; ++b) {
                    a[k][b] += xxb[(size_t)p[k] * RN3_TB + b];
                }
            }
        }
        for (int k = 0; k < RN3_STEP; ++k) {
            memcpy(acc + (size_t)slot[k] * RN3_TB, a[k], sizeof a[k]);
            for (int b = 0; b < RN3_TB; ++b) {
                a[k][b] = rn3_keep(a[k][b], keep, k);
            }
        }
    }
#endif
}

// Stage B of a block for a token block: acc[(r * RN3_ROWS + b) * RN3_TB + t]; each row's
// tokens as vector lanes (per row and token the rn_stage_b sequence), the block's rows as
// eight independent chains. y[t * out_features + b] for t < nt, b < nr.
// ``tbs``: tokens per (rail, row) entry of acc (RN3_TB, or 8 for the 8-token blocks, whose
// two halves of four go through here one after the other).
static inline void rn3_stage_b_rows_tbs(const double* acc, int tbs, const double* rails,
                                        int32_t rail_count, int nr, int nt, double* y,
                                        int64_t out_features) {
#if defined(__AVX2__)
    static_assert(RN3_TB == 4, "one AVX2 vector of tokens per row");
    __m256d s[RN3_ROWS];
    const __m256d r0 = _mm256_set1_pd(rails[0]);
    for (int b = 0; b < RN3_ROWS; ++b) {
        s[b] = _mm256_mul_pd(_mm256_loadu_pd(acc + b * tbs), r0);
    }
    for (int32_t r = 1; r < rail_count; ++r) {
        const __m256d rv = _mm256_set1_pd(rails[r]);
        const double* a = acc + (int64_t)r * RN3_ROWS * tbs;
        for (int b = 0; b < RN3_ROWS; ++b) {
            s[b] = _mm256_add_pd(s[b], _mm256_mul_pd(_mm256_loadu_pd(a + b * tbs), rv));
        }
    }
    for (int b = 0; b < nr; ++b) {
        double out[RN3_TB];
        _mm256_storeu_pd(out, s[b]);
        for (int t = 0; t < nt; ++t) {
            y[(int64_t)t * out_features + b] = out[t];
        }
    }
#else
    for (int b = 0; b < nr; ++b) {
        for (int t = 0; t < nt; ++t) {
            y[(int64_t)t * out_features + b] =
                rn_stage_b(acc + b * tbs + t, rails, rail_count, RN3_ROWS * tbs);
        }
    }
#endif
}

static inline void rn3_stage_b_rows_tb(const double* acc, const double* rails, int32_t rail_count,
                                       int nr, int nt, double* y, int64_t out_features) {
    rn3_stage_b_rows_tbs(acc, RN3_TB, rails, rail_count, nr, nt, y, out_features);
}

#if defined(__AVX2__)
// Eight tokens a pass (two AVX2 vectors per lane): each plan entry's index is decoded once
// for eight tokens, and an entry's eight values are one cache line of the token table --
// half the table reads per token of the four-token blocks, which are bound by them (the
// tables live in L2, read at random). Per token the same adds in the same order: the
// same bits as rn3_block_tb and as one railnet_linear_fp64_v3 call.
// xxb8[e * 8 + b] = entry e of token b's signed table; acc[slot * 8 + b].
static void rn3_block_tb8(const uint16_t* p, const double* xxb, double* acc) {
    const uint32_t n_groups = (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    p += 2;
    __m256d lo[RN3_STEP], hi[RN3_STEP];
    for (int k = 0; k < RN3_STEP; ++k) {
        lo[k] = _mm256_setzero_pd();
        hi[k] = _mm256_setzero_pd();
    }
    for (uint32_t g = 0; g < n_groups; ++g) {
        const int32_t len = p[0];
        const unsigned keep = p[1];
        const uint16_t* slot = p + 2;
        p += RN3_HDR;
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            uint64_t w[2];
            memcpy(w, p, 16);
            for (int k = 0; k < 8; ++k) {
                const double* e = xxb + (size_t)((w[k >> 2] >> (16 * (k & 3))) & 0xFFFF) * 8;
                lo[k] = _mm256_add_pd(lo[k], _mm256_load_pd(e));
                hi[k] = _mm256_add_pd(hi[k], _mm256_load_pd(e + 4));
            }
            const double* e8 = xxb + (size_t)p[8] * 8;
            lo[8] = _mm256_add_pd(lo[8], _mm256_load_pd(e8));
            hi[8] = _mm256_add_pd(hi[8], _mm256_load_pd(e8 + 4));
        }
        for (int k = 0; k < RN3_STEP; ++k) {
            double* dst = acc + (size_t)slot[k] * 8;
            _mm256_storeu_pd(dst, lo[k]);
            _mm256_storeu_pd(dst + 4, hi[k]);
            const __m256d m =
                _mm256_castsi256_pd(_mm256_set1_epi64x(-(int64_t)((keep >> k) & 1u)));
            lo[k] = _mm256_and_pd(lo[k], m);
            hi[k] = _mm256_and_pd(hi[k], m);
        }
    }
}
#endif

// The eight-token block with AVX-512 where the CPU and the OS have it: one 512-bit
// vector of tokens per lane -- nine loads and nine adds per plan step, as the four-token
// block, against eighteen and eighteen for two AVX2 vectors, which bound rn3_block_tb8.
// The same IEEE double adds per token in the same order (no FMA), and the keep mask
// clears an accumulator to +0.0 as the AND does: the bits of rn3_block_tb8. Chosen at
// run time (railnet_v3_avx512); the library is still built for AVX2.
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  #define RN3_AVX512 1
  #define RN3_AVX512_FN __attribute__((target("avx512f")))
#elif defined(_MSC_VER) && defined(_M_X64)
  #define RN3_AVX512 1
  #define RN3_AVX512_FN
#endif

#if defined(RN3_AVX512)
RN3_AVX512_FN static void rn3_block_tb8_avx512(const uint16_t* p, const double* xxb,
                                               double* acc) {
    const uint32_t n_groups = (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    p += 2;
    __m512d a[RN3_STEP];
    for (int k = 0; k < RN3_STEP; ++k) {
        a[k] = _mm512_setzero_pd();
    }
    for (uint32_t g = 0; g < n_groups; ++g) {
        const int32_t len = p[0];
        const unsigned keep = p[1];
        const uint16_t* slot = p + 2;
        p += RN3_HDR;
        for (int32_t s = 0; s < len; ++s, p += RN3_STEP) {
            uint64_t w[2];
            memcpy(w, p, 16);
            for (int k = 0; k < 8; ++k) {
                // aligned: the table is 64-byte aligned and an entry is 64 bytes
                const double* e = xxb + (size_t)((w[k >> 2] >> (16 * (k & 3))) & 0xFFFF) * 8;
                a[k] = _mm512_add_pd(a[k], _mm512_load_pd(e));
            }
            a[8] = _mm512_add_pd(a[8], _mm512_load_pd(xxb + (size_t)p[8] * 8));
        }
        for (int k = 0; k < RN3_STEP; ++k) {
            _mm512_storeu_pd(acc + (size_t)slot[k] * 8, a[k]);
            if (!((keep >> k) & 1u)) {
                a[k] = _mm512_setzero_pd();
            }
        }
    }
}

static int rn3_avx512_supported(void) {
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) {
        return 0;
    }
    __cpuid(r, 1);
    if (!(r[2] & (1 << 27))) {  // OSXSAVE
        return 0;
    }
    __cpuidex(r, 7, 0);
    if (!(r[1] & (1 << 16))) {  // AVX512F
        return 0;
    }
    return (_xgetbv(0) & 0xE6) == 0xE6;  // the OS saves the SSE, AVX and AVX-512 state
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") ? 1 : 0;  // checks the OS's XCR0 too
#endif
}
#endif

// -1: undecided (the CPU's answer on first use, unless RAILNET_AVX512=0); 0 / 1 fixed.
static int rn3_avx512_mode = -1;

static int rn3_use_avx512(void) {
    int mode = rn3_avx512_mode;
    if (mode < 0) {
#if defined(RN3_AVX512)
        const char* env = getenv("RAILNET_AVX512");
        mode = (env && env[0] == '0') ? 0 : rn3_avx512_supported();
#else
        mode = 0;
#endif
        rn3_avx512_mode = mode;
    }
    return mode;
}

RAILNET_API int railnet_v3_avx512(int mode) {
    if (mode == 0) {
        rn3_avx512_mode = 0;
    } else if (mode > 0) {
#if defined(RN3_AVX512)
        rn3_avx512_mode = rn3_avx512_supported();
#else
        rn3_avx512_mode = 0;
#endif
    }
    return rn3_use_avx512();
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
        rail_count <= 0 || rail_count > RN3_MAX_RAILS) {
        return -2;
    }
    // tokens per block: 8 when there are more than 4 (AVX2 builds), else 4
#if defined(__AVX2__)
    const int64_t TB = n_tokens > RN3_TB ? 8 : RN3_TB;
#else
    const int64_t TB = RN3_TB;
#endif
    const int64_t n_tblocks = (n_tokens + TB - 1) / TB;
    const int64_t table = 2 * in_features + 1;
#if defined(__AVX2__) && defined(RN3_AVX512)
    const int avx512 = TB == 8 && rn3_use_avx512();
#endif
    // Per token block: the signed tables of its tokens, interleaved token-minor.
    // Aligned to a cache line, so no entry's TB doubles straddle two lines.
    void* xxb_mem = malloc((size_t)(n_tblocks * table * TB) * sizeof(double) + 64);
    if (!xxb_mem) {
        return -3;
    }
    double* xxb = (double*)(((uintptr_t)xxb_mem + 63) & ~(uintptr_t)63);
    for (int64_t tb = 0; tb < n_tblocks; ++tb) {
        double* dst = xxb + tb * table * TB;
        for (int64_t b = 0; b < TB; ++b) {
            const int64_t tok = tb * TB + b;
            for (int64_t i = 0; i < in_features; ++i) {
                const double v = tok < n_tokens ? x[tok * in_features + i] : 0.0;
                dst[i * TB + b] = v;
                dst[(in_features + 1 + i) * TB + b] = -v;
            }
            dst[in_features * TB + b] = 0.0;
        }
    }
    const int64_t n_blocks = (out_features + RN3_ROWS - 1) / RN3_ROWS;
    const int64_t width = rail_count + 1;
    int status = 0;
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    // Token blocks go in groups whose tables fit in about half a core's L2 (the
    // entries hit them at random): within a group every row block runs all its
    // token blocks while its plan is in L1, and the plan is streamed once per group.
    const int64_t tblock_bytes = table * TB * (int64_t)sizeof(double);
    int64_t group = rn3_table_budget() / tblock_bytes;
    if (group < 1) {
        group = 1;
    }
    #pragma omp parallel
    {
        double* acc = (double*)malloc((size_t)(RN3_ROWS * width * TB) * sizeof(double));
        if (!acc) {
            #pragma omp atomic write
            status = -3;
        }
        for (int64_t t0 = 0; t0 < n_tblocks; t0 += group) {
            const int64_t t1 = t0 + group < n_tblocks ? t0 + group : n_tblocks;
            #pragma omp for schedule(guided)
            for (int64_t blk = 0; blk < n_blocks; ++blk) {
                if (!acc) {
                    continue;
                }
                const int64_t j0 = blk * RN3_ROWS;
                const int nr = (int)(out_features - j0 < RN3_ROWS ? out_features - j0 : RN3_ROWS);
                for (int64_t tb = t0; tb < t1; ++tb) {
                    memset(acc, 0, (size_t)(RN3_ROWS * width * TB) * sizeof(double));
                    int64_t nt = n_tokens - tb * TB;
                    if (nt > TB) {
                        nt = TB;
                    }
                    double* yb = y + tb * TB * out_features + j0;
#if defined(__AVX2__)
                    if (TB == 8) {
  #if defined(RN3_AVX512)
                        if (avx512) {
                            rn3_block_tb8_avx512(plan + row_offsets[j0], xxb + tb * table * 8,
                                                 acc);
                        } else
  #endif
                        rn3_block_tb8(plan + row_offsets[j0], xxb + tb * table * 8, acc);
                        // the two halves of four tokens, each the four-token Stage B
                        rn3_stage_b_rows_tbs(acc, 8, rails, rail_count, nr,
                                             (int)(nt < 4 ? nt : 4), yb, out_features);
                        if (nt > 4) {
                            rn3_stage_b_rows_tbs(acc + 4, 8, rails, rail_count, nr, (int)(nt - 4),
                                                 yb + 4 * out_features, out_features);
                        }
                        continue;
                    }
#endif
                    rn3_block_tb(plan + row_offsets[j0], xxb + tb * table * RN3_TB, acc);
                    rn3_stage_b_rows_tb(acc, rails, rail_count, nr, (int)nt, yb, out_features);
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
    #pragma omp parallel for schedule(guided)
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

// ---------------------------------------------------------------------------
// LM head in a defined order (LM head order version 1)
//
// logits[v] = sum_i E[v, i] * h[i] for a (vocab, hidden) table of 16-bit float
// patterns, in this order, whatever the thread count or the machine:
//   p_k (k = 0..7) starts at +0.0 and adds fl(E[v, i] * h[i]) for i = k, k + 8,
//   k + 16, ... in increasing i -- a product rounded, then a sum rounded, no FMA;
//   logits[v] = ((p_0 + p_1) + (p_2 + p_3)) + ((p_4 + p_5) + (p_6 + p_7)).
// railnet/embedding.py: lm_head_reference is the same definition in numpy.
// Before it, the logits were BLAS dgemv's over 32,768-row chunks: an order that
// depends on the BLAS build, its blocking and its thread count.
//
// E is decoded exactly: BF16 (fmt 0) by a 16-bit shift to float32, then widened;
// any other format (fmt 1) through a 65,536-entry table the caller builds with its
// reference decoder. Rows are independent, so they run in parallel, four at a time
// (eight independent add chains) to cover the add latency; E is read once, as
// stored, instead of being widened to a float64 copy first.
// ---------------------------------------------------------------------------

#define RN_LMH_LANES 8

static inline double rn_lmh_combine(const double* p) {
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// One row, scalar: the definition as written (also the tail of the vector path).
static inline void rn_lmh_row_scalar(const uint16_t* e, int64_t i0, int64_t hidden, const double* h,
                                     int32_t fmt, const double* table, double* p) {
    for (int64_t i = i0; i < hidden; ++i) {
        const double w = fmt == 0 ? rn_bf16_value(e[i]) : table[e[i]];
        volatile double prod = w * h[i];  // keep mul and add separate
        p[i & (RN_LMH_LANES - 1)] += prod;
    }
}

RAILNET_API int railnet_lm_head_order_version(void) {
    return 1;
}

// Rows v0 .. v0 + nr - 1 (nr <= 4) of the LM head for one hidden vector, in the defined
// order: four rows at a time with AVX2 (BF16), the scalar definition otherwise.
static inline void rn_lmh_quad(const uint16_t* rows, int64_t v0, int nr, int64_t hidden,
                               int32_t fmt, const double* table, const double* h, double* out) {
    double p[4][RN_LMH_LANES];
    int64_t i0 = 0;
#if defined(__AVX2__)
    const int64_t body = hidden - hidden % RN_LMH_LANES;  // whole groups of eight
    if (nr == 4 && fmt == 0) {
        __m256d a[4][2];
        for (int r = 0; r < 4; ++r) {
            a[r][0] = _mm256_setzero_pd();
            a[r][1] = _mm256_setzero_pd();
        }
        for (int64_t i = 0; i < body; i += RN_LMH_LANES) {
            const __m256d h0 = _mm256_loadu_pd(h + i);
            const __m256d h1 = _mm256_loadu_pd(h + i + 4);
            for (int r = 0; r < 4; ++r) {
                const __m128i raw =
                    _mm_loadu_si128((const __m128i*)(rows + (v0 + r) * hidden + i));
                const __m256 f =
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                const __m256d e0 = _mm256_cvtps_pd(_mm256_castps256_ps128(f));
                const __m256d e1 = _mm256_cvtps_pd(_mm256_extractf128_ps(f, 1));
                // a separate multiply and add (the library is built without contraction)
                a[r][0] = _mm256_add_pd(a[r][0], _mm256_mul_pd(e0, h0));
                a[r][1] = _mm256_add_pd(a[r][1], _mm256_mul_pd(e1, h1));
            }
        }
        for (int r = 0; r < 4; ++r) {
            _mm256_storeu_pd(p[r], a[r][0]);
            _mm256_storeu_pd(p[r] + 4, a[r][1]);
        }
        i0 = body;
    }
#endif
    for (int r = 0; r < nr; ++r) {
        if (i0 == 0) {
            for (int k = 0; k < RN_LMH_LANES; ++k) {
                p[r][k] = 0.0;
            }
        }
        rn_lmh_row_scalar(rows + (v0 + r) * hidden, i0, hidden, h, fmt, table, p[r]);
        out[v0 + r] = rn_lmh_combine(p[r]);
    }
}

// n hidden vectors at once (h: n x hidden, out: n x vocab): each group of four table
// rows is read once from memory and applied to every vector while it is in cache, so
// the table -- 604 MB for Gemma3 1B, what bounds the LM head -- streams once per call
// instead of once per vector. Every logit is the single-vector kernel's, bit for bit.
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
) {
    if (vocab < 0 || hidden <= 0 || n < 0 || (fmt != 0 && fmt != 1)) {
        return -2;
    }
    if (vocab == 0 || n == 0) {
        return 0;
    }
    if (!rows || !h || !out || (fmt == 1 && !table)) {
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
    const int64_t n_quads = (vocab + 3) / 4;
    #pragma omp parallel for schedule(guided)
    for (int64_t qd = 0; qd < n_quads; ++qd) {
        const int64_t v0 = qd * 4;
        const int nr = (int)(vocab - v0 < 4 ? vocab - v0 : 4);
        for (int64_t j = 0; j < n; ++j) {
            rn_lmh_quad(rows, v0, nr, hidden, fmt, table, h + j * hidden, out + j * vocab);
        }
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    return 0;
}

RAILNET_API int railnet_lm_head_fp64(
    const uint16_t* rows,
    int64_t vocab,
    int64_t hidden,
    int32_t fmt,
    const double* table,
    const double* h,
    double* out,
    int32_t num_threads
) {
    return railnet_lm_head_fp64_batch(rows, vocab, hidden, fmt, table, h, 1, out, num_threads);
}

// ---------------------------------------------------------------------------
// The LM head's argmax from an int8 copy of its table (railnet/embedding.py:
// Q8ArgmaxHead)
//
// Greedy decoding needs only the LM head's largest logit, and the LM head is bound by
// reading its table (604 MB of BF16 for Gemma3 1B). An int8 copy -- one scale per row,
// s_v = max_i |E[v, i]| / 127, q[v, i] = round(E[v, i] / s_v) -- is half the bytes. With
// h quantized too (g = round(h / s_h), int16), the approximation s_v s_h (q[v] . g) is an
// exact integer sum, and
//   |E[v] . h - s_v s_h (q[v] . g)| <= ||E[v] - s_v q[v]||_2 ||h||_2 + (s_h / 2) s_v ||q[v]||_1
// (Cauchy-Schwarz on the row's residual; |h_i - s_h g_i| <= s_h / 2). Rows whose upper
// bound reaches the largest lower bound are the only ones that can hold the exact
// maximum; the caller computes those exactly in the LM head order
// (railnet_lm_head_fp64), and the argmax is the full LM head's.
//
// build: q, s, the residual norm, the row norm and s_v ||q[v]||_1.
// approx: out[j, v] = s_v * s_h[j] * (q[v] . g[j]) -- integer products summed in int32
// lanes (vpmaddwd, at most 1,024 values per block, then int64), so every machine and
// path gives the same bits.
// ---------------------------------------------------------------------------

RAILNET_API int railnet_lm_head_q8_build(
    const uint16_t* rows,
    int64_t vocab,
    int64_t hidden,
    int32_t fmt,
    const double* table,
    int8_t* q,
    double* scale,
    double* resid,
    double* norm,
    double* l1,
    int32_t num_threads
) {
    if (vocab < 0 || hidden <= 0 || (fmt != 0 && fmt != 1)) {
        return -2;
    }
    if (!rows || !q || !scale || !resid || !norm || !l1 || (fmt == 1 && !table)) {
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
    #pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < vocab; ++v) {
        const uint16_t* e = rows + v * hidden;
        int8_t* qv = q + v * hidden;
        double m = 0.0, nn = 0.0;
        for (int64_t i = 0; i < hidden; ++i) {
            const double w = fmt == 0 ? rn_bf16_value(e[i]) : table[e[i]];
            const double a = w < 0 ? -w : w;
            m = a > m ? a : m;
            nn += w * w;
        }
        const double sv = m > 0.0 ? m / 127.0 : 1.0;
        double rr = 0.0, aq = 0.0;
        for (int64_t i = 0; i < hidden; ++i) {
            const double w = fmt == 0 ? rn_bf16_value(e[i]) : table[e[i]];
            double t = nearbyint(w / sv);
            t = t > 127.0 ? 127.0 : (t < -127.0 ? -127.0 : t);
            qv[i] = (int8_t)t;
            const double r = w - sv * t;
            rr += r * r;
            aq += t < 0 ? -t : t;
        }
        scale[v] = sv;
        resid[v] = sqrt(rr);
        norm[v] = sqrt(nn);
        l1[v] = sv * aq;
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    return 0;
}

// q[v] . g for one row and up to 16 int16 vectors, exactly.
static inline void rn_q8_dots(const int8_t* qv, const int16_t* g, int64_t hidden, int64_t n,
                              int64_t* dot) {
    for (int64_t j = 0; j < n; ++j) {
        dot[j] = 0;
    }
    int64_t i0 = 0;
#if defined(__AVX2__)
    const int64_t body = hidden - hidden % 16;
    for (int64_t b0 = 0; b0 < body; b0 += 1024) {  // int32 lanes: <= 64 pair sums each
        const int64_t b1 = b0 + 1024 < body ? b0 + 1024 : body;
        __m256i acc[16];
        for (int64_t j = 0; j < n; ++j) {
            acc[j] = _mm256_setzero_si256();
        }
        for (int64_t i = b0; i < b1; i += 16) {
            const __m256i w = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(qv + i)));
            for (int64_t j = 0; j < n; ++j) {
                const __m256i x = _mm256_loadu_si256((const __m256i*)(g + j * hidden + i));
                acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(w, x));
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            int32_t lanes[8];
            _mm256_storeu_si256((__m256i*)lanes, acc[j]);
            for (int k = 0; k < 8; ++k) {
                dot[j] += lanes[k];
            }
        }
    }
    i0 = body;
#endif
    for (int64_t i = i0; i < hidden; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            dot[j] += (int64_t)qv[i] * (int64_t)g[j * hidden + i];
        }
    }
}

RAILNET_API int railnet_lm_head_q8_approx(
    const int8_t* q,
    const double* scale,
    int64_t vocab,
    int64_t hidden,
    const int16_t* g,
    const double* g_scale,
    int64_t n,
    double* out,
    int32_t num_threads
) {
    if (vocab < 0 || hidden <= 0 || n < 0 || n > 16) {
        return -2;
    }
    if (vocab == 0 || n == 0) {
        return 0;
    }
    if (!q || !scale || !g || !g_scale || !out) {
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
    #pragma omp parallel for schedule(static, 512)
    for (int64_t v = 0; v < vocab; ++v) {
        int64_t dot[16];
        rn_q8_dots(q + v * hidden, g, hidden, n, dot);
        for (int64_t j = 0; j < n; ++j) {
            out[j * vocab + v] = scale[v] * g_scale[j] * (double)dot[j];
        }
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    return 0;
}

// ---------------------------------------------------------------------------
// Bit-packed route ids (railnet/artifacts/route_packing.py: pack_route_ids)
//
// `count` ids of `width` bits (1-25), MSB first, back to back from bit 0. Id i
// starts at bit i * width and lies within the four bytes from byte (i*w) >> 3
// (width + 7 <= 32). Eight ids fill exactly `width` bytes, so a row of eight
// starts on a byte and rows unpack in parallel. Bytes past `nbytes` read as 0
// (only the last ids of a buffer packed without slack reach them). out_bytes: 2
// (uint16, width <= 16), 4 (int32) or 8 (int64).
// ---------------------------------------------------------------------------

RAILNET_API int railnet_unpack_route_ids(
    const uint8_t* packed,
    int64_t nbytes,
    int32_t width,
    int64_t count,
    int32_t out_bytes,
    void* out,
    int32_t num_threads
) {
    if (width < 1 || width > 25 || count < 0 || nbytes < 0 ||
        (out_bytes != 2 && out_bytes != 4 && out_bytes != 8) || (out_bytes == 2 && width > 16)) {
        return -2;
    }
    if (count == 0) {
        return 0;
    }
    if (!packed || !out) {
        return -1;
    }
    if (nbytes < (count * (int64_t)width + 7) / 8) {
        return -2;  // the ids do not fit the buffer
    }
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
#else
    (void)num_threads;
#endif
    const uint32_t mask = (uint32_t)((1u << width) - 1u);
    const int64_t rows = (count + 7) / 8;
    const int64_t per_block = 1 << 13;  // rows per work item
    const int64_t n_blocks = (rows + per_block - 1) / per_block;
    #pragma omp parallel for schedule(guided)
    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        const int64_t i0 = blk * per_block * 8;
        const int64_t i1 = (blk + 1) * per_block * 8 < count ? (blk + 1) * per_block * 8 : count;
        for (int64_t i = i0; i < i1; ++i) {
            const int64_t bit = i * (int64_t)width;
            const int64_t b = bit >> 3;
            uint32_t word;
            if (b + 4 <= nbytes) {
                word = ((uint32_t)packed[b] << 24) | ((uint32_t)packed[b + 1] << 16) |
                       ((uint32_t)packed[b + 2] << 8) | (uint32_t)packed[b + 3];
            } else {
                word = 0;
                for (int k = 0; k < 4; ++k) {
                    word = (word << 8) | (b + k < nbytes ? (uint32_t)packed[b + k] : 0u);
                }
            }
            const uint32_t v = (word >> (32 - width - (int)(bit & 7))) & mask;
            if (out_bytes == 2) {
                ((uint16_t*)out)[i] = (uint16_t)v;
            } else if (out_bytes == 4) {
                ((int32_t*)out)[i] = (int32_t)v;
            } else {
                ((int64_t*)out)[i] = (int64_t)v;
            }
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

        #pragma omp for schedule(guided)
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

        #pragma omp for schedule(guided)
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


// ---------------------------------------------------------------------------
// The exact-weight card's linear, exactly (railnet/runtime/bf16w_card_emulator.py)
//
// out[t, o] = float32 bits of round_to_nearest_even(sum_i sig[w] * q[t, i] * 2^(eeff[w] - e0))
// for 16-bit weight patterns w = W[o, i] (sig: signed significand, 0 for a dead pattern;
// eeff: effective exponent, >= e0 for every live pattern) and integer activations
// |q| < 2^31, in_f <= 8192. Per output and token the terms go into one int64 bucket per
// exponent (|sig * q| < 2^42, a bucket below 2^55), the buckets into a 384-bit two's
// complement integer, and that is rounded once -- as railnet.runtime.bf16_tile_model.
// int_to_f32_bits does: no subnormals (an integer), 2^128 and above to infinity.
// q is (in_f, T) row-major (a token's activations interleaved), so the inner loop runs
// over tokens. Returns -1 for a null pointer, -2 for arguments out of range.
// ---------------------------------------------------------------------------

namespace {

const int RN_EX_LIMBS = 6;  // 384 bits: 2^55 buckets shifted by up to 253 binades

// l += (int64 v) << s, two's complement over RN_EX_LIMBS limbs
inline void rn_ex_add_shifted(uint64_t* l, int64_t v, int s) {
    const int limb = s >> 6, off = s & 63;
    const uint64_t ext = v < 0 ? ~0ULL : 0ULL;
    uint64_t parts[3];
    parts[0] = (uint64_t)v << off;
    parts[1] = off ? (uint64_t)(v >> (64 - off)) : ext;  // arithmetic shift: sign-filled
    parts[2] = ext;
    uint64_t carry = 0;
    for (int k = limb; k < RN_EX_LIMBS; ++k) {
        const uint64_t add = k - limb < 3 ? parts[k - limb] : ext;
        const uint64_t a = l[k];
        uint64_t sum = a + add;
        uint64_t c1 = sum < a;
        const uint64_t sum2 = sum + carry;
        c1 |= sum2 < sum;
        l[k] = sum2;
        carry = c1;
    }
}

inline int rn_ex_top_bit(uint64_t v) {  // v != 0
#if defined(_MSC_VER)
    unsigned long idx;
    _BitScanReverse64(&idx, v);
    return (int)idx;
#else
    return 63 - __builtin_clzll(v);
#endif
}

inline int rn_ex_bit(const uint64_t* m, int p) {
    return (int)((m[p >> 6] >> (p & 63)) & 1ULL);
}

// any bit of m below position p set
inline bool rn_ex_any_below(const uint64_t* m, int p) {
    const int limb = p >> 6, off = p & 63;
    for (int k = 0; k < limb; ++k) {
        if (m[k]) return true;
    }
    return off && (m[limb] & ((1ULL << off) - 1ULL));
}

inline uint32_t rn_ex_to_f32_bits(const uint64_t* l) {
    uint64_t m[RN_EX_LIMBS];
    const bool neg = (l[RN_EX_LIMBS - 1] >> 63) != 0;
    uint64_t carry = 1;
    for (int k = 0; k < RN_EX_LIMBS; ++k) {  // magnitude: negate if negative
        const uint64_t v = neg ? ~l[k] : l[k];
        if (neg) {
            const uint64_t s = v + carry;
            carry = s < v;
            m[k] = s;
        } else {
            m[k] = v;
        }
    }
    int top = -1;
    for (int k = RN_EX_LIMBS - 1; k >= 0 && top < 0; --k) {
        if (m[k]) top = k * 64 + rn_ex_top_bit(m[k]);
    }
    if (top < 0) return 0;
    const uint32_t sign = neg ? 0x80000000u : 0u;
    int e = top;
    uint64_t kept = 0;
    if (e > 23) {
        const int shift = e - 23;
        for (int b = 0; b < 24; ++b) kept |= (uint64_t)rn_ex_bit(m, shift + b) << b;
        const int half = rn_ex_bit(m, shift - 1);
        const bool below = rn_ex_any_below(m, shift - 1);
        if (half && (below || (kept & 1))) {
            kept += 1;
            if (kept == (1ULL << 24)) {
                kept >>= 1;
                e += 1;
            }
        }
    } else {
        kept = m[0] << (23 - e);
    }
    if (e + 127 >= 255) return sign | 0x7F800000u;
    return sign | ((uint32_t)(e + 127) << 23) | (uint32_t)(kept & 0x7FFFFF);
}

// l (RN_EX_LIMBS limbs, two's complement) as a 128-bit integer (lo, hi); false if it
// does not fit
inline bool rn_ex_to_s128(const uint64_t* l, uint64_t* lo, int64_t* hi) {
    const uint64_t ext = (l[1] >> 63) ? ~0ULL : 0ULL;
    for (int k = 2; k < RN_EX_LIMBS; ++k) {
        if (l[k] != ext) return false;
    }
    *lo = l[0];
    *hi = (int64_t)l[1];
    return true;
}

// out (and, if s_lo, the exact sums as 128-bit integers s_lo + s_hi * 2^64)
int rn_exact_linear(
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
) {
    if (out_f < 0 || in_f < 0 || in_f > 8192 || tokens < 0 || span < 1 || span > 254) {
        return -2;
    }
    if (out_f == 0 || tokens == 0) {
        return 0;
    }
    if (!w || !q || !sig || !eeff || !out || (s_lo && !s_hi) || (s_hi && !s_lo)) {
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
    int bad = 0, wide = 0;
    #pragma omp parallel
    {
        std::vector<int64_t> acc((size_t)(tokens * span));
        std::vector<uint8_t> used((size_t)span);
        #pragma omp for schedule(guided)
        for (int64_t o = 0; o < out_f; ++o) {
            std::fill(acc.begin(), acc.end(), 0);
            std::fill(used.begin(), used.end(), 0);
            const uint16_t* row = w + o * in_f;
            for (int64_t i = 0; i < in_f; ++i) {
                const int64_t s = sig[row[i]];
                if (!s) continue;
                const int k = eeff[row[i]] - e0;
                if (k < 0 || k >= span) {
                    bad = 1;
                    continue;
                }
                used[k] = 1;
                const int64_t* qi = q + i * tokens;
                int64_t* a = acc.data() + (int64_t)k * tokens;  // an exponent's tokens together
                for (int64_t t = 0; t < tokens; ++t) a[t] += s * qi[t];
            }
            for (int64_t t = 0; t < tokens; ++t) {
                uint64_t l[RN_EX_LIMBS] = {0, 0, 0, 0, 0, 0};
                for (int k = 0; k < span; ++k) {
                    const int64_t v = acc[(size_t)((int64_t)k * tokens + t)];
                    if (used[k] && v) rn_ex_add_shifted(l, v, k);
                }
                out[t * out_f + o] = rn_ex_to_f32_bits(l);
                if (s_lo && !rn_ex_to_s128(l, s_lo + t * out_f + o, s_hi + t * out_f + o)) {
                    wide = 1;
                }
            }
        }
    }
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(orig_threads);
    }
#endif
    return bad ? -2 : (wide ? -3 : 0);
}

}  // namespace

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
) {
    return rn_exact_linear(
        w, out_f, in_f, q, tokens, sig, eeff, e0, span, out, nullptr, nullptr, num_threads
    );
}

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
) {
    if (!s_lo || !s_hi) return -1;
    return rn_exact_linear(
        w, out_f, in_f, q, tokens, sig, eeff, e0, span, out, s_lo, s_hi, num_threads
    );
}

// A 16-bit float pattern's value as an integer at the tensor's scale: +/- sig << (eeff - e0)
// (0 for zero; callers exclude Inf / NaN and keep eeff - e0 in [0, 62 - mant]: below 2^63).
static inline int64_t rn_pattern_int(uint32_t b, int mant, int expb, int e0) {
    const uint32_t e = (b >> mant) & ((1u << expb) - 1u);
    const uint32_t m = b & ((1u << mant) - 1u);
    const int64_t sig = (int64_t)(e ? (m | (1u << mant)) : m);
    const int k = (e ? (int)e : 1) - e0;
    const int64_t v = sig ? (sig << (k < 0 ? 0 : k)) : 0;
    return (b >> 15) ? -v : v;
}

// A receipt verifier's key for one weight tensor (railnet/verification/receipts.py): per
// prime p, w[p, i] = sum_j u[p, j] * W[j, i] mod p, W the weights decoded as integers
// (rn_pattern_int; mant / expb: the format's mantissa and exponent bits), and the largest
// row sum of |W| as a 128-bit integer. Exact: 128-bit accumulators, no table. Returns -3 if
// out_f > 2^26, -4 if a live weight's exponent is outside [e0, e0 + 62 - mant].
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
) {
    if (out_f < 0 || in_f < 0 || num_primes < 1 || num_primes > 16) return -2;
    if (mant < 1 || expb < 1 || mant + expb != 15) return -2;
    if (out_f > (int64_t(1) << 26)) return -3;
    if (!w || !u || !primes || !out_w || !l1_max) return -1;
    typedef __int128 i128;
    typedef unsigned __int128 u128;
    const int P = num_primes;
    const int64_t BLOCK = 128;
    int bad = 0;
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#else
    (void)num_threads;
#endif
    #pragma omp parallel
    {
        std::vector<i128> acc((size_t)(P * BLOCK));
        int64_t vals[BLOCK];
        #pragma omp for schedule(dynamic)
        for (int64_t i0 = 0; i0 < in_f; i0 += BLOCK) {
            const int64_t n = std::min(BLOCK, in_f - i0);
            std::fill(acc.begin(), acc.end(), (i128)0);
            for (int64_t j = 0; j < out_f; ++j) {
                const uint16_t* row = w + j * in_f + i0;
                for (int64_t i = 0; i < n; ++i) {
                    const uint32_t b = row[i];
                    const uint32_t e = (b >> mant) & ((1u << expb) - 1u);
                    const int k = (e ? (int)e : 1) - e0;
                    if ((k < 0 || k > 62 - mant) && (b & 0x7FFFu)) bad = 1;
                    vals[i] = rn_pattern_int(b, mant, expb, e0);
                }
                for (int p = 0; p < P; ++p) {
                    const int64_t up = u[(int64_t)p * out_f + j];
                    i128* ap = acc.data() + (int64_t)p * BLOCK;
                    for (int64_t i = 0; i < n; ++i) ap[i] += (i128)up * vals[i];
                }
            }
            for (int p = 0; p < P; ++p) {
                const i128 m = (i128)primes[p];
                for (int64_t i = 0; i < n; ++i) {
                    i128 r = acc[(int64_t)p * BLOCK + i] % m;
                    if (r < 0) r += m;
                    out_w[(int64_t)p * in_f + i0 + i] = (int64_t)r;
                }
            }
        }
    }
    u128 best = 0;
    #pragma omp parallel
    {
        u128 mine = 0;
        #pragma omp for schedule(static)
        for (int64_t j = 0; j < out_f; ++j) {
            const uint16_t* row = w + j * in_f;
            u128 sum = 0;
            for (int64_t i = 0; i < in_f; ++i) {
                const int64_t v = rn_pattern_int(row[i], mant, expb, e0);
                sum += (u128)(uint64_t)(v < 0 ? -v : v);
            }
            if (sum > mine) mine = sum;
        }
        #pragma omp critical
        {
            if (mine > best) best = mine;
        }
    }
#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(orig_threads);
#endif
    l1_max[0] = (uint64_t)best;
    l1_max[1] = (uint64_t)(best >> 64);
    return bad ? -4 : 0;
}

// One side of a receipt's check: out[p, t] = sum_j u[p, j] * S[t, j] mod primes[p], the sums
// S = s_lo + s_hi * 2^64 (128-bit two's complement), exact: sum u * s_lo below 2^127 and
// sum u * s_hi in 128 bits for m < 2^31 and u below 2^32.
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
) {
    if (tokens < 0 || m < 0 || m >= (int64_t(1) << 31) || num_primes < 1) return -2;
    if ((tokens && m) && (!s_lo || !s_hi || !u || !primes || !out)) return -1;
    typedef __int128 i128;
    typedef unsigned __int128 u128;
    const int64_t P = num_primes;
#if defined(_OPENMP)
    int orig_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#else
    (void)num_threads;
#endif
    #pragma omp parallel for schedule(dynamic)
    for (int64_t pt = 0; pt < P * tokens; ++pt) {
        const int64_t p = pt / tokens, t = pt % tokens;
        const int64_t* up = u + p * m;
        const uint64_t* lo = s_lo + t * m;
        const int64_t* hi = s_hi + t * m;
        u128 a = 0;
        i128 b = 0;
        for (int64_t j = 0; j < m; ++j) {
            a += (u128)(uint64_t)up[j] * lo[j];
            b += (i128)up[j] * hi[j];
        }
        const uint64_t q = (uint64_t)primes[p];
        const uint64_t c64 = (uint64_t)(((u128)1 << 64) % q);
        i128 br = b % (i128)q;
        if (br < 0) br += (i128)q;
        out[p * tokens + t] = (int64_t)(((u128)(a % q) + (u128)(uint64_t)br * c64) % q);
    }
#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(orig_threads);
#endif
    return 0;
}

RAILNET_API int railnet_s128_to_f32_bits(
    const uint64_t* s_lo, const int64_t* s_hi, int64_t n, uint32_t* out
) {
    if (n < 0) return -2;
    if (n && (!s_lo || !s_hi || !out)) return -1;
    for (int64_t j = 0; j < n; ++j) {
        uint64_t l[RN_EX_LIMBS];
        l[0] = s_lo[j];
        l[1] = (uint64_t)s_hi[j];
        const uint64_t ext = s_hi[j] < 0 ? ~0ULL : 0ULL;
        for (int k = 2; k < RN_EX_LIMBS; ++k) l[k] = ext;
        out[j] = rn_ex_to_f32_bits(l);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// The host's float64 math in a defined order (railnet/hostmath.py, HOST_MATH_VERSION 1)
//
// numpy's exp, tanh and power run SIMD code picked for the CPU, and its matrix products
// OpenBLAS's kernel for the CPU, so the host's last bits differed from machine to machine.
// These are railnet/hostmath.py's numpy references operation for operation: every step an
// IEEE add, subtract, multiply, divide, round-to-integer or exact scaling by a power of
// two, with no contraction into fused multiply-adds (-ffp-contract=off, /fp:precise).

static const double RN_LN2_HI = 0x1.62e42fee00000p-1;
static const double RN_LN2_LO = 0x1.a39ef35793c76p-33;
static const double RN_INV_LN2 = 0x1.71547652b82fep+0;
static const double RN_EXP_HI = 0x1.62e42fefa39efp+9;
static const double RN_EXP_LO = -0x1.74910d52d3051p+9;
static const double RN_INV_FACT[14] = {
    0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x1.0000000000000p-1, 0x1.5555555555555p-3,
    0x1.5555555555555p-5, 0x1.1111111111111p-7, 0x1.6c16c16c16c17p-10, 0x1.a01a01a01a01ap-13,
    0x1.a01a01a01a01ap-16, 0x1.71de3a556c734p-19, 0x1.27e4fb7789f5cp-22, 0x1.ae64567f544e4p-26,
    0x1.1eed8eff8d898p-29, 0x1.6124613a86d09p-33,
};

RAILNET_API int railnet_host_math_version(void) {
    return 2;  // 2: railnet_host_softmax_rows
}

// 2^k for integer-valued k in [-1022, 1023], exactly
static inline double rn_pow2(double k) {
    const uint64_t bits = (uint64_t)((int64_t)k + 1023) << 52;
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}

// p * 2^k rounded once (p in [0.5, 2), k in [-1100, 1100]): hostmath._scale2
static inline double rn_scale2(double p, double k) {
    if (k > 1023.0) return (p * rn_pow2(k - 1023.0)) * 0x1p+1023;
    if (k < -1022.0) return (p * rn_pow2(k + 1022.0)) * 0x1p-1022;
    return p * rn_pow2(k);
}

static inline double rn_exp_core(double x) {
    const double k = nearbyint(x * RN_INV_LN2);
    const double r = (x - k * RN_LN2_HI) - k * RN_LN2_LO;
    double h = RN_INV_FACT[13];
    for (int n = 12; n >= 0; --n) h = h * r + RN_INV_FACT[n];
    return rn_scale2(h, k);
}

// exp(y) - 1 for y in [0, 44]
static inline double rn_expm1_core(double y) {
    const double k = nearbyint(y * RN_INV_LN2);
    const double r = (y - k * RN_LN2_HI) - k * RN_LN2_LO;
    double h = RN_INV_FACT[13];
    for (int n = 12; n >= 1; --n) h = h * r + RN_INV_FACT[n];
    const double q = h * r;
    const double s = rn_pow2(k);
    return s * q + (s - 1.0);
}

static inline double rn_host_exp1(double x) {
    if (x != x) return x;
    if (x > RN_EXP_HI) return HUGE_VAL;
    if (x < RN_EXP_LO) return 0.0;
    return rn_exp_core(x);
}

static inline double rn_host_tanh1(double x) {
    if (x != x) return x;
    const double a = fabs(x);
    double t = 1.0;
    if (!(a > 22.0)) {
        const double em = rn_expm1_core(2.0 * a);
        t = em / (em + 2.0);
    }
    return copysign(t, x);
}

#if defined(__AVX2__)
// The same operations four values at a time: comparisons and blends select what the
// scalar code's branches do, and multiplying by 1.0 (outside rn_scale2's two ends) is exact.
static inline __m256d rn_v_pow2(__m256d k) {  // 2^k, k integer-valued in [-1022, 1023]
    const __m256d t =
        _mm256_add_pd(_mm256_add_pd(k, _mm256_set1_pd(1023.0)), _mm256_set1_pd(0x1p52));
    return _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(t), 52));
}

static inline __m256d rn_v_scale2(__m256d p, __m256d k) {
    const __m256d hi = _mm256_cmp_pd(k, _mm256_set1_pd(1023.0), _CMP_GT_OQ);
    const __m256d lo = _mm256_cmp_pd(k, _mm256_set1_pd(-1022.0), _CMP_LT_OQ);
    __m256d e = _mm256_blendv_pd(k, _mm256_sub_pd(k, _mm256_set1_pd(1023.0)), hi);
    e = _mm256_blendv_pd(e, _mm256_add_pd(k, _mm256_set1_pd(1022.0)), lo);
    __m256d f = _mm256_blendv_pd(_mm256_set1_pd(1.0), _mm256_set1_pd(0x1p+1023), hi);
    f = _mm256_blendv_pd(f, _mm256_set1_pd(0x1p-1022), lo);
    return _mm256_mul_pd(_mm256_mul_pd(p, rn_v_pow2(e)), f);
}

// k and r of x = k ln 2 + r
static inline __m256d rn_v_reduce(__m256d x, __m256d* r) {
    const __m256d k = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(RN_INV_LN2)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    *r = _mm256_sub_pd(_mm256_sub_pd(x, _mm256_mul_pd(k, _mm256_set1_pd(RN_LN2_HI))),
                       _mm256_mul_pd(k, _mm256_set1_pd(RN_LN2_LO)));
    return k;
}

static inline __m256d rn_v_exp(__m256d x) {
    const __m256d xc =
        _mm256_min_pd(_mm256_max_pd(x, _mm256_set1_pd(RN_EXP_LO)), _mm256_set1_pd(RN_EXP_HI));
    __m256d r;
    const __m256d k = rn_v_reduce(xc, &r);
    __m256d h = _mm256_set1_pd(RN_INV_FACT[13]);
    for (int n = 12; n >= 0; --n)
        h = _mm256_add_pd(_mm256_mul_pd(h, r), _mm256_set1_pd(RN_INV_FACT[n]));
    __m256d y = rn_v_scale2(h, k);
    y = _mm256_blendv_pd(y, _mm256_set1_pd(HUGE_VAL),
                         _mm256_cmp_pd(x, _mm256_set1_pd(RN_EXP_HI), _CMP_GT_OQ));
    y = _mm256_blendv_pd(y, _mm256_setzero_pd(),
                         _mm256_cmp_pd(x, _mm256_set1_pd(RN_EXP_LO), _CMP_LT_OQ));
    return _mm256_blendv_pd(y, x, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
}

static inline __m256d rn_v_tanh(__m256d x) {
    const __m256d sign = _mm256_set1_pd(-0.0);
    const __m256d a = _mm256_andnot_pd(sign, x);
    const __m256d y = _mm256_mul_pd(_mm256_set1_pd(2.0), _mm256_min_pd(a, _mm256_set1_pd(22.0)));
    __m256d r;
    const __m256d k = rn_v_reduce(y, &r);
    __m256d h = _mm256_set1_pd(RN_INV_FACT[13]);
    for (int n = 12; n >= 1; --n)
        h = _mm256_add_pd(_mm256_mul_pd(h, r), _mm256_set1_pd(RN_INV_FACT[n]));
    const __m256d q = _mm256_mul_pd(h, r);
    const __m256d s = rn_v_pow2(k);
    const __m256d em =
        _mm256_add_pd(_mm256_mul_pd(s, q), _mm256_sub_pd(s, _mm256_set1_pd(1.0)));
    __m256d t = _mm256_div_pd(em, _mm256_add_pd(em, _mm256_set1_pd(2.0)));
    t = _mm256_blendv_pd(t, _mm256_set1_pd(1.0),
                         _mm256_cmp_pd(a, _mm256_set1_pd(22.0), _CMP_GT_OQ));
    t = _mm256_or_pd(_mm256_andnot_pd(sign, t), _mm256_and_pd(sign, x));
    return _mm256_blendv_pd(t, x, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
}
#endif

RAILNET_API int railnet_host_exp(const double* x, int64_t n, double* out) {
    if (n < 0) return -2;
    if (n && (!x || !out)) return -1;
    int64_t i = 0;
#if defined(__AVX2__)
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(out + i, rn_v_exp(_mm256_loadu_pd(x + i)));
#endif
    for (; i < n; ++i) out[i] = rn_host_exp1(x[i]);
    return 0;
}

RAILNET_API int railnet_host_tanh(const double* x, int64_t n, double* out) {
    if (n < 0) return -2;
    if (n && (!x || !out)) return -1;
    int64_t i = 0;
#if defined(__AVX2__)
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(out + i, rn_v_tanh(_mm256_loadu_pd(x + i)));
#endif
    for (; i < n; ++i) out[i] = rn_host_tanh1(x[i]);
    return 0;
}

// GELU (tanh form) as railnet/transformer.py's gelu_tanh computes it, in place, step by
// step: t = x * x; t *= x; t *= 0.044715; t += x; t *= c; t = tanh(t); t += 1;
// out = 0.5 * x; out *= t -- and out *= mul[i] when mul is given (the up projection).
static inline double rn_host_gelu1(double x, double c) {
    double t = x * x;
    t = t * x;
    t = t * 0.044715;
    t = t + x;
    t = t * c;
    t = rn_host_tanh1(t);
    t = t + 1.0;
    return (0.5 * x) * t;
}

RAILNET_API int railnet_host_gelu_tanh(const double* x, const double* mul, int64_t n, double c,
                                       double* out) {
    if (n < 0) return -2;
    if (n && (!x || !out)) return -1;
    int64_t i = 0;
#if defined(__AVX2__)
    const __m256d vc = _mm256_set1_pd(c), k3 = _mm256_set1_pd(0.044715);
    for (; i + 4 <= n; i += 4) {
        const __m256d xv = _mm256_loadu_pd(x + i);
        __m256d t = _mm256_mul_pd(_mm256_mul_pd(xv, xv), xv);
        t = _mm256_mul_pd(_mm256_add_pd(_mm256_mul_pd(t, k3), xv), vc);
        t = _mm256_add_pd(rn_v_tanh(t), _mm256_set1_pd(1.0));
        __m256d o = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), xv), t);
        if (mul) o = _mm256_mul_pd(o, _mm256_loadu_pd(mul + i));
        _mm256_storeu_pd(out + i, o);
    }
#endif
    for (; i < n; ++i) {
        const double o = rn_host_gelu1(x[i], c);
        out[i] = mul ? o * mul[i] : o;
    }
    return 0;
}

static inline double rn_combine8(const double* l);

// softmax of n-value rows (hostmath.softmax_reference): e = exp(x - max), the sum in eight
// lanes (index mod 8, increasing) combined as ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)),
// then e / sum.
RAILNET_API int railnet_host_softmax_rows(const double* x, int64_t rows, int64_t n, double* out) {
    if (rows < 0 || n < 0) return -2;
    if (!rows || !n) return 0;
    if (!x || !out) return -1;
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = x + r * n;
        double* o = out + r * n;
        double m = xr[0];
        for (int64_t i = 1; i < n; ++i) m = xr[i] > m ? xr[i] : m;  // as numpy's max, no NaNs
        int64_t i = 0;
#if defined(__AVX2__)
        const __m256d mv = _mm256_set1_pd(m);
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(o + i, rn_v_exp(_mm256_sub_pd(_mm256_loadu_pd(xr + i), mv)));
#endif
        for (; i < n; ++i) o[i] = rn_host_exp1(xr[i] - m);
        double l[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int64_t j = 0;
        for (; j + 8 <= n; j += 8)
            for (int k = 0; k < 8; ++k) l[k] += o[j + k];
        for (int k = 0; j + k < n; ++k) l[k] += o[j + k];
        const double sum = rn_combine8(l);
        for (int64_t k = 0; k < n; ++k) o[k] = o[k] / sum;
    }
    return 0;
}

static inline double rn_combine8(const double* l) {
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

// NR rows of q against every key: the rows share each key's loads
template <int NR>
static void rn_scores_block(const double* q, int64_t q_rs, const double* k, int64_t k_rs,
                            int64_t keys, int64_t dim, double* out, int64_t out_rs) {
    const int64_t full = dim - dim % 8;
    for (int64_t t = 0; t < keys; ++t) {
        const double* kt = k + t * k_rs;
        double l[NR][8];
#if defined(__AVX2__)
        __m256d a[NR][2];
        for (int i = 0; i < NR; ++i) a[i][0] = a[i][1] = _mm256_setzero_pd();
        for (int64_t d = 0; d < full; d += 8) {
            const __m256d k0 = _mm256_loadu_pd(kt + d), k1 = _mm256_loadu_pd(kt + d + 4);
            for (int i = 0; i < NR; ++i) {
                const double* qi = q + i * q_rs + d;
                a[i][0] = _mm256_add_pd(a[i][0], _mm256_mul_pd(_mm256_loadu_pd(qi), k0));
                a[i][1] = _mm256_add_pd(a[i][1], _mm256_mul_pd(_mm256_loadu_pd(qi + 4), k1));
            }
        }
        for (int i = 0; i < NR; ++i) {
            _mm256_storeu_pd(l[i], a[i][0]);
            _mm256_storeu_pd(l[i] + 4, a[i][1]);
        }
#else
        for (int i = 0; i < NR; ++i)
            for (int j = 0; j < 8; ++j) l[i][j] = 0.0;
        for (int64_t d = 0; d < full; d += 8)
            for (int i = 0; i < NR; ++i)
                for (int j = 0; j < 8; ++j) l[i][j] += q[i * q_rs + d + j] * kt[d + j];
#endif
        for (int64_t d = full; d < dim; ++d)
            for (int i = 0; i < NR; ++i) l[i][d - full] += q[i * q_rs + d] * kt[d];
        for (int i = 0; i < NR; ++i) out[i * out_rs + t] = rn_combine8(l[i]);
    }
}

RAILNET_API int railnet_host_attn_scores(
    const double* q, int64_t q_gs, int64_t q_rs, const double* k, int64_t k_gs, int64_t k_rs,
    int64_t groups, int64_t rows, int64_t keys, int64_t dim, double* out) {
    if (groups < 0 || rows < 0 || keys < 0 || dim < 0) return -2;
    if (!groups || !rows || !keys) return 0;
    if (!q || !k || !out) return -1;
    for (int64_t g = 0; g < groups; ++g) {
        const double* qg = q + g * q_gs;
        const double* kg = k + g * k_gs;
        double* og = out + g * rows * keys;
        int64_t r = 0;
        for (; r + 4 <= rows; r += 4)
            rn_scores_block<4>(qg + r * q_rs, q_rs, kg, k_rs, keys, dim, og + r * keys, keys);
        for (; r < rows; ++r)
            rn_scores_block<1>(qg + r * q_rs, q_rs, kg, k_rs, keys, dim, og + r * keys, keys);
    }
    return 0;
}

// out[r, d] = sum_t p[r, t] v[t, d], each sum from +0.0 in increasing t. The value rows
// stream past in order (a decode step's come from memory: walking them by columns instead
// missed the cache on every row), once per block of 4 rows, whose sums stay in the L1
// cache (4 x dim values) and take four keys per load and store.
RAILNET_API int railnet_host_attn_mix(
    const double* p, int64_t p_gs, int64_t p_rs, const double* v, int64_t v_gs, int64_t v_rs,
    int64_t groups, int64_t rows, int64_t keys, int64_t dim, double* out) {
    if (groups < 0 || rows < 0 || keys < 0 || dim < 0) return -2;
    if (!groups || !rows || !dim) return 0;
    if (!p || !v || !out) return -1;
    const int64_t RB = 4;
    std::vector<double> acc((size_t)(RB * dim));
    for (int64_t g = 0; g < groups; ++g) {
        const double* vg = v + g * v_gs;
        for (int64_t r0 = 0; r0 < rows; r0 += RB) {
            const int64_t nr = rows - r0 < RB ? rows - r0 : RB;
            const double* pr = p + g * p_gs + r0 * p_rs;
            std::fill(acc.begin(), acc.end(), 0.0);
            int64_t t = 0;
            for (; t + 4 <= keys; t += 4) {
                const double* v0 = vg + t * v_rs;
                const double* v1 = v0 + v_rs;
                const double* v2 = v1 + v_rs;
                const double* v3 = v2 + v_rs;
                for (int64_t i = 0; i < nr; ++i) {
                    const double* pi = pr + i * p_rs + t;
                    const double p0 = pi[0], p1 = pi[1], p2 = pi[2], p3 = pi[3];
                    double* a = acc.data() + i * dim;
                    int64_t d = 0;
#if defined(__AVX2__)
                    const __m256d q0 = _mm256_set1_pd(p0), q1 = _mm256_set1_pd(p1);
                    const __m256d q2 = _mm256_set1_pd(p2), q3 = _mm256_set1_pd(p3);
                    for (; d + 4 <= dim; d += 4) {
                        __m256d s = _mm256_loadu_pd(a + d);
                        s = _mm256_add_pd(s, _mm256_mul_pd(q0, _mm256_loadu_pd(v0 + d)));
                        s = _mm256_add_pd(s, _mm256_mul_pd(q1, _mm256_loadu_pd(v1 + d)));
                        s = _mm256_add_pd(s, _mm256_mul_pd(q2, _mm256_loadu_pd(v2 + d)));
                        s = _mm256_add_pd(s, _mm256_mul_pd(q3, _mm256_loadu_pd(v3 + d)));
                        _mm256_storeu_pd(a + d, s);
                    }
#endif
                    for (; d < dim; ++d) {
                        double s = a[d];
                        s += p0 * v0[d];
                        s += p1 * v1[d];
                        s += p2 * v2[d];
                        s += p3 * v3[d];
                        a[d] = s;
                    }
                }
            }
            for (; t < keys; ++t) {
                const double* vt = vg + t * v_rs;
                for (int64_t i = 0; i < nr; ++i) {
                    const double pt = pr[i * p_rs + t];
                    double* a = acc.data() + i * dim;
                    for (int64_t d = 0; d < dim; ++d) a[d] += pt * vt[d];
                }
            }
            for (int64_t i = 0; i < nr; ++i)
                memcpy(out + (g * rows + r0 + i) * dim, acc.data() + i * dim, sizeof(double) * dim);
        }
    }
    return 0;
}
