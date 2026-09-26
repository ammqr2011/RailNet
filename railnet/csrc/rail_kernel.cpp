#define RAILNET_EXPORTS
#include "rail_kernel.h"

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

