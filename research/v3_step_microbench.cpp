// The v3 kernel's step loop, alone: the shipped form against the alternatives.
//
// One step adds one table entry into each of nine independent lane accumulators
// (railnet/csrc/rail_kernel.cpp: rn3_block). Variants: "scalar" (the kernel's:
// two 64-bit loads unpacked by shifts + one 16-bit load), "gather" / "gather2"
// (AVX-512 vgatherdpd for lanes 0-7), "movzx" (nine 16-bit loads), "mixed", and
// "byteoff" (entries as pre-scaled byte offsets). Every variant must give the same
// sums (same=1): the same additions in the same order per lane.
//
//   g++ -O3 -std=c++17 -mavx2 -mfma -ffp-contract=off research/v3_step_microbench.cpp -o /tmp/mb
//   /tmp/mb 1152
//
// 2026-09-26, the 4-vCPU cloud Xeon (AVX-512 F/VL/BW), in_features 1152, ns per step:
// scalar 3.5-3.9, gather 9.7-10.1, gather2 9.6-11.1, movzx 3.9-4.1, mixed 3.6-3.7,
// byteoff 3.8-4.0 -- the shipped loop is the fastest; gathers are 2.5x slower here.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#define STEP 9
static double scalar_run(const uint16_t* p, int64_t steps, const double* xx, double* out) {
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;
    for (int64_t s = 0; s < steps; ++s, p += STEP) {
        uint64_t w0, w1; memcpy(&w0, p, 8); memcpy(&w1, p + 4, 8);
        a0 += xx[w0 & 0xFFFF]; a1 += xx[(w0 >> 16) & 0xFFFF]; a2 += xx[(w0 >> 32) & 0xFFFF]; a3 += xx[w0 >> 48];
        a4 += xx[w1 & 0xFFFF]; a5 += xx[(w1 >> 16) & 0xFFFF]; a6 += xx[(w1 >> 32) & 0xFFFF]; a7 += xx[w1 >> 48];
        a8 += xx[p[8]];
    }
    out[0]=a0;out[1]=a1;out[2]=a2;out[3]=a3;out[4]=a4;out[5]=a5;out[6]=a6;out[7]=a7;out[8]=a8;
    return a0;
}
__attribute__((target("avx512f")))
static double gather_run(const uint16_t* p, int64_t steps, const double* xx, double* out) {
    __m512d a = _mm512_setzero_pd(); double a8 = 0;
    for (int64_t s = 0; s < steps; ++s, p += STEP) {
        __m256i idx = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
        a = _mm512_add_pd(a, _mm512_i32gather_pd(idx, xx, 8));
        a8 += xx[p[8]];
    }
    _mm512_storeu_pd(out, a); out[8] = a8; return out[0];
}
__attribute__((target("avx512f")))
static double gather_run2(const uint16_t* p, int64_t steps, const double* xx, double* out) {
    // two accumulators interleaved over steps? no: exactness needs one chain per lane.
    __m512d a = _mm512_setzero_pd(); double a8 = 0;
    int64_t s = 0;
    for (; s + 1 < steps; s += 2, p += 2 * STEP) {
        __m256i i0 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
        __m256i i1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(p + STEP)));
        __m512d g0 = _mm512_i32gather_pd(i0, xx, 8);
        __m512d g1 = _mm512_i32gather_pd(i1, xx, 8);
        a = _mm512_add_pd(a, g0); a = _mm512_add_pd(a, g1);
        a8 += xx[p[8]]; a8 += xx[p[STEP + 8]];
    }
    for (; s < steps; ++s, p += STEP) {
        __m256i idx = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
        a = _mm512_add_pd(a, _mm512_i32gather_pd(idx, xx, 8)); a8 += xx[p[8]];
    }
    _mm512_storeu_pd(out, a); out[8] = a8; return out[0];
}

static double movzx_run(const uint16_t* p, int64_t steps, const double* xx, double* out) {
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;
    for (int64_t s = 0; s < steps; ++s, p += STEP) {
        a0 += xx[p[0]]; a1 += xx[p[1]]; a2 += xx[p[2]]; a3 += xx[p[3]];
        a4 += xx[p[4]]; a5 += xx[p[5]]; a6 += xx[p[6]]; a7 += xx[p[7]]; a8 += xx[p[8]];
    }
    out[0]=a0;out[1]=a1;out[2]=a2;out[3]=a3;out[4]=a4;out[5]=a5;out[6]=a6;out[7]=a7;out[8]=a8;
    return a0;
}
static double mixed_run(const uint16_t* p, int64_t steps, const double* xx, double* out) {
    // one 64-bit word by shifts, the other five entries by movzx loads
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;
    for (int64_t s = 0; s < steps; ++s, p += STEP) {
        uint64_t w0; memcpy(&w0, p, 8);
        a0 += xx[w0 & 0xFFFF]; a1 += xx[(w0 >> 16) & 0xFFFF]; a2 += xx[(w0 >> 32) & 0xFFFF]; a3 += xx[w0 >> 48];
        a4 += xx[p[4]]; a5 += xx[p[5]]; a6 += xx[p[6]]; a7 += xx[p[7]]; a8 += xx[p[8]];
    }
    out[0]=a0;out[1]=a1;out[2]=a2;out[3]=a3;out[4]=a4;out[5]=a5;out[6]=a6;out[7]=a7;out[8]=a8;
    return a0;
}
static double bytes_run(const uint16_t* p, int64_t steps, const double* xx, double* out) {
    // entries as byte offsets (idx*8 fits 16 bits when 2n+1 <= 8191): base + offset, no scale
    const char* b = (const char*)xx;
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0;
#define L(k) (*(const double*)(b + p[k]))
    for (int64_t s = 0; s < steps; ++s, p += STEP) {
        a0 += L(0); a1 += L(1); a2 += L(2); a3 += L(3); a4 += L(4); a5 += L(5); a6 += L(6); a7 += L(7); a8 += L(8);
    }
    out[0]=a0;out[1]=a1;out[2]=a2;out[3]=a3;out[4]=a4;out[5]=a5;out[6]=a6;out[7]=a7;out[8]=a8;
    return a0;
}
int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 1152;
    int64_t steps = 4000000;
    int T = 2 * n + 1;
    double* xx = (double*)aligned_alloc(64, sizeof(double) * ((T + 7) / 8 * 8));
    for (int i = 0; i < T; ++i) xx[i] = (i % 97) * 0.001 - 0.03;
    uint16_t* plan = (uint16_t*)malloc(sizeof(uint16_t) * steps * STEP);
    uint32_t r = 12345;
    for (int64_t i = 0; i < steps * STEP; ++i) { r = r * 1103515245u + 12345u; plan[i] = (uint16_t)((r >> 8) % T); }
    double o1[9], o2[9], o3[9], o4[9], o5[9], o6[9];
    uint16_t* planb = (uint16_t*)malloc(sizeof(uint16_t) * steps * STEP);
    for (int64_t i = 0; i < steps * STEP; ++i) planb[i] = (uint16_t)(plan[i] * 8u);
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = std::chrono::steady_clock::now(); scalar_run(plan, steps, xx, o1);
        auto t1 = std::chrono::steady_clock::now(); gather_run(plan, steps, xx, o2);
        auto t2 = std::chrono::steady_clock::now(); gather_run2(plan, steps, xx, o3);
        auto t3 = std::chrono::steady_clock::now();
        double ns1 = std::chrono::duration<double, std::nano>(t1 - t0).count() / steps;
        double ns2 = std::chrono::duration<double, std::nano>(t2 - t1).count() / steps;
        double ns3 = std::chrono::duration<double, std::nano>(t3 - t2).count() / steps;
        auto t4 = std::chrono::steady_clock::now(); movzx_run(plan, steps, xx, o4);
        auto t5 = std::chrono::steady_clock::now(); mixed_run(plan, steps, xx, o5);
        auto t6 = std::chrono::steady_clock::now(); if (T * 8 < 65536) bytes_run(planb, steps, xx, o6); else memcpy(o6, o1, sizeof o1);
        auto t7 = std::chrono::steady_clock::now();
        printf("   movzx %.2f  mixed %.2f  byteoff %.2f  same=%d %d %d\n", std::chrono::duration<double, std::nano>(t5 - t4).count() / steps,
               std::chrono::duration<double, std::nano>(t6 - t5).count() / steps, std::chrono::duration<double, std::nano>(t7 - t6).count() / steps,
               memcmp(o1, o4, sizeof o1) == 0, memcmp(o1, o5, sizeof o1) == 0, memcmp(o1, o6, sizeof o1) == 0);
        printf("n=%d scalar %.2f ns/step  gather %.2f  gather2 %.2f  same=%d %d\n", n, ns1, ns2, ns3, memcmp(o1, o2, sizeof o1) == 0, memcmp(o1, o3, sizeof o1) == 0);
    }
}
