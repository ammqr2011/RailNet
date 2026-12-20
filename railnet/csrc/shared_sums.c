/* Exact Stage A (and Stage B) for shared-sum programs (railnet/compiler/shared_sums.py).

   Items: the B activations of each input (int64, block-fixed), then each virtual input
   item[n + k] = item[a_k] + s_k * item[b_k], computed in order (a_k, b_k < n + k).
   Stage A: for each non-empty group g (= row * rails + rail), G[g] = sum over its terms of
   +/- item[i]; terms are coded as (i << 1) | negative, grouped by a CSR pointer array.
   Integer adds only: every grouping gives the same G, so the shared program and the plain
   route terms (no virtual inputs) produce identical bits. The caller bounds |item| < 2^62.

   Stage B: S_j = sum_r G_jr * sig_r * 2^k_r in 128-bit integers (|S_j| < 2^112), then one
   round to nearest even to float32 bits, as railnet.runtime.bf16_tile_model.int_to_f32_bits. */

#include <stdint.h>
#include <string.h>

void ss_items(int64_t *xe, int64_t n, int64_t P, const int32_t *pa, const int32_t *pb,
              const int8_t *ps, int64_t B) {
    for (int64_t k = 0; k < P; k++) {
        int64_t *d = xe + (n + k) * B;
        const int64_t *u = xe + (int64_t)pa[k] * B;
        const int64_t *v = xe + (int64_t)pb[k] * B;
        if (ps[k] > 0)
            for (int64_t b = 0; b < B; b++) d[b] = u[b] + v[b];
        else
            for (int64_t b = 0; b < B; b++) d[b] = u[b] - v[b];
    }
}

/* G has n_groups * B entries (group-major); gid[g] is the group's index into G. */
void ss_stage_a(const int64_t *xe, int64_t n_groups, const int64_t *gid, const int64_t *ptr,
                const uint32_t *term, int64_t B, int64_t *G) {
    if (B == 1) {
        for (int64_t g = 0; g < n_groups; g++) {
            int64_t acc = 0;
            for (int64_t t = ptr[g]; t < ptr[g + 1]; t++) {
                uint32_t c = term[t];
                int64_t v = xe[c >> 1];
                int64_t m = -(int64_t)(c & 1u);
                acc += (v ^ m) - m;
            }
            G[gid[g]] = acc;
        }
        return;
    }
    for (int64_t g = 0; g < n_groups; g++) {
        int64_t *acc = G + gid[g] * B;
        memset(acc, 0, (size_t)B * sizeof(int64_t));
        for (int64_t t = ptr[g]; t < ptr[g + 1]; t++) {
            uint32_t c = term[t];
            const int64_t *v = xe + (int64_t)(c >> 1) * B;
            if (c & 1u)
                for (int64_t b = 0; b < B; b++) acc[b] -= v[b];
            else
                for (int64_t b = 0; b < B; b++) acc[b] += v[b];
        }
    }
}

static uint32_t i128_to_f32_bits(__int128 n) {
    if (n == 0) return 0;
    uint32_t sign = n < 0 ? 0x80000000u : 0u;
    unsigned __int128 m = n < 0 ? (unsigned __int128)(-n) : (unsigned __int128)n;
    int e = 127;
    while (!((m >> e) & 1)) e--;
    unsigned __int128 kept;
    if (e > 23) {
        int shift = e - 23;
        kept = m >> shift;
        unsigned __int128 rem = m - (kept << shift);
        unsigned __int128 half = (unsigned __int128)1 << (shift - 1);
        if (rem > half || (rem == half && (kept & 1))) {
            kept += 1;
            if (kept == ((unsigned __int128)1 << 24)) {
                kept >>= 1;
                e += 1;
            }
        }
    } else {
        kept = m << (23 - e);
    }
    if (e + 127 >= 255) return sign | 0x7F800000u;
    return sign | ((uint32_t)(e + 127) << 23) | ((uint32_t)kept & 0x7FFFFFu);
}

/* G: m * rails * B (row-major (row, rail, token)); sig/shift per rail; out: m * B. */
void ss_stage_b(const int64_t *G, int64_t m, int64_t rails, int64_t B, const int64_t *sig,
                const int32_t *shift, uint32_t *out) {
    for (int64_t j = 0; j < m; j++)
        for (int64_t b = 0; b < B; b++) {
            __int128 acc = 0;
            for (int64_t r = 0; r < rails; r++) {
                int64_t g = G[(j * rails + r) * B + b];
                if (g) acc += ((__int128)g * sig[r]) << shift[r];
            }
            out[j * B + b] = i128_to_f32_bits(acc);
        }
}
