#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_gpu.h"

#define T_Q5_K 13u
#define T_Q6_K 14u

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
} test_block_q5_K;

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} test_block_q6_K;

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            bits = s | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void deq_q5_K_row(const test_block_q5_K *b, uint32_t nb, float *out) {
    for (uint32_t bi = 0; bi < nb; bi++) {
        const float d = f16_to_f32(b[bi].d);
        const float dmin = f16_to_f32(b[bi].dmin);
        const uint8_t *sc = b[bi].scales;
        for (uint32_t g = 0; g < 8; g++) {
            uint32_t s, mn;
            if (g < 4) { s = sc[g] & 63u; mn = sc[g + 4] & 63u; }
            else {
                s = (sc[g + 4] & 0xFu) | ((sc[g - 4] & 0xC0u) >> 2);
                mn = (sc[g + 4] >> 4) | ((sc[g] & 0xC0u) >> 2);
            }
            const float dl = d * (float)s;
            const float ml = dmin * (float)mn;
            const uint8_t *qs = b[bi].qs + (g >> 1) * 32u;
            const uint32_t shift = (g & 1u) * 4u;
            const uint8_t hmask = (uint8_t)(1u << g);
            for (uint32_t l = 0; l < 32; l++) {
                uint32_t q = ((uint32_t)qs[l] >> shift) & 0xFu;
                if (b[bi].qh[l] & hmask) q += 16u;
                out[bi * 256u + g * 32u + l] = dl * (float)q - ml;
            }
        }
    }
}

static void deq_q6_K_row(const test_block_q6_K *b, uint32_t nb, float *out) {
    for (uint32_t bi = 0; bi < nb; bi++) {
        const float d = f16_to_f32(b[bi].d);
        for (uint32_t n = 0; n < 2; n++) {
            const uint8_t *ql = b[bi].ql + n * 64u;
            const uint8_t *qh = b[bi].qh + n * 32u;
            const int8_t *sc = b[bi].scales + n * 8u;
            for (uint32_t l = 0; l < 32; l++) {
                uint32_t is = l / 16u;
                int q1 = (int)((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                float *dst = out + bi * 256u + n * 128u;
                dst[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                dst[l + 32] = d * (float)sc[is + 2] * (float)q2;
                dst[l + 64] = d * (float)sc[is + 4] * (float)q3;
                dst[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
        }
    }
}

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}

static void check_quant_type(uint32_t wtype, const char *name) {
    const uint32_t in_dim = 512;
    const uint32_t out_dim = 64;
    const uint32_t nb = in_dim / 256;
    const uint64_t row_bytes = (wtype == T_Q5_K) ? (uint64_t)nb * sizeof(test_block_q5_K)
                                                 : (uint64_t)nb * sizeof(test_block_q6_K);
    const uint64_t w_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t map_size = ((w_bytes + 16383u) / 16384u) * 16384u;
    void *wmap = NULL;
    assert(posix_memalign(&wmap, 16384, (size_t)map_size) == 0);
    memset(wmap, 0, (size_t)map_size);
    assert(ds4_gpu_set_model_map(wmap, map_size) != 0);

    float *w_ref = calloc((size_t)out_dim * in_dim, sizeof(float));
    assert(w_ref != NULL);

    for (uint32_t r = 0; r < out_dim; r++) {
        uint8_t *rp = (uint8_t *)wmap + (uint64_t)r * row_bytes;
        if (wtype == T_Q5_K) {
            test_block_q5_K *bs = (test_block_q5_K *)rp;
            for (uint32_t bi = 0; bi < nb; bi++) {
                bs[bi].d = f32_to_f16(0.005f + 0.001f * (float)((r + bi) % 7));
                bs[bi].dmin = f32_to_f16(0.002f + 0.0005f * (float)((r + bi) % 5));
                for (int i = 0; i < 12; i++) bs[bi].scales[i] = (uint8_t)(xorshift32() & 0xFFu);
                for (int i = 0; i < 32; i++) bs[bi].qh[i] = (uint8_t)(xorshift32() & 0xFFu);
                for (int i = 0; i < 128; i++) bs[bi].qs[i] = (uint8_t)(xorshift32() & 0xFFu);
            }
            deq_q5_K_row(bs, nb, w_ref + (size_t)r * in_dim);
        } else {
            test_block_q6_K *bs = (test_block_q6_K *)rp;
            for (uint32_t bi = 0; bi < nb; bi++) {
                bs[bi].d = f32_to_f16(0.004f + 0.001f * (float)((r + bi) % 7));
                for (int i = 0; i < 128; i++) bs[bi].ql[i] = (uint8_t)(xorshift32() & 0xFFu);
                for (int i = 0; i < 64; i++) bs[bi].qh[i] = (uint8_t)(xorshift32() & 0xFFu);
                for (int i = 0; i < 16; i++) bs[bi].scales[i] = (int8_t)((int)(xorshift32() % 31u) - 15);
            }
            deq_q6_K_row(bs, nb, w_ref + (size_t)r * in_dim);
        }
    }

    /* 1. Verify get_rows on Metal */
    {
        int32_t toks[4] = { 0, 17, 42, 63 };
        ds4_gpu_tensor *gtok = ds4_gpu_tensor_alloc(sizeof(toks));
        ds4_gpu_tensor *gout = ds4_gpu_tensor_alloc(4u * in_dim * sizeof(float));
        assert(gtok && gout);
        assert(ds4_gpu_tensor_write(gtok, 0, toks, sizeof(toks)) != 0);
        assert(ds4_gpu_embed_tokens_quant_tensor(gout, gtok, wmap, map_size, 0,
                                                 wtype, out_dim, 4, in_dim) != 0);
        float *got = calloc(4u * in_dim, sizeof(float));
        assert(ds4_gpu_tensor_read(gout, 0, got, 4u * in_dim * sizeof(float)) != 0);
        float max_err = 0.0f;
        for (int t = 0; t < 4; t++) {
            const float *exp = w_ref + (size_t)toks[t] * in_dim;
            for (uint32_t i = 0; i < in_dim; i++) {
                float e = fabsf(got[(size_t)t * in_dim + i] - exp[i]);
                if (e > max_err) max_err = e;
            }
        }
        assert(max_err < 1e-5f);
        printf("  %s get_rows: PASS (max_err=%.2e)\n", name, max_err);
        free(got);
        ds4_gpu_tensor_free(gtok);
        ds4_gpu_tensor_free(gout);
    }

    /* 2. Verify matvec (n_tok=1), small-batch (n_tok=4), and prefill matmul (n_tok=32) */
    const uint32_t shapes[3] = { 1, 4, 32 };
    for (int s = 0; s < 3; s++) {
        const uint32_t n_tok = shapes[s];
        float *x_host = calloc((size_t)n_tok * in_dim, sizeof(float));
        float *y_got  = calloc((size_t)n_tok * out_dim, sizeof(float));
        assert(x_host && y_got);
        for (size_t i = 0; i < (size_t)n_tok * in_dim; i++) {
            x_host[i] = ((float)(int32_t)(xorshift32() % 2001u) - 1000.0f) * 0.001f;
        }
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)n_tok * in_dim * sizeof(float));
        ds4_gpu_tensor *gy = ds4_gpu_tensor_alloc((uint64_t)n_tok * out_dim * sizeof(float));
        assert(gx && gy);
        assert(ds4_gpu_tensor_write(gx, 0, x_host, (uint64_t)n_tok * in_dim * sizeof(float)) != 0);
        assert(ds4_gpu_matmul_quant_tensor(gy, wmap, map_size, 0, wtype,
                                           in_dim, out_dim, gx, n_tok) != 0);
        assert(ds4_gpu_tensor_read(gy, 0, y_got, (uint64_t)n_tok * out_dim * sizeof(float)) != 0);

        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (uint32_t t = 0; t < n_tok; t++) {
            for (uint32_t r = 0; r < out_dim; r++) {
                double acc = 0.0;
                for (uint32_t k = 0; k < in_dim; k++) {
                    acc += (double)w_ref[(size_t)r * in_dim + k] * (double)x_host[(size_t)t * in_dim + k];
                }
                float ref = (float)acc;
                float e = fabsf(y_got[(size_t)t * out_dim + r] - ref);
                if (e > max_err) max_err = e;
                if (fabsf(ref) > max_ref) max_ref = fabsf(ref);
            }
        }
        const float tol = (n_tok >= 32) ? (max_ref * 2e-2f + 1e-2f) : (max_ref * 2e-3f + 1e-4f);
        assert(max_err <= tol);
        printf("  %s matmul n_tok=%u: PASS (max_err=%.2e, max_ref=%.3f)\n",
               name, n_tok, max_err, max_ref);
        free(x_host);
        free(y_got);
        ds4_gpu_tensor_free(gx);
        ds4_gpu_tensor_free(gy);
    }

    /* 3. Verify kslice matvec (second half k_off=256, k_cnt=256) */
    {
        const uint32_t k_off = 256u, k_cnt = 256u;
        float *x_host = calloc(in_dim, sizeof(float));
        float *y_got  = calloc(out_dim, sizeof(float));
        assert(x_host && y_got);
        for (uint32_t i = 0; i < in_dim; i++) {
            x_host[i] = ((float)(int32_t)(xorshift32() % 2001u) - 1000.0f) * 0.001f;
        }
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
        ds4_gpu_tensor *gy = ds4_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
        assert(gx && gy);
        assert(ds4_gpu_tensor_write(gx, 0, x_host, (uint64_t)in_dim * sizeof(float)) != 0);
        assert(ds4_gpu_matmul_quant_kslice_tensor(gy, wmap, map_size, 0, wtype,
                                                  in_dim, k_off, k_cnt, out_dim,
                                                  gx, k_off) != 0);
        assert(ds4_gpu_tensor_read(gy, 0, y_got, (uint64_t)out_dim * sizeof(float)) != 0);

        float max_err = 0.0f, max_ref = 0.0f;
        for (uint32_t r = 0; r < out_dim; r++) {
            double acc = 0.0;
            for (uint32_t k = k_off; k < k_off + k_cnt; k++) {
                acc += (double)w_ref[(size_t)r * in_dim + k] * (double)x_host[k];
            }
            float ref = (float)acc;
            float e = fabsf(y_got[r] - ref);
            if (e > max_err) max_err = e;
            if (fabsf(ref) > max_ref) max_ref = fabsf(ref);
        }
        assert(max_err <= max_ref * 2e-3f + 1e-4f);
        printf("  %s kslice [%u..%u): PASS (max_err=%.2e, max_ref=%.3f)\n",
               name, k_off, k_off + k_cnt, max_err, max_ref);
        free(x_host);
        free(y_got);
        ds4_gpu_tensor_free(gx);
        ds4_gpu_tensor_free(gy);
    }

    free(w_ref);
    free(wmap);
}

int main(void) {
    assert(ds4_gpu_init() != 0);
    check_quant_type(T_Q5_K, "Q5_K");
    check_quant_type(T_Q6_K, "Q6_K");
    printf("Dense Q5_K / Q6_K Metal parity: PASS\n");
    return 0;
}
