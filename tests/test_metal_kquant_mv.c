/* Q5_K / Q6_K decode matvec: the classic kernels and mul_mv_ext against a
 * double-precision CPU reference (ggml's dequantize_row_q5_K / q6_K, MIT), on
 * random blocks with the DeepSeek V4.1 core shapes. Prints the relative error
 * of each path and the GPU time per call; fails if a path is off by more than
 * float rounding.
 *
 *   make tests/test_metal_kquant_mv && ./tests/test_metal_kquant_mv
 */
#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define QK_K 256
typedef struct { uint16_t d, dmin; uint8_t scales[12], qh[QK_K/8], qs[QK_K/2]; } q5k_block;
typedef struct { uint8_t ql[QK_K/2], qh[QK_K/4]; int8_t scales[QK_K/16]; uint16_t d; } q6k_block;

static float fp16(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    uint32_t bits;
    if (e == 0) {
        if (!m) bits = s;
        else { float f = ldexpf((float)m, -24); return s ? -f : f; }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

static void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); *m = (q[j+4] >> 4) | ((q[j-0] >> 6) << 4); }
}

static void deq_q5k(const q5k_block *x, double *y, int nb) {
    for (int i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs, *qh = x[i].qh;
        const double d = fp16(x[i].d), mn = fp16(x[i].dmin);
        int is = 0; uint8_t sc, m, u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            scale_min_k4(is + 0, x[i].scales, &sc, &m); const double d1 = d * sc, m1 = mn * m;
            scale_min_k4(is + 1, x[i].scales, &sc, &m); const double d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

static void deq_q6k(const q6k_block *x, double *y, int nb) {
    for (int i = 0; i < nb; i++) {
        const double d = fp16(x[i].d);
        const uint8_t *ql = x[i].ql, *qh = x[i].qh; const int8_t *sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l/16;
                const int q1 = ((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1; y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static uint32_t rng = 12345u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* Returns 0 on failure. Runs the current path (classic or ext, chosen by env). */
static int run_path(uint32_t type, int in_dim, int out_dim, const char *path, int reps) {
    const int nb = in_dim / QK_K;
    const size_t bs = type == 13 ? sizeof(q5k_block) : sizeof(q6k_block);
    const uint64_t row_bytes = (uint64_t)nb * bs, page = getpagesize();
    /* Copies of the matrix, > 400 MB in all for the small shapes, so the batched
     * timing reads DRAM like the engine and not the system level cache. */
    const uint64_t mat_bytes = (row_bytes * out_dim + page - 1) / page * page;
    const int copies = mat_bytes >= (UINT64_C(400) << 20) ? 1 : (int)((UINT64_C(400) << 20) / mat_bytes) + 1;
    const uint64_t model_size = mat_bytes * copies;
    void *model = NULL;
    if (posix_memalign(&model, page, model_size)) return 0;
    rng = 12345u + type * 7u + (uint32_t)in_dim;
    for (uint64_t i = 0; i < mat_bytes; i++) ((uint8_t *)model)[i] = (uint8_t)rnd();
    for (int r = 0; r < out_dim; r++) for (int b = 0; b < nb; b++) {
        uint8_t *blk = (uint8_t *)model + r * row_bytes + b * bs;
        const uint16_t d = 0x1c00 + (rnd() & 0x3ff);   /* ~0.004..0.008 */
        if (type == 13) { ((q5k_block *)blk)->d = d; ((q5k_block *)blk)->dmin = 0x1800 + (rnd() & 0x3ff); }
        else ((q6k_block *)blk)->d = d;
    }
    for (int c = 1; c < copies; c++) memcpy((uint8_t *)model + c * mat_bytes, model, mat_bytes);
    float *x = malloc((size_t)in_dim * sizeof(float));
    float *out = malloc((size_t)out_dim * sizeof(float));
    double *w = malloc((size_t)in_dim * sizeof(double));
    for (int k = 0; k < in_dim; k++) x[k] = ((int)(rnd() % 2001) - 1000) / 1000.0f;

    int ok = ds4_gpu_set_model_map(model, model_size);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    ok = ok && xt && ot && ds4_gpu_tensor_write(xt, 0, x, (uint64_t)in_dim * sizeof(float));
    double t0 = 0, best = 1e30;
    for (int rep = 0; rep < reps && ok; rep++) {
        t0 = now_ms();
        ok = ds4_gpu_matmul_quant_tensor(ot, model, model_size, 0, type, in_dim, out_dim, xt, 1);
        const double dt = now_ms() - t0;
        if (rep && dt < best) best = dt;
    }
    double bt = 1e30;
    for (int rep = 0; rep < 3 && ok; rep++) {
        const double tb = now_ms();
        ok = ds4_gpu_begin_commands();
        for (int c = 0; c < 50 && ok; c++)
            ok = ds4_gpu_matmul_quant_tensor(ot, model, model_size, (uint64_t)(c % copies) * mat_bytes,
                                             type, in_dim, out_dim, xt, 1);
        ok = ok && ds4_gpu_end_commands();
        const double dt = (now_ms() - tb) / 50;
        if (rep && dt < bt) bt = dt;
    }
    ok = ok && ds4_gpu_tensor_read(ot, 0, out, (uint64_t)out_dim * sizeof(float));
    double err2 = 0, ref2 = 0, maxrel = 0;
    for (int r = 0; r < out_dim && ok; r++) {
        if (type == 13) deq_q5k((const q5k_block *)((uint8_t *)model + r * row_bytes), w, nb);
        else deq_q6k((const q6k_block *)((uint8_t *)model + r * row_bytes), w, nb);
        double ref = 0, mag = 0;
        for (int k = 0; k < in_dim; k++) { ref += w[k] * x[k]; mag += fabs(w[k] * x[k]); }
        const double e = out[r] - ref;
        if (!isfinite(out[r])) { ok = 0; break; }
        err2 += e * e; ref2 += ref * ref;
        if (mag > 0 && fabs(e) / mag > maxrel) maxrel = fabs(e) / mag;
    }
    const double rel = sqrt(err2 / (ref2 > 0 ? ref2 : 1));
    printf("%-5s in=%5d out=%6d %-7s rel_rms=%.2e max_err/sum|wx|=%.2e  %.3f ms/call (incl. sync), batched %.3f ms = %.0f GB/s\n",
           type == 13 ? "Q5_K" : "Q6_K", in_dim, out_dim, path, rel, maxrel, best, bt,
           (double)row_bytes * out_dim / bt / 1e6);
    /* float32 accumulation over in_dim terms: well under 1e-4 of the magnitude */
    if (ok && maxrel > 1e-4) { fprintf(stderr, "  FAIL: %s error above float rounding\n", path); ok = 0; }
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    free(x); free(out); free(w); free(model);
    return ok;
}

int main(void) {
    const struct { int in, out; } shapes[] = {
        {5120, 512}, {5120, 1280}, {1280, 32768}, {5120, 2304}, {2304, 5120}, {5120, 129280},
    };
    int ok = 1;
    for (uint32_t type = 13; type <= 14; type++) {
        for (unsigned s = 0; s < sizeof(shapes) / sizeof(*shapes); s++) {
            if (type == 13 && shapes[s].out == 129280) continue;   /* output head is Q6_K only */
            unsetenv("DS4_METAL_DISABLE_Q56_MV_CLASSIC");
            ok &= run_path(type, shapes[s].in, shapes[s].out, "classic", 6);
            setenv("DS4_METAL_DISABLE_Q56_MV_CLASSIC", "1", 1);
            ok &= run_path(type, shapes[s].in, shapes[s].out, "ext", 6);
        }
    }
    printf(ok ? "kquant mv: PASS\n" : "kquant mv: FAIL\n");
    return ok ? 0 : 1;
}
