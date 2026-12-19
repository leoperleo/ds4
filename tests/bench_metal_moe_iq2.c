/* Routed MoE of one decode token in isolation: 6 of 384 resident experts,
 * IQ2_XXS gate/up + Q2_K down, DeepSeek V4.1 shapes (5120 -> 2304 -> 5120).
 * Prints the time per call and the bandwidth over the 6 experts' bytes
 * (59.7 MB), to tell a slow kernel from a slow call pattern in the engine.
 * Timing only: the expert bytes are random, the output is not checked.
 *
 *   make tests/bench_metal_moe_iq2 && ./tests/bench_metal_moe_iq2
 */
#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { N_EXPERT = 384, N_USED = 6, IN = 5120, MID = 2304, OUT = 5120 };
enum { TYPE_Q2_K = 10, TYPE_IQ2_XXS = 16 };

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static uint32_t rng = 777u;
static uint8_t rnd8(void) { rng = rng * 1664525u + 1013904223u; return (uint8_t)(rng >> 24); }

int main(int argc, char **argv) {
    const int calls = argc > 1 ? atoi(argv[1]) : 200;
    const uint64_t gate_row = (IN / 256) * 66;              /* IQ2_XXS: 66 B per 256 */
    const uint64_t down_row = (MID / 256) * 84;             /* Q2_K: 84 B per 256 */
    const uint64_t gate_expert = MID * gate_row, down_expert = OUT * down_row;
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t gate_off = 0, up_off = N_EXPERT * gate_expert, down_off = 2 * N_EXPERT * gate_expert;
    const uint64_t map_bytes = (down_off + N_EXPERT * down_expert + page - 1) / page * page;
    uint8_t *map = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (map == MAP_FAILED || !ds4_gpu_set_model_map(map, map_bytes)) { fprintf(stderr, "map failed\n"); return 1; }

    /* 48 filled experts (480 MB, beyond the system level cache); each batched
     * call routes to the next 6 of them. */
    enum { N_FILLED = 48 };
    int32_t sel[N_USED] = {0, 1, 2, 3, 4, 5};
    const float w[N_USED] = {0.3f, 0.25f, 0.2f, 0.12f, 0.08f, 0.05f};
    for (int e = 0; e < N_FILLED; e++) {
        uint8_t *spans[3] = { map + gate_off + e * gate_expert, map + up_off + e * gate_expert,
                              map + down_off + e * down_expert };
        const uint64_t lens[3] = { gate_expert, gate_expert, down_expert };
        for (int s = 0; s < 3; s++) {
            for (uint64_t i = 0; i < lens[s]; i++) spans[s][i] = rnd8();
            /* keep the fp16 scales small and finite: d at the start of each block */
            const uint64_t bs = s < 2 ? 66 : 84, doff = s < 2 ? 0 : 80;
            for (uint64_t b = 0; b + bs <= lens[s]; b += bs) { spans[s][b + doff] = rnd8(); spans[s][b + doff + 1] = 0x14; }
            if (s == 2) for (uint64_t b = 0; b + bs <= lens[s]; b += bs) { spans[s][b + 82] = rnd8(); spans[s][b + 83] = 0x10; }
        }
    }

    ds4_gpu_tensor *sels[N_FILLED / N_USED];
    for (int g = 0; g < N_FILLED / N_USED; g++) {
        int32_t s6[N_USED];
        for (int i = 0; i < N_USED; i++) s6[i] = g * N_USED + i;
        sels[g] = ds4_gpu_tensor_alloc(sizeof(s6));
        if (!sels[g] || !ds4_gpu_tensor_write(sels[g], 0, s6, sizeof(s6))) return 1;
    }
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(IN * 4), *st = ds4_gpu_tensor_alloc(sizeof(sel)),
                   *wt = ds4_gpu_tensor_alloc(sizeof(w));
    ds4_gpu_tensor *t[5];
    for (int i = 0; i < 5; i++) t[i] = ds4_gpu_tensor_alloc(N_USED * 5120 * 4);
    float h[IN];
    for (int i = 0; i < IN; i++) h[i] = (float)((int)rnd8() - 128) / 128.0f;
    if (!x || !st || !wt || !ds4_gpu_tensor_write(x, 0, h, sizeof(h)) ||
        !ds4_gpu_tensor_write(st, 0, sel, sizeof(sel)) || !ds4_gpu_tensor_write(wt, 0, w, sizeof(w))) return 1;

    double best = 1e30, total = 0;
    for (int c = 0; c < calls + 5; c++) {
        const double t0 = now_ms();
        if (!ds4_gpu_routed_moe_one_tensor(t[4], t[0], t[1], t[2], t[3], map, map_bytes,
                gate_off, up_off, down_off, TYPE_IQ2_XXS, TYPE_Q2_K, gate_expert, gate_row,
                down_expert, down_row, IN, MID, OUT, st, wt, N_EXPERT, N_USED, 10.0f, x, NULL, 0, true)) {
            fprintf(stderr, "routed moe call failed\n"); return 1;
        }
        const double dt = now_ms() - t0;
        if (c >= 5) { total += dt; if (dt < best) best = dt; }
        if (argc > 2) usleep((useconds_t)atoi(argv[2]));   /* idle gap, like the engine's per-layer waits */
    }
    const double bytes = N_USED * (2.0 * gate_expert + down_expert);
    /* Batched: the calls queue in one command stream and wait once, so the
     * time is GPU execution, without a submit+wait per call. */
    const int batch = 50;
    double bbest = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        const double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) return 1;
        for (int c = 0; c < batch; c++)
            if (!ds4_gpu_routed_moe_one_tensor(t[4], t[0], t[1], t[2], t[3], map, map_bytes,
                    gate_off, up_off, down_off, TYPE_IQ2_XXS, TYPE_Q2_K, gate_expert, gate_row,
                    down_expert, down_row, IN, MID, OUT, sels[c % (N_FILLED / N_USED)], wt, N_EXPERT, N_USED, 10.0f, x, NULL, 0, true)) return 1;
        if (!ds4_gpu_end_commands()) return 1;
        const double dt = (now_ms() - t0) / batch;
        if (rep && dt < bbest) bbest = dt;
    }
    printf("batched x%d: %.3f ms per call -> %.0f GB/s\n", batch, bbest, bytes / bbest / 1e6);
    printf("routed MoE 6x(IQ2_XXS gate/up + Q2_K down) %.1f MB: avg %.3f ms, best %.3f ms per call "
           "(incl. submit+wait) -> %.0f GB/s avg, %.0f GB/s best\n",
           bytes / 1e6, total / calls, best, bytes / (total / calls) / 1e6, bytes / best / 1e6);
    return 0;
}
