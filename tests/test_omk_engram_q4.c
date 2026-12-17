#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_engram.h"
#include "omk_engram_q4.h"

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

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = (e == 0 && m == 0) ? s : (s | ((e + (127u - 15u)) << 23) | (m << 13));
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void make_q4_row(uint32_t seed, uint8_t raw[OMK_ENGRAM_ROW_BYTES], float ref[OMK_ENGRAM_DIM]) {
    uint32_t s = seed * 2654435761u + 1u;
    for (uint32_t b = 0; b < 8u; b++) {
        uint8_t *blk = raw + b * 18u;
        uint16_t dh = f32_to_f16(0.01f + 0.002f * (float)((seed + b) % 9u));
        memcpy(blk, &dh, 2);
        float d = f16_to_f32(dh);
        for (uint32_t j = 0; j < 16u; j++) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            uint8_t lo = (uint8_t)(s & 0x0Fu);
            uint8_t hi = (uint8_t)((s >> 4) & 0x0Fu);
            blk[2u + j] = (uint8_t)(lo | (hi << 4));
            ref[b * 32u + j]       = d * (float)((int)lo - 8);
            ref[b * 32u + 16u + j] = d * (float)((int)hi - 8);
        }
    }
}

int main(void) {
    const char *bin_path = "/tmp/test_omk_engram_q4.bin";
    const char *idx_path = "/tmp/test_omk_engram_top.idx";
    const uint32_t rows0 = 128u, rows1 = 96u;
    const uint64_t off0 = 4096u;
    const uint64_t off1 = off0 + ((((uint64_t)rows0 * OMK_ENGRAM_ROW_BYTES) + 4095u) / 4096u) * 4096u;
    const uint64_t total = off1 + (uint64_t)rows1 * OMK_ENGRAM_ROW_BYTES;

    uint8_t *fbuf = calloc(1, (size_t)total);
    float *ref0 = calloc((size_t)rows0 * OMK_ENGRAM_DIM, sizeof(float));
    float *ref1 = calloc((size_t)rows1 * OMK_ENGRAM_DIM, sizeof(float));
    assert(fbuf && ref0 && ref1);

    omk_engram_q4_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, OMK_ENGRAM_MAGIC, 8);
    hdr.version = OMK_ENGRAM_VERSION;
    hdr.n_layers = 2;
    hdr.dim = OMK_ENGRAM_DIM;
    hdr.quant_type = OMK_ENGRAM_Q4_0_TYPE;
    hdr.row_bytes = OMK_ENGRAM_ROW_BYTES;
    hdr.rows[0] = rows0;
    hdr.rows[1] = rows1;
    hdr.layer_offset[0] = off0;
    hdr.layer_offset[1] = off1;
    memcpy(fbuf, &hdr, sizeof(hdr));

    for (uint32_t r = 0; r < rows0; r++) {
        make_q4_row(100u + r, fbuf + off0 + (uint64_t)r * OMK_ENGRAM_ROW_BYTES,
                    ref0 + (size_t)r * OMK_ENGRAM_DIM);
    }
    for (uint32_t r = 0; r < rows1; r++) {
        make_q4_row(5000u + r, fbuf + off1 + (uint64_t)r * OMK_ENGRAM_ROW_BYTES,
                    ref1 + (size_t)r * OMK_ENGRAM_DIM);
    }

    FILE *f = fopen(bin_path, "wb");
    assert(f && fwrite(fbuf, 1, (size_t)total, f) == (size_t)total);
    fclose(f);

    /* Write OMKIDX01 pre-warm index for 16 hot rows */
    omk_engram_idx_header ih;
    memcpy(ih.magic, OMK_ENGRAM_IDX_MAGIC, 8);
    ih.version = OMK_ENGRAM_VERSION;
    ih.count = 16;
    omk_engram_idx_entry entries[16];
    for (uint32_t i = 0; i < 8; i++) {
        entries[i].layer = 0; entries[i].row_id = i * 7u;
        entries[8 + i].layer = 1; entries[8 + i].row_id = i * 5u;
    }
    FILE *fi = fopen(idx_path, "wb");
    assert(fi && fwrite(&ih, sizeof(ih), 1, fi) == 1 &&
           fwrite(entries, sizeof(entries[0]), 16, fi) == 16);
    fclose(fi);

    /* 1. Direct open + pre-warm + zero-miss verification */
    omk_engram_q4 *st = omk_engram_q4_open(bin_path, 4u << 20);
    assert(st != NULL);
    assert(omk_engram_q4_rows(st, 0) == rows0);
    assert(omk_engram_q4_rows(st, 1) == rows1);
    assert(omk_engram_q4_prewarm(st, idx_path) == 16u);

    uint32_t hot0[8] = { 0, 7, 14, 21, 28, 35, 42, 49 };
    float got[8 * OMK_ENGRAM_DIM];
    assert(omk_engram_q4_read(st, 0, hot0, 8, got));
    for (uint32_t i = 0; i < 8; i++) {
        for (uint32_t d = 0; d < OMK_ENGRAM_DIM; d++) {
            assert(got[i * OMK_ENGRAM_DIM + d] == ref0[hot0[i] * OMK_ENGRAM_DIM + d]);
        }
    }
    uint64_t hits = 0, misses = 0;
    omk_engram_q4_stats(st, &hits, &misses);
    assert(hits == 8 && misses == 0);

    /* Cold read then warm re-read */
    uint32_t cold1[4] = { 3, 19, 63, 95 };
    assert(omk_engram_q4_read(st, 1, cold1, 4, got));
    omk_engram_q4_stats(st, &hits, &misses);
    assert(hits == 8 && misses == 4);
    assert(omk_engram_q4_read(st, 1, cold1, 4, got));
    omk_engram_q4_stats(st, &hits, &misses);
    assert(hits == 12 && misses == 4);
    for (uint32_t i = 0; i < 4; i++) {
        for (uint32_t d = 0; d < OMK_ENGRAM_DIM; d++) {
            assert(got[i * OMK_ENGRAM_DIM + d] == ref1[cold1[i] * OMK_ENGRAM_DIM + d]);
        }
    }
    omk_engram_q4_close(st);

    /* 2. Integration through ds4_engram_table_open_omk + parallel ds4_engram_read_batch */
    ds4_engram_table tables[2];
    assert(ds4_engram_table_open_omk(tables, bin_path, idx_path, 4u << 20));
    const size_t n_tok = 16;
    uint32_t batch_ids[16 * DS4_ENGRAM_COLS];
    for (size_t t = 0; t < n_tok; t++) {
        for (size_t c = 0; c < DS4_ENGRAM_COLS; c++) {
            batch_ids[t * DS4_ENGRAM_COLS + c] = (uint32_t)((t * 13 + c * 5) % rows0);
        }
    }
    float *batch_out = calloc(n_tok * DS4_ENGRAM_COLS * OMK_ENGRAM_DIM, sizeof(float));
    assert(batch_out != NULL);
    assert(ds4_engram_read_batch(&tables[0], batch_ids, n_tok, DS4_ENGRAM_COLS, batch_out));
    for (size_t t = 0; t < n_tok; t++) {
        for (size_t c = 0; c < DS4_ENGRAM_COLS; c++) {
            uint32_t r = batch_ids[t * DS4_ENGRAM_COLS + c];
            const float *g = batch_out + (t * DS4_ENGRAM_COLS + c) * OMK_ENGRAM_DIM;
            const float *e = ref0 + (size_t)r * OMK_ENGRAM_DIM;
            for (uint32_t d = 0; d < OMK_ENGRAM_DIM; d++) assert(g[d] == e[d]);
        }
    }
    ds4_engram_table_close(&tables[1]);
    ds4_engram_table_close(&tables[0]);

    free(batch_out);
    free(fbuf);
    free(ref0);
    free(ref1);
    unlink(bin_path);
    unlink(idx_path);
    printf("OMKENG01 Q4_0 + striped LRU + prewarm + parallel batch: PASS\n");
    return 0;
}
