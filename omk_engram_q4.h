#ifndef OMK_ENGRAM_Q4_H
#define OMK_ENGRAM_Q4_H

/*
 * OMKENG01 — External Q4_0 split-nibble Engram table store + striped LRU cache
 * with boot-time pre-warming (engram_top500k.idx) for DeepSeek-V4.1-Flash-1214.
 *
 * Each 256-dim row is 8 GGML Q4_0 blocks (8 x 18 B = 144 B/row):
 *   block = { uint16_t d_f16; uint8_t qs[16]; }
 *   elems 0..15  = d * ((qs[j] & 0x0F) - 8)
 *   elems 16..31 = d * ((qs[j] >> 4)   - 8)
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define OMK_ENGRAM_MAGIC      "OMKENG01"
#define OMK_ENGRAM_IDX_MAGIC  "OMKIDX01"
#define OMK_ENGRAM_VERSION    1u
#define OMK_ENGRAM_HDR_BYTES  4096u
#define OMK_ENGRAM_DIM        256u
#define OMK_ENGRAM_Q4_0_TYPE  2u
#define OMK_ENGRAM_ROW_BYTES  144u /* 8 * 18 B GGML Q4_0 blocks */
#define OMK_ENGRAM_DEFAULT_LRU_BYTES (UINT64_C(512) << 20)

typedef struct {
    char     magic[8];         /* "OMKENG01" */
    uint32_t version;          /* 1 */
    uint32_t n_layers;         /* 2 */
    uint32_t dim;              /* 256 */
    uint32_t quant_type;       /* 2 (GGML Q4_0) */
    uint32_t row_bytes;        /* 144 */
    uint32_t reserved_pad;     /* 0 */
    uint32_t rows[2];          /* row count for layer 0 (blk.1) and layer 1 (blk.14) */
    uint64_t layer_offset[2];  /* 4KB-aligned file offsets for each layer table */
    uint8_t  sha256_hdr[32];   /* optional integrity tag */
} omk_engram_q4_header;

typedef struct {
    char     magic[8];         /* "OMKIDX01" */
    uint32_t version;          /* 1 */
    uint32_t count;            /* number of omk_engram_idx_entry items */
} omk_engram_idx_header;

typedef struct {
    uint32_t layer;            /* 0 or 1 */
    uint32_t row_id;
} omk_engram_idx_entry;

typedef struct omk_engram_q4 omk_engram_q4;

/* Open an OMKENG01 file with F_NOCACHE on macOS and allocate a striped Q4_0 LRU. */
omk_engram_q4 *omk_engram_q4_open(const char *path, uint64_t lru_bytes);
void omk_engram_q4_close(omk_engram_q4 *st);

/* Query header metadata (row count per layer). */
uint32_t omk_engram_q4_rows(const omk_engram_q4 *st, uint32_t layer);

/* Pre-warm the Q4_0 LRU from an OMKIDX01 index file. Returns rows loaded. */
size_t omk_engram_q4_prewarm(omk_engram_q4 *st, const char *idx_path);

/* Read and dequantize `count` rows from `layer` into `out[count * 256]`. Thread-safe. */
bool omk_engram_q4_read(omk_engram_q4 *st, uint32_t layer,
                        const uint32_t *rows, size_t count, float *out);

/* Dequantize one raw 144-byte Q4_0 row into 256 floats (exposed for tests). */
void omk_engram_q4_dequant_row(const uint8_t raw[OMK_ENGRAM_ROW_BYTES],
                               float out[OMK_ENGRAM_DIM]);

/* Read atomic cache hit/miss counters. */
void omk_engram_q4_stats(const omk_engram_q4 *st, uint64_t *hits_out, uint64_t *misses_out);

#endif
