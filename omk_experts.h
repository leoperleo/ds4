#ifndef OMK_EXPERTS_H
#define OMK_EXPERTS_H

/*
 * OMKEXP01 — Contiguous 4 KB-aligned external routed-expert store for
 * DeepSeek-V4.1-Flash-1214 (384 full-rank experts/layer, 9,953,280 B/expert
 * = 2,430 x 4 KB, 0 B waste, single pread per expert @ 6.55 GB/s on M2 Pro).
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define OMK_EXPERTS_MAGIC "OMKEXP01"
#define OMK_EXPERTS_VERSION 1u
#define OMK_EXPERTS_HEADER_BYTES 4096u

/* Virtual offset space for external OMKEXP01 expert tensors (strictly < LLONG_MAX).
 * part: 0 = gate, 1 = up, 2 = down. */
#define OMK_VIRT_EXPERT_BASE   (UINT64_C(1) << 62)
#define OMK_VIRT_PART_STRIDE   (UINT64_C(1) << 34)

static inline uint64_t omk_experts_virt_base(uint32_t layer, uint32_t part) {
    return OMK_VIRT_EXPERT_BASE + ((uint64_t)layer * 3u + (uint64_t)part) * OMK_VIRT_PART_STRIDE;
}

typedef struct {
    char     magic[8];          /* "OMKEXP01" */
    uint32_t version;           /* 1 */
    uint32_t n_layers;          /* 40 (or 1..40 for unit tests) */
    uint32_t n_experts;         /* 384 (or 24 for Layer-20 sample test) */
    uint32_t hidden_dim;        /* 5120 */
    uint32_t inter_dim;         /* 2304 */
    uint32_t gate_type;         /* 16 = IQ2_XXS */
    uint32_t up_type;           /* 16 = IQ2_XXS */
    uint32_t down_type;         /* 10 = Q2_K */
    uint32_t reserved0;
    uint32_t reserved_pad;      /* keeps gate_bytes at exact 8-byte aligned offset 48 */
    uint64_t gate_bytes;        /* 3041280 */
    uint64_t up_bytes;          /* 3041280 */
    uint64_t down_bytes;        /* 3870720 */
    uint64_t slot_disk_bytes;   /* 9953280 (exact 2430 * 4096) */
    uint64_t data_offset;       /* >= 4096, multiple of 4096 */
    uint64_t prewarm_offset;    /* 0 if absent; else n_layers * prewarm_k * uint16_t */
    uint64_t prefetch_offset;   /* 0 if absent; else n_layers * n_experts * 2 * uint16_t */
    uint32_t prewarm_k;         /* e.g. 48 */
    uint32_t reserved1;
    uint8_t  sha256_hdr[32];
} omk_experts_header;

typedef struct {
    int                fd;
    uint64_t           file_size;
    omk_experts_header hdr;
    uint16_t          *prewarm_ids;   /* [n_layers * prewarm_k] if present */
    uint16_t          *prefetch_next; /* [n_layers * n_experts * 2] if present */
} omk_experts_store;

/* Open and validate an OMKEXP01 experts.bin with F_NOCACHE on macOS. */
bool omk_experts_open(omk_experts_store *st, const char *path);
void omk_experts_close(omk_experts_store *st);

static inline bool omk_experts_decode_virt(
        const omk_experts_store *st,
        uint64_t virt_offset,
        uint64_t *disk_offset_out) {
    if (!st || st->fd < 0 || !disk_offset_out || virt_offset < OMK_VIRT_EXPERT_BASE) {
        return false;
    }
    const uint64_t rel = virt_offset - OMK_VIRT_EXPERT_BASE;
    const uint64_t slot_idx = rel / OMK_VIRT_PART_STRIDE;
    const uint64_t in_part = rel % OMK_VIRT_PART_STRIDE;
    const uint32_t layer = (uint32_t)(slot_idx / 3u);
    const uint32_t part = (uint32_t)(slot_idx % 3u);
    if (layer >= st->hdr.n_layers) return false;
    const uint64_t part_bytes = (part == 2u) ? st->hdr.down_bytes
                              : (part == 1u) ? st->hdr.up_bytes : st->hdr.gate_bytes;
    if (part_bytes == 0) return false;
    const uint32_t expert = (uint32_t)(in_part / part_bytes);
    const uint64_t rem = in_part % part_bytes;
    if (expert >= st->hdr.n_experts) return false;
    const uint64_t part_off = (part == 0u) ? 0u
                            : (part == 1u) ? st->hdr.gate_bytes
                            : (st->hdr.gate_bytes + st->hdr.up_bytes);
    *disk_offset_out = st->hdr.data_offset +
        ((uint64_t)layer * (uint64_t)st->hdr.n_experts + (uint64_t)expert) * st->hdr.slot_disk_bytes +
        part_off + rem;
    return true;
}

/* Compute exact byte offset of (layer, expert_id) in experts.bin. */
uint64_t omk_experts_slot_offset(const omk_experts_store *st,
                                 uint32_t layer,
                                 uint32_t expert_id);

/*
 * Single contiguous 4KB-aligned pread() of gate+up+down into `dst`
 * (must be at least hdr.slot_disk_bytes, ideally 16KB-aligned for Apple Silicon).
 * Returns pointers to the 3 sub-tensors inside `dst` (all >=128B aligned).
 */
bool omk_experts_read_slot(const omk_experts_store *st,
                           uint32_t layer,
                           uint32_t expert_id,
                           uint8_t *dst,
                           uint8_t **gate_out,
                           uint8_t **up_out,
                           uint8_t **down_out);

/* Return pointer to prewarm_k expert IDs for `layer`, or NULL if absent. */
const uint16_t *omk_experts_prewarm_for_layer(const omk_experts_store *st,
                                              uint32_t layer,
                                              uint32_t *count_out);

/* Return top-2 predicted next-layer expert IDs for (layer, expert_id), or false. */
bool omk_experts_predict_next(const omk_experts_store *st,
                              uint32_t layer,
                              uint32_t expert_id,
                              uint16_t *next0_out,
                              uint16_t *next1_out);

#endif
