#include "omk_experts.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static bool pread_exact(int fd, uint8_t *dst, size_t len, uint64_t offset) {
    while (len > 0) {
        ssize_t n = pread(fd, dst, len, (off_t)offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        dst += (size_t)n;
        len -= (size_t)n;
        offset += (uint64_t)n;
    }
    return true;
}

bool omk_experts_open(omk_experts_store *st, const char *path) {
    if (!st || !path || !path[0]) return false;
    memset(st, 0, sizeof(*st));
    st->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
#ifdef __APPLE__
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < (off_t)OMK_EXPERTS_HEADER_BYTES) {
        close(fd);
        return false;
    }

    uint8_t hbuf[OMK_EXPERTS_HEADER_BYTES];
    if (!pread_exact(fd, hbuf, sizeof(hbuf), 0)) {
        close(fd);
        return false;
    }

    omk_experts_header hdr;
    memcpy(&hdr, hbuf, sizeof(hdr));
    if (memcmp(hdr.magic, OMK_EXPERTS_MAGIC, 8) != 0 ||
        hdr.version != OMK_EXPERTS_VERSION ||
        hdr.n_layers == 0 || hdr.n_experts == 0 ||
        hdr.data_offset < OMK_EXPERTS_HEADER_BYTES ||
        (hdr.data_offset % 4096u) != 0 ||
        (hdr.slot_disk_bytes % 4096u) != 0 ||
        hdr.gate_bytes + hdr.up_bytes + hdr.down_bytes > hdr.slot_disk_bytes) {
        close(fd);
        return false;
    }

    const uint64_t total_slots = (uint64_t)hdr.n_layers * (uint64_t)hdr.n_experts;
    const uint64_t needed = hdr.data_offset + total_slots * hdr.slot_disk_bytes;
    if ((uint64_t)sb.st_size < needed) {
        close(fd);
        return false;
    }

    st->fd = fd;
    st->file_size = (uint64_t)sb.st_size;
    st->hdr = hdr;

    if (hdr.prewarm_offset && hdr.prewarm_k > 0) {
        size_t n = (size_t)hdr.n_layers * (size_t)hdr.prewarm_k;
        st->prewarm_ids = (uint16_t *)malloc(n * sizeof(uint16_t));
        if (!st->prewarm_ids ||
            !pread_exact(fd, (uint8_t *)st->prewarm_ids, n * sizeof(uint16_t), hdr.prewarm_offset)) {
            omk_experts_close(st);
            return false;
        }
    }

    if (hdr.prefetch_offset) {
        size_t n = (size_t)hdr.n_layers * (size_t)hdr.n_experts * 2u;
        st->prefetch_next = (uint16_t *)malloc(n * sizeof(uint16_t));
        if (!st->prefetch_next ||
            !pread_exact(fd, (uint8_t *)st->prefetch_next, n * sizeof(uint16_t), hdr.prefetch_offset)) {
            omk_experts_close(st);
            return false;
        }
    }

    return true;
}

void omk_experts_close(omk_experts_store *st) {
    if (!st) return;
    if (st->fd >= 0) close(st->fd);
    free(st->prewarm_ids);
    free(st->prefetch_next);
    memset(st, 0, sizeof(*st));
    st->fd = -1;
}

uint64_t omk_experts_slot_offset(const omk_experts_store *st,
                                 uint32_t layer,
                                 uint32_t expert_id) {
    const uint64_t idx = (uint64_t)layer * (uint64_t)st->hdr.n_experts + (uint64_t)expert_id;
    return st->hdr.data_offset + idx * st->hdr.slot_disk_bytes;
}

bool omk_experts_read_slot(const omk_experts_store *st,
                           uint32_t layer,
                           uint32_t expert_id,
                           uint8_t *dst,
                           uint8_t **gate_out,
                           uint8_t **up_out,
                           uint8_t **down_out) {
    if (!st || st->fd < 0 || !dst ||
        layer >= st->hdr.n_layers || expert_id >= st->hdr.n_experts) {
        return false;
    }
    const uint64_t off = omk_experts_slot_offset(st, layer, expert_id);
    if (!pread_exact(st->fd, dst, (size_t)st->hdr.slot_disk_bytes, off)) {
        return false;
    }
    if (gate_out) *gate_out = dst;
    if (up_out)   *up_out   = dst + st->hdr.gate_bytes;
    if (down_out) *down_out = dst + st->hdr.gate_bytes + st->hdr.up_bytes;
    return true;
}

const uint16_t *omk_experts_prewarm_for_layer(const omk_experts_store *st,
                                              uint32_t layer,
                                              uint32_t *count_out) {
    if (!st || !st->prewarm_ids || layer >= st->hdr.n_layers || st->hdr.prewarm_k == 0) {
        if (count_out) *count_out = 0;
        return NULL;
    }
    if (count_out) *count_out = st->hdr.prewarm_k;
    return st->prewarm_ids + (size_t)layer * (size_t)st->hdr.prewarm_k;
}

bool omk_experts_predict_next(const omk_experts_store *st,
                              uint32_t layer,
                              uint32_t expert_id,
                              uint16_t *next0_out,
                              uint16_t *next1_out) {
    if (!st || !st->prefetch_next ||
        layer >= st->hdr.n_layers || expert_id >= st->hdr.n_experts) {
        return false;
    }
    const size_t idx = ((size_t)layer * (size_t)st->hdr.n_experts + (size_t)expert_id) * 2u;
    if (next0_out) *next0_out = st->prefetch_next[idx];
    if (next1_out) *next1_out = st->prefetch_next[idx + 1u];
    return true;
}
