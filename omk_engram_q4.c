#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "omk_engram_q4.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define OMK_ENGRAM_SHARDS 64u
#define OMK_ENGRAM_NIL    UINT32_MAX

typedef struct {
    uint64_t key;        /* ((uint64_t)layer << 32) | row_id */
    uint32_t prev;
    uint32_t next;
    uint32_t hnext;      /* hash bucket chain */
    uint8_t  used;
    uint8_t  raw[OMK_ENGRAM_ROW_BYTES];
} engram_lru_node;

typedef struct {
    pthread_mutex_t  mu;
    uint32_t         cap;
    uint32_t         count;
    uint32_t         head;      /* MRU */
    uint32_t         tail;      /* LRU */
    uint32_t         bucket_mask;
    uint32_t        *buckets;
    engram_lru_node *nodes;
} engram_lru_shard;

struct omk_engram_q4 {
    int                  fd;
    uint64_t             file_size;
    omk_engram_q4_header hdr;
    engram_lru_shard     shards[OMK_ENGRAM_SHARDS];
    _Atomic uint64_t     hits;
    _Atomic uint64_t     misses;
};

static inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 127u - 14u;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                e--;
            }
            bits = s | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void omk_engram_q4_dequant_row(const uint8_t raw[OMK_ENGRAM_ROW_BYTES],
                               float out[OMK_ENGRAM_DIM]) {
    for (uint32_t b = 0; b < 8u; b++) {
        const uint8_t *blk = raw + b * 18u;
        uint16_t dh;
        memcpy(&dh, blk, sizeof(dh));
        const float d = f16_bits_to_f32(dh);
        const uint8_t *qs = blk + 2u;
        float *dst = out + b * 32u;
        for (uint32_t j = 0; j < 16u; j++) {
            const uint8_t v = qs[j];
            dst[j]       = d * (float)((int)(v & 0x0Fu) - 8);
            dst[16u + j] = d * (float)((int)(v >> 4) - 8);
        }
    }
}

static inline uint64_t mix_key(uint64_t k) {
    k ^= k >> 33;
    k *= UINT64_C(0xff51afd7ed558ccd);
    k ^= k >> 33;
    k *= UINT64_C(0xc4ceb9fe1a85ec53);
    k ^= k >> 33;
    return k;
}

static bool pread_full(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n == 0) errno = EIO;
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

static bool shard_init(engram_lru_shard *s, uint32_t cap) {
    memset(s, 0, sizeof(*s));
    if (pthread_mutex_init(&s->mu, NULL) != 0) return false;
    s->head = OMK_ENGRAM_NIL;
    s->tail = OMK_ENGRAM_NIL;
    s->cap = cap;
    if (cap == 0) return true;
    uint32_t nb = 16u;
    while (nb < cap * 2u && nb < (1u << 26)) nb <<= 1;
    s->bucket_mask = nb - 1u;
    s->buckets = malloc((size_t)nb * sizeof(uint32_t));
    s->nodes = calloc(cap, sizeof(engram_lru_node));
    if (!s->buckets || !s->nodes) {
        free(s->buckets);
        free(s->nodes);
        s->buckets = NULL;
        s->nodes = NULL;
        s->cap = 0;
        pthread_mutex_destroy(&s->mu);
        return false;
    }
    for (uint32_t i = 0; i < nb; i++) s->buckets[i] = OMK_ENGRAM_NIL;
    return true;
}

static void shard_destroy(engram_lru_shard *s) {
    free(s->buckets);
    free(s->nodes);
    s->buckets = NULL;
    s->nodes = NULL;
    s->cap = 0;
    pthread_mutex_destroy(&s->mu);
}

static void shard_unlink_lru(engram_lru_shard *s, uint32_t idx) {
    engram_lru_node *n = &s->nodes[idx];
    if (n->prev != OMK_ENGRAM_NIL) s->nodes[n->prev].next = n->next;
    else s->head = n->next;
    if (n->next != OMK_ENGRAM_NIL) s->nodes[n->next].prev = n->prev;
    else s->tail = n->prev;
    n->prev = OMK_ENGRAM_NIL;
    n->next = OMK_ENGRAM_NIL;
}

static void shard_push_front(engram_lru_shard *s, uint32_t idx) {
    engram_lru_node *n = &s->nodes[idx];
    n->prev = OMK_ENGRAM_NIL;
    n->next = s->head;
    if (s->head != OMK_ENGRAM_NIL) s->nodes[s->head].prev = idx;
    else s->tail = idx;
    s->head = idx;
}

static void shard_hash_remove(engram_lru_shard *s, uint32_t idx) {
    const uint32_t b = (uint32_t)(mix_key(s->nodes[idx].key) & s->bucket_mask);
    uint32_t *pp = &s->buckets[b];
    while (*pp != OMK_ENGRAM_NIL) {
        if (*pp == idx) {
            *pp = s->nodes[idx].hnext;
            s->nodes[idx].hnext = OMK_ENGRAM_NIL;
            return;
        }
        pp = &s->nodes[*pp].hnext;
    }
}

static bool shard_get(engram_lru_shard *s, uint64_t key, uint8_t out_raw[OMK_ENGRAM_ROW_BYTES]) {
    if (s->cap == 0) return false;
    pthread_mutex_lock(&s->mu);
    const uint32_t b = (uint32_t)(mix_key(key) & s->bucket_mask);
    for (uint32_t idx = s->buckets[b]; idx != OMK_ENGRAM_NIL; idx = s->nodes[idx].hnext) {
        if (s->nodes[idx].key == key) {
            memcpy(out_raw, s->nodes[idx].raw, OMK_ENGRAM_ROW_BYTES);
            if (idx != s->head) {
                shard_unlink_lru(s, idx);
                shard_push_front(s, idx);
            }
            pthread_mutex_unlock(&s->mu);
            return true;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return false;
}

static void shard_put(engram_lru_shard *s, uint64_t key, const uint8_t raw[OMK_ENGRAM_ROW_BYTES]) {
    if (s->cap == 0) return;
    pthread_mutex_lock(&s->mu);
    const uint32_t b = (uint32_t)(mix_key(key) & s->bucket_mask);
    for (uint32_t idx = s->buckets[b]; idx != OMK_ENGRAM_NIL; idx = s->nodes[idx].hnext) {
        if (s->nodes[idx].key == key) {
            memcpy(s->nodes[idx].raw, raw, OMK_ENGRAM_ROW_BYTES);
            if (idx != s->head) {
                shard_unlink_lru(s, idx);
                shard_push_front(s, idx);
            }
            pthread_mutex_unlock(&s->mu);
            return;
        }
    }
    uint32_t idx;
    if (s->count < s->cap) {
        idx = s->count++;
    } else {
        idx = s->tail;
        shard_unlink_lru(s, idx);
        shard_hash_remove(s, idx);
    }
    engram_lru_node *n = &s->nodes[idx];
    n->key = key;
    n->used = 1;
    memcpy(n->raw, raw, OMK_ENGRAM_ROW_BYTES);
    n->hnext = s->buckets[b];
    s->buckets[b] = idx;
    shard_push_front(s, idx);
    pthread_mutex_unlock(&s->mu);
}

omk_engram_q4 *omk_engram_q4_open(const char *path, uint64_t lru_bytes) {
    if (!path || !path[0]) {
        errno = EINVAL;
        return NULL;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;

    struct stat stbuf;
    if (fstat(fd, &stbuf) != 0 || !S_ISREG(stbuf.st_mode) || stbuf.st_size < (off_t)OMK_ENGRAM_HDR_BYTES) {
        close(fd);
        errno = EINVAL;
        return NULL;
    }

#ifdef __APPLE__
    (void)fcntl(fd, F_NOCACHE, 1);
    (void)fcntl(fd, F_RDAHEAD, 0);
#elif defined(POSIX_FADV_RANDOM)
    (void)posix_fadvise(fd, 0, stbuf.st_size, POSIX_FADV_RANDOM);
#endif

    omk_engram_q4_header hdr;
    if (!pread_full(fd, &hdr, sizeof(hdr), 0)) {
        close(fd);
        return NULL;
    }
    if (memcmp(hdr.magic, OMK_ENGRAM_MAGIC, 8) != 0 ||
        hdr.version != OMK_ENGRAM_VERSION ||
        hdr.n_layers != 2u ||
        hdr.dim != OMK_ENGRAM_DIM ||
        hdr.quant_type != OMK_ENGRAM_Q4_0_TYPE ||
        hdr.row_bytes != OMK_ENGRAM_ROW_BYTES) {
        close(fd);
        errno = EINVAL;
        return NULL;
    }
    for (uint32_t l = 0; l < 2u; l++) {
        uint64_t tbytes = (uint64_t)hdr.rows[l] * OMK_ENGRAM_ROW_BYTES;
        if (hdr.rows[l] == 0 ||
            hdr.layer_offset[l] < OMK_ENGRAM_HDR_BYTES ||
            hdr.layer_offset[l] > (uint64_t)stbuf.st_size ||
            tbytes > (uint64_t)stbuf.st_size - hdr.layer_offset[l]) {
            close(fd);
            errno = EINVAL;
            return NULL;
        }
    }

    omk_engram_q4 *st = calloc(1, sizeof(*st));
    if (!st) {
        close(fd);
        return NULL;
    }
    st->fd = fd;
    st->file_size = (uint64_t)stbuf.st_size;
    st->hdr = hdr;

    const uint64_t node_budget = sizeof(engram_lru_node) + 2u * sizeof(uint32_t);
    const uint64_t total_slots = lru_bytes / node_budget;
    const uint32_t per_shard = (uint32_t)(total_slots / OMK_ENGRAM_SHARDS);
    for (uint32_t i = 0; i < OMK_ENGRAM_SHARDS; i++) {
        if (!shard_init(&st->shards[i], per_shard)) {
            for (uint32_t j = 0; j < i; j++) shard_destroy(&st->shards[j]);
            close(fd);
            free(st);
            return NULL;
        }
    }
    return st;
}

void omk_engram_q4_close(omk_engram_q4 *st) {
    if (!st) return;
    for (uint32_t i = 0; i < OMK_ENGRAM_SHARDS; i++) {
        shard_destroy(&st->shards[i]);
    }
    if (st->fd >= 0) close(st->fd);
    st->fd = -1;
    free(st);
}

uint32_t omk_engram_q4_rows(const omk_engram_q4 *st, uint32_t layer) {
    if (!st || layer >= 2u) return 0;
    return st->hdr.rows[layer];
}

size_t omk_engram_q4_prewarm(omk_engram_q4 *st, const char *idx_path) {
    if (!st || !idx_path || !idx_path[0]) return 0;
    FILE *f = fopen(idx_path, "rb");
    if (!f) return 0;

    omk_engram_idx_header ih;
    if (fread(&ih, sizeof(ih), 1, f) != 1 ||
        memcmp(ih.magic, OMK_ENGRAM_IDX_MAGIC, 8) != 0 ||
        ih.version != OMK_ENGRAM_VERSION) {
        fclose(f);
        return 0;
    }

    uint64_t cap = (uint64_t)st->shards[0].cap * OMK_ENGRAM_SHARDS;
    if (cap == 0) {
        fclose(f);
        return 0;
    }

    size_t loaded = 0;
    omk_engram_idx_entry batch[256];
    uint8_t raw[OMK_ENGRAM_ROW_BYTES];
    uint32_t remaining = ih.count;

    while (remaining > 0 && loaded < cap) {
        uint32_t chunk = remaining < 256u ? remaining : 256u;
        size_t got = fread(batch, sizeof(batch[0]), chunk, f);
        if (got == 0) break;
        remaining -= (uint32_t)got;
        for (size_t i = 0; i < got && loaded < cap; i++) {
            const uint32_t l = batch[i].layer;
            const uint32_t r = batch[i].row_id;
            if (l >= 2u || r >= st->hdr.rows[l]) continue;
            const uint64_t off = st->hdr.layer_offset[l] + (uint64_t)r * OMK_ENGRAM_ROW_BYTES;
            if (!pread_full(st->fd, raw, OMK_ENGRAM_ROW_BYTES, off)) continue;
            const uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
            const uint32_t sid = (uint32_t)(mix_key(key) & (OMK_ENGRAM_SHARDS - 1u));
            shard_put(&st->shards[sid], key, raw);
            loaded++;
        }
    }
    fclose(f);
    return loaded;
}

/* DS4_V41_FORECAST_STATS: wall time spent in omk_engram_q4_read. */
static _Atomic uint64_t g_engram_read_ns, g_engram_read_calls;
static void engram_stats_print(void) {
    fprintf(stderr, "ds4: engram q4 reads: %llu calls, %.1f ms total\n",
            (unsigned long long)g_engram_read_calls, (double)g_engram_read_ns / 1e6);
}
__attribute__((constructor)) static void engram_stats_init(void) {
    if (getenv("DS4_V41_FORECAST_STATS")) atexit(engram_stats_print);
}
static bool omk_engram_q4_read_impl(omk_engram_q4 *st, uint32_t layer,
                                    const uint32_t *rows, size_t count, float *out);
bool omk_engram_q4_read(omk_engram_q4 *st, uint32_t layer,
                        const uint32_t *rows, size_t count, float *out) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    const bool ok = omk_engram_q4_read_impl(st, layer, rows, count, out);
    clock_gettime(CLOCK_MONOTONIC, &b);
    atomic_fetch_add(&g_engram_read_ns, (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec)));
    atomic_fetch_add(&g_engram_read_calls, 1);
    return ok;
}
static bool omk_engram_q4_read_impl(omk_engram_q4 *st, uint32_t layer,
                                    const uint32_t *rows, size_t count, float *out) {
    if (!st || st->fd < 0 || layer >= 2u || (count && (!rows || !out))) {
        errno = EINVAL;
        return false;
    }
    const uint32_t n_rows = st->hdr.rows[layer];
    const uint64_t base_off = st->hdr.layer_offset[layer];
    uint8_t raw[OMK_ENGRAM_ROW_BYTES];
    uint64_t local_hits = 0, local_misses = 0;

    for (size_t i = 0; i < count; i++) {
        const uint32_t r = rows[i];
        if (r >= n_rows) {
            errno = EINVAL;
            return false;
        }
        const uint64_t key = ((uint64_t)layer << 32) | (uint64_t)r;
        const uint32_t sid = (uint32_t)(mix_key(key) & (OMK_ENGRAM_SHARDS - 1u));
        if (shard_get(&st->shards[sid], key, raw)) {
            local_hits++;
        } else {
            const uint64_t off = base_off + (uint64_t)r * OMK_ENGRAM_ROW_BYTES;
            if (!pread_full(st->fd, raw, OMK_ENGRAM_ROW_BYTES, off)) return false;
            shard_put(&st->shards[sid], key, raw);
            local_misses++;
        }
        omk_engram_q4_dequant_row(raw, out + i * OMK_ENGRAM_DIM);
    }
    if (local_hits) atomic_fetch_add_explicit(&st->hits, local_hits, memory_order_relaxed);
    if (local_misses) atomic_fetch_add_explicit(&st->misses, local_misses, memory_order_relaxed);
    return true;
}

void omk_engram_q4_stats(const omk_engram_q4 *st, uint64_t *hits_out, uint64_t *misses_out) {
    if (!st) return;
    if (hits_out) *hits_out = atomic_load_explicit(&st->hits, memory_order_relaxed);
    if (misses_out) *misses_out = atomic_load_explicit(&st->misses, memory_order_relaxed);
}
