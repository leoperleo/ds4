#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "omk_experts.h"

static uint32_t crc32_buf(const uint8_t *buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return ~crc;
}

static void test_synthetic_roundtrip(void) {
    const char *path = "/tmp/test_omk_experts_synth.bin";
    const uint32_t n_layers = 2, n_experts = 3, prewarm_k = 2;
    const uint64_t g_bytes = 4096, u_bytes = 4096, d_bytes = 4096;
    const uint64_t slot_bytes = g_bytes + u_bytes + d_bytes;
    const uint64_t prewarm_off = 4096;
    const uint64_t prefetch_off = prewarm_off + (uint64_t)n_layers * prewarm_k * sizeof(uint16_t);
    const uint64_t data_off = 8192;

    omk_experts_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, OMK_EXPERTS_MAGIC, 8);
    hdr.version = OMK_EXPERTS_VERSION;
    hdr.n_layers = n_layers;
    hdr.n_experts = n_experts;
    hdr.hidden_dim = 5120;
    hdr.inter_dim = 2304;
    hdr.gate_type = 16;
    hdr.up_type = 16;
    hdr.down_type = 10;
    hdr.gate_bytes = g_bytes;
    hdr.up_bytes = u_bytes;
    hdr.down_bytes = d_bytes;
    hdr.slot_disk_bytes = slot_bytes;
    hdr.data_offset = data_off;
    hdr.prewarm_offset = prewarm_off;
    hdr.prefetch_offset = prefetch_off;
    hdr.prewarm_k = prewarm_k;

    uint16_t prewarm[4] = { 2, 0, 1, 2 };
    uint16_t prefetch[12] = { 1, 2, 0, 2, 0, 1, 2, 0, 1, 0, 1, 2 };

    uint64_t total_size = data_off + (uint64_t)n_layers * n_experts * slot_bytes;
    uint8_t *filebuf = calloc(1, (size_t)total_size);
    assert(filebuf != NULL);
    memcpy(filebuf, &hdr, sizeof(hdr));
    memcpy(filebuf + prewarm_off, prewarm, sizeof(prewarm));
    memcpy(filebuf + prefetch_off, prefetch, sizeof(prefetch));

    for (uint32_t l = 0; l < n_layers; l++) {
        for (uint32_t e = 0; e < n_experts; e++) {
            uint8_t *slot = filebuf + data_off + ((uint64_t)l * n_experts + e) * slot_bytes;
            memset(slot, (int)(0x10 + l * 16 + e), (size_t)g_bytes);
            memset(slot + g_bytes, (int)(0x50 + l * 16 + e), (size_t)u_bytes);
            memset(slot + g_bytes + u_bytes, (int)(0x90 + l * 16 + e), (size_t)d_bytes);
        }
    }

    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(filebuf, 1, (size_t)total_size, f) == (size_t)total_size);
    fclose(f);

    omk_experts_store st;
    assert(omk_experts_open(&st, path));
    assert(st.hdr.n_layers == n_layers && st.hdr.n_experts == n_experts);
    assert(st.hdr.slot_disk_bytes == slot_bytes);

    uint32_t pw_n = 0;
    const uint16_t *pw0 = omk_experts_prewarm_for_layer(&st, 0, &pw_n);
    assert(pw0 != NULL && pw_n == prewarm_k && pw0[0] == 2 && pw0[1] == 0);

    uint16_t n0 = 0, n1 = 0;
    assert(omk_experts_predict_next(&st, 0, 1, &n0, &n1) && n0 == 0 && n1 == 2);

    uint8_t *dst = NULL;
    assert(posix_memalign((void **)&dst, 16384, (size_t)slot_bytes) == 0);
    for (uint32_t l = 0; l < n_layers; l++) {
        for (uint32_t e = 0; e < n_experts; e++) {
            uint8_t *g = NULL, *u = NULL, *d = NULL;
            assert(omk_experts_read_slot(&st, l, e, dst, &g, &u, &d));
            assert(g == dst && u == dst + g_bytes && d == dst + g_bytes + u_bytes);
            const uint8_t *ref = filebuf + data_off + ((uint64_t)l * n_experts + e) * slot_bytes;
            assert(memcmp(dst, ref, (size_t)slot_bytes) == 0);
            uint64_t dg = 0, du = 0, dd = 0;
            assert(omk_experts_decode_virt(&st, omk_experts_virt_base(l, 0u) + (uint64_t)e * g_bytes, &dg));
            assert(omk_experts_decode_virt(&st, omk_experts_virt_base(l, 1u) + (uint64_t)e * u_bytes, &du));
            assert(omk_experts_decode_virt(&st, omk_experts_virt_base(l, 2u) + (uint64_t)e * d_bytes, &dd));
            const uint64_t base_slot = omk_experts_slot_offset(&st, l, e);
            assert(dg == base_slot && du == base_slot + g_bytes && dd == base_slot + g_bytes + u_bytes);
        }
    }
    assert(!omk_experts_read_slot(&st, n_layers, 0, dst, NULL, NULL, NULL));

    free(dst);
    omk_experts_close(&st);
    free(filebuf);
    unlink(path);
    printf("OMKEXP01 synthetic roundtrip: PASS\n");
}

static void test_optional_l20_fixture(void) {
    const char *bin_path = "tests/experts_l20_test.bin";
    const char *json_path = "tests/experts_l20_test.json";
    if (access(bin_path, R_OK) != 0 || access(json_path, R_OK) != 0) {
        return;
    }

    omk_experts_store st;
    assert(omk_experts_open(&st, bin_path));
    assert(st.hdr.slot_disk_bytes == 9953280u);
    assert((st.hdr.slot_disk_bytes % 4096u) == 0);
    assert(st.hdr.gate_bytes == 3041280u && st.hdr.up_bytes == 3041280u && st.hdr.down_bytes == 3870720u);

    uint8_t *dst = NULL;
    assert(posix_memalign((void **)&dst, 16384, (size_t)st.hdr.slot_disk_bytes) == 0);

    FILE *jf = fopen(json_path, "rb");
    assert(jf != NULL);
    char jbuf[4096];
    size_t n = fread(jbuf, 1, sizeof(jbuf) - 1, jf);
    jbuf[n] = '\0';
    fclose(jf);

    const char *p = jbuf;
    uint32_t checked = 0;
    while ((p = strstr(p, "\"slot\":")) != NULL) {
        unsigned slot = 0, gc = 0, uc = 0, dc = 0;
        const char *gstr = strstr(p, "\"gate_crc32\":");
        const char *ustr = strstr(p, "\"up_crc32\":");
        const char *dstr = strstr(p, "\"down_crc32\":");
        assert(gstr && ustr && dstr);
        assert(sscanf(p, "\"slot\": %u", &slot) == 1);
        assert(sscanf(gstr, "\"gate_crc32\": %u", &gc) == 1);
        assert(sscanf(ustr, "\"up_crc32\": %u", &uc) == 1);
        assert(sscanf(dstr, "\"down_crc32\": %u", &dc) == 1);

        uint8_t *gp = NULL, *up = NULL, *dp = NULL;
        assert(omk_experts_read_slot(&st, 0, slot, dst, &gp, &up, &dp));
        assert(crc32_buf(gp, (size_t)st.hdr.gate_bytes) == gc);
        assert(crc32_buf(up, (size_t)st.hdr.up_bytes) == uc);
        assert(crc32_buf(dp, (size_t)st.hdr.down_bytes) == dc);
        checked++;
        p = dstr + 10;
    }
    assert(checked == st.hdr.n_experts);
    printf("OMKEXP01 Layer-20 real fixture CRC32 (%u experts): PASS\n", checked);

    free(dst);
    omk_experts_close(&st);
}

int main(void) {
    test_synthetic_roundtrip();
    test_optional_l20_fixture();
    return 0;
}
