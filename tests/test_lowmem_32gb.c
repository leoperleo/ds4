#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../ds4.c"
#include <assert.h>

int main(void) {
    g_ds4_shape = DS4_SHAPE_FLASH41;
    const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    const uint64_t host = 32ULL * gib;
    const uint64_t rec = 26ULL * gib;
    const uint64_t core_bytes = (uint64_t)(6.3 * (double)gib);

    setenv("DS4_V41_LOW_MEM", "0", 1);
    uint64_t stock_g = ds41_graph_bytes(32768);
    setenv("DS4_V41_LOW_MEM", "1", 1);
    uint64_t low_g = ds41_graph_bytes(32768);
    assert(low_g < gib);
    assert(stock_g > 6ULL * gib);

    ds4_tensor fake_gate = {.type = DS4_TENSOR_IQ2_XXS, .ndim = 3, .dim = {5120, 2304, 384}, .bytes = 384ULL * 3041280ULL};
    ds4_tensor fake_up   = {.type = DS4_TENSOR_IQ2_XXS, .ndim = 3, .dim = {5120, 2304, 384}, .bytes = 384ULL * 3041280ULL};
    ds4_tensor fake_down = {.type = DS4_TENSOR_Q2_K,    .ndim = 3, .dim = {2304, 5120, 384}, .bytes = 384ULL * 3870720ULL};
    ds4_tensor fake_core = {.type = DS4_TENSOR_Q8_0,    .ndim = 2, .dim = {5120, 129280},    .bytes = core_bytes, .abs_offset = 4096};
    ds4_tensor fake_norm = {.type = DS4_TENSOR_F32,     .ndim = 1, .dim = {5120},            .bytes = 5120 * 4,   .abs_offset = 4096 + core_bytes};

    ds4_engine e = {0};
    e.backend = DS4_BACKEND_METAL;
    e.ssd_streaming = true;
    e.ssd_streaming_cache_experts = 40u * 384u;
    e.weights.token_embd = &fake_core;
    e.weights.output = &fake_core;
    e.weights.output_norm = &fake_norm;
    e.weights.layer[0].attn_norm = &fake_norm;
    for (uint32_t l = 0; l < 40; l++) {
        e.weights.layer[l].ffn_gate_exps = &fake_gate;
        e.weights.layer[l].ffn_up_exps = &fake_up;
        e.weights.layer[l].ffn_down_exps = &fake_down;
    }

    uint64_t hr = 1;
    assert(ds4_streaming_prefill_headroom_bytes(&e.weights, &hr) && hr == 0);
    g_ds4_shape = DS4_SHAPE_FLASH;
    assert(ds4_streaming_prefill_headroom_bytes(&e.weights, &hr) && hr > 0);
    g_ds4_shape = DS4_SHAPE_FLASH41;
    e.ssd_streaming_prefill_headroom_bytes = 0;
    assert(ds41_memory_admit_for_host(&e, low_g, true, host, rec));
    assert(e.ssd_streaming_cache_experts >= 40u * 34u);
    printf("V4.1 low-memory 32 GiB admission: PASS (graph %.2f -> %.2f GiB, %u cached experts)\n",
           ds4_bytes_to_gib(stock_g), ds4_bytes_to_gib(low_g), e.ssd_streaming_cache_experts);
    return 0;
}
