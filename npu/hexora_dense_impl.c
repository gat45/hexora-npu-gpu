// Hexora dense HTP kernels (provenance and compatibility: docs/provenance-runtime.md).
// Design inspired by the public MobiInfer HTP architecture (int8 block
// activation quantization + vrmpy byte dot products, tiled 32x32 weights,
// f16 per-row scales), reimplemented for Hexora's own tiled formats:
//   kind 0: Q4_K dense tile 640 B = 512 nibbles + 32 f16 scale + 32 f16 bias
//   kind 1: Q4_0 dense tile 640 B (same layout, bias=0, offset 8 at runtime)
//   kind 2: Q6_K dense tile 1152 B = 1024 unsigned bytes + 2*32 f16 scales
// Dense buffers are host rpcmem mapped zero-copy into DSP VA (dense_map).

#include <HAP_mem.h>
#include <qurt_memory.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <math.h>

#define HEXORA_NDENSE_MAP 4096
// Unified budget: 512 dense-tensor slots [0,512), 511 expert slots and
// 1 compact staging slot [512,1024). Host client mirrors these limits.
#define HEXORA_DENSE_SLOTS 768
static uint8_t* g_dense_va[HEXORA_NDENSE_MAP];
static uint64_t g_dense_sz[HEXORA_NDENSE_MAP];

AEEResult __QAIC_IMPL(hexora_npu_dense_map)(remote_handle64 h, int32 fd, uint64 size, uint32* slot) {
    (void)h;
    if (!slot || size == 0 || fd < 0) return AEE_EBADPARM;
    int idx = -1;
    for (int i = 0; i < HEXORA_DENSE_SLOTS; ++i) {
        if (!g_dense_va[i]) { idx = i; break; }
    }
    if (idx < 0) return AEE_ENOMEMORY;
    uint64_t dsp_va = 0;
    HAP_mem_req_payload_t payload;
    __builtin_memset(&payload, 0, sizeof(payload));
    payload.request_id = HAP_MEM_MAP;
    payload.mmap.addr = 0;
    payload.mmap.len = size;
    payload.mmap.prot = HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_WRITEBACK;
    payload.mmap.flags = 0;
    payload.mmap.fd = (int)fd;
    if (HAP_mem_request(&payload) == 0 && payload.mmap.dsp_va != 0) {
        dsp_va = payload.mmap.dsp_va;
    } else {
        void* va = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)fd, 0);
        if (!va || va == (void*)-1) return AEE_EFAILED;
        dsp_va = (uint64_t)(uintptr_t)va;
    }
    g_dense_va[idx] = (uint8_t*)(uintptr_t)dsp_va;
    g_dense_sz[idx] = size;
    *slot = (uint32)idx;
    return AEE_SUCCESS;
}

AEEResult __QAIC_IMPL(hexora_npu_dense_map_nc)(remote_handle64 h, int32 fd, uint64 size, uint32* slot) {
    (void)h;
    if (!slot || size == 0 || fd < 0) return AEE_EBADPARM;
    int idx = -1;
    for (int i = HEXORA_DENSE_SLOTS; i < HEXORA_NDENSE_MAP; ++i) { if (!g_dense_va[i]) { idx = i; break; } }
    if (idx < 0) return AEE_ENOMEMORY;
    uint64_t dsp_va = 0;
    HAP_mem_req_payload_t payload;
    __builtin_memset(&payload, 0, sizeof(payload));
    payload.request_id = HAP_MEM_MAP;
    payload.mmap.addr = 0;
    payload.mmap.len = size;
    payload.mmap.prot = HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_NON_SHARED;
    payload.mmap.flags = 0;
    payload.mmap.fd = (int)fd;
    if (HAP_mem_request(&payload) == 0 && payload.mmap.dsp_va != 0) {
        dsp_va = payload.mmap.dsp_va;
    } else {
        void* va = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, (int)fd, 0);
        if (!va || va == (void*)-1) return AEE_EFAILED;
        dsp_va = (uint64_t)(uintptr_t)va;
    }
    g_dense_va[idx] = (uint8_t*)(uintptr_t)dsp_va;
    g_dense_sz[idx] = size;
    *slot = (uint32)idx;
    return AEE_SUCCESS;
}

AEEResult __QAIC_IMPL(hexora_npu_dense_unmap)(remote_handle64 h, uint32 slot, uint64 size) {
    (void)h; (void)size;
    if (slot >= HEXORA_NDENSE_MAP) return AEE_EBADPARM;
    if (!g_dense_va[slot]) return AEE_SUCCESS;
    HAP_mem_req_payload_t payload;
    __builtin_memset(&payload, 0, sizeof(payload));
    payload.request_id = HAP_MEM_UNMAP;
    payload.munmap.dsp_va = (uint64_t)(uintptr_t)g_dense_va[slot];
    payload.munmap.len = g_dense_sz[slot];
    if (HAP_mem_request(&payload) != 0) {
        if (HAP_munmap2((void*)g_dense_va[slot], (size_t)g_dense_sz[slot]) != 0) return AEE_EFAILED;
    }
    g_dense_va[slot] = 0;
    g_dense_sz[slot] = 0;
    return AEE_SUCCESS;
}

#include "hexora_q8_prepare.h"
static Q8XBlock* prepare_x(const float* x, uint32 cols) {
    if (!cols || (cols & 31u)) return NULL;
    uint32 nk = cols >> 5;
    Q8XBlock* qb = (Q8XBlock*)malloc((size_t)nk * sizeof(*qb));
    if (qb && !dense_quantize_x(x, qb, nk)) { free(qb); return NULL; }
    return qb;
}

// 4-bit tiled dense matvec: kind 0 (Q4_K, offset 0, bias) or 1 (Q4_0, offset 8, no bias).
// Processes 4 row tiles at once (independent acc chains) to hide vrmpy latency.
#define DENSE_Q4_STEP(TILE, ACC) do { \
    const uint8_t* _t = (TILE); \
    if ((size_t)(_t - W) / 640u + nk < (size_t)nct * nk) __builtin_prefetch(_t + (size_t)nk * 640u, 0, 3); \
    HVX_Vector _v0 = *(const HVX_Vector*)(_t + 0u); \
    HVX_Vector _v1 = *(const HVX_Vector*)(_t + 128u); \
    HVX_Vector _v2 = *(const HVX_Vector*)(_t + 256u); \
    HVX_Vector _v3 = *(const HVX_Vector*)(_t + 384u); \
    HVX_VectorPair _w0 = hx_unpack_row_words(_v0); \
    HVX_VectorPair _w1 = hx_unpack_row_words(_v1); \
    HVX_VectorPair _w2 = hx_unpack_row_words(_v2); \
    HVX_VectorPair _w3 = hx_unpack_row_words(_v3); \
    HVX_Vector _sa = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(_w0), a0); \
    _sa = Q6_Vw_vrmpyacc_VwVubRb(_sa, Q6_V_hi_W(_w0), b0); \
    _sa = Q6_Vw_vrmpyacc_VwVubRb(_sa, Q6_V_lo_W(_w1), a1); \
    _sa = Q6_Vw_vrmpyacc_VwVubRb(_sa, Q6_V_hi_W(_w1), b1); \
    HVX_Vector _sb = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(_w2), a2); \
    _sb = Q6_Vw_vrmpyacc_VwVubRb(_sb, Q6_V_hi_W(_w2), b2); \
    _sb = Q6_Vw_vrmpyacc_VwVubRb(_sb, Q6_V_lo_W(_w3), a3); \
    _sb = Q6_Vw_vrmpyacc_VwVubRb(_sb, Q6_V_hi_W(_w3), b3); \
    HVX_Vector _vs = Q6_Vw_vadd_VwVw(_sa, _sb); \
    if (offset) _vs = Q6_Vw_vsub_VwVw(_vs, Q6_V_vsplat_R(qb[kt].sum_q * offset)); \
    HVX_Vector _vf = Q6_Vsf_equals_Vw(_vs); \
    HVX_Vector _scm = Q6_V_vand_VV(*(const HVX_Vector*)(_t + 512u), mask_lo64); \
    HVX_Vector _scale = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(_scm), dsc)); \
    HVX_Vector _term = Q6_Vsf_vmpy_VsfVsf(_vf, _scale); \
    if (has_bias) { \
        HVX_Vector _bim = Q6_V_vand_VV(hx_load_scale64(_t + 576u), mask_lo64); \
        HVX_Vector _bf = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(_bim), one_h)); \
        _term = Q6_Vsf_vsub_VsfVsf(_term, Q6_Vsf_vmpy_VsfVsf(_bf, sxv)); \
    } \
    (ACC) = Q6_Vsf_vadd_VsfVsf((ACC), _term); \
} while (0)

__attribute__((noinline))
static int dense_matvec_q4_seq(const uint8_t* __restrict W, const Q8XBlock* __restrict qb,
                               float* __restrict y, uint32 rows, uint32 cols, int offset, int has_bias) {
    if ((cols & 31u) || cols == 0 || rows == 0) return 0;
    uint32 nk = cols >> 5;
    uint32 nct = (rows + 31u) >> 5;
    uint8_t __attribute__((aligned(128))) lo_tab[128];
    for (int i = 0; i < 64; ++i) lo_tab[i] = 0xFF;
    for (int i = 64; i < 128; ++i) lo_tab[i] = 0;
    HVX_Vector mask_lo64 = *(const HVX_Vector*)lo_tab;
    HVX_Vector one_h = Q6_Vh_vsplat_R(0x3c00);
    uint32 ct = 0;
    for (; hx_full_four_tiles(ct, rows); ct += 4u) {
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const int8_t* q = qb[kt].q;
            int32_t a0, b0, a1, b1, a2, b2, a3, b3;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&b0, q + 4, 4);
            __builtin_memcpy(&a1, q + 8, 4);  __builtin_memcpy(&b1, q + 12, 4);
            __builtin_memcpy(&a2, q + 16, 4); __builtin_memcpy(&b2, q + 20, 4);
            __builtin_memcpy(&a3, q + 24, 4); __builtin_memcpy(&b3, q + 28, 4);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            float sx = qb[kt].sum_x; int32_t sxb; __builtin_memcpy(&sxb, &sx, 4);
            HVX_Vector sxv = Q6_V_vsplat_R(sxb);
            const uint8_t* base_ct = W + ((size_t)ct * nk + kt) * 640u;
            DENSE_Q4_STEP(base_ct, acc0);
            DENSE_Q4_STEP(base_ct + (size_t)nk * 640u, acc1);
            DENSE_Q4_STEP(base_ct + (size_t)nk * 1280u, acc2);
            DENSE_Q4_STEP(base_ct + (size_t)nk * 1920u, acc3);
        }
        float __attribute__((aligned(128))) o0[32], o1[32], o2[32], o3[32];
        *(HVX_Vector*)o0 = acc0; *(HVX_Vector*)o1 = acc1;
        *(HVX_Vector*)o2 = acc2; *(HVX_Vector*)o3 = acc3;
        __builtin_memcpy(y + (size_t)(ct + 0u) * 32u, o0, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 1u) * 32u, o1, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 2u) * 32u, o2, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 3u) * 32u, o3, 32 * sizeof(float));
    }
    for (; ct < nct; ++ct) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const int8_t* q = qb[kt].q;
            int32_t a0, b0, a1, b1, a2, b2, a3, b3;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&b0, q + 4, 4);
            __builtin_memcpy(&a1, q + 8, 4);  __builtin_memcpy(&b1, q + 12, 4);
            __builtin_memcpy(&a2, q + 16, 4); __builtin_memcpy(&b2, q + 20, 4);
            __builtin_memcpy(&a3, q + 24, 4); __builtin_memcpy(&b3, q + 28, 4);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            float sx = qb[kt].sum_x; int32_t sxb; __builtin_memcpy(&sxb, &sx, 4);
            HVX_Vector sxv = Q6_V_vsplat_R(sxb);
            const uint8_t* tile = W + ((size_t)ct * nk + kt) * 640u;
            DENSE_Q4_STEP(tile, acc);
        }
        float __attribute__((aligned(128))) out[32];
        *(HVX_Vector*)out = acc;
        uint32 left = rows - ct * 32u;
        if (left > 32u) left = 32u;
        __builtin_memcpy(y + (size_t)ct * 32u, out, (size_t)left * sizeof(float));
    }
    return 1;
}

// Q6_K dense matvec: byte-per-weight tile (8 col groups x 32 rows x 4 B) plus
// two f16 scale vectors (16-col sub-blocks). 4 row tiles at once.
#define DENSE_Q6_STEP(TILE, ACC) do { \
    const uint8_t* _t = (TILE); \
    if ((size_t)(_t - W) / 1152u + nk < (size_t)nct * nk) __builtin_prefetch(_t + (size_t)nk * 1152u, 0, 3); \
    HVX_Vector _a = Q6_Vw_vrmpy_VubRb(*(const HVX_Vector*)(_t + 0u), a0); \
    HVX_Vector _b = Q6_Vw_vrmpy_VubRb(*(const HVX_Vector*)(_t + 128u), a1); \
    _a = Q6_Vw_vrmpyacc_VwVubRb(_a, *(const HVX_Vector*)(_t + 256u), a2); \
    _b = Q6_Vw_vrmpyacc_VwVubRb(_b, *(const HVX_Vector*)(_t + 384u), a3); \
    HVX_Vector _vlo = Q6_Vw_vadd_VwVw(_a, _b); \
    HVX_Vector _c = Q6_Vw_vrmpy_VubRb(*(const HVX_Vector*)(_t + 512u), a4); \
    HVX_Vector _d = Q6_Vw_vrmpy_VubRb(*(const HVX_Vector*)(_t + 640u), a5); \
    _c = Q6_Vw_vrmpyacc_VwVubRb(_c, *(const HVX_Vector*)(_t + 768u), a6); \
    _d = Q6_Vw_vrmpyacc_VwVubRb(_d, *(const HVX_Vector*)(_t + 896u), a7); \
    HVX_Vector _vhi = Q6_Vw_vadd_VwVw(_c, _d); \
    _vlo = Q6_Vw_vsub_VwVw(_vlo, off_lo); \
    _vhi = Q6_Vw_vsub_VwVw(_vhi, off_hi); \
    HVX_Vector _vflo = Q6_Vsf_equals_Vw(_vlo); \
    HVX_Vector _vfhi = Q6_Vsf_equals_Vw(_vhi); \
    HVX_Vector _sclo = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(Q6_V_vand_VV(*(const HVX_Vector*)(_t + 1024u), mask_lo64)), dsc)); \
    HVX_Vector _schi = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(Q6_V_vand_VV(hx_load_scale64(_t + 1088u), mask_lo64)), dsc)); \
    HVX_Vector _term = Q6_Vsf_vmpy_VsfVsf(_vflo, _sclo); \
    _term = Q6_Vsf_vadd_VsfVsf(_term, Q6_Vsf_vmpy_VsfVsf(_vfhi, _schi)); \
    (ACC) = Q6_Vsf_vadd_VsfVsf((ACC), _term); \
} while (0)

__attribute__((noinline))
static int dense_matvec_q6k_seq(const uint8_t* __restrict W, const Q8XBlock* __restrict qb,
                                float* __restrict y, uint32 rows, uint32 cols) {
    if ((cols & 31u) || cols == 0 || rows == 0) return 0;
    uint32 nk = cols >> 5;
    uint32 nct = (rows + 31u) >> 5;
    uint8_t __attribute__((aligned(128))) lo_tab[128];
    for (int i = 0; i < 64; ++i) lo_tab[i] = 0xFF;
    for (int i = 64; i < 128; ++i) lo_tab[i] = 0;
    HVX_Vector mask_lo64 = *(const HVX_Vector*)lo_tab;
    uint32 ct = 0;
    for (; hx_full_four_tiles(ct, rows); ct += 4u) {
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const int8_t* q = qb[kt].q;
            int32_t a0, a1, a2, a3, a4, a5, a6, a7;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&a1, q + 4, 4);
            __builtin_memcpy(&a2, q + 8, 4);  __builtin_memcpy(&a3, q + 12, 4);
            __builtin_memcpy(&a4, q + 16, 4); __builtin_memcpy(&a5, q + 20, 4);
            __builtin_memcpy(&a6, q + 24, 4); __builtin_memcpy(&a7, q + 28, 4);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            HVX_Vector off_lo = Q6_V_vsplat_R(qb[kt].sum_q_lo * 32);
            HVX_Vector off_hi = Q6_V_vsplat_R(qb[kt].sum_q_hi * 32);
            const uint8_t* base_ct = W + ((size_t)ct * nk + kt) * 1152u;
            DENSE_Q6_STEP(base_ct, acc0);
            DENSE_Q6_STEP(base_ct + (size_t)nk * 1152u, acc1);
            DENSE_Q6_STEP(base_ct + (size_t)nk * 2304u, acc2);
            DENSE_Q6_STEP(base_ct + (size_t)nk * 3456u, acc3);
        }
        float __attribute__((aligned(128))) o0[32], o1[32], o2[32], o3[32];
        *(HVX_Vector*)o0 = acc0; *(HVX_Vector*)o1 = acc1;
        *(HVX_Vector*)o2 = acc2; *(HVX_Vector*)o3 = acc3;
        __builtin_memcpy(y + (size_t)(ct + 0u) * 32u, o0, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 1u) * 32u, o1, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 2u) * 32u, o2, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 3u) * 32u, o3, 32 * sizeof(float));
    }
    for (; ct < nct; ++ct) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const int8_t* q = qb[kt].q;
            int32_t a0, a1, a2, a3, a4, a5, a6, a7;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&a1, q + 4, 4);
            __builtin_memcpy(&a2, q + 8, 4);  __builtin_memcpy(&a3, q + 12, 4);
            __builtin_memcpy(&a4, q + 16, 4); __builtin_memcpy(&a5, q + 20, 4);
            __builtin_memcpy(&a6, q + 24, 4); __builtin_memcpy(&a7, q + 28, 4);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            HVX_Vector off_lo = Q6_V_vsplat_R(qb[kt].sum_q_lo * 32);
            HVX_Vector off_hi = Q6_V_vsplat_R(qb[kt].sum_q_hi * 32);
            const uint8_t* tile = W + ((size_t)ct * nk + kt) * 1152u;
            DENSE_Q6_STEP(tile, acc);
        }
        float __attribute__((aligned(128))) out[32];
        *(HVX_Vector*)out = acc;
        uint32 left = rows - ct * 32u;
        if (left > 32u) left = 32u;
        __builtin_memcpy(y + (size_t)ct * 32u, out, (size_t)left * sizeof(float));
    }
    return 1;
}


static int dense_matvec_q4_seq(const uint8_t* __restrict W, const Q8XBlock* __restrict qb,
                               float* __restrict y, uint32 rows, uint32 cols, int offset, int has_bias);
static int dense_matvec_q6k_seq(const uint8_t* __restrict W, const Q8XBlock* __restrict qb,
                                float* __restrict y, uint32 rows, uint32 cols);
static int dense_matvec_expert576_seq(const uint8_t* __restrict W, const Q8XBlock* __restrict qb,
                                      float* __restrict y, uint32 rows, uint32 cols);
// ---- Persistent HVX worker group (own design, qurt threads) ----
#include <stdint.h>
static volatile int g_wpool_gen = 0;
static volatile int g_wpool_done = 0;
static volatile unsigned g_wpool_n = 1;
static void (*g_wpool_fn)(void*, unsigned, unsigned) = 0;
static void* g_wpool_arg = 0;
static qurt_thread_t g_wpool_tid[3];
static void* g_wpool_stack[3];
static int g_wpool_total = 2; // main + worker 1 (lazy init changes this)
static int g_wpool_ready = 0;

static void hex_worker_main(void* arg) {
    unsigned id = (unsigned)(uintptr_t)arg;
    int seen = 0;
    for (;;) {
        int cur;
        while ((cur = __atomic_load_n(&g_wpool_gen, __ATOMIC_ACQUIRE)) == seen) {
            qurt_futex_wait((void*)&g_wpool_gen, seen);
        }
        seen = cur;
        unsigned n = __atomic_load_n(&g_wpool_n, __ATOMIC_RELAXED);
        if (id < n) g_wpool_fn(g_wpool_arg, id, n);
        __atomic_fetch_sub(&g_wpool_done, 1, __ATOMIC_RELEASE);
    }
}

static void hex_pool_init(void) {
    if (g_wpool_ready) return;
    g_wpool_ready = 1;
    g_wpool_total = 1;
    int nw = 3;
    for (int i = 0; i < nw; ++i) {
        g_wpool_stack[i] = malloc(48 * 1024);
        if (!g_wpool_stack[i]) break;
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, g_wpool_stack[i]);
        qurt_thread_attr_set_stack_size(&attr, 48 * 1024);
        qurt_thread_attr_set_name(&attr, "hexora-hvx");
        int prio = qurt_thread_get_priority(qurt_thread_get_id());
        if (prio < 1) prio = 1;
        if (prio > 200) prio = 200;
        qurt_thread_attr_set_priority(&attr, prio);
        int err = qurt_thread_create(&g_wpool_tid[i], &attr, hex_worker_main, (void*)(uintptr_t)(i + 1));
        if (err != 0) { free(g_wpool_stack[i]); g_wpool_stack[i] = 0; break; }
        g_wpool_total++;
    }
}

static void hex_pool_run(void (*fn)(void*, unsigned, unsigned), void* arg, unsigned want) {
    hex_pool_init();
    unsigned n = (unsigned)g_wpool_total;
    if (want < n) n = want;
    if (n <= 1) { fn(arg, 0, 1); return; }
    g_wpool_fn = fn; g_wpool_arg = arg;
    __atomic_store_n(&g_wpool_n, n, __ATOMIC_RELAXED);
    /* Every awakened worker, including inactive workers, acknowledges this generation. */
    __atomic_store_n(&g_wpool_done, g_wpool_total, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_wpool_gen, 1, __ATOMIC_RELEASE);
    qurt_futex_wake((void*)&g_wpool_gen, (int)(g_wpool_total - 1));
    fn(arg, 0, n);
    __atomic_fetch_sub(&g_wpool_done, 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&g_wpool_done, __ATOMIC_ACQUIRE) > 0) {
        __asm__ volatile("nop");
    }
}

typedef struct {
    const uint8_t* W; const Q8XBlock* qb; float* y;
    const uint8_t* W2; float* y2;
    uint32_t rows, cols, nk, nct;
    int offset, has_bias;
    int failed;
} HexPar;

static void q4_job(void* a, unsigned tid, unsigned n) {
    HexPar* p = (HexPar*)a;
    uint32_t c0 = (uint32_t)((uint64_t)p->nct * tid / n);
    uint32_t c1 = (uint32_t)((uint64_t)p->nct * (tid + 1) / n);
    if (c0 >= c1) return;
    uint32_t row0 = c0 * 32u;
    uint32_t rem = p->rows - row0;
    uint32_t cap = (c1 - c0) * 32u;
    if (rem > cap) rem = cap;
    if (!dense_matvec_q4_seq(p->W + (size_t)c0 * p->nk * 640u, p->qb, p->y + row0, rem, p->cols, p->offset, p->has_bias)) __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
    if (p->W2 && !dense_matvec_q4_seq(p->W2 + (size_t)c0 * p->nk * 640u, p->qb, p->y2 + row0, rem, p->cols, p->offset, p->has_bias)) __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
}

static void q6_job(void* a, unsigned tid, unsigned n) {
    HexPar* p = (HexPar*)a;
    uint32_t c0 = (uint32_t)((uint64_t)p->nct * tid / n);
    uint32_t c1 = (uint32_t)((uint64_t)p->nct * (tid + 1) / n);
    if (c0 >= c1) return;
    uint32_t row0 = c0 * 32u;
    uint32_t rem = p->rows - row0;
    uint32_t cap = (c1 - c0) * 32u;
    if (rem > cap) rem = cap;
    if (!dense_matvec_q6k_seq(p->W + (size_t)c0 * p->nk * 1152u, p->qb, p->y + row0, rem, p->cols)) __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
}

static void e576_job(void* a, unsigned tid, unsigned n) {
    HexPar* p = (HexPar*)a;
    uint32_t c0 = (uint32_t)((uint64_t)p->nct * tid / n);
    uint32_t c1 = (uint32_t)((uint64_t)p->nct * (tid + 1) / n);
    if (c0 >= c1) return;
    uint32_t row0 = c0 * 32u;
    uint32_t rem = p->rows - row0;
    uint32_t cap = (c1 - c0) * 32u;
    if (rem > cap) rem = cap;
    if (!dense_matvec_expert576_seq(p->W + (size_t)c0 * p->nk * 576u, p->qb, p->y + row0, rem, p->cols)) __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
    if (p->W2 && !dense_matvec_expert576_seq(p->W2 + (size_t)c0 * p->nk * 576u, p->qb, p->y2 + row0, rem, p->cols)) __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
}

// One immutable Q8 activation buffer per dispatch, shared by every row worker.
static int run_prepared(const uint8_t* W, const uint8_t* W2, const Q8XBlock* qb,
                        float* y, float* y2, uint32 rows, uint32 cols, int kind,
                        int offset, int has_bias) {
    if (!qb || !rows || !cols || (cols & 31u)) return 0;
    uint32 nct = (rows + 31u) >> 5;
    HexPar p = {0};
    p.W = W; p.W2 = W2; p.qb = qb; p.y = y; p.y2 = y2;
    p.rows = rows; p.cols = cols; p.nk = cols >> 5; p.nct = nct;
    p.offset = offset; p.has_bias = has_bias;
    void (*job)(void*, unsigned, unsigned) = kind == 0 ? q4_job : kind == 1 ? q6_job : e576_job;
    if (nct >= 2 && (uint64_t)rows * cols >= 262144u) hex_pool_run(job, &p, 4u);
    else job(&p, 0, 1);
    return !__atomic_load_n(&p.failed, __ATOMIC_RELAXED);
}

static int run_quantized(const uint8_t* W, const uint8_t* W2, const float* x,
                        float* y, float* y2, uint32 rows, uint32 cols, int kind,
                        int offset, int has_bias) {
    Q8XBlock* qb = prepare_x(x, cols);
    int ok = run_prepared(W, W2, qb, y, y2, rows, cols, kind, offset, has_bias);
    free(qb);
    return ok;
}

static int dense_matvec_q4_hvx(const uint8_t* W, const float* x, float* y, uint32 rows, uint32 cols, int offset, int has_bias) {
    return run_quantized(W, NULL, x, y, NULL, rows, cols, 0, offset, has_bias);
}
static int dense_matvec_q6k_hvx(const uint8_t* W, const float* x, float* y, uint32 rows, uint32 cols) {
    return run_quantized(W, NULL, x, y, NULL, rows, cols, 1, 0, 0);
}
static int dense_matvec_expert576_hvx(const uint8_t* W, const float* x, float* y, uint32 rows, uint32 cols) {
    return run_quantized(W, NULL, x, y, NULL, rows, cols, 2, 8, 0);
}

#pragma clang fp contract(off)
static void dense_matvec_f32_seq(const float* __restrict W, const float* __restrict x,
                                 float* __restrict y, uint32 rows, uint32 cols) {
    for (uint32 r = 0; r < rows; ++r) {
        const float* row = W + (size_t)r * cols;
        float sum = 0.0f;
        for (uint32 c = 0; c < cols; ++c) {
            float prod = row[c] * x[c];
            sum = sum + prod;
        }
        y[r] = sum;
    }
}
static void dense_matvec_f32_range(const float* __restrict Wt, const float* __restrict x,
                                   float* __restrict y, uint32 rows, uint32 cols,
                                   uint32 b0, uint32 b1) {
    for (uint32 rb = b0; rb < b1; rb += 32u) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32 c = 0; c < cols; ++c) {
            HVX_Vector wv = *(const HVX_Vector*)(Wt + (size_t)c * rows + rb);
            uint32_t bits;
            __builtin_memcpy(&bits, &x[c], 4);
            HVX_Vector xv = Q6_V_vsplat_R((int32_t)bits);
            HVX_Vector prod = Q6_Vsf_vmpy_VsfVsf(wv, xv);
            acc = Q6_Vsf_vadd_VsfVsf(acc, prod);
        }
        *(HVX_Vector*)(y + rb) = acc;
    }
}
static void dense_matvec_f32_hvx(const float* __restrict Wt, const float* __restrict x,
                                 float* __restrict y, uint32 rows, uint32 cols) {
    dense_matvec_f32_range(Wt, x, y, rows, cols, 0u, rows & ~31u);
    if (rows & 31u) {
        for (uint32 r = rows & ~31u; r < rows; ++r) {
            const float* row = Wt + (size_t)r * cols;
            float sum = 0.0f;
            for (uint32 c = 0; c < cols; ++c) sum = sum + row[c] * x[c];
            y[r] = sum;
        }
    }
}
typedef struct { const float* Wt; const float* x; float* y; uint32 rows, cols; } F32Par;
static void f32_job(void* a, unsigned tid, unsigned n) {
    F32Par* p = (F32Par*)a;
    uint32 blocks = p->rows >> 5;
    uint32 b0 = (uint32)((uint64_t)blocks * tid / n) << 5;
    uint32 b1 = (uint32)((uint64_t)blocks * (tid + 1) / n) << 5;
    if (b0 < b1) dense_matvec_f32_range(p->Wt, p->x, p->y, p->rows, p->cols, b0, b1);
}
static int dense_matvec_f32_any(const float* W, const float* x, float* y, uint32 rows, uint32 cols) {
    if (!rows || !cols) return 0;
    if ((rows & 31u) == 0u) {
        if ((uint64_t)rows * cols >= 262144u) {
            F32Par p = {W, x, y, rows, cols};
            hex_pool_run(f32_job, &p, 4u);
        } else {
            dense_matvec_f32_range(W, x, y, rows, cols, 0u, rows);
        }
    } else {
        dense_matvec_f32_seq(W, x, y, rows, cols);
    }
    return 1;
}
// Exact f32 dot for the small row-count Q4_K tensors (HC inject vectors):
// row-major GGUF blocks, f32 accumulation order identical to the host
// reference (row_dot in src/quant.rs), so batching it with the HC down
// matvec keeps bit-identical outputs.
#pragma clang fp contract(off)
static float hx_f16_to_f32_bits(uint16_t h) {
    uint32_t sign = (uint32_t)((h >> 15) & 1u);
    uint32_t exp = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t frac = (uint32_t)(h & 0x3ffu);
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) bits = sign << 31;
        else {
            uint32_t e = 127u - 15u + 1u;
            uint32_t f = frac;
            while ((f & 0x400u) == 0u) { f <<= 1; e -= 1u; }
            f &= 0x3ffu;
            bits = (sign << 31) | (e << 23) | (f << 13);
        }
    } else if (exp == 0x1fu) {
        bits = (sign << 31) | (0xffu << 23) | (frac << 13);
    } else {
        bits = (sign << 31) | ((exp + 127u - 15u) << 23) | (frac << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}
static int dense_matvec_q4k_exact_f32(const uint8_t* __restrict W, const float* __restrict x,
                                      float* __restrict y, uint32 rows, uint32 cols) {
    if (!rows || !cols || (cols & 255u)) return 0;
    uint32 blocks = cols >> 8;
    size_t row_bytes = (size_t)blocks * 144u;
    for (uint32 r = 0; r < rows; ++r) {
        const uint8_t* row = W + (size_t)r * row_bytes;
        float acc = 0.0f;
        for (uint32 b = 0; b < blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 144u;
            float d = hx_f16_to_f32_bits((uint16_t)(blk[0] | (blk[1] << 8)));
            float dmin = hx_f16_to_f32_bits((uint16_t)(blk[2] | (blk[3] << 8)));
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            float sc[8], mn[8];
            for (int j = 0; j < 8; ++j) {
                uint32_t s, m;
                if (j < 4) { s = scales[j] & 63u; m = scales[j + 4] & 63u; }
                else {
                    s = (uint32_t)(scales[j + 4] & 0x0fu) | ((uint32_t)(scales[j - 4] >> 6) << 4);
                    m = ((uint32_t)(scales[j + 4] >> 4)) | ((uint32_t)(scales[j] >> 6) << 4);
                }
                sc[j] = d * (float)s;
                mn[j] = dmin * (float)m;
            }
            const float* xb = x + (size_t)b * 256u;
            for (int j = 0; j < 4; ++j) {
                const uint8_t* q = qs + j * 32;
                const float* xlo = xb + j * 64;
                const float* xhi = xlo + 32;
                float s_lo = 0.0f, s_hi = 0.0f, sx_lo = 0.0f, sx_hi = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    uint8_t qv = q[l];
                    float a = xlo[l];
                    float c = xhi[l];
                    s_lo += (float)(qv & 0x0fu) * a;
                    s_hi += (float)(qv >> 4) * c;
                    sx_lo += a;
                    sx_hi += c;
                }
                float s1 = sc[2 * j], s2 = sc[2 * j + 1];
                float m1 = mn[2 * j], m2 = mn[2 * j + 1];
                acc += s1 * s_lo - m1 * sx_lo + s2 * s_hi - m2 * sx_hi;
            }
        }
        y[r] = acc;
    }
    return 1;
}
#pragma clang fp contract(on)
#include "hexora_dense_batch.h"

AEEResult __QAIC_IMPL(hexora_npu_dense_matvec)(remote_handle64 h, uint32 slot, const float* x, int xLen,
                                               float* y, int yLen, uint32 rows, uint32 cols, uint32 kind) {
    (void)h;
    if (slot >= HEXORA_NDENSE_MAP || !g_dense_va[slot] || !x || !y) return AEE_EBADPARM;
    uint64_t required;
    if (kind > 4 || xLen < 0 || yLen < 0 || (uint32_t)xLen < cols || (uint32_t)yLen < rows)
        return AEE_EBADPARM;
    if (kind == 4) {
        required = (uint64_t)rows * (uint64_t)(cols / 256u) * 144u;
        if (required > g_dense_sz[slot]) return AEE_EBADPARM;
        return dense_matvec_q4k_exact_f32(g_dense_va[slot], x, y, rows, cols)
            ? AEE_SUCCESS : AEE_EFAILED;
    }
    if (kind == 3) {
        required = (uint64_t)rows * (uint64_t)cols * 4u;
        if (required > g_dense_sz[slot]) return AEE_EBADPARM;
        return dense_matvec_f32_any((const float*)g_dense_va[slot], x, y, rows, cols)
            ? AEE_SUCCESS : AEE_EFAILED;
    }
    if (!hx_tile_bytes(rows, cols, kind == 2 ? 1152u : 640u, 1, &required) ||
        required > g_dense_sz[slot]) return AEE_EBADPARM;
    const uint8_t* W = g_dense_va[slot];
    if (kind > 2) return AEE_EBADPARM;
    Q8XBlock* q = prepare_x(x, cols);
    if (!q) return AEE_EFAILED;
    int ok = 0;
    if ((uint64_t)rows * cols >= 262144u) {
        // Large matvecs stream weight tiles into VTCM with a DMA double
        // buffer (same path as dense_batch), which avoids DDR latency on
        // every HVX load. Small products use the direct path.
        if (hx_vt_init() >= 1) {
            ok = hx_stream(&g_hx_vt[0], W, q, y, rows, cols, kind);
        }
    }
    if (!ok) {
        ok = run_prepared(W, NULL, q, y, NULL, rows, cols, kind == 2, kind == 1 ? 8 : 0, kind == 0);
    }
    free(q);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

AEEResult __QAIC_IMPL(hexora_npu_dense_ffn)(remote_handle64 h, uint32 slot, const float* x, int xLen,
                                            float* y, int yLen, uint32 embd, uint32 ff) {
    (void)h;
    if (slot >= HEXORA_NDENSE_MAP || !g_dense_va[slot] || !x || !y) return AEE_EBADPARM;
    if (!embd || !ff || (embd & 31u) || (ff & 31u)) return AEE_EBADPARM;
    if (xLen < 0 || yLen < 0 || (uint32_t)xLen < embd || (uint32_t)yLen < embd) return AEE_EBADPARM;
    const uint8_t* W = g_dense_va[slot];
    uint64_t required;
    if (!hx_tile_bytes(ff, embd, 640, 3, &required) || required > g_dense_sz[slot]) return AEE_EBADPARM;
    uint64_t bpt = required / 3u;
    float* gate = (float*)malloc((size_t)ff * sizeof(float));
    float* up = (float*)malloc((size_t)ff * sizeof(float));
    float* act = (float*)malloc((size_t)ff * sizeof(float));
    if (!gate || !up || !act) { free(gate); free(up); free(act); return AEE_ENOMEMORY; }
    int ok = run_quantized(W, W + bpt, x, gate, up, ff, embd, 0, 8, 0);
    if (ok) {
        for (uint32 i = 0; i < ff; ++i) act[i] = silu_f32(gate[i]) * up[i];
        ok = dense_matvec_q4_hvx(W + 2u * bpt, act, y, embd, ff, 8, 0);
    }
    free(gate); free(up); free(act);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}
// Expert 576-byte tile matvec (hexagon-tiled-v1 on disk): unaligned HVX
// loads, no padding copy, Q4_0 (offset 8, no bias).
#define DENSE_Q4U_STEP(TILE, ACC) do { \
    const uint8_t* _t = (TILE); \
    HVX_VectorPair _w0 = hx_unpack_row_words(HVX_VMEMU(_t + 0u)); \
    HVX_VectorPair _w1 = hx_unpack_row_words(HVX_VMEMU(_t + 128u)); \
    HVX_VectorPair _w2 = hx_unpack_row_words(HVX_VMEMU(_t + 256u)); \
    HVX_VectorPair _w3 = hx_unpack_row_words(HVX_VMEMU(_t + 384u)); \
    HVX_Vector _sa = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(_w0), a0); \
    _sa = Q6_Vw_vrmpyacc_VwVubRb(_sa, Q6_V_hi_W(_w0), b0); \
    _sa = Q6_Vw_vrmpyacc_VwVubRb(_sa, Q6_V_lo_W(_w1), a1); \
    _sa = Q6_Vw_vrmpyacc_VwVubRb(_sa, Q6_V_hi_W(_w1), b1); \
    HVX_Vector _sb = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(_w2), a2); \
    _sb = Q6_Vw_vrmpyacc_VwVubRb(_sb, Q6_V_hi_W(_w2), b2); \
    _sb = Q6_Vw_vrmpyacc_VwVubRb(_sb, Q6_V_lo_W(_w3), a3); \
    _sb = Q6_Vw_vrmpyacc_VwVubRb(_sb, Q6_V_hi_W(_w3), b3); \
    HVX_Vector _vs = Q6_Vw_vadd_VwVw(_sa, _sb); \
    _vs = Q6_Vw_vsub_VwVw(_vs, off8); \
    HVX_Vector _vf = Q6_Vsf_equals_Vw(_vs); \
    HVX_Vector _scm = Q6_V_vand_VV(hx_load_scale64(_t + 512u), mask_lo64); \
    HVX_Vector _scale = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(_scm), dsc)); \
    (ACC) = Q6_Vsf_vadd_VsfVsf((ACC), Q6_Vsf_vmpy_VsfVsf(_vf, _scale)); \
} while (0)

__attribute__((noinline))
static int dense_matvec_expert576_seq(const uint8_t* __restrict W, const Q8XBlock* __restrict qb,
                                      float* __restrict y, uint32 rows, uint32 cols) {
    if ((cols & 31u) || cols == 0 || rows == 0) return 0;
    uint32 nk = cols >> 5;
    uint32 nct = (rows + 31u) >> 5;
    uint8_t __attribute__((aligned(128))) lo_tab[128];
    for (int i = 0; i < 64; ++i) lo_tab[i] = 0xFF;
    for (int i = 64; i < 128; ++i) lo_tab[i] = 0;
    HVX_Vector mask_lo64 = *(const HVX_Vector*)lo_tab;
    uint32 ct = 0;
    for (; hx_full_four_tiles(ct, rows); ct += 4u) {
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const int8_t* q = qb[kt].q;
            int32_t a0, b0, a1, b1, a2, b2, a3, b3;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&b0, q + 4, 4);
            __builtin_memcpy(&a1, q + 8, 4);  __builtin_memcpy(&b1, q + 12, 4);
            __builtin_memcpy(&a2, q + 16, 4); __builtin_memcpy(&b2, q + 20, 4);
            __builtin_memcpy(&a3, q + 24, 4); __builtin_memcpy(&b3, q + 28, 4);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            HVX_Vector off8 = Q6_V_vsplat_R(qb[kt].sum_q * 8);
            const uint8_t* base_ct = W + ((size_t)ct * nk + kt) * 576u;
            DENSE_Q4U_STEP(base_ct, acc0);
            DENSE_Q4U_STEP(base_ct + (size_t)nk * 576u, acc1);
            DENSE_Q4U_STEP(base_ct + (size_t)nk * 1152u, acc2);
            DENSE_Q4U_STEP(base_ct + (size_t)nk * 1728u, acc3);
        }
        float __attribute__((aligned(128))) o0[32], o1[32], o2[32], o3[32];
        *(HVX_Vector*)o0 = acc0; *(HVX_Vector*)o1 = acc1;
        *(HVX_Vector*)o2 = acc2; *(HVX_Vector*)o3 = acc3;
        __builtin_memcpy(y + (size_t)(ct + 0u) * 32u, o0, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 1u) * 32u, o1, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 2u) * 32u, o2, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 3u) * 32u, o3, 32 * sizeof(float));
    }
    for (; ct < nct; ++ct) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const int8_t* q = qb[kt].q;
            int32_t a0, b0, a1, b1, a2, b2, a3, b3;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&b0, q + 4, 4);
            __builtin_memcpy(&a1, q + 8, 4);  __builtin_memcpy(&b1, q + 12, 4);
            __builtin_memcpy(&a2, q + 16, 4); __builtin_memcpy(&b2, q + 20, 4);
            __builtin_memcpy(&a3, q + 24, 4); __builtin_memcpy(&b3, q + 28, 4);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            HVX_Vector off8 = Q6_V_vsplat_R(qb[kt].sum_q * 8);
            const uint8_t* tile = W + ((size_t)ct * nk + kt) * 576u;
            DENSE_Q4U_STEP(tile, acc);
        }
        float __attribute__((aligned(128))) out[32];
        *(HVX_Vector*)out = acc;
        uint32 left = rows - ct * 32u;
        if (left > 32u) left = 32u;
        __builtin_memcpy(y + (size_t)ct * 32u, out, (size_t)left * sizeof(float));
    }
    return 1;
}

AEEResult __QAIC_IMPL(hexora_npu_dense_ffn576)(remote_handle64 h, uint32 slot, const float* x, int xLen,
                                               float* y, int yLen, uint32 embd, uint32 ff) {
    (void)h;
    if (slot >= HEXORA_NDENSE_MAP || !g_dense_va[slot] || !x || !y) return AEE_EBADPARM;
    if (!embd || !ff || (embd & 31u) || (ff & 31u)) return AEE_EBADPARM;
    if (xLen < 0 || yLen < 0 || (uint32_t)xLen < embd || (uint32_t)yLen < embd) return AEE_EBADPARM;
    const uint8_t* W = g_dense_va[slot];
    uint64_t required;
    if (!hx_tile_bytes(ff, embd, 576, 3, &required) || required > g_dense_sz[slot]) return AEE_EBADPARM;
    uint64_t bpt = required / 3u;
    qurt_mem_cache_clean((qurt_addr_t)0, (qurt_size_t)0,
                         QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    {
        uintptr_t a = ((uintptr_t)W) & ~(uintptr_t)63u;
        uintptr_t e = (uintptr_t)W + (uintptr_t)(3u * bpt);
        for (; a < e; a += 64u) Q6_dccleaninva_A((void*)a);
        __asm__ volatile("syncht" ::: "memory");
    }
    float* gate = (float*)malloc((size_t)ff * sizeof(float));
    float* up = (float*)malloc((size_t)ff * sizeof(float));
    float* act = (float*)malloc((size_t)ff * sizeof(float));
    if (!gate || !up || !act) { free(gate); free(up); free(act); return AEE_ENOMEMORY; }
    int ok = run_quantized(W, W + bpt, x, gate, up, ff, embd, 2, 8, 0);
    if (ok) {
        for (uint32 i = 0; i < ff; ++i) act[i] = silu_f32(gate[i]) * up[i];
        ok = dense_matvec_expert576_hvx(W + 2u * bpt, act, y, embd, ff);
    }
    free(gate); free(up); free(act);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

#ifdef HX_GROUP_RPC
#define HX_GROUP_SYNC() __asm__ volatile("syncht" ::: "memory")
#include "hexora_group_dsp.h"
#endif

#ifdef HX_DENSE_BATCH
// hexora_dense_batch.h is included above, before hexora_npu_dense_matvec.
#endif

// ---- DSP dspqueue worker (opbatch transport; original Hexora design) ----
#include <dspqueue.h>
static dspqueue_t g_hxq = NULL;
static volatile int g_hxq_run = 0;
static volatile int g_hxq_stop = 0;
static volatile uint64_t g_hxq_id = 0;
static qurt_thread_t g_hxq_tid;
static void* g_hxq_stack = NULL;
static volatile uint32_t g_hxq_msgs = 0;
static volatile int g_hxq_rc = 0;

static void hex_queue_worker(void* arg) {
    (void)arg;
    dspqueue_t q = NULL;
    int rc = dspqueue_import(g_hxq_id, NULL, NULL, NULL, &q);
    g_hxq_rc = rc;
    if (rc != 0 || !q) { g_hxq_run = 0; return; }
    g_hxq = q;
    while (!g_hxq_stop) {
        uint32_t flags = 0, nbufs = 0, mlen = 0;
        struct dspqueue_buffer buf;
        __builtin_memset(&buf, 0, sizeof(buf));
        uint8_t msg[32];
        __builtin_memset(msg, 0, sizeof(msg));
        rc = dspqueue_read_noblock(q, &flags, 1, &nbufs, &buf, sizeof(msg), &mlen, msg);
        if (rc == 0) {
            ++g_hxq_msgs;
            uint8_t rsp[192];
            __builtin_memset(rsp, 0, sizeof(rsp));
            uint64_t seq = 0;
            uint32_t op = 0, a = 0, b = 0, c = 0, d = 0;
            __builtin_memcpy(&seq, msg, 8);
            if (mlen >= 28) {
                __builtin_memcpy(&op, msg + 8, 4);
                __builtin_memcpy(&a, msg + 12, 4);
                __builtin_memcpy(&b, msg + 16, 4);
                __builtin_memcpy(&c, msg + 20, 4);
                __builtin_memcpy(&d, msg + 24, 4);
            }
            uint32_t status = 0;
            uint8_t* bp = (nbufs >= 1 && buf.ptr) ? (uint8_t*)buf.ptr : NULL;
            if (bp && buf.size >= 32u && op == 0u) { // probe echo/marker path
                __builtin_memcpy(rsp + 96, bp, 16);
                uint32_t mark = 0x4845584fu;
                __builtin_memcpy(bp + 16, &mark, 4);
                status = 1u;
            } else if (bp && buf.size >= 128u) {
                if (op == 1u) { // dense_batch: plan@0, x@128, y@16512
                    const uint32_t xoff = 128u, yoff = 65664u;
                    if (a >= 6u && a <= 24u && (a % 3u) == 0u && b <= 16384u &&
                        yoff + (uint64_t)c * 4u <= buf.size) {
                        AEEResult r = hexora_npu_dense_batch(0, (const uint32*)bp, (int)a,
                            (const float*)(bp + xoff), (int)b, (float*)(bp + yoff), (int)c, d);
                        status = (r == AEE_SUCCESS) ? 1u : 0u;
                    }
                } else if (op == 2u) { // routed_group: slots@0, versions@64, x@128, y@16512
                    const uint32_t xoff = 128u, yoff = 65664u;
                    if (a >= 1u && a <= 8u && b <= 16384u &&
                        yoff + (uint64_t)a * (uint64_t)b * 4u <= buf.size) {
                        AEEResult r = hexora_npu_routed_group(0, (const uint32*)bp, (int)a,
                            (const uint64*)(bp + 64), (int)a, (const float*)(bp + xoff),
                            (int)b, (float*)(bp + yoff), (int)(a * b), b, c);
                        status = (r == AEE_SUCCESS) ? 1u : 0u;
                    }
                } else if (op == 3u) { // dense_matvec: slot=a, cols=b, rows=c, kind=d
                    const uint32_t xoff = 128u, yoff = 65664u;
                    if (a < HEXORA_NDENSE_MAP && b >= 32u && b <= 16384u && (b & 31u) == 0u &&
                        c >= 1u && yoff + (uint64_t)c * 4u <= buf.size) {
                        AEEResult r = hexora_npu_dense_matvec(0, a, (const float*)(bp + xoff),
                            (int)b, (float*)(bp + yoff), (int)c, c, b, d);
                        status = (r == AEE_SUCCESS) ? 1u : 0u;
                    }
                } else if (op == 4u) { // fused HC mix: xn@128 -> mix@65664
                    const uint32_t xoff = 128u, yoff = 65664u;
                    uint32_t dm = 0, hc = 0, dslot = 0, uslot = 0, low = 0, dk = 0, uk = 0;
                    __builtin_memcpy(&dm, bp + 0, 4); __builtin_memcpy(&hc, bp + 4, 4);
                    __builtin_memcpy(&dslot, bp + 8, 4); __builtin_memcpy(&uslot, bp + 12, 4);
                    __builtin_memcpy(&low, bp + 16, 4); __builtin_memcpy(&dk, bp + 20, 4);
                    __builtin_memcpy(&uk, bp + 24, 4);
                    uint64_t d = (uint64_t)dm * hc;
                    if (dm >= 1u && dm <= 2048u && hc >= 1u && hc <= 4u && low >= 1u && low <= 512u &&
                        dslot < HEXORA_NDENSE_MAP && uslot < HEXORA_NDENSE_MAP &&
                        g_dense_va[dslot] && g_dense_va[uslot] &&
                        yoff + (uint64_t)dm * 4u <= buf.size && (uint64_t)xoff + d * 4u <= yoff) {
                        static float* hx_xn = NULL;
                        static float* hx_lo = NULL;
                        static float* hx_g = NULL;
                        if (!hx_xn) {
                            hx_xn = (float*)malloc(8192u * 4u);
                            hx_lo = (float*)malloc(512u * 4u);
                            hx_g = (float*)malloc(8192u * 4u);
                        }
                        if (hx_xn && hx_lo && hx_g) {
                            const float* xn = (const float*)(bp + xoff);
                            float* mix = (float*)(bp + yoff);
                            AEEResult r = hexora_npu_dense_matvec(0, dslot, xn, (int)d, hx_lo,
                                (int)low, low, (uint32_t)d, dk);
                            if (r == AEE_SUCCESS) {
                                float inv = 1.0f / (float)hc;
                                for (uint32_t j = 0; j < low; ++j) {
                                    float v = hx_lo[j] * inv;
                                    hx_lo[j] = v / (1.0f + expf(-v));
                                }
                                r = hexora_npu_dense_matvec(0, uslot, hx_lo, (int)low, hx_g,
                                    (int)d, (uint32_t)d, low, uk);
                            }
                            if (r == AEE_SUCCESS) {
                                float inv = 1.0f / (float)hc;
                                for (uint32_t c = 0; c < dm; ++c) {
                                    float acc = 0.0f;
                                    for (uint32_t s = 0; s < hc; ++s) {
                                        float gv = hx_g[s * dm + c];
                                        float sig = 1.0f / (1.0f + expf(-gv));
                                        acc += xn[s * dm + c] * sig;
                                    }
                                    mix[c] = acc * inv;
                                }
                                status = 1u;
                            }
                        }
                    }
                } else if (op == 5u) { // multi-op batch (opbatch): descriptor table
                    // header @0 nops; descriptors @32 each 64 bytes:
                    // kind,a,b,c,d,xoff,yoff,aux0,aux1,pad[6]
                    // kind 2: routed_group(a=count,b=embd,c=ff,aux0=slots,aux1=vers)
                    // kind 3: dense_matvec(a=slot,b=cols,c=rows,d=kind)
                    uint32_t nops = 0;
                    __builtin_memcpy(&nops, bp + 0, 4);
                    if (a >= 1u && a <= 6u && b == nops && buf.size >= 32u + (uint64_t)nops * 64u) {
                        int allok = 1;
                        for (uint32_t k = 0; k < nops && allok; ++k) {
                            const uint8_t* d = bp + 32u + (size_t)k * 64u;
                            uint32_t w[10];
                            __builtin_memcpy(w, d, 40);
                            uint32_t kind = w[0], wa = w[1], wb = w[2], wc = w[3], wd = w[4];
                            uint32_t xoff = w[5], yoff = w[6], aux0 = w[7], aux1 = w[8];
                            if (kind == 2u) {
                                if (wa < 1u || wa > 8u || wb > 16384u || (wb & 31u) ||
                                    (uint64_t)xoff + (uint64_t)wb * 4u > buf.size ||
                                    (uint64_t)yoff + (uint64_t)wa * (uint64_t)wb * 4u > buf.size ||
                                    (uint64_t)aux0 + (uint64_t)wa * 4u > buf.size ||
                                    (uint64_t)aux1 + (uint64_t)wa * 8u > buf.size) { allok = 0; break; }
                                AEEResult r = hexora_npu_routed_group(0, (const uint32*)(bp + aux0), (int)wa,
                                    (const uint64*)(bp + aux1), (int)wa, (const float*)(bp + xoff),
                                    (int)wb, (float*)(bp + yoff), (int)(wa * wb), wb, wc);
                                if (r != AEE_SUCCESS) allok = 0;
                            } else if (kind == 3u) {
                                if (wa >= HEXORA_NDENSE_MAP || !g_dense_va[wa] || wb < 32u || wb > 16384u ||
                                    (wb & 31u) || wc < 1u || wd > 4u ||
                                    (uint64_t)xoff + (uint64_t)wb * 4u > buf.size ||
                                    (uint64_t)yoff + (uint64_t)wc * 4u > buf.size) { allok = 0; break; }
                                AEEResult r = hexora_npu_dense_matvec(0, wa, (const float*)(bp + xoff),
                                    (int)wb, (float*)(bp + yoff), (int)wc, wc, wb, wd);
                                if (r != AEE_SUCCESS) allok = 0;
                            } else { allok = 0; }
                        }
                        status = allok ? 1u : 0u;
                    }
                } else if (op == 9u) { // math probe: n floats -> 4 outputs each
                    const uint32_t xoff = 128u, yoff = 65664u;
                    if (a >= 1u && a <= 4096u &&
                        (uint64_t)yoff + (uint64_t)a * 16u <= buf.size &&
                        (uint64_t)xoff + (uint64_t)a * 4u <= yoff) {
                        const float* in = (const float*)(bp + xoff);
                        float* out = (float*)(bp + yoff);
                        for (uint32_t i = 0; i < a; ++i) {
                            float x = in[i];
                            out[4u * i + 0u] = expf(x);
                            out[4u * i + 1u] = (x > 0.0f) ? logf(x) : 0.0f;
                            out[4u * i + 2u] = 1.0f / (1.0f + expf(-x));
                            out[4u * i + 3u] = x / (1.0f + expf(-x));
                        }
                        status = 1u;
                    }
                }
            }
            uint64_t usecs = 0;
            uint32_t magic = 0x4f505333u;
            uint32_t nb = nbufs, nt = 0, no = 0;
            __builtin_memcpy(rsp + 0, &seq, 8);
            __builtin_memcpy(rsp + 24, &status, 4);
            __builtin_memcpy(rsp + 28, &nb, 4);
            __builtin_memcpy(rsp + 32, &nt, 4);
            __builtin_memcpy(rsp + 36, &no, 4);
            __builtin_memcpy(rsp + 40, &usecs, 8);
            __builtin_memcpy(rsp + 88, &magic, 4);
            if (nbufs >= 1 && buf.ptr && buf.size >= 32) {
                buf.flags = 0x90u; // flush sender + invalidate recipient
                rc = dspqueue_write(q, 0, 1, &buf, sizeof(rsp), rsp, 1000);
            } else {
                rc = dspqueue_write(q, 0, 0, NULL, sizeof(rsp), rsp, 1000);
            }
            if (rc != 0) g_hxq_rc = rc;
        } else if (rc != 0x204 && rc != 0x8000040c) {
            g_hxq_rc = rc;
        }
    }
    dspqueue_close(q);
    g_hxq = NULL;
    g_hxq_run = 0;
}

AEEResult __QAIC_IMPL(hexora_npu_queue_start)(remote_handle64 h, uint64 queue_id) {
    (void)h;
    if (g_hxq_run) return AEE_EBADSTATE;
    if (!g_hxq_stack) g_hxq_stack = malloc(48 * 1024);
    if (!g_hxq_stack) return AEE_ENOMEMORY;
    g_hxq_id = queue_id;
    g_hxq_stop = 0;
    g_hxq_rc = 0;
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, g_hxq_stack);
    qurt_thread_attr_set_stack_size(&attr, 48 * 1024);
    qurt_thread_attr_set_name(&attr, "hexora-queue");
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > 200) prio = 200;
    qurt_thread_attr_set_priority(&attr, prio);
    g_hxq_run = 1;
    int err = qurt_thread_create(&g_hxq_tid, &attr, hex_queue_worker, NULL);
    if (err != 0) { g_hxq_run = 0; return AEE_EFAILED; }
    return AEE_SUCCESS;
}

AEEResult __QAIC_IMPL(hexora_npu_queue_stop)(remote_handle64 h) {
    (void)h;
    g_hxq_stop = 1;
    return AEE_SUCCESS;
}

AEEResult __QAIC_IMPL(hexora_npu_queue_status)(remote_handle64 h, uint32* msgs, int32* rc_out, uint32* run) {
    (void)h;
    if (!msgs || !rc_out || !run) return AEE_EBADPARM;
    *msgs = g_hxq_msgs;
    *rc_out = g_hxq_rc;
    *run = (uint32)g_hxq_run;
    return AEE_SUCCESS;
}






