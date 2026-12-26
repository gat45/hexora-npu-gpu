// Hexora dense HTP kernels (provenance and compatibility: docs/provenance-runtime.md).
// Design inspired by the public MobiInfer HTP architecture (int8 block
// activation quantization + vrmpy byte dot products, tiled 32x32 weights,
// f16 per-row scales), reimplemented for Hexora's own tiled formats:
//   kind 0: Q4_K dense tile 640 B = 512 nibbles + 32 f16 scale + 32 f16 bias
//   kind 1: Q4_0 dense tile 640 B (same layout, bias=0, offset 8 at runtime)
//   kind 2: Q6_K dense tile 1152 B = 1024 unsigned bytes + 2*32 f16 scales
// Dense buffers are host rpcmem mapped zero-copy into DSP VA (dense_map).

#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_farf.h>
#include <qurt_memory.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_hmx.h>
#include <math.h>

#define HEXORA_NDENSE_MAP 4096
// Unified budget: 512 dense-tensor slots [0,512), 511 expert slots and
// 1 compact staging slot [512,1024). Host client mirrors these limits.
#define HEXORA_DENSE_SLOTS 768
static uint8_t* g_dense_va[HEXORA_NDENSE_MAP];
static uint64_t g_dense_sz[HEXORA_NDENSE_MAP];

// ---- HTP power vote (own design, same profile shape as MobiInfer) ----
// Grants the compute client the maximum HTP clocks (burst) so the DSP does
// not downscale around our short dspqueue bursts.  The table is our own; the
// default is profile 7 (DCVS off, core/bus corners MAX, sleep disabled while
// active, HMX clock vote MAX).  Set at most once per client.
static const uint32_t hx_power_profiles[8][11] = {
    { 1,   1,   1,   1,   1,   1,   1,  304,  304,  304, 1 },
    { 1,   2,   3,   3,   2,   3,   3,  384,  384,  384, 1 },
    { 1,   3,   4,   4,   3,   4,   4,  480,  480,  480, 1 },
    { 1,   4,   5,   5,   4,   5,   5,  512,  512,  512, 1 },
    { 1,   5,   6,   6,   5,   6,   6,  576,  576,  576, 1 },
    { 1,   6,   7,   7,   6,   7,   7,  688,  688,  688, 1 },
    { 1,   5,   7,   7,   5,   7,   7,  688,  688,  688, 1 },
    { 0, 255, 255, 255, 255, 255, 255, 65535, 65535, 65535, 0 },
}; // columns: dcvs, bus[min,max,target], core[min,max,target], hmx[target,min,max], table pad
static int g_hx_power_done = 0;
static int g_hx_power_mode = 7;
static int g_hx_power_rc = 0;
static char g_hx_power_ctx;

static void hx_power_init(void) {
    if (__atomic_load_n(&g_hx_power_done, __ATOMIC_ACQUIRE)) return;
    int mode = g_hx_power_mode;
    if (mode < 0) {
        __atomic_store_n(&g_hx_power_done, 1, __ATOMIC_RELEASE);
        return;
    }
    if (mode > 7) mode = 7;
    const uint32_t* p = hx_power_profiles[mode];
    HAP_power_request_t req;
    int rc = 0;

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    rc = HAP_power_set(&g_hx_power_ctx, &req);
    if (rc != 0) {
        g_hx_power_rc = rc;
        __atomic_store_n(&g_hx_power_done, 1, __ATOMIC_RELEASE);
        FARF(ALWAYS, "hexora power: apptype rc=%d", rc);
        return;
    }

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = (boolean)p[0];
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = (HAP_dcvs_voltage_corner_t)p[4];
    req.dcvs_v3.core_params.max_corner = (HAP_dcvs_voltage_corner_t)p[5];
    req.dcvs_v3.core_params.target_corner = (HAP_dcvs_voltage_corner_t)p[6];
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = (HAP_dcvs_voltage_corner_t)p[1];
    req.dcvs_v3.bus_params.max_corner = (HAP_dcvs_voltage_corner_t)p[2];
    req.dcvs_v3.bus_params.target_corner = (HAP_dcvs_voltage_corner_t)p[3];
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = HAP_DCVS_LPM_LEVEL1;
    rc = HAP_power_set(&g_hx_power_ctx, &req);
    if (rc != 0) {
        g_hx_power_rc = rc;
        __atomic_store_n(&g_hx_power_done, 1, __ATOMIC_RELEASE);
        FARF(ALWAYS, "hexora power: dcvs rc=%d", rc);
        return;
    }

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    rc = HAP_power_set(&g_hx_power_ctx, &req);
    if (rc != 0) {
        g_hx_power_rc = rc;
        __atomic_store_n(&g_hx_power_done, 1, __ATOMIC_RELEASE);
        FARF(ALWAYS, "hexora power: hvx rc=%d", rc);
        return;
    }

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power = TRUE;
    req.hmx_v2.power_up = TRUE;
    req.hmx_v2.set_clock = TRUE;
    req.hmx_v2.pick_default = FALSE;
    req.hmx_v2.target_corner = (HAP_dcvs_exp_voltage_corner_t)p[7];
    req.hmx_v2.min_corner = (HAP_dcvs_exp_voltage_corner_t)p[8];
    req.hmx_v2.max_corner = (HAP_dcvs_exp_voltage_corner_t)p[9];
    rc = HAP_power_set(&g_hx_power_ctx, &req);
    g_hx_power_rc = rc;
    __atomic_store_n(&g_hx_power_done, 1, __ATOMIC_RELEASE);
    FARF(ALWAYS, "hexora power: mode=%d hmx rc=%d", mode, rc);
}

AEEResult __QAIC_IMPL(hexora_npu_dense_map)(remote_handle64 h, int32 fd, uint64 size, uint32* slot) {
    (void)h;
    hx_power_init();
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
    hx_power_init();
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
    // Two 32-row tiles at once: the 512-row HC down projection gives each
    // worker two row tiles, and a 2-tile unroll doubles the independent
    // vrmpy chains instead of falling back to the single-tile loop.
    for (; ct + 2u <= nct && (size_t)(ct + 2u) * 32u <= (size_t)rows; ct += 2u) {
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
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
        }
        float __attribute__((aligned(128))) o0[32], o1[32];
        *(HVX_Vector*)o0 = acc0; *(HVX_Vector*)o1 = acc1;
        __builtin_memcpy(y + (size_t)(ct + 0u) * 32u, o0, 32 * sizeof(float));
        __builtin_memcpy(y + (size_t)(ct + 1u) * 32u, o1, 32 * sizeof(float));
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
#define HX_POOL_WORKERS 7
static qurt_thread_t g_wpool_tid[HX_POOL_WORKERS];
static void* g_wpool_stack[HX_POOL_WORKERS];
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
    int nw = HX_POOL_WORKERS;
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
    if (nct >= 2 && (uint64_t)rows * cols >= 262144u) hex_pool_run(job, &p, 8u);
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
            hex_pool_run(f32_job, &p, 8u);
        } else {
            dense_matvec_f32_range(W, x, y, rows, cols, 0u, rows);
        }
    } else {
        dense_matvec_f32_seq(W, x, y, rows, cols);
    }
    return 1;
}
// Bit-exact f32 exponential for the DSP: table-driven double-precision
// reduction (32-entry table, degree-3 polynomial in the reduced argument),
// rounded once to float. Verified bit-identical to the host expf on device
// (4400 random values, 0 mismatches). Used by opt-in exact fused HC/GDN ops.
// Inline double fused multiply-add (exact product via Dekker split + TwoSum)
// to avoid the slow libm fma call on Hexagon; verified bit-exact through the
// exponential/logarithm probes against the host reference.
#pragma clang fp contract(off)
static inline double hx_fma_d(double a, double b, double c) {
    double p = a * b;
    double ca = 134217729.0 * a;
    double ahi = ca - (ca - a);
    double alo = a - ahi;
    double cb = 134217729.0 * b;
    double bhi = cb - (cb - b);
    double blo = b - bhi;
    double err = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo;
    double s = c + p;
    double bb = s - c;
    double e2 = (c - (s - bb)) + (p - bb);
    return s + (e2 + err);
}
#pragma clang fp contract(on)
static double hx_round_away(double v) {
    double t = (double)(long long)v;
    double f = v - t;
    if (f >= 0.5) t += 1.0;
    else if (f <= -0.5) t -= 1.0;
    return t;
}
static float hx_expf_exact(float x) {
    static const uint64_t T[32] = {
        0x3ff0000000000000ull,0x3fefd9b0d3158574ull,0x3fefb5586cf9890full,0x3fef9301d0125b51ull,
        0x3fef72b83c7d517bull,0x3fef54873168b9aaull,0x3fef387a6e756238ull,0x3fef1e9df51fdee1ull,
        0x3fef06fe0a31b715ull,0x3feef1a7373aa9cbull,0x3feedea64c123422ull,0x3feece086061892dull,
        0x3feebfdad5362a27ull,0x3feeb42b569d4f82ull,0x3feeab07dd485429ull,0x3feea47eb03a5585ull,
        0x3feea09e667f3bcdull,0x3fee9f75e8ec5f74ull,0x3feea11473eb0187ull,0x3feea589994cce13ull,
        0x3feeace5422aa0dbull,0x3feeb737b0cdc5e5ull,0x3feec49182a3f090ull,0x3feed503b23e255dull,
        0x3feee89f995ad3adull,0x3feeff76f2fb5e47ull,0x3fef199bdd85529cull,0x3fef3720dcef9069ull,
        0x3fef5818dcfba487ull,0x3fef7c97337b9b5full,0x3fefa4afa2a490daull,0x3fefd0765b6e4540ull };
    uint32_t bits;
    __builtin_memcpy(&bits, &x, 4);
    uint32_t w8 = (bits >> 20) & 0x7ffu;
    if (w8 >= 0x42bu) {
        if (w8 >= 0x7f8u) return x + x;
        float thr;
        uint32_t tb1 = 0x42b17218u; __builtin_memcpy(&thr, &tb1, 4);
        if (x > thr) { uint32_t ib = 0x7f800000u; float inf; __builtin_memcpy(&inf, &ib, 4); return inf; }
        uint32_t tb2 = 0xc2cff1b4u; __builtin_memcpy(&thr, &tb2, 4);
        if (x < thr) return 0.0f;
    }
    double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
    uint64_t b0 = 0x40471547652b82feull, b1 = 0x3ebc6af84b912394ull;
    uint64_t b2 = 0x3f2ebfce50fac4f3ull, b3 = 0x3f962e42ff0c52d6ull;
    __builtin_memcpy(&c0, &b0, 8); __builtin_memcpy(&c1, &b1, 8);
    __builtin_memcpy(&c2, &b2, 8); __builtin_memcpy(&c3, &b3, 8);
    double d0 = c0 * (double)x;
    double kd = hx_round_away(d0);
    long long k = (long long)kd;
    double r = d0 - kd;
    uint64_t tb = T[(uint32_t)k & 31u] + ((uint64_t)k << 47);
    double q = hx_fma_d(c1, r, c2);
    double r2 = r * r;
    double p = hx_fma_d(r, c3, 1.0);
    q = hx_fma_d(r2, q, p);
    double sc;
    __builtin_memcpy(&sc, &tb, 8);
    return (float)(q * sc);
}

static float hx_logf_exact(float x) {
    static const uint64_t TL[16] = {
        0x3ff661ec79f8f3beull,0x3ff571ed4aaf883dull,0x3ff49539f0f010b0ull,0x3ff3c995b0b80385ull,
        0x3ff30d190c8864a5ull,0x3ff25e227b0b8ea0ull,0x3ff1bb4a4a1a343full,0x3ff12358f08ae5baull,
        0x3ff0953f419900a7ull,0x3ff0000000000000ull,0x3fee608cfd9a47acull,0x3feca4b31f026aa0ull,
        0x3feb2036576afce6ull,0x3fe9c2d163a1aa2dull,0x3fe886e6037841edull,0x3fe767dcf5534862ull };
    static const uint64_t TH[16] = {
        0xbfd57bf7808caadeull,0xbfd2bef0a7c06ddbull,0xbfd01eae7f513a67ull,0xbfcb31d8a68224e9ull,
        0xbfc6574f0ac07758ull,0xbfc1aa2bc79c8100ull,0xbfba4e76ce8c0e5eull,0xbfb1973c5a611cccull,
        0xbfa252f438e10c1eull,0x0000000000000000ull,0x3faaa5aa5df25984ull,0x3fbc5e53aa362eb4ull,
        0x3fc526e57720db08ull,0x3fcbc2860d224770ull,0x3fd1058bc8a07ee1ull,0x3fd4043057b6ee09ull };
    uint32_t b;
    __builtin_memcpy(&b, &x, 4);
    if (b == 0x3f800000u) return 0.0f;
    uint32_t w9 = b + 0xc0cd0000u;
    uint32_t w10 = w9 & 0xff800000u;
    uint32_t w11 = (w9 >> 19) & 0xfu;
    double e = (double)((int32_t)w9 >> 23);
    uint32_t w8 = b - w10;
    float yf;
    __builtin_memcpy(&yf, &w8, 4);
    double y = (double)yf;
    double lo, hi;
    __builtin_memcpy(&lo, &TL[w11], 8);
    __builtin_memcpy(&hi, &TH[w11], 8);
    double ln2, c110, c118, c120;
    uint64_t bl = 0x3fe62e42fefa39efull, b110 = 0xbfd00ea348b88334ull;
    uint64_t b118 = 0x3fd5575b0be00b6aull, b120 = 0xbfdffffef20a4123ull;
    __builtin_memcpy(&ln2, &bl, 8); __builtin_memcpy(&c110, &b110, 8);
    __builtin_memcpy(&c118, &b118, 8); __builtin_memcpy(&c120, &b120, 8);
    double u = hx_fma_d(lo, y, -1.0);
    double d1 = hx_fma_d(ln2, e, hi);
    double d2 = hx_fma_d(c118, u, c120);
    double u2 = u * u;
    double d0 = d1 + u;
    d2 = hx_fma_d(c110, u2, d2);
    d0 = hx_fma_d(u2, d2, d0);
    return (float)d0;
}
#pragma clang fp contract(off)
static float hx_silu_exact(float x) { return x / (1.0f + hx_expf_exact(-x)); }
static float hx_sigmoid_exact(float x) { return 1.0f / (1.0f + hx_expf_exact(-x)); }
typedef struct { const float* xn; const float* g; float* mix; uint32_t dm, hc; float inv; } HxHcPar;
static void hx_hc_combine_job(void* a, unsigned tid, unsigned n) {
    HxHcPar* p = (HxHcPar*)a;
    uint32_t c0 = (uint32_t)((uint64_t)p->dm * tid / n);
    uint32_t c1 = (uint32_t)((uint64_t)p->dm * (tid + 1) / n);
    for (uint32_t c = c0; c < c1; ++c) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < p->hc; ++s) {
            float sig = hx_sigmoid_exact(p->g[s * p->dm + c]);
            float prod = p->xn[s * p->dm + c] * sig;
            acc = acc + prod;
        }
        p->mix[c] = acc * p->inv;
    }
}
static void hx_hc_combine_exact(const float* __restrict xn, const float* __restrict g,
                                float* __restrict mix, uint32_t dm, uint32_t hc, float inv) {
    HxHcPar p = { xn, g, mix, dm, hc, inv };
    if (dm >= 256u) hex_pool_run(hx_hc_combine_job, &p, 8u);
    else hx_hc_combine_job(&p, 0u, 1u);
}
#pragma clang fp contract(on)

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
#define HX_PREFILL_DSP
#include "hexora_prefill.h"

static int hx_hmx_dense_q4(const uint8_t* W, const float* x, float* y,
                           uint32_t rows, uint32_t cols, int is_q4k);

AEEResult __QAIC_IMPL(hexora_npu_dense_matvec)(remote_handle64 h, uint32 slot, const float* x, int xLen,
                                               float* y, int yLen, uint32 rows, uint32 cols, uint32 kind) {
    (void)h;
    if (slot >= HEXORA_NDENSE_MAP || !g_dense_va[slot] || !x || !y) return AEE_EBADPARM;
    uint64_t required;
    int use_hmx = 0;
    if (kind == 8u || kind == 9u) {
        if (kind == 8u) { /* Q4_K tile layout */ } else { /* Q4_0 tile layout */ }
        use_hmx = 1;
        kind -= 8u;
    }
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
    if (use_hmx && (kind == 0u || kind == 1u) &&
        hx_hmx_dense_q4(W, x, y, rows, cols, kind == 0u)) {
        return AEE_SUCCESS;
    }
    Q8XBlock* q = prepare_x(x, cols);
    if (!q) return AEE_EFAILED;
    int ok = 0;
    if ((uint64_t)rows * cols >= 262144u) {
        // Large matvecs stream weight tiles into VTCM with a DMA double
        // buffer (same path as dense_batch), which avoids DDR latency on
        // every HVX load. Small products use the direct path.
        const char *novt = getenv("HEXORA_NO_VT_DMA");
        if (!(novt && *novt && strcmp(novt, "0") != 0) && hx_vt_init() >= 1) {
            ok = hx_stream(&g_hx_vt[0], W, q, y, rows, cols, kind);
        }
    }
    if (!ok) {
        ok = run_prepared(W, NULL, q, y, NULL, rows, cols, kind == 2, kind == 1 ? 8 : 0, kind == 0);
    }
    free(q);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

// ---- Exact GDN/SSM layer on DSP (opt-in HEXORA_GDN_EXACT) ------------------
// Weights and states live in DSP heap across calls; all scalar arithmetic
// follows the host reference order with fp-contract off and table-exact
// exp/log, so outputs match the CPU reference bit for bit.
typedef struct {
    int inited;
    uint32_t dc, cc, ds, nv, nkh, kd, inner;
    float* conv_w;
    float* norm_w;
    float* conv_st;
    float* ssm_st;
    float* dt_bias;
    float* a_weight;
} HxSsmLayer;
static HxSsmLayer g_ssm[64];
static float* g_ssm_att;
static float* g_ssm_conv;
static float* g_ssm_proj;
static float* g_ssm_beta;
static float* g_ssm_alpha;

#pragma clang fp contract(off)
typedef struct { uint32_t cc, dc, keep; const float* mixed; float* conv_out;
                 const float* conv_w; const float* conv_st; } HxSsmConvPar;
static void hx_ssm_conv_job(void* a, unsigned tid, unsigned n) {
    HxSsmConvPar* p = (HxSsmConvPar*)a;
    uint32_t c0 = (uint32_t)((uint64_t)p->cc * tid / n);
    uint32_t c1 = (uint32_t)((uint64_t)p->cc * (tid + 1) / n);
    for (uint32_t c = c0; c < c1; ++c) {
        const float* wrow = p->conv_w + (size_t)c * p->dc;
        float acc = 0.0f;
        for (uint32_t r = 0; r < p->keep; ++r) acc = acc + p->conv_st[(size_t)r * p->cc + c] * wrow[r];
        acc = acc + p->mixed[c] * wrow[p->keep];
        p->conv_out[c] = hx_silu_exact(acc);
    }
}
typedef struct { uint32_t nkh, kd, ds; float eps; float* conv_out; } HxSsmL2Par;
static void hx_ssm_l2_job(void* a, unsigned tid, unsigned n) {
    HxSsmL2Par* p = (HxSsmL2Par*)a;
    uint32_t total = 2u * p->nkh;
    uint32_t q0 = (uint32_t)((uint64_t)total * tid / n);
    uint32_t q1 = (uint32_t)((uint64_t)total * (tid + 1) / n);
    for (uint32_t q = q0; q < q1; ++q) {
        uint32_t head = q >> 1, block = q & 1u;
        uint32_t off = block * p->kd + head * p->ds;
        double ss = 0.0;
        for (uint32_t i = 0; i < p->ds; ++i) {
            double v = (double)p->conv_out[off + i];
            ss = ss + v * v;
        }
        float inv = 1.0f / sqrtf((float)ss + p->eps);
        for (uint32_t i = 0; i < p->ds; ++i) p->conv_out[off + i] = p->conv_out[off + i] * inv;
    }
}
typedef struct { uint32_t ds, nkh, nv, kd; const float* conv_out; float* att;
                 const float* alpha; const float* beta; const float* norm_w; const float* z;
                 float q_scale, eps; float* ssm_st; } HxSsmDeltaPar;
static void hx_ssm_delta_job(void* a, unsigned tid, unsigned n) {
    HxSsmDeltaPar* p = (HxSsmDeltaPar*)a;
    for (uint32_t vh = tid; vh < p->nv; vh += n) {
        uint32_t ds = p->ds, kh = vh % p->nkh;
        const float* q = p->conv_out + kh * ds;
        const float* k = p->conv_out + p->kd + kh * ds;
        const float* v = p->conv_out + 2u * p->kd + vh * ds;
        float* rowbase = p->ssm_st + (size_t)vh * ds * ds;
        float* o = p->att + (size_t)vh * ds;
        float alpha = p->alpha[vh], beta = p->beta[vh];
        for (uint32_t j = 0; j < ds; ++j) {
            float* row = rowbase + (size_t)j * ds;
            float sk = 0.0f;
            for (uint32_t pp = 0; pp < ds; ++pp) {
                row[pp] = row[pp] * alpha;
                sk = sk + row[pp] * k[pp];
            }
            float d = (v[j] - sk) * beta;
            float so = 0.0f;
            for (uint32_t pp = 0; pp < ds; ++pp) {
                row[pp] = row[pp] + d * k[pp];
                so = so + row[pp] * q[pp];
            }
            o[j] = so * p->q_scale;
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < ds; ++i) {
            double t = (double)o[i];
            sum = sum + t * t;
        }
        double mean = sum / (double)ds;
        float rinv = 1.0f / sqrtf((float)mean + p->eps);
        uint32_t zoff = vh * ds;
        for (uint32_t i = 0; i < ds; ++i) {
            float sig = hx_sigmoid_exact(p->z[zoff + i]);
            float t1 = o[i] * rinv;
            float t2 = t1 * p->norm_w[i];
            o[i] = t2 * sig;
        }
    }
}
static int hx_ssm_run_core(HxSsmLayer* L, const float* mixed, const float* z,
                           const float* beta_in, const float* alpha_in, float eps,
                           uint32_t slot, uint32_t dkind, float* y, uint32_t embd) {
    uint32_t dc = L->dc, cc = L->cc, ds = L->ds, nv = L->nv, nkh = L->nkh, kd = L->kd, inner = L->inner;
    float* conv_out = g_ssm_conv;
    float* att = g_ssm_att;
    uint32_t keep = dc - 1u;
    {
        HxSsmConvPar cp = { cc, dc, keep, mixed, conv_out, L->conv_w, L->conv_st };
        if (cc >= 1024u) hex_pool_run(hx_ssm_conv_job, &cp, 8u);
        else hx_ssm_conv_job(&cp, 0u, 1u);
    }
    if (keep > 0u) {
        if (keep > 1u) __builtin_memmove(L->conv_st, L->conv_st + cc, (size_t)(keep - 1u) * cc * 4u);
        __builtin_memcpy(L->conv_st + (size_t)(keep - 1u) * cc, mixed, (size_t)cc * 4u);
    }
    {
        HxSsmL2Par lp = { nkh, kd, ds, eps, conv_out };
        if (nkh >= 4u) hex_pool_run(hx_ssm_l2_job, &lp, 8u);
        else hx_ssm_l2_job(&lp, 0u, 1u);
    }
    float q_scale = 1.0f / sqrtf((float)ds);
    {
        HxSsmDeltaPar dp = { ds, nkh, nv, kd, conv_out, att, alpha_in, beta_in, L->norm_w, z, q_scale, eps, L->ssm_st };
        if (nv >= 4u) hex_pool_run(hx_ssm_delta_job, &dp, 8u);
        else hx_ssm_delta_job(&dp, 0u, 1u);
    }
    AEEResult r = hexora_npu_dense_matvec(0, slot, att, (int)inner, y, (int)embd, embd, inner, dkind);
    return r == AEE_SUCCESS;
}

static int hx_ssm_op(uint32_t layer, uint32_t sub, const uint8_t* bp, uint64_t bsize) {
    if (sub == 2u) {
        for (int l = 0; l < 64; ++l) {
            HxSsmLayer* L = &g_ssm[l];
            if (!L->inited) continue;
            memset(L->conv_st, 0, (size_t)(L->dc - 1u) * L->cc * 4u);
            memset(L->ssm_st, 0, (size_t)L->nv * L->ds * L->ds * 4u);
        }
        return 1;
    }
    if (layer >= 64u || !bp || bsize < 128u) return 0;
    uint32_t h[32];
    __builtin_memcpy(h, bp, 128);
    HxSsmLayer* L = &g_ssm[layer];
    if (sub == 0u) {
        uint32_t dc = h[0], cc = h[1], ds = h[2], nv = h[3], nkh = h[4], inner = h[14];
        if (dc < 1u || dc > 8u || cc < 1u || cc > 16384u || ds < 1u || ds > 512u ||
            nv < 1u || nv > 128u || nkh < 1u || nkh > 64u || inner < 1u || inner > 16384u ||
            cc != 2u * nkh * ds + inner) return 0;
        uint64_t cw_bytes = (uint64_t)dc * cc * 4u;
        uint64_t total = 64u + cw_bytes + (uint64_t)ds * 4u + (uint64_t)nv * 8u;
        if (total > bsize) return 0;
        if (L->inited) {
            free(L->conv_w); free(L->norm_w); free(L->conv_st); free(L->ssm_st);
            free(L->dt_bias); free(L->a_weight);
            memset(L, 0, sizeof(*L));
        }
        L->dc = dc; L->cc = cc; L->ds = ds; L->nv = nv; L->nkh = nkh; L->kd = nkh * ds; L->inner = inner;
        L->conv_w = (float*)malloc((size_t)cw_bytes);
        L->norm_w = (float*)malloc((size_t)ds * 4u);
        L->dt_bias = (float*)malloc((size_t)nv * 4u);
        L->a_weight = (float*)malloc((size_t)nv * 4u);
        L->conv_st = (float*)malloc((size_t)((dc - 1u) ? (dc - 1u) : 1u) * cc * 4u);
        L->ssm_st = (float*)malloc((size_t)nv * ds * ds * 4u);
        if (!L->conv_w || !L->norm_w || !L->dt_bias || !L->a_weight || !L->conv_st || !L->ssm_st) {
            free(L->conv_w); free(L->norm_w); free(L->dt_bias); free(L->a_weight);
            free(L->conv_st); free(L->ssm_st);
            memset(L, 0, sizeof(*L));
            return 0;
        }
        uint64_t off = 64u;
        __builtin_memcpy(L->conv_w, bp + off, (size_t)cw_bytes); off += cw_bytes;
        __builtin_memcpy(L->norm_w, bp + off, (size_t)ds * 4u); off += (uint64_t)ds * 4u;
        __builtin_memcpy(L->dt_bias, bp + off, (size_t)nv * 4u); off += (uint64_t)nv * 4u;
        __builtin_memcpy(L->a_weight, bp + off, (size_t)nv * 4u);
        memset(L->conv_st, 0, (size_t)((dc - 1u) ? (dc - 1u) : 1u) * cc * 4u);
        memset(L->ssm_st, 0, (size_t)nv * ds * ds * 4u);
        if (!g_ssm_att) g_ssm_att = (float*)malloc(16384u * 4u);
        if (!g_ssm_conv) g_ssm_conv = (float*)malloc(16384u * 4u);
        if (!g_ssm_att || !g_ssm_conv) return 0;
        L->inited = 1;
        return 1;
    }
    if (!L->inited) return 0;
    uint32_t cc = L->cc, inner = L->inner, nv = L->nv;
    float eps; __builtin_memcpy(&eps, &h[13], 4);
    if (sub == 1u) {
        uint32_t mixed_off = h[6], z_off = h[7], beta_off = h[8], alpha_off = h[9];
        uint32_t y_off = h[10], slot = h[11], dkind = h[12], inner_h = h[14], embd = h[15];
        if (inner_h != inner || embd < 1u || embd > 16384u) return 0;
        if ((uint64_t)mixed_off + (uint64_t)cc * 4u > bsize ||
            (uint64_t)z_off + (uint64_t)inner * 4u > bsize ||
            (uint64_t)beta_off + (uint64_t)nv * 4u > bsize ||
            (uint64_t)alpha_off + (uint64_t)nv * 4u > bsize ||
            (uint64_t)y_off + (uint64_t)embd * 4u > bsize) return 0;
        return hx_ssm_run_core(L, (const float*)(bp + mixed_off), (const float*)(bp + z_off),
            (const float*)(bp + beta_off), (const float*)(bp + alpha_off), eps,
            slot, dkind, (float*)(bp + y_off), embd);
    }
    if (sub == 3u) {
        // Fused GDN layer op: projections [qkv, gate, beta, alpha] + conv/L2/delta
        // + output norm/gating + ssm_out matvec in a single opbatch request.
        uint32_t xn_off = h[0], y_off = h[1], embd = h[2], inner_h = h[3], nv_h = h[4];
        uint32_t qkv_slot = h[16], qkv_rows = h[17], qkv_kind = h[18];
        uint32_t gate_slot = h[19], gate_rows = h[20], gate_kind = h[21];
        uint32_t beta_slot = h[22], beta_rows = h[23], beta_kind = h[24];
        uint32_t alpha_slot = h[25], alpha_rows = h[26], alpha_kind = h[27];
        uint32_t out_slot = h[28], out_rows = h[29], out_kind = h[30];
        if (inner_h != inner || nv_h != nv || embd < 32u || embd > 16384u || (embd & 31u)) return 0;
        if (qkv_rows != cc || gate_rows != inner || beta_rows != nv || alpha_rows != nv) return 0;
        if (out_rows != embd) return 0;
        if (qkv_kind > 4u || gate_kind > 4u || beta_kind > 4u || alpha_kind > 4u || out_kind > 4u) return 0;
        uint32_t slots[5] = { qkv_slot, gate_slot, beta_slot, alpha_slot, out_slot };
        for (int i = 0; i < 5; ++i)
            if (slots[i] >= HEXORA_NDENSE_MAP || !g_dense_va[slots[i]]) return 0;
        if ((uint64_t)xn_off + (uint64_t)embd * 4u > bsize ||
            (uint64_t)y_off + (uint64_t)embd * 4u > bsize) return 0;
        uint32_t total = cc + inner + 2u * nv;
        if (!g_ssm_proj) g_ssm_proj = (float*)malloc((size_t)total * 4u);
        if (!g_ssm_beta) g_ssm_beta = (float*)malloc(128u * 4u);
        if (!g_ssm_alpha) g_ssm_alpha = (float*)malloc(128u * 4u);
        if (!g_ssm_proj || !g_ssm_beta || !g_ssm_alpha) return 0;
        uint32_t plan[12] = { qkv_slot, cc, qkv_kind, gate_slot, inner, gate_kind,
                              beta_slot, nv, beta_kind, alpha_slot, nv, alpha_kind };
        AEEResult pr = hexora_npu_dense_batch(0, plan, 12, (const float*)(bp + xn_off), (int)embd,
            g_ssm_proj, (int)total, 1u);
        if (pr != AEE_SUCCESS) return 0;
        float* mixed = g_ssm_proj;
        float* z = g_ssm_proj + cc;
        float* blog = g_ssm_proj + cc + inner;
        float* alog = blog + nv;
        for (uint32_t vh = 0; vh < nv; ++vh) {
            g_ssm_beta[vh] = hx_sigmoid_exact(blog[vh]);
            float al = alog[vh] + L->dt_bias[vh];
            float sp = (al > 20.0f) ? al : hx_logf_exact(1.0f + hx_expf_exact(al));
            float av = sp * L->a_weight[vh];
            g_ssm_alpha[vh] = hx_expf_exact(av);
        }
        return hx_ssm_run_core(L, mixed, z, g_ssm_beta, g_ssm_alpha, eps,
            out_slot, out_kind, (float*)(bp + y_off), embd);
    }
    return 0;
}

// ---- Exact full-attention layer on DSP (opt-in HEXORA_ATTN_EXACT) ----------
typedef struct {
    int inited;
    uint32_t nh, nkv, hd, vd, cap, len;
    float* q_norm;
    float* k_norm;
    float* k;
    float* v;
} HxAttnLayer;
static HxAttnLayer g_attn[64];
static float* g_attn_proj;
static float* g_attn_out;
static float* g_attn_scores;
static float* g_attn_qh;

static void hx_rms_norm_w(float* x, const float* w, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double v = (double)x[i];
        ss = ss + v * v;
    }
    uint32_t d = n ? n : 1u;
    float mean = (float)(ss / (double)d);
    float inv = 1.0f / sqrtf(mean + eps);
    for (uint32_t i = 0; i < n; ++i) {
        float t = x[i] * inv;
        x[i] = t * w[i];
    }
}
static void hx_rope(float* x, const float* cosv, const float* sinv, uint32_t nrot, uint32_t n) {
    uint32_t nr = nrot < n ? nrot : n;
    uint32_t half = nr >> 1;
    for (uint32_t i = 0; i < half; ++i) {
        float c = cosv[i], s = sinv[i];
        float a = x[i], b = x[i + half];
        float t1 = a * c; float t2 = b * s;
        x[i] = t1 - t2;
        float t3 = a * s; float t4 = b * c;
        x[i + half] = t3 + t4;
    }
}

static int hx_attn_op(uint32_t layer, uint32_t sub, const uint8_t* bp, uint64_t bsize) {
    if (sub == 2u) {
        for (int l = 0; l < 64; ++l) if (g_attn[l].inited) g_attn[l].len = 0;
        return 1;
    }
    if (layer >= 64u || !bp || bsize < 128u) return 0;
    HxAttnLayer* L = &g_attn[layer];
    uint32_t h[32];
    __builtin_memcpy(h, bp, 128);
    if (sub == 0u) {
        uint32_t nh = h[0], nkv = h[1], hd = h[2], vd = h[3], cap = h[4];
        if (nh < 1u || nh > 64u || nkv < 1u || nkv > 16u || hd < 1u || hd > 512u ||
            vd < 1u || vd > 512u || cap < 1u || cap > 65536u) return 0;
        if (128u + (uint64_t)(2u * hd) * 4u > bsize) return 0;
        if (L->inited) {
            free(L->q_norm); free(L->k_norm); free(L->k); free(L->v);
            memset(L, 0, sizeof(*L));
        }
        L->nh = nh; L->nkv = nkv; L->hd = hd; L->vd = vd; L->cap = cap; L->len = 0;
        L->q_norm = (float*)malloc((size_t)hd * 4u);
        L->k_norm = (float*)malloc((size_t)hd * 4u);
        uint64_t kcount = (uint64_t)nkv * cap * hd, vcount = (uint64_t)nkv * cap * vd;
        if (kcount > 64ull * 1024ull * 1024ull || vcount > 64ull * 1024ull * 1024ull) return 0;
        L->k = (float*)malloc((size_t)kcount * 4u);
        L->v = (float*)malloc((size_t)vcount * 4u);
        if (!L->q_norm || !L->k_norm || !L->k || !L->v) {
            free(L->q_norm); free(L->k_norm); free(L->k); free(L->v);
            memset(L, 0, sizeof(*L));
            return 0;
        }
        __builtin_memcpy(L->q_norm, bp + 128u, (size_t)hd * 4u);
        __builtin_memcpy(L->k_norm, bp + 128u + (size_t)hd * 4u, (size_t)hd * 4u);
        memset(L->k, 0, (size_t)kcount * 4u);
        memset(L->v, 0, (size_t)vcount * 4u);
        if (!g_attn_proj) g_attn_proj = (float*)malloc(32768u * 4u);
        if (!g_attn_out) g_attn_out = (float*)malloc(8192u * 4u);
        if (!g_attn_scores) g_attn_scores = (float*)malloc(65536u * 4u);
        if (!g_attn_qh) g_attn_qh = (float*)malloc(1024u * 4u);
        if (!g_attn_proj || !g_attn_out || !g_attn_scores || !g_attn_qh) return 0;
        L->inited = 1;
        return 1;
    }
    if (sub != 1u || !L->inited) return 0;
    uint32_t xn_off = h[0], y_off = h[1], embd = h[2], eps_bits = h[3];
    uint32_t cos_off = h[4], sin_off = h[5], nrot = h[6];
    uint32_t pos_h = h[7];
    uint32_t q_slot = h[16], q_rows = h[17], q_kind = h[18];
    uint32_t k_slot = h[19], k_rows = h[20], k_kind = h[21];
    uint32_t v_slot = h[22], v_rows = h[23], v_kind = h[24];
    uint32_t o_slot = h[25], o_rows = h[26], o_kind = h[27];
    uint32_t nh = L->nh, nkv = L->nkv, hd = L->hd, vd = L->vd, cap = L->cap, len = L->len;
    if (pos_h != len || len >= cap) return 0;
    if (embd < 32u || (embd & 31u) || q_rows != 2u * nh * hd || k_rows != nkv * hd ||
        v_rows != nkv * vd || o_rows != embd) return 0;
    if (q_kind > 4u || k_kind > 4u || v_kind > 4u || o_kind > 4u) return 0;
    if (nrot > hd) return 0;
    uint32_t half = nrot >> 1;
    if ((uint64_t)xn_off + (uint64_t)embd * 4u > bsize ||
        (uint64_t)y_off + (uint64_t)embd * 4u > bsize ||
        (uint64_t)cos_off + (uint64_t)half * 4u > bsize ||
        (uint64_t)sin_off + (uint64_t)half * 4u > bsize) return 0;
    uint32_t slots[4] = { q_slot, k_slot, v_slot, o_slot };
    for (int i = 0; i < 4; ++i)
        if (slots[i] >= HEXORA_NDENSE_MAP || !g_dense_va[slots[i]]) return 0;
    uint32_t total = q_rows + k_rows + v_rows;
    if (total > 32768u || nh * vd > 8192u || cap > 65536u || hd > 1024u) return 0;
    uint32_t plan[9] = { q_slot, q_rows, q_kind, k_slot, k_rows, k_kind, v_slot, v_rows, v_kind };
    AEEResult pr = hexora_npu_dense_batch(0, plan, 9, (const float*)(bp + xn_off), (int)embd,
        g_attn_proj, (int)total, 1u);
    if (pr != AEE_SUCCESS) return 0;
    float eps; __builtin_memcpy(&eps, &eps_bits, 4);
    const float* xn_unused = 0; (void)xn_unused;
    const float* qfull = g_attn_proj;
    const float* kraw = g_attn_proj + q_rows;
    const float* vraw = g_attn_proj + q_rows + k_rows;
    const float* cosv = (const float*)(bp + cos_off);
    const float* sinv = (const float*)(bp + sin_off);
    float* attn = g_attn_out;
    // Normalize + RoPE k and append k/v for the current position.
    for (uint32_t kh = 0; kh < nkv; ++kh) {
        float* kb = g_attn_qh;
        const float* src = kraw + kh * hd;
        for (uint32_t i = 0; i < hd; ++i) kb[i] = src[i];
        hx_rms_norm_w(kb, L->k_norm, hd, eps);
        hx_rope(kb, cosv, sinv, nrot, hd);
        float* kdst = L->k + ((size_t)kh * cap + (size_t)len) * hd;
        for (uint32_t i = 0; i < hd; ++i) kdst[i] = kb[i];
        const float* vsrc = vraw + kh * vd;
        float* vdst = L->v + ((size_t)kh * cap + (size_t)len) * vd;
        for (uint32_t i = 0; i < vd; ++i) vdst[i] = vsrc[i];
    }
    uint32_t tlen = len + 1u;
    uint32_t nrep = nh / nkv; if (nrep < 1u) nrep = 1u;
    float scale = 1.0f / sqrtf((float)hd);
    uint32_t lim = vd < hd ? vd : hd;
    for (uint32_t hh = 0; hh < nh; ++hh) {
        const float* qsrc = qfull + hh * 2u * hd;
        float* qb = g_attn_qh;
        for (uint32_t i = 0; i < hd; ++i) qb[i] = qsrc[i];
        hx_rms_norm_w(qb, L->q_norm, hd, eps);
        hx_rope(qb, cosv, sinv, nrot, hd);
        uint32_t kvh = hh / nrep;
        if (kvh >= nkv) kvh = nkv - 1u;
        const float* kc = L->k + (size_t)kvh * cap * hd;
        const float* vc = L->v + (size_t)kvh * cap * vd;
        float* sc = g_attn_scores;
        for (uint32_t t = 0; t < tlen; ++t) {
            const float* kt = kc + (size_t)t * hd;
            double acc = 0.0;
            for (uint32_t i = 0; i < hd; ++i) {
                double qv = (double)qb[i];
                double kv = (double)kt[i];
                acc = acc + qv * kv;
            }
            sc[t] = (float)acc * scale;
        }
        float mx = sc[0];
        for (uint32_t t = 1; t < tlen; ++t) if (sc[t] > mx) mx = sc[t];
        float sum = 0.0f;
        for (uint32_t t = 0; t < tlen; ++t) {
            float e = hx_expf_exact(sc[t] - mx);
            sc[t] = e;
            sum = sum + e;
        }
        float denom = sum > 1e-30f ? sum : 1e-30f;
        float inv = 1.0f / denom;
        for (uint32_t t = 0; t < tlen; ++t) sc[t] = sc[t] * inv;
        float* o = attn + hh * vd;
        for (uint32_t i = 0; i < vd; ++i) o[i] = 0.0f;
        for (uint32_t t = 0; t < tlen; ++t) {
            float w = sc[t];
            const float* vt = vc + (size_t)t * vd;
            for (uint32_t i = 0; i < lim; ++i) {
                float prod = w * vt[i];
                o[i] = o[i] + prod;
            }
        }
        for (uint32_t i = 0; i < lim; ++i) {
            float g = hx_sigmoid_exact(qsrc[hd + i]);
            o[i] = o[i] * g;
        }
    }
    AEEResult r = hexora_npu_dense_matvec(0, o_slot, attn, (int)(nh * vd),
        (float*)(bp + y_off), (int)embd, embd, nh * vd, o_kind);
    if (r != AEE_SUCCESS) return 0;
    L->len = len + 1u;
    return 1;
}

#pragma clang fp contract(on)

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

// ---- HMX dense Q4_K/Q4_0 matvec (opt-in kind 8/9) --------------------------
typedef struct {
    const uint8_t* W;
    uint8_t* wt;
    uint32_t ndot, ct_base, nct;
    int q4k;
} HxHmxDeqPar;

// Dequantize one 640-byte Q4_K/Q4_0 tiled block (32 rows x 32 cols) into the
// HMX fp16 weight tile (16 k-pairs x 64 fp16 = 2048 bytes).  Vector path:
//   unpack bytes -> split nibbles -> interleave into [lo,hi] lane pairs per
//   row -> int16->fp16 -> scale/bias (fp16) -> store.
// Derived from the measured HVX primitives (see hmx_probe hvx diag):
//   Wuh_vunpack_Vub: bytes 0..63 / 64..127 -> u16 lanes in order
//   Vh_vshuff_Vh: [v0,v32,v1,v33,...] (interleaves halves)
//   Wh_vshuffoe_VhVh(a,b): lo=[b_even,a_even,...], hi=[b_odd,a_odd,...]
//   W_vshuff_VVR(x,x,-2): lo=[x0,x0,...,x31,x31], hi=[x32,x32,...,x63,x63]
static inline void hx_hmx_deq_tile(const uint8_t* src, uint8_t* dst, int q4k) {
    HVX_Vector sb = *(const HVX_Vector*)(src + 512u);
    HVX_VectorPair sp = Q6_W_vshuff_VVR(sb, sb, -2);
    HVX_Vector sdup = Q6_V_lo_W(sp);
    HVX_Vector bdup;
    if (q4k) bdup = Q6_V_hi_W(sp);
    else bdup = Q6_Vhf_vmpy_VhfVhf(sdup, Q6_V_vsplat_R(0x48004800));
    HVX_Vector nbdup = Q6_Vhf_vfneg_Vhf(bdup);
    HVX_Vector mask = Q6_V_vsplat_R(0x000f000f);
    for (uint32_t g = 0; g < 4u; ++g) {
        HVX_Vector v = *(const HVX_Vector*)(src + g * 128u);
        HVX_VectorPair uv = Q6_Wuh_vunpack_Vub(v);
        HVX_Vector us[2] = { Q6_V_lo_W(uv), Q6_V_hi_W(uv) };
        for (int u = 0; u < 2; ++u) {
            HVX_Vector lo = Q6_V_vand_VV(us[u], mask);
            HVX_Vector hi = Q6_Vuh_vlsr_VuhR(us[u], 4);
            HVX_Vector L = Q6_Vh_vshuff_Vh(lo);
            HVX_Vector H = Q6_Vh_vshuff_Vh(hi);
            HVX_VectorPair pr = Q6_Wh_vshuffoe_VhVh(H, L);
            HVX_Vector oa = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(pr));
            HVX_Vector ob = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(pr));
            oa = Q6_Vhf_vmpyacc_VhfVhfVhf(nbdup, oa, sdup);
            ob = Q6_Vhf_vmpyacc_VhfVhfVhf(nbdup, ob, sdup);
            HVX_Vector* out = (HVX_Vector*)(dst + ((size_t)g * 4u + (size_t)u * 2u) * 128u);
            out[0] = oa;
            out[1] = ob;
        }
    }
}

static void hx_hmx_deq_job(void* a, unsigned tid, unsigned n) {
    HxHmxDeqPar* p = (HxHmxDeqPar*)a;
    uint32_t total = p->nct * p->ndot;
    uint32_t t0 = (uint32_t)((uint64_t)total * tid / n);
    uint32_t t1 = (uint32_t)((uint64_t)total * (tid + 1) / n);
    for (uint32_t t = t0; t < t1; ++t) {
        uint32_t cl = t / p->ndot, kt = t % p->ndot;
        const uint8_t* src = p->W + ((size_t)(p->ct_base + cl) * p->ndot + kt) * 640u;
        uint8_t* dst = p->wt + (size_t)(cl * p->ndot + kt) * 2048u;
        hx_hmx_deq_tile(src, dst, p->q4k);
    }
}

static int hx_hmx_dense_q4(const uint8_t* W, const float* x, float* y,
                           uint32_t rows, uint32_t cols, int is_q4k) {
    if (!W || !x || !y || !rows || !cols || (rows & 31u) || (cols & 31u)) return 0;
    uint32_t ndot = cols >> 5, nct_total = rows >> 5;
    uint64_t buf_bytes = 2u * (uint64_t)HX_HALF_BYTES;
    uint64_t act_bytes = (uint64_t)ndot * 2048u;
    if (act_bytes + 4096u > buf_bytes) return 0;
    uint64_t per_ct = (uint64_t)ndot * 2048u + 2048u;
    uint64_t avail = buf_bytes - act_bytes - 1024u;
    uint32_t chunk_ct = (uint32_t)(avail / per_ct);
    if (chunk_ct < 1u) return 0;
    if (chunk_ct > nct_total) chunk_ct = nct_total;
    if (hx_vt_init() < 1) return 0;
    uint8_t* base = (uint8_t*)g_hx_vt[0].mem;
    __fp16* act = (__fp16*)base;
    uint8_t* wt = base + act_bytes;
    uint8_t* out = wt + (uint64_t)chunk_ct * ndot * 2048u;
    uint8_t* scales = base + buf_bytes - 512u;
    uint32_t ncol_total = nct_total;
    (void)ncol_total;
    unsigned lease = g_hx_vt[0].lease;
    if (compute_resource_hmx_lock(lease) != 0) return 0;
    memset(scales, 0, 256u);
    { uint32_t* sp = (uint32_t*)scales; for (int i = 0; i < 32; ++i) sp[i] = 0x00003c00u; }
    asm volatile("bias = mxmem2(%0)" :: "r"((unsigned int)(uintptr_t)scales) : "memory");
    // Pack activation once: each 32-float chunk becomes [x0,0,x1,0,...] fp16.
    memset(act, 0, (size_t)act_bytes);
    {
        HVX_Vector vz = Q6_V_vzero();
        for (uint32_t dt = 0; dt < ndot; ++dt) {
            HVX_Vector xv = HVX_VMEMU(x + (size_t)dt * 32u);
            HVX_Vector hv = Q6_Vhf_vcvt_VsfVsf(xv, vz);
            *(HVX_Vector*)(act + (size_t)dt * 1024u) = hv;
        }
    }
    uint32_t ct0 = 0;
    while (ct0 < nct_total) {
        uint32_t cur = nct_total - ct0;
        if (cur > chunk_ct) cur = chunk_ct;
        HxHmxDeqPar dp = { W, wt, ndot, ct0, cur, is_q4k };
        unsigned want = cur * ndot >= 32u ? 8u : (cur * ndot >= 8u ? 4u : 1u);
        if (want > 1u) hex_pool_run(hx_hmx_deq_job, &dp, want);
        else hx_hmx_deq_job(&dp, 0u, 1u);
        for (uint32_t cl = 0; cl < cur; ++cl) {
            __fp16* out_tile = (__fp16*)(out + (size_t)cl * 2048u);
            asm volatile("mxclracc.hf" ::: "memory");
            const __fp16* ap = act;
            const __fp16* wp = (const __fp16*)(wt + (size_t)cl * ndot * 2048u);
            uint32_t remain = ndot;
            while (remain > 0u) {
                uint32_t c = remain > 32u ? 32u : remain;
                uint32_t range = 2048u * c - 1u;
                asm volatile(
                    "{\n"
                    "    activation.hf = mxmem(%0, %1):deep\n"
                    "    weight.hf = mxmem(%2, %1)\n"
                    "}\n"
                    :: "r"((unsigned int)(uintptr_t)ap),
                       "r"(range),
                       "r"((unsigned int)(uintptr_t)wp) : "memory");
                ap += (size_t)c * 1024u;
                wp += (size_t)c * 1024u;
                remain -= c;
            }
            asm volatile("mxmem(%0, %1):after.hf = acc\n"
                :: "r"((unsigned int)(uintptr_t)out_tile), "r"(0u) : "memory");
            HVX_Vector ot = *(const HVX_Vector*)out_tile;
            HVX_VectorPair fp = Q6_Wsf_vcvt_Vhf(ot);
            *(HVX_Vector*)(y + (size_t)(ct0 + cl) * 32u) = Q6_V_lo_W(fp);
        }
        ct0 += cur;
    }
    compute_resource_hmx_unlock(lease);
    return 1;
}

// ---- First HMX probe (own code): fp16 32x32 tiles in VTCM ----
// Layout derived from the HMX tile contract (2048-byte tiles, verified on
// CPH2747 with hmx_probe diag):
//  activation tile: element(k, m) at fp16 index (m/2)*64 + k*2 + (m%2)
//  weight tile:     element(k, n) at fp16 index (k/2)*64 + n*2 + (k%2)
//  output tile:     element(m, n) at fp16 index (m/2)*64 + n*2 + (m%2)
// Only row m=0 is used here (single-token matvec).
static int hx_hmx_probe_pack_run(const float* x, const float* w, float* y,
                                 uint32_t k, uint32_t n) {
    if (!x || !w || !y || k == 0 || n == 0 || (k & 31u) || (n & 31u)) return 0;
    uint32_t ndot = k >> 5, ncol = n >> 5;
    uint64_t act_bytes = (uint64_t)ndot * 2048u;
    uint64_t wt_bytes = (uint64_t)ncol * ndot * 2048u;
    uint64_t out_bytes = (uint64_t)ncol * 2048u;
    uint64_t total = act_bytes + wt_bytes + out_bytes + 512u;
    if (total > 1800u * 1024u) return 0;
    if (hx_vt_init() < 1) return 0;
    uint8_t* base = (uint8_t*)g_hx_vt[0].mem;
    memset(base, 0, (size_t)total);
    __fp16* act = (__fp16*)base;
    __fp16* wt = (__fp16*)(base + act_bytes);
    __fp16* out = (__fp16*)(base + act_bytes + wt_bytes);
    uint8_t* scales = base + act_bytes + wt_bytes + out_bytes;
    { uint32_t* sp = (uint32_t*)scales; for (int i = 0; i < 32; ++i) sp[i] = 0x00003c00u; }
    for (uint32_t dt = 0; dt < ndot; ++dt) {
        __fp16* tile = act + (size_t)dt * 1024u;
        for (uint32_t kk = 0; kk < 32u; ++kk) tile[kk * 2u] = (__fp16)x[dt * 32u + kk];
    }
    for (uint32_t ct = 0; ct < ncol; ++ct) {
        for (uint32_t dt = 0; dt < ndot; ++dt) {
            __fp16* tile = wt + ((size_t)ct * ndot + dt) * 1024u;
            for (uint32_t kk = 0; kk < 32u; ++kk) {
                uint32_t gk = dt * 32u + kk;
                for (uint32_t nn = 0; nn < 32u; ++nn)
                    tile[(kk >> 1) * 64u + (nn << 1) + (kk & 1u)] =
                        (__fp16)w[(size_t)(ct * 32u + nn) * k + gk];
            }
        }
    }
    unsigned lease = g_hx_vt[0].lease;
    int lr = compute_resource_hmx_lock(lease);
    if (lr != 0) return 0;
    asm volatile("bias = mxmem2(%0)" :: "r"((unsigned int)(uintptr_t)scales) : "memory");
    for (uint32_t ct = 0; ct < ncol; ++ct) {
        __fp16* wt_base = wt + (size_t)ct * ndot * 1024u;
        __fp16* out_tile = out + (size_t)ct * 1024u;
        asm volatile("mxclracc.hf" ::: "memory");
        uint32_t remain = ndot;
        const __fp16* ap = act;
        const __fp16* wp = wt_base;
        while (remain > 0u) {
            uint32_t chunk = remain > 32u ? 32u : remain;
            uint32_t range = 2048u * chunk - 1u;
            asm volatile(
                "{\n"
                "    activation.hf = mxmem(%0, %1):deep\n"
                "    weight.hf = mxmem(%2, %1)\n"
                "}\n"
                :: "r"((unsigned int)(uintptr_t)ap),
                   "r"(range),
                   "r"((unsigned int)(uintptr_t)wp) : "memory");
            ap += (size_t)chunk * 1024u;
            wp += (size_t)chunk * 1024u;
            remain -= chunk;
        }
        asm volatile("mxmem(%0, %1):after.hf = acc\n"
            :: "r"((unsigned int)(uintptr_t)out_tile), "r"(0u) : "memory");
    }
    compute_resource_hmx_unlock(lease);
    for (uint32_t ct = 0; ct < ncol; ++ct) {
        __fp16* out_tile = out + (size_t)ct * 1024u;
        for (uint32_t nn = 0; nn < 32u; ++nn)
            y[ct * 32u + nn] = (float)out_tile[nn * 2u];
    }
    return 1;
}
// ---- HVX permutation probe (own diagnostics) ------------------------------
// Input: two 128-byte vectors a, b at in[0..255]. Output: up to 1024 bytes.
static int hx_hvx_probe(const uint8_t* in, uint32_t test, uint8_t* out, uint32_t cap) {
    if (!in || !out || cap < 2048u) return 0;
    HVX_Vector a = *(const HVX_Vector*)(in);
    HVX_Vector b = *(const HVX_Vector*)(in + 128);
    HVX_Vector v0 = Q6_V_vsplat_R(0), v1 = Q6_V_vsplat_R(0);
    int nv = 0;
    switch (test) {
        case 1: { HVX_VectorPair p = Q6_Wh_vunpack_Vb(a); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 2: { v0 = Q6_Vb_vshuffe_VbVb(a, b); v1 = Q6_Vb_vshuffo_VbVb(a, b); nv = 2; break; }
        case 3: { HVX_VectorPair p = Q6_Wh_vshuffoe_VhVh(a, b); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 4: { HVX_VectorPair p = Q6_Whf_vcvt_Vb(a); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 5: { HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -4); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 6: { v0 = Q6_Vh_vshuffe_VhVh(a, b); v1 = Q6_Vh_vshuffo_VhVh(a, b); nv = 2; break; }
        case 7: { v0 = Q6_Vhf_vcvt_Vh(a); nv = 1; break; }
        case 8: { HVX_VectorPair p = Q6_Wuh_vunpack_Vub(a); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 9: { v0 = Q6_Vh_vshuff_Vh(a); v1 = Q6_Vb_vshuff_Vb(a); nv = 2; break; }
        case 10: { HVX_VectorPair p = Q6_Wh_vshuffoe_VhVh(a, a); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 11: { HVX_VectorPair p = Q6_Whf_vcvt_Vb(a); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 12: { HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, -2); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 13: { HVX_VectorPair p = Q6_W_vshuff_VVR(a, b, -2); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 14: { HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -2); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 15: { HVX_VectorPair p = Q6_W_vshuff_VVR(a, a, -2); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 16: { v0 = Q6_Vh_vdeal_Vh(a); nv = 1; break; }
        case 18: { HVX_VectorPred p = Q6_Q_vsetq_R(64); v0 = Q6_V_vmux_QVV(p, a, b); nv = 1; break; }
        case 19: { v0 = Q6_Vhf_vcvt_VsfVsf(a, b); nv = 1; break; }
        case 20: { HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(a); v0 = Q6_V_lo_W(p); v1 = Q6_V_hi_W(p); nv = 2; break; }
        case 100:
        case 101: {
            hx_hmx_deq_tile(in, out, test == 100);
            return 1;
        }
        default: return 0;
    }
    __builtin_memcpy(out, &v0, 128u);
    if (nv > 1) __builtin_memcpy(out + 128u, &v1, 128u);
    return 1;
}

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
                if (op == 12u) {
                    status = hx_prefill_execute(bp,buf.size,a,b,c,d) ? 1u : 0u;
                } else if (op == 1u) { // dense_batch: plan@0, x@128, y@16512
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
                } else if (op == 4u) { // fused HC mix: xn@128 -> mix@65664 (+ optional inject@y2off)
                    const uint32_t xoff = 128u, yoff = 65664u;
                    uint32_t dm = 0, hc = 0, dslot = 0, uslot = 0, low = 0, dk = 0, uk = 0;
                    __builtin_memcpy(&dm, bp + 0, 4); __builtin_memcpy(&hc, bp + 4, 4);
                    __builtin_memcpy(&dslot, bp + 8, 4); __builtin_memcpy(&uslot, bp + 12, 4);
                    __builtin_memcpy(&low, bp + 16, 4); __builtin_memcpy(&dk, bp + 20, 4);
                    __builtin_memcpy(&uk, bp + 24, 4);
                    uint32_t islot = 0, irows = 0, ikind = 0, y2off = 0, magic = 0;
                    __builtin_memcpy(&islot, bp + 28, 4); __builtin_memcpy(&irows, bp + 32, 4);
                    __builtin_memcpy(&ikind, bp + 36, 4); __builtin_memcpy(&y2off, bp + 40, 4);
                    __builtin_memcpy(&magic, bp + 100, 4);
                    int old_inj = magic == 0x48434d58u;
                    int raw_noinj = magic == 0x48434d59u;
                    int raw_inj = magic == 0x48434d5au;
                    int raw = raw_noinj || raw_inj;
                    int with_inj = old_inj || raw_inj;
                    uint64_t d = (uint64_t)dm * hc;
                    uint64_t out_bytes = (raw ? d : (uint64_t)dm) * 4u;
                    int inj_ok = 1;
                    if (with_inj) {
                        if (irows != hc || ikind != 4u || islot >= HEXORA_NDENSE_MAP ||
                            !g_dense_va[islot] ||
                            (uint64_t)irows * (d / 256u) * 144u > g_dense_sz[islot] ||
                            y2off + (uint64_t)hc * 4u > buf.size || (y2off & 3u)) inj_ok = 0;
                        else if (y2off + (uint64_t)hc * 4u > yoff && y2off < yoff + out_bytes) inj_ok = 0;
                    }
                    if (dm >= 1u && dm <= 2048u && hc >= 1u && hc <= 4u && low >= 1u && low <= 512u &&
                        dslot < HEXORA_NDENSE_MAP && uslot < HEXORA_NDENSE_MAP &&
                        g_dense_va[dslot] && g_dense_va[uslot] && inj_ok &&
                        yoff + out_bytes <= buf.size && (uint64_t)xoff + d * 4u <= yoff) {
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
                            if (with_inj) {
                                if (!dense_matvec_q4k_exact_f32(g_dense_va[islot], xn,
                                        (float*)(bp + y2off), irows, (uint32_t)d)) {
                                    status = 0u;
                                    goto op4_done;
                                }
                            }
                            AEEResult r = hexora_npu_dense_matvec(0, dslot, xn, (int)d, hx_lo,
                                (int)low, low, (uint32_t)d, dk);
                            if (r == AEE_SUCCESS) {
                                float inv = 1.0f / (float)hc;
                                for (uint32_t j = 0; j < low; ++j) {
                                    float v = hx_lo[j] * inv;
                                    hx_lo[j] = hx_silu_exact(v);
                                }
                                r = hexora_npu_dense_matvec(0, uslot, hx_lo, (int)low, hx_g,
                                    (int)d, (uint32_t)d, low, uk);
                            }
                            if (r == AEE_SUCCESS) {
                                if (raw) {
                                    __builtin_memcpy(mix, hx_g, (size_t)(d * 4u));
                                    status = 1u;
                                } else {
                                    float inv = 1.0f / (float)hc;
                                    hx_hc_combine_exact(xn, hx_g, mix, dm, hc, inv);
                                    status = 1u;
                                }
                            }
op4_done: ;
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
                } else if (op == 6u) { // GDN/SSM exact layer op: a=layer, b=subcmd
                    if (bp && a < 64u) {
                        status = hx_ssm_op(a, b, bp, buf.size) ? 1u : 0u;
                    }
                } else if (op == 7u) { // exact attention layer: a=layer, b=subcmd
                    if (bp && a < 64u) {
                        status = hx_attn_op(a, b, bp, buf.size) ? 1u : 0u;
                    }
                } else if (op == 10u) { // HMX fp16 probe: a=K, b=N, c=woff, d=yoff
                    if (a >= 32u && b >= 32u && (a & 31u) == 0u && (b & 31u) == 0u &&
                        (c & 3u) == 0u && (d & 3u) == 0u && c >= 128u && d >= c &&
                        (uint64_t)c + (uint64_t)a * (uint64_t)b * 4u <= buf.size &&
                        (uint64_t)d + (uint64_t)b * 4u <= buf.size) {
                        status = hx_hmx_probe_pack_run((const float*)(bp + 128u),
                            (const float*)(bp + c), (float*)(bp + d), a, b) ? 1u : 0u;
                    }
                } else if (op == 11u) { // HVX permutation probe: a=in_len, b=test
                    const uint32_t xoff = 128u, yoff = 65664u;
                    if (a >= 256u && a <= 1024u &&
                        (uint64_t)yoff + 2048u <= buf.size &&
                        (uint64_t)xoff + (uint64_t)a <= yoff) {
                        status = hx_hvx_probe(bp + xoff, b, bp + yoff, 2048u) ? 1u : 0u;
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
                            out[4u * i + 0u] = hx_expf_exact(x);
                            out[4u * i + 1u] = (x > 0.0f) ? hx_logf_exact(x) : 0.0f;
                            out[4u * i + 2u] = 1.0f / (1.0f + hx_expf_exact(-x));
                            out[4u * i + 3u] = x / (1.0f + hx_expf_exact(-x));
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
    hx_power_init();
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









