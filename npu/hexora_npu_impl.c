#include "hexora_npu.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "hexora_layout.h"

#define HVX_VMEMU(A) (*((const HVX_UVector *)(A)))

int __QAIC_IMPL(hexora_npu_open)(const char* uri, remote_handle64* h) {
    (void)uri; *h = (remote_handle64)0x48584e50ULL; return 0;
}
int __QAIC_IMPL(hexora_npu_close)(remote_handle64 h) { (void)h; return 0; }
AEEResult __QAIC_IMPL(hexora_npu_ping)(remote_handle64 h, uint32 value, uint32* out_value) {
    (void)h; if (!out_value) return AEE_EBADPARM; *out_value = value + 1u; return AEE_SUCCESS;
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t o;
    if (e == 0) {
        if (m == 0) { o = s; }
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= 0x3ffu;
            o = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        o = s | 0x7f800000u | (m << 13);
    } else {
        o = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    __builtin_memcpy(&f, &o, 4);
    return f;
}

/* A raw 576-byte tile ends after exactly 64 scale bytes. */
static inline HVX_Vector hx_load_scale64(const uint8_t *p) {
    HVX_Vector v = Q6_V_vzero();
    memcpy(&v, p, 64);
    return v;
}

static void matmul_scalar(const float* __restrict a, const float* __restrict b,
                          float* __restrict res, uint32 m, uint32 n, uint32 k) {
    for (uint32 i = 0; i < m; ++i) {
        float* __restrict ri = res + (size_t)i * n;
        const float* __restrict ai = a + (size_t)i * k;
        for (uint32 j = 0; j < n; ++j) ri[j] = 0.0f;
        for (uint32 l = 0; l < k; ++l) {
            const float av = ai[l];
            const float* __restrict bl = b + (size_t)l * n;
            for (uint32 j = 0; j < n; ++j) ri[j] += av * bl[j];
        }
    }
}

AEEResult __QAIC_IMPL(hexora_npu_matmul)(remote_handle64 h, const float* a, int aLen,
                                         const float* b, int bLen, float* res, int resLen,
                                         uint32 m, uint32 n, uint32 k) {
    (void)h;
    if (!a || !b || !res) return AEE_EBADPARM;
    if (aLen < (int)(m * k) || bLen < (int)(k * n) || resLen < (int)(m * n)) return AEE_EBADPARM;
    matmul_scalar(a, b, res, m, n, k);
    return AEE_SUCCESS;
}

/* hexagon-tiled-v1 Q4_0: [col_tile][k_tile][576B tile]
   576B = 16 planes x 32 bytes + 32 f16 scales.
   For row r (0..31), plane p byte b gives weights 2p (low nibble-8) and 2p+1 (high nibble-8),
   scaled by the row scale d[r]. */
__attribute__((noinline))
static void tiled_matvec_scalar(const uint8_t* __restrict W, const float* __restrict x,
                                float* __restrict y, uint32 ne0, uint32 ne1) {
    uint32 nk = ne0 >> 5;
    for (uint32 row = 0; row < ne1; ++row) {
        uint32 ct = row >> 5, r = row & 31u;
        float acc = 0.0f;
        for (uint32 kt = 0; kt < nk; ++kt) {
            const uint8_t* tile = W + ((size_t)ct * nk + kt) * 576u;
            uint16_t hb = (uint16_t)tile[512 + 2 * r] | ((uint16_t)tile[513 + 2 * r] << 8);
            float d = f16_to_f32(hb);
            const float* xb = x + (size_t)kt * 32u;
            float s = 0.0f;
            for (uint32 j = 0; j < 16; ++j) {
                unsigned shift = 4u * (j & 1u);
                s += (float)((int)((tile[(j/2)*32u+r] >> shift) & 15u)-8) * xb[j];
                s += (float)((int)((tile[(8u+j/2)*32u+r] >> shift) & 15u)-8) * xb[j+16];
            }
            acc += d * s;
        }
        y[row] = acc;
    }
}

/* HVX kernel.  HVX conversions are word-lane oriented:
   Q6_Whf_vcvt_Vb(128 bytes) -> hlo=[b0,b1,b4,b5,...], hhi=[b2,b3,b6,b7,...];
   Q6_Vh_vshuff_Vh(v) = [v0,v32,v1,v33,...]; then Q6_Wsf_vcvt_Vhf(sh)
   lo = v[0..31], hi = v[32..63] as f32.  Combining these gives, for the four
   32-byte planes in a 128-byte chunk, pattern-A rows (0,1,4,5,...) and
   pattern-B rows (2,3,6,7,...) in two 16-lane halves of four vectors.  We
   accumulate those (x split across the two halves by vmux) and finish the 32
   rows per column tile with the per-row scales. */
/* HVX kernel (v81): nibble plane bytes -> f16 with Q6_Whf_vcvt_Vb, then
   half*half -> f32 accumulate with Q6_Wsf_vmpyacc_WsfVhfVhf.
   The byte conversion maps positions 4t,4t+1 into the low half and 4t+2,4t+3
   into the high half of the pair, so with a 16-lane repeating x multiplier
   (one per plane group) four accumulator pairs cover pattern-A rows
   (0,1,4,5,...) and pattern-B rows (2,3,6,7,...) of all 16 planes.
   The row scales and the small lane fold are done once per k-tile. */
__attribute__((noinline))
static int tiled_matvec_hvx_f32(const uint8_t* __restrict W, const float* __restrict x,
                            float* __restrict y, uint32 ne0, uint32 ne1) {
    if ((ne0 & 31u) || (ne1 & 31u)) return 0;
    uint32 nk = ne0 >> 5;
    HVX_Vector vmask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    HVX_Vector v8 = Q6_Vb_vsplat_R(8);
    HVX_VectorPred p16 = Q6_Q_vsetq_R(64);
    for (uint32 ct = 0; ct < (ne1 >> 5); ++ct) {
        float __attribute__((aligned(128))) yrow[32];
        for (int r = 0; r < 32; ++r) yrow[r] = 0.0f;
        for (uint32 kt = 0; kt < nk; ++kt) {
            const uint8_t* tile = W + ((size_t)ct * nk + kt) * 576u;
            const float* xb = x + (size_t)kt * 32u;
            HVX_Vector accA = Q6_V_vsplat_R(0);
            HVX_Vector accB = Q6_V_vsplat_R(0);
            for (uint32 chunk = 0; chunk < 4; ++chunk) {
                HVX_Vector b = HVX_VMEMU(tile + chunk * 128u);
                HVX_Vector lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(b, vmask0f), v8);
                HVX_Vector hi = Q6_Vub_vlsr_VubR(b, 4);
                hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(hi, vmask0f), v8);
                HVX_VectorPair P = Q6_Whf_vcvt_Vb(lo);
                HVX_VectorPair Q = Q6_Whf_vcvt_Vb(hi);
                HVX_VectorPair PA = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(Q6_V_lo_W(P)));
                HVX_VectorPair PB = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(Q6_V_hi_W(P)));
                HVX_VectorPair QA = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q)));
                HVX_VectorPair QB = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(Q6_V_hi_W(Q)));
                uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
                __builtin_memcpy(&r0, &xb[8 * chunk + 0], 4);
                __builtin_memcpy(&r1, &xb[8 * chunk + 1], 4);
                __builtin_memcpy(&r2, &xb[8 * chunk + 2], 4);
                __builtin_memcpy(&r3, &xb[8 * chunk + 3], 4);
                __builtin_memcpy(&r4, &xb[8 * chunk + 4], 4);
                __builtin_memcpy(&r5, &xb[8 * chunk + 5], 4);
                __builtin_memcpy(&r6, &xb[8 * chunk + 6], 4);
                __builtin_memcpy(&r7, &xb[8 * chunk + 7], 4);
                HVX_Vector xA01 = Q6_V_vmux_QVV(p16, Q6_V_vsplat_R(r0), Q6_V_vsplat_R(r2));
                HVX_Vector xA23 = Q6_V_vmux_QVV(p16, Q6_V_vsplat_R(r4), Q6_V_vsplat_R(r6));
                HVX_Vector xB01 = Q6_V_vmux_QVV(p16, Q6_V_vsplat_R(r1), Q6_V_vsplat_R(r3));
                HVX_Vector xB23 = Q6_V_vmux_QVV(p16, Q6_V_vsplat_R(r5), Q6_V_vsplat_R(r7));
                accA = Q6_Vsf_vadd_VsfVsf(accA, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(PA), xA01));
                accA = Q6_Vsf_vadd_VsfVsf(accA, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(PA), xA23));
                accA = Q6_Vsf_vadd_VsfVsf(accA, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(QA), xB01));
                accA = Q6_Vsf_vadd_VsfVsf(accA, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(QA), xB23));
                accB = Q6_Vsf_vadd_VsfVsf(accB, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(PB), xA01));
                accB = Q6_Vsf_vadd_VsfVsf(accB, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(PB), xA23));
                accB = Q6_Vsf_vadd_VsfVsf(accB, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(QB), xB01));
                accB = Q6_Vsf_vadd_VsfVsf(accB, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(QB), xB23));
            }
            float __attribute__((aligned(128))) araw[32], braw[32], d[32];
            *(HVX_Vector *)araw = accA;
            *(HVX_Vector *)braw = accB;
            HVX_Vector hs = hx_load_scale64(tile + 512u);
            HVX_VectorPair ds = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(hs));
            *(HVX_Vector *)d = Q6_V_lo_W(ds);
            for (uint32 a = 0; a < 16; ++a) {
                uint32 r = (a >> 1) * 4u + (a & 1u);
                yrow[r] += (araw[a] + araw[16 + a]) * d[r];
            }
            for (uint32 b = 0; b < 16; ++b) {
                uint32 r = (b >> 1) * 4u + 2u + (b & 1u);
                yrow[r] += (braw[b] + braw[16 + b]) * d[r];
            }
        }
        __builtin_memcpy(y + (size_t)ct * 32u, yrow, 32 * sizeof(float));
    }
    return 1;
}
/* Fast Q4_0 tiled matvec (int8 compact activations + vrmpy), inspired by the
   public MobiInfer kernel design (historical helper adaptation documented):
   - activation row quantized per 32-block to int8 q[j] with f32 scale d
     (stored as f16) and sum_q;
   - each 128-byte tile chunk holds 4 planes = 8 weights/row; unpack to bytes
     (unsigned 0..15) gives 32 lanes (rows) x 4 weights per word;
   - Q6_Vw_vrmpy_VubRb dots 32 words with the same 4 q bytes per instruction
     (signed q), 8 vrmpyacc per tile cover the 32 k values of the tile;
   - subtract 8*sum_q, widen to f32, multiply by row scale (f16) * d (f16)
     via Wsf_vmpy_VhfVhf, accumulate the 32 output rows in one vector across kt.
   No scalar finalize per tile. */
typedef struct {
    int8_t q[32];
    int32_t sum_q;
    uint16_t d_f16;
} Q8Block;

/* Byte-lane contract: use a compiler shuffle of four planes rather than
 * the previously adapted sequence of HVX unpack/interleave intrinsics. */
static inline HVX_VectorPair hx_unpack_row_words(HVX_Vector source) {
    HVX_Vector first, second;
    hx_unpack_four_planes(&source, &first, &second);
    return Q6_W_vcombine_VV(second, first);
}

__attribute__((noinline))
static int tiled_matvec_hvx_q8(const uint8_t* __restrict W, const float* __restrict x,
                               float* __restrict y, uint32 ne0, uint32 ne1) {
    if ((ne0 & 31u) || (ne1 & 31u)) return 0;
    uint32 nk = ne0 >> 5, nct = ne1 >> 5;
    if (nk == 0) return 0;
    Q8Block* qb = (Q8Block*)malloc((size_t)nk * sizeof(Q8Block));
    if (!qb) return 0;
    for (uint32 kt = 0; kt < nk; ++kt) {
        const float* xb = x + (size_t)kt * 32u;
        float amax = 0.0f;
        for (uint32 j = 0; j < 32; ++j) {
            float a = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (a > amax) amax = a;
        }
        Q8Block* b = &qb[kt];
        if (!(amax > 0.0f)) {
            __builtin_memset(b->q, 0, 32);
            b->sum_q = 0;
            b->d_f16 = 0;
            continue;
        }
        float d = amax / 127.0f;
        float inv = 1.0f / d;
        int32_t sum = 0;
        for (uint32 j = 0; j < 32; ++j) {
            float v = xb[j] * inv;
            int32_t qi = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            b->q[j] = (int8_t)qi;
            sum += qi;
        }
        b->sum_q = sum;
        __fp16 h = (__fp16)d;
        __builtin_memcpy(&b->d_f16, &h, 2);
    }
    for (uint32 ct = 0; ct < nct; ++ct) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const uint8_t* tile = W + ((size_t)ct * nk + kt) * 576u;
            HVX_Vector v0 = HVX_VMEMU(tile + 0u);
            HVX_Vector v1 = HVX_VMEMU(tile + 128u);
            HVX_Vector v2 = HVX_VMEMU(tile + 256u);
            HVX_Vector v3 = HVX_VMEMU(tile + 384u);
            HVX_VectorPair w0 = hx_unpack_row_words(v0);
            HVX_VectorPair w1 = hx_unpack_row_words(v1);
            HVX_VectorPair w2 = hx_unpack_row_words(v2);
            HVX_VectorPair w3 = hx_unpack_row_words(v3);
            int32_t a0, b0, a1, b1, a2, b2, a3, b3;
            const int8_t* q = qb[kt].q;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&b0, q + 4, 4);
            __builtin_memcpy(&a1, q + 8, 4);  __builtin_memcpy(&b1, q + 12, 4);
            __builtin_memcpy(&a2, q + 16, 4); __builtin_memcpy(&b2, q + 20, 4);
            __builtin_memcpy(&a3, q + 24, 4); __builtin_memcpy(&b3, q + 28, 4);
            HVX_Vector vs = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(w0), a0);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w0), b0);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_lo_W(w1), a1);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w1), b1);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_lo_W(w2), a2);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w2), b2);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_lo_W(w3), a3);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w3), b3);
            vs = Q6_Vw_vsub_VwVw(vs, Q6_V_vsplat_R(qb[kt].sum_q * 8));
            HVX_Vector vf = Q6_Vsf_equals_Vw(vs);
            HVX_Vector sc = hx_load_scale64(tile + 512u);
            HVX_Vector sc_even = Q6_Vh_vshuff_Vh(sc);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            HVX_Vector scale = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(sc_even, dsc));
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(vf, scale));
        }
        float __attribute__((aligned(128))) out[32];
        *(HVX_Vector *)out = acc;
        __builtin_memcpy(y + (size_t)ct * 32u, out, 32 * sizeof(float));
    }
    free(qb);
    return 1;
}

static void tiled_matvec(const uint8_t* W, const float* x, float* y, uint32 ne0, uint32 ne1) {
    if (!tiled_matvec_hvx_q8(W, x, y, ne0, ne1)) {
        if (!tiled_matvec_hvx_f32(W, x, y, ne0, ne1)) tiled_matvec_scalar(W, x, y, ne0, ne1);
    }
}

AEEResult __QAIC_IMPL(hexora_npu_tiled_matvec)(remote_handle64 h, const uint8* w, int wLen,
                                               const float* x, int xLen, float* y, int yLen,
                                               uint32 ne0, uint32 ne1) {
    (void)h;
    uint64_t bpt;
    if (!w || !x || !y || ne1 % 32 || !hx_tile_bytes(ne1, ne0, 576, 1, &bpt)) return AEE_EBADPARM;
    if (wLen < 0 || xLen < 0 || yLen < 0 || (uint64_t)wLen < bpt || (uint32_t)xLen < ne0 || (uint32_t)yLen < ne1) return AEE_EBADPARM;
    tiled_matvec(w, x, y, ne0, ne1);
    return AEE_SUCCESS;
}

static float silu_f32(float v) { return v / (1.0f + __builtin_expf(-v)); }

AEEResult __QAIC_IMPL(hexora_npu_tiled_ffn)(remote_handle64 h, const uint8* w, int wLen,
                                            const float* x, int xLen, float* y, int yLen,
                                            uint32 embd, uint32 ff) {
    (void)h;
    uint64_t bpt;
    if (ff % 32 || !hx_tile_bytes(ff, embd, 576, 1, &bpt)) return AEE_EBADPARM;
    if (!w || !x || !y) return AEE_EBADPARM;
    if (wLen < 0 || xLen < 0 || yLen < 0 || bpt > (uint64_t)wLen / 3u || (uint32_t)xLen < embd || (uint32_t)yLen < embd) return AEE_EBADPARM;
    float* gate = (float*)malloc((size_t)ff * sizeof(float));
    float* up = (float*)malloc((size_t)ff * sizeof(float));
    float* act = (float*)malloc((size_t)ff * sizeof(float));
    if (!gate || !up || !act) { free(gate); free(up); free(act); return AEE_ENOMEMORY; }
    tiled_matvec(w, x, gate, embd, ff);
    tiled_matvec(w + bpt, x, up, embd, ff);
    for (uint32 i = 0; i < ff; ++i) act[i] = silu_f32(gate[i]) * up[i];
    tiled_matvec(w + 2u * bpt, act, y, ff, embd);
    free(gate); free(up); free(act);
    return AEE_SUCCESS;
}

AEEResult __QAIC_IMPL(hexora_npu_hvx_probe)(remote_handle64 h, const uint32* inp, int inpLen, uint32* outp, int outpLen) {
    (void)h;
    if (!inp || !outp || inpLen < 32 || outpLen < 128) return AEE_EBADPARM;
    float __attribute__((aligned(128))) tab[32];
    __builtin_memcpy(tab, inp, 128);
    int32_t __attribute__((aligned(128))) off[32];
    for (int i = 0; i < 32; ++i) off[i] = 4 * ((i + 5) % 32);
    HVX_Vector voff = *(HVX_Vector *)off;
    for (int mu = 0; mu < 4; ++mu) {
        HVX_Vector out = Q6_V_vzero();
        Q6_vgather_ARMVw(&out, (size_t)tab, (uint32_t)mu, voff);
        __builtin_memcpy(outp + 32 * mu, &out, 128);
    }
    return AEE_SUCCESS;
}
AEEResult __QAIC_IMPL(hexora_npu_tiled_ffn_rep)(remote_handle64 h, const uint8* w, int wLen,
                                               const float* x, int xLen, float* y, int yLen,
                                               uint32 embd, uint32 ff, uint32 iters) {
    (void)h;
    uint64_t bpt;
    if (ff % 32 || !hx_tile_bytes(ff, embd, 576, 1, &bpt)) return AEE_EBADPARM;
    if (!w || !x || !y || iters == 0) return AEE_EBADPARM;
    if (wLen < 0 || xLen < 0 || yLen < 0 || bpt > (uint64_t)wLen / 3u || (uint32_t)xLen < embd || (uint32_t)yLen < embd) return AEE_EBADPARM;
    float* gate = (float*)malloc((size_t)ff * sizeof(float));
    float* up = (float*)malloc((size_t)ff * sizeof(float));
    float* act = (float*)malloc((size_t)ff * sizeof(float));
    if (!gate || !up || !act) { free(gate); free(up); free(act); return AEE_ENOMEMORY; }
    for (uint32 it = 0; it < iters; ++it) {
        tiled_matvec(w, x, gate, embd, ff);
        tiled_matvec(w + bpt, x, up, embd, ff);
        for (uint32 i = 0; i < ff; ++i) act[i] = silu_f32(gate[i]) * up[i];
        tiled_matvec(w + 2u * bpt, act, y, ff, embd);
    }
    free(gate); free(up); free(act);
    return AEE_SUCCESS;
}












#define HEXORA_NSLAB 16
static uint8_t* g_slab_raw[HEXORA_NSLAB];
static uint8_t* g_slab_w[HEXORA_NSLAB];
static uint32_t g_slab_tiles[HEXORA_NSLAB];

/* Same Q8/vrmpy kernel on host-prepadded 640-byte aligned tiles
   (512 nibble bytes + 64 scale bytes at +512 + 64 zero padding). */
__attribute__((noinline))
static int tiled_matvec_hvx_q8_padded(const uint8_t* __restrict W, const float* __restrict x,
                                      float* __restrict y, uint32 ne0, uint32 ne1) {
    if ((ne0 & 31u) || (ne1 & 31u)) return 0;
    uint32 nk = ne0 >> 5, nct = ne1 >> 5;
    if (nk == 0) return 0;
    Q8Block* qb = (Q8Block*)malloc((size_t)nk * sizeof(Q8Block));
    if (!qb) return 0;
    for (uint32 kt = 0; kt < nk; ++kt) {
        const float* xb = x + (size_t)kt * 32u;
        float amax = 0.0f;
        for (uint32 j = 0; j < 32; ++j) {
            float a = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (a > amax) amax = a;
        }
        Q8Block* b = &qb[kt];
        if (!(amax > 0.0f)) {
            __builtin_memset(b->q, 0, 32);
            b->sum_q = 0;
            b->d_f16 = 0;
            continue;
        }
        float d = amax / 127.0f;
        float inv = 1.0f / d;
        int32_t sum = 0;
        for (uint32 j = 0; j < 32; ++j) {
            float v = xb[j] * inv;
            int32_t qi = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            b->q[j] = (int8_t)qi;
            sum += qi;
        }
        b->sum_q = sum;
        __fp16 h = (__fp16)d;
        __builtin_memcpy(&b->d_f16, &h, 2);
    }
    for (uint32 ct = 0; ct < nct; ++ct) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32 kt = 0; kt < nk; ++kt) {
            const uint8_t* tile = W + ((size_t)ct * nk + kt) * 640u;
            HVX_Vector v0 = *(const HVX_Vector *)(tile + 0u);
            HVX_Vector v1 = *(const HVX_Vector *)(tile + 128u);
            HVX_Vector v2 = *(const HVX_Vector *)(tile + 256u);
            HVX_Vector v3 = *(const HVX_Vector *)(tile + 384u);
            HVX_VectorPair w0 = hx_unpack_row_words(v0);
            HVX_VectorPair w1 = hx_unpack_row_words(v1);
            HVX_VectorPair w2 = hx_unpack_row_words(v2);
            HVX_VectorPair w3 = hx_unpack_row_words(v3);
            int32_t a0, b0, a1, b1, a2, b2, a3, b3;
            const int8_t* q = qb[kt].q;
            __builtin_memcpy(&a0, q + 0, 4);  __builtin_memcpy(&b0, q + 4, 4);
            __builtin_memcpy(&a1, q + 8, 4);  __builtin_memcpy(&b1, q + 12, 4);
            __builtin_memcpy(&a2, q + 16, 4); __builtin_memcpy(&b2, q + 20, 4);
            __builtin_memcpy(&a3, q + 24, 4); __builtin_memcpy(&b3, q + 28, 4);
            HVX_Vector vs = Q6_Vw_vrmpy_VubRb(Q6_V_lo_W(w0), a0);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w0), b0);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_lo_W(w1), a1);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w1), b1);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_lo_W(w2), a2);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w2), b2);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_lo_W(w3), a3);
            vs = Q6_Vw_vrmpyacc_VwVubRb(vs, Q6_V_hi_W(w3), b3);
            vs = Q6_Vw_vsub_VwVw(vs, Q6_V_vsplat_R(qb[kt].sum_q * 8));
            HVX_Vector vf = Q6_Vsf_equals_Vw(vs);
            HVX_Vector sc = *(const HVX_Vector *)(tile + 512u);
            HVX_Vector sc_even = Q6_Vh_vshuff_Vh(sc);
            HVX_Vector dsc = Q6_Vh_vsplat_R((int32_t)qb[kt].d_f16);
            HVX_Vector scale = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(sc_even, dsc));
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(vf, scale));
        }
        float __attribute__((aligned(128))) out[32];
        *(HVX_Vector *)out = acc;
        __builtin_memcpy(y + (size_t)ct * 32u, out, 32 * sizeof(float));
    }
    free(qb);
    return 1;
}

AEEResult __QAIC_IMPL(hexora_npu_slab_upload)(remote_handle64 h, const uint8* w, int wLen,
                                              uint32 slot, uint32 ntiles) {
    (void)h;
    if (!w || slot >= HEXORA_NSLAB || ntiles == 0) return AEE_EBADPARM;
    if (wLen < (int)((uint64_t)ntiles * 640u)) return AEE_EBADPARM;
    if (g_slab_raw[slot]) {
        free(g_slab_raw[slot]);
        g_slab_raw[slot] = 0; g_slab_w[slot] = 0; g_slab_tiles[slot] = 0;
    }
    uint8_t* raw = (uint8_t*)malloc((size_t)ntiles * 640u + 128u);
    if (!raw) return AEE_ENOMEMORY;
    uint8_t* al = (uint8_t*)(((uintptr_t)raw + 127u) & ~(uintptr_t)127u);
    __builtin_memcpy(al, w, (size_t)ntiles * 640u);
    g_slab_raw[slot] = raw;
    g_slab_w[slot] = al;
    g_slab_tiles[slot] = ntiles;
    return AEE_SUCCESS;
}

AEEResult __QAIC_IMPL(hexora_npu_slab_free)(remote_handle64 h, uint32 slot) {
    (void)h;
    if (slot >= HEXORA_NSLAB) return AEE_EBADPARM;
    if (g_slab_raw[slot]) {
        free(g_slab_raw[slot]);
        g_slab_raw[slot] = 0; g_slab_w[slot] = 0; g_slab_tiles[slot] = 0;
    }
    return AEE_SUCCESS;
}

AEEResult __QAIC_IMPL(hexora_npu_slab_ffn)(remote_handle64 h, uint32 slot, const float* x,
                                           int xLen, float* y, int yLen, uint32 embd, uint32 ff) {
    (void)h;
    if (slot >= HEXORA_NSLAB || !g_slab_w[slot] || !x || !y) return AEE_EBADPARM;
    if (embd == 0 || ff == 0 || (embd & 31u) || (ff & 31u)) return AEE_EBADPARM;
    uint64_t bpt_tiles = (uint64_t)(embd >> 5) * (ff >> 5);
    if ((uint64_t)g_slab_tiles[slot] != 3u * bpt_tiles) return AEE_EBADPARM;
    if (xLen < (int)embd || yLen < (int)embd) return AEE_EBADPARM;
    float* gate = (float*)malloc((size_t)ff * sizeof(float));
    float* up = (float*)malloc((size_t)ff * sizeof(float));
    float* act = (float*)malloc((size_t)ff * sizeof(float));
    if (!gate || !up || !act) { free(gate); free(up); free(act); return AEE_ENOMEMORY; }
    const uint8_t* W = g_slab_w[slot];
    int ok = tiled_matvec_hvx_q8_padded(W, x, gate, embd, ff)
          && tiled_matvec_hvx_q8_padded(W + bpt_tiles * 640u, x, up, embd, ff);
    if (ok) {
        for (uint32 i = 0; i < ff; ++i) act[i] = silu_f32(gate[i]) * up[i];
        ok = tiled_matvec_hvx_q8_padded(W + 2u * bpt_tiles * 640u, act, y, ff, embd);
    }
    free(gate); free(up); free(act);
    return ok ? AEE_SUCCESS : AEE_EFAILED;
}

#include "hexora_dense_impl.c"
