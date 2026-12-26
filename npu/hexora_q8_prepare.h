#ifndef HEXORA_Q8_PREPARE_H
#define HEXORA_Q8_PREPARE_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#ifdef __hexagon__
typedef __fp16 hx_q8_half;
#else
typedef _Float16 hx_q8_half;
#endif
typedef struct {
    int8_t q[32];
    int32_t sum_q;
    int32_t sum_q_lo;
    int32_t sum_q_hi;
    uint16_t d_f16;
    float sum_x;
} Q8XBlock;

static int dense_quantize_x(const float* __restrict x, Q8XBlock* qb, uint32_t nk) {
    for (uint32_t kt = 0; kt < nk; ++kt) {
        const float* xb = x + (size_t)kt * 32u;
        float amax = 0.0f;
        float sx = 0.0f;
        for (uint32_t j = 0; j < 32; ++j) {
            if (!isfinite(xb[j])) return 0;
            float a = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (a > amax) amax = a;
            sx += xb[j];
        }
        Q8XBlock* b = &qb[kt];
        if (!isfinite(sx)) return 0;
        b->sum_x = sx;
        if (!(amax > 0.0f)) {
            __builtin_memset(b->q, 0, 32);
            b->sum_q = 0; b->sum_q_lo = 0; b->sum_q_hi = 0;
            b->d_f16 = 0;
            continue;
        }
        float d = amax / 127.0f;
        float inv = 1.0f / d;
        if (!isfinite(inv)) return 0;
        int32_t slo = 0, shi = 0;
        for (uint32_t j = 0; j < 32; ++j) {
            float v = xb[j] * inv;
            int32_t qi = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            b->q[j] = (int8_t)qi;
            if (j < 16) slo += qi; else shi += qi;
        }
        b->sum_q_lo = slo; b->sum_q_hi = shi; b->sum_q = slo + shi;
        hx_q8_half h = (hx_q8_half)d;
        if (!isfinite((float)h)) return 0;
        __builtin_memcpy(&b->d_f16, &h, 2);
    }
    return 1;
}
#endif
