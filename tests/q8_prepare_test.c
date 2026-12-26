#include "../npu/hexora_q8_prepare.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>

static void baseline_quantize(const float* __restrict x, Q8XBlock* qb, uint32_t nk) {
    for (uint32_t kt = 0; kt < nk; ++kt) {
        const float* xb = x + (size_t)kt * 32u;
        float amax = 0.0f;
        float sx = 0.0f;
        for (uint32_t j = 0; j < 32; ++j) {
            float a = xb[j] < 0.0f ? -xb[j] : xb[j];
            if (a > amax) amax = a;
            sx += xb[j];
        }
        Q8XBlock* b = &qb[kt];
        b->sum_x = sx;
        if (!(amax > 0.0f)) {
            __builtin_memset(b->q, 0, 32);
            b->sum_q = 0; b->sum_q_lo = 0; b->sum_q_hi = 0;
            b->d_f16 = 0;
            continue;
        }
        float d = amax / 127.0f;
        float inv = 1.0f / d;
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
        __builtin_memcpy(&b->d_f16, &h, 2);
    }
}


#define NK 64
static volatile int sink;
static uint32_t rng = 0x9162abd1u;
static uint32_t next(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
int main(void) {
    float x[NK*32], act[8*32];
    Q8XBlock a[NK], b[NK];
    for (unsigned iter=0; iter<2048; ++iter) {
        memset(a,0,sizeof a); memset(b,0,sizeof b);
        for (unsigned i=0;i<NK*32;++i) x[i]=(iter%17==0) ? 0.f : ((int)(next()%20001)-10000)*0.0007f;
        baseline_quantize(x,a,NK);
        assert(dense_quantize_x(x,b,NK));
        assert(memcmp(a,b,sizeof a)==0);
    }
    x[0]=NAN; assert(!dense_quantize_x(x,b,NK));
    x[0]=INFINITY; assert(!dense_quantize_x(x,b,NK));
    for(unsigned i=0;i<NK*32;++i) x[i]=((int)(next()%20001)-10000)*0.0007f;
    for(unsigned i=0;i<8*32;++i) act[i]=x[i];
    const unsigned loops=10000;
    clock_t start=clock();
    for(unsigned it=0;it<loops;++it) {
        for(unsigned j=0;j<8;++j){ baseline_quantize(x,a,NK);sink+=a[0].q[j]; }
        for(unsigned j=0;j<4;++j){ baseline_quantize(act,b,8);sink+=b[0].q[j]; }
    }
    double old=(double)(clock()-start)/CLOCKS_PER_SEC;
    start=clock();
    for(unsigned it=0;it<loops;++it) {
        assert(dense_quantize_x(x,a,NK)); for(unsigned j=0;j<8;++j)sink+=a[0].q[j];
        assert(dense_quantize_x(act,b,8)); for(unsigned j=0;j<4;++j)sink+=b[0].q[j];
    }
    double new=(double)(clock()-start)/CLOCKS_PER_SEC;
    printf("Q8 parity: %u blocks, %u activations, 0 byte differences; NaN/Inf rejected\n",2048*NK,2048*NK*32);
    printf("Q8 preparation only (host): old %.6f s new %.6f s reduction %.2f%% speedup %.2fx\n",old,new,100*(1-new/old),old/new);
    return 0;
}
