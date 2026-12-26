#include "q4_adaptive.h"
#include <string.h>
#include <limits.h>

#define TILE 576u
#define R 32u
/* No fast-math, reassociation or contraction: compile with -ffp-contract=off. */
static float half_le(const uint8_t *p) {
    unsigned h = (unsigned)p[0] | ((unsigned)p[1] << 8);
    uint32_t s=(uint32_t)(h>>15)<<31, e=(h>>10)&31, f=h&1023, bits;
    if (!e) {
        if (!f) bits=s;
        else { int ex=113; while (!(f&1024)) { f<<=1; --ex; }
            bits=s|((uint32_t)ex<<23)|((f&1023)<<13); }
    } else if (e==31) bits=s|0x7f800000u|(f<<13);
    else bits=s|((e+112)<<23)|(f<<13);
    float v; memcpy(&v,&bits,sizeof v); return v;
}
/* Compatibility mapping, explicitly credit MobiInfer's unpack_tile_row_4bit:
 * https://github.com/IPADS-SAI/Mobiinfer-Android/blob/974cd7620e7a67b546a79d72af76a9060b1bfe13/ggml/src/ggml-hexagon/htp-repack.cpp#L41-L50
 * Written as a reference using the public tile format, not a copied DSP kernel. */
static float repack(const uint8_t *t,size_t r,const float *x) {
    uint8_t q[16];
    for(size_t j=0;j<16;++j) {
        unsigned shift=(unsigned)(j&1)*4;
        q[j]=(uint8_t)(((t[(j/2)*32+r]>>shift)&15) |
                      (((t[(8+j/2)*32+r]>>shift)&15)<<4));
    }
    float s=0;
    for(size_t j=0;j<16;++j) {
        s+=(float)((int)(q[j]&15)-8)*x[j];
        s+=(float)((int)(q[j]>>4)-8)*x[j+16];
    }
    return 0.0f+half_le(t+512+2*r)*s;
}
static float direct(const uint8_t *t,size_t r,const float *x) {
    float s=0;
    for(size_t j=0;j<16;++j) {
        unsigned shift=(unsigned)(j&1)*4;
        s+=(float)((int)((t[(j/2)*32+r]>>shift)&15)-8)*x[j];
        s+=(float)((int)((t[(8+j/2)*32+r]>>shift)&15)-8)*x[j+16];
    }
    return 0.0f+half_le(t+512+2*r)*s;
}
/* Decode entire planes instead of one row. HVX uses 128-byte compiler
 * vectors; the host uses 16-byte vectors. memcpy handles unaligned tiles.
 * The arithmetic loop is vectorizable across independent output rows,
 * never across the sequential FP32 reductions within a row. */
#if defined(__hexagon__) && defined(__HVX__)
#define VBYTES 128
#define HX_BACKEND "hexagon-hvx-vector"
#elif defined(__GNUC__) || defined(__clang__)
#define VBYTES 16
#define HX_BACKEND "host-vector"
#else
#define HX_BACKEND "portable-scalar"
#endif
#ifdef VBYTES
typedef uint8_t hx_vu8 __attribute__((vector_size(VBYTES)));
#endif
const char *hx_q4_backend(void) { return HX_BACKEND; }
static void hybrid_tile(const uint8_t *t,const float *x,float *out) {
    uint8_t lo[512],hi[512];
#ifdef VBYTES
    hx_vu8 mask; memset(&mask,15,sizeof mask);
    for(size_t i=0;i<512;i+=VBYTES) {
        hx_vu8 v; memcpy(&v,t+i,sizeof v);
        hx_vu8 a=v&mask,b=(v>>4)&mask;
        memcpy(lo+i,&a,sizeof a); memcpy(hi+i,&b,sizeof b);
    }
#else
    for(size_t i=0;i<512;++i) { lo[i]=t[i]&15; hi[i]=t[i]>>4; }
#endif
    float sum[32]={0};
    for(size_t j=0;j<16;++j) {
        const uint8_t *p=(j&1?hi:lo)+(j/2)*32;
        const uint8_t *q=p+256;
        for(size_t r=0;r<32;++r) {
            sum[r]+=(float)((int)p[r]-8)*x[j];
            sum[r]+=(float)((int)q[r]-8)*x[j+16];
        }
    }
    for(size_t r=0;r<32;++r) out[r]+=0.0f+half_le(t+512+2*r)*sum[r];
}
int hx_q4_matvec(int mode,const uint8_t *w,size_t bytes,size_t cols,
                 size_t rows,const float *x,float *y) {
    if(!w||!x||!y||!rows||!cols||rows%R||cols%R||mode<0||mode>2) return -1;
    size_t kt=cols/R, ct=rows/R;
    if(ct>SIZE_MAX/kt || ct*kt>SIZE_MAX/TILE || rows>SIZE_MAX/sizeof(float)) return -1;
    if(bytes<ct*kt*TILE) return -1;
    if(mode==HX_HYBRID) {
        memset(y,0,rows*sizeof *y);
        for(size_t i=0;i<ct;++i)
            for(size_t k=0;k<kt;++k)
                hybrid_tile(w+(i*kt+k)*TILE,x+k*R,y+i*R);
    } else {
        for(size_t r=0;r<rows;++r) {
            float s=0;
            for(size_t k=0;k<kt;++k) {
                const uint8_t *t=w+((r/R)*kt+k)*TILE;
                s+=mode==HX_REPACK?repack(t,r%R,x+k*R):direct(t,r%R,x+k*R);
            }
            y[r]=s;
        }
    }
    return 0;
}
