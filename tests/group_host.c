// Exercise the production DSP group loop with portable stand-ins for HVX and QuRT.
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include "../npu/hexora_layout.h"
#include "../npu/hexora_q8_prepare.h"
typedef uint32_t uint32;
typedef uint64_t uint64;
typedef int AEEResult;
typedef int remote_handle64;
#define __QAIC_IMPL(x) x
#define HEXORA_NDENSE_MAP 8
#define AEE_EBADPARM 1
#define AEE_EFAILED 2
#define AEE_SUCCESS 0
#define HX_GROUP_SYNC() ((void)0)
#define Q6_dccleaninva_A(x) ((void)(x))
#define qurt_mem_cache_clean(...) (++cleans)
static int cleans,preps;
static uint8_t* g_dense_va[8];
static uint64_t g_dense_sz[8];
static Q8XBlock* prepare_x(const float*x,uint32 n){
    preps++;
    Q8XBlock* q=malloc(sizeof(*q)*(n/32));
    assert(q && dense_quantize_x(x,q,n/32));return q;
}
static float silu_f32(float x){return x/(1.f+expf(-x));}
static void dot(const uint8_t*w,const Q8XBlock*q,float*y){
    for(int r=0;r<32;r++){
        int sum=0;
        for(int k=0;k<32;k++){
            unsigned byte=w[(k/2)*32+r];
            sum+=(((int)(byte>>(4*(k%2)))&15)-8)*q->q[k];
        }
        hx_q8_half scale;memcpy(&scale,&q->d_f16,2);
        y[r]=(float)sum*(float)scale*0.0625f;
    }
}
static int run_prepared(const uint8_t*w,const uint8_t*u,const Q8XBlock*q,float*y,float*z,
 uint32 r,uint32 c,int kind,int off,int bias){
    assert(r==32&&c==32&&kind==2&&off==8&&!bias);dot(w,q,y);dot(u,q,z);return 1;
}
static int dense_matvec_expert576_hvx(const uint8_t*w,const float*x,float*y,uint32 r,uint32 c){
    assert(r==32 && c==32);Q8XBlock*q=prepare_x(x,c);dot(w,q,y);free(q);return 1;
}
#include "../npu/hexora_group_dsp.h"
int main(void){
    uint8_t w[8][1728];float x[32],y[256],ref[256],gate[32],up[32];
    uint32 ids[8]={4,7,1,6,2,3,5,0};uint64 versions[8];
    srand(64);
    for(int i=0;i<8;i++){g_dense_va[i]=w[i];g_dense_sz[i]=1728;versions[i]=1;
      for(int j=0;j<1728;j++)w[i][j]=(uint8_t)rand();}
    for(int t=0;t<128;t++){
        for(int k=0;k<32;k++)x[k]=((rand()%1024)-512)/512.f;
        for(int r=0;r<8;r++){
            const uint8_t*b=w[ids[r]];
            Q8XBlock*q=prepare_x(x,32);dot(b,q,gate);dot(b+576,q,up);free(q);
            for(int j=0;j<32;j++)gate[j]=silu_f32(gate[j])*up[j];
            dense_matvec_expert576_hvx(b+1152,gate,ref+32*r,32,32);
        }
        preps=0;cleans=0;
        assert(!hexora_npu_routed_group(0,ids,8,versions,8,x,32,y,256,32,32));
        assert(!memcmp(ref,y,sizeof y) && preps==9 && cleans==1);
    }
    ids[0]=ids[1];assert(hexora_npu_routed_group(0,ids,8,versions,8,x,32,y,256,32,32)==AEE_EBADPARM);
    puts("32768 FP32 host outputs equal; Q8 preparations 16 -> 9 per group, global maintenance 8 -> 1");
}
