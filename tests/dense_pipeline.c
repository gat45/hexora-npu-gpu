#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "hexora_layout.h"
#include "hexora_q8_prepare.h"
typedef uint32_t uint32;
typedef int AEEResult;
typedef int remote_handle64;
#define AEE_SUCCESS 0
#define AEE_EBADPARM 1
#define AEE_EFAILED 2
#define __QAIC_IMPL(x) x
#define HEXORA_NDENSE_MAP 3
#define HX_DMA_TEST
static uint8_t* g_dense_va[3];
static uint64_t g_dense_sz[3];
typedef struct {uint8_t*mem;} HxTransfer;
static uint8_t* pending;
static const uint8_t* source;
static unsigned size,overlaps,starts,preps;
static int fail,deny;
static int hx_open(HxTransfer*t,unsigned n){if(deny)return 0;t->mem=malloc(n);return !!t->mem;}
static void hx_close(HxTransfer*t){assert(!pending);free(t->mem);}
static void hx_start(HxTransfer*t,uint8_t*d,const uint8_t*s,unsigned n){
 assert(!pending && n<=1048576 && (d==t->mem || d==t->mem+1048576));
 pending=d;source=s;size=n;starts++;
}
static int hx_wait(HxTransfer*t){(void)t;assert(pending);memcpy(pending,source,size);pending=NULL;return 1;}
static Q8XBlock* prepare_x(const float*x,uint32 n){
 Q8XBlock*q=malloc(n/32*sizeof(*q));assert(q && dense_quantize_x(x,q,n/32));preps++;return q;
}
static int run_prepared(const uint8_t*w,const uint8_t*other,const Q8XBlock*q,float*y,float*z,
 uint32 rows,uint32 cols,int k,int offset,int bias){
 assert(!other && !z);if(pending){assert(w!=pending);overlaps++;}
 if(fail)return 0;
 for(unsigned r=0;r<rows;r++){
    int sum=0;
    for(unsigned b=0;b<cols/32;b++){
        const uint8_t*tile=w+((r/32)*(cols/32)+b)*(k?1152:640);
        for(unsigned j=0;j<32;j++){
            int v=k?tile[j*32+r%32]:((tile[(j/2)*32+r%32]>>(4*(j%2)))&15);
            sum+=(v-offset)*q[b].q[j];
        }
        if(bias)sum-=tile[576+r%32];
    }
    y[r]=(float)sum;
 }
 return 1;
}
#include "hexora_dense_batch.h"
int main(void){
 uint32 plan[]={0,1031,0,1,769,1,2,512,2};
 float x[2048],ref[2312],out[2312];
 for(int i=0;i<2048;i++)x[i]=(i%53-24)*0.003f;
 int pos=0;
 for(int i=0;i<3;i++){
    unsigned rows=plan[i*3+1];
    assert(hx_tile_bytes(rows,2048,i==2?1152:640,1,&g_dense_sz[i]));
    uint8_t*w=g_dense_va[i]=malloc(g_dense_sz[i]);
    for(size_t j=0;j<g_dense_sz[i];j++)w[j]=(uint8_t)(rand()%64);
    Q8XBlock*q=prepare_x(x,2048);
    assert(run_prepared(w,NULL,q,ref+pos,NULL,rows,2048,i==2,i==1?8:0,i==0));
    free(q);pos+=rows;
 }
 assert(preps==3);preps=0;
 assert(!hexora_npu_dense_batch(0,plan,9,x,2048,out,pos,1));
 assert(preps==1 && overlaps && starts==6 && !memcmp(ref,out,sizeof out));
 printf("outputs=%d DMA transfers=%u overlapped submissions=%u\n",pos,starts,overlaps);
 assert(!hexora_npu_dense_batch(0,plan,9,x,2048,out,pos,0) && !memcmp(ref,out,sizeof out));
 fail=1;assert(hexora_npu_dense_batch(0,plan,9,x,2048,out,pos,1)==AEE_EFAILED && !pending);
 fail=0;deny=1;assert(hexora_npu_dense_batch(0,plan,9,x,2048,out,pos,1)==AEE_EFAILED);
 assert(hexora_npu_dense_batch(0,plan,9,x,2048,out,pos-1,0)==AEE_EBADPARM);
 plan[2]=3;assert(hexora_npu_dense_batch(0,plan,9,x,2048,out,pos,0)==AEE_EBADPARM);
 for(int i=0;i<3;i++)free(g_dense_va[i]);
}
