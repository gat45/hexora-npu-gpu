"""Run real host encoder and DSP packet reader with a deterministic dense stub."""
from pathlib import Path
import tempfile, subprocess
root = Path(__file__).resolve().parents[1]
src = (root / "npu/hexora_npu_client.c").read_text()
client = src[src.index("int hexora_client_prefill("):src.index("#endif", src.index("int hexora_client_prefill("))]
prefix = r"""
#include <stdint.h>
#include <assert.h>
#include <string.h>
#define HX_PREFILL_DSP
#define AEE_SUCCESS 0
#define HEX_DQ_BYTES (4*1024*1024)
#define HEX_DENSE_MAX 3
typedef struct {int used,cols,rows,kind,dsp_slot;} DenseEnt;
static DenseEnt g_dense[3]={{1,32,32,3,7},{1,32,64,1,8},{1,32,64,1,9}};
static int g_h=1, packets, calls;
static uint8_t g_dqbuf[HEX_DQ_BYTES] __attribute__((aligned(128)));
static int dq_init(void){return 0;}
static int dspqueue_enabled(void){return 1;}
static int hexora_npu_dense_batch(int h,const uint32_t*p,int n,const float*x,int cols,float*y,int rows,uint32_t dma){
    assert(!h && n==9 && p[0]==7 && p[3]==8 && p[6]==9 && cols==32 && rows==160 && dma==1);
    for(int i=0;i<rows;i++)y[i]=x[i%cols]+(float)i;
    calls++;
    return 0;
}
#include "hexora_prefill.h"
static int dq_call(int op,int m,int c,int r,int dma,uint32_t size,uint8_t *rsp){
    assert(op==12 && rsp);
    packets++;
    assert(!hx_prefill_execute(g_dqbuf,size-1,m,c,r,dma));
    return !hx_prefill_execute(g_dqbuf,size,m,c,r,dma);
}
"""
suffix = r"""
int main(void){
    int handles[]={0,1,2};
    float x[32*32],y[32*160];
    for(int i=0;i<1024;i++)x[i]=(float)i;
    for(int m=2;m<=32;m++){
        assert(!hexora_client_prefill(handles,m,x,32,y,160,1));
        for(int t=0;t<m;t++)for(int j=0;j<160;j++)assert(y[t*160+j]==x[t*32+j%32]+j);
    }
    assert(calls==527 && packets==31);
    assert(hexora_client_prefill(handles,33,x,32,y,160,1));
    assert(hexora_client_prefill(handles,2,x,32,y,128,1));
    assert(hexora_client_prefill(handles,2,x,32,y,160,2));
    return 0;
}
"""
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"packet.c"
    p.write_text(prefix+client+suffix)
    subprocess.run(["cc","-I",str(root/"npu"),"-Werror","-Wall","-Wextra","-fsanitize=undefined",
                    str(p),"-o",d+"/packet"],check=True)
    subprocess.run([d+"/packet"],check=True)
    print("prefill packet: widths 2..32, layout, truncation, invalid dimensions PASS")
