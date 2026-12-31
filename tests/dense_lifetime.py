"""Compile the actual dense allocation/release code against a fault-injected ABI."""
from pathlib import Path
import tempfile,subprocess
root=Path(__file__).resolve().parents[1]
s=(root/"npu/hexora_npu_client.c").read_text()
a=s.index("#define HEX_DENSE_MAX")
b=s.index("static void dense_flush_range",a)
c=s.index("static float dense_f16",b)
d=s.index("// Expert file pool",c)
prefix=r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <limits.h>
#define HEX_RPCMEM_HEAP 25
#define HEX_RPCMEM_FLAGS 1
#define FASTRPC_MAP_FD_DELAYED 0
static int g_h=1,g_domain=3,live,host_live,dsp_live,fail_dsp,fail_host,fail_map;
static int hexora_client_open(void){return 0;}
static void* rpcmem_alloc2(int h,int f,size_t n){(void)h;(void)f;live++;return calloc(1,n);}
static void rpcmem_free(void*p){assert(live>0 && !host_live && !dsp_live);--live;free(p);}
static int rpcmem_to_fd(void*p){assert(p);return 1;}
static int fastrpc_mmap(int d,int f,void*p,int o,size_t n,int flags){(void)d;(void)f;(void)p;(void)o;(void)n;(void)flags;host_live++;return 0;}
static int fastrpc_munmap(int d,int f,void*p,size_t n){(void)d;(void)f;(void)p;(void)n;if(fail_host)return -1;host_live--;return 0;}
static int hexora_npu_dense_map(int h,int fd,uint64_t sz,uint32_t*slot){(void)h;(void)fd;(void)sz;if(fail_map)return -1;*slot=0;dsp_live++;return 0;}
static int hexora_npu_dense_unmap(int h,int s,uint64_t z){(void)h;(void)s;(void)z;if(fail_dsp)return -1;dsp_live--;return 0;}
static int hexora_npu_dense_matvec(int h,int s,const float*x,int c,float*y,int r,uint32_t rr,uint32_t cc,uint32_t k){(void)h;(void)s;(void)x;(void)c;(void)y;(void)r;(void)rr;(void)cc;(void)k;return 0;}
static void dense_flush_range(void*p,size_t n){(void)p;(void)n;}
"""
suffix=r"""
int main(void){
    unsigned char w[18]={0}; float x[32]={0},y[1];
    assert(hexora_client_dense_register(2,1,32,w,17)<0 && !live);
    assert(hexora_client_dense_register(2,INT_MAX,32,w,18)<0 && !live);
    for(int i=0;i<100;i++){
        int id=hexora_client_dense_register(2,1,32,w,18);
        assert(id==0 && live==1 && host_live==1 && dsp_live==1);
        assert(!hexora_client_dense_matvec(id,x,y));
        fail_dsp=1;assert(hexora_client_dense_release(id)<0 && live==1 && dsp_live==1);
        fail_dsp=0;fail_host=1;
        assert(hexora_client_dense_release(id)<0 && live==1 && !dsp_live);
        assert(hexora_client_dense_matvec(id,x,y)<0);
        fail_host=0;assert(dense_release_all() && !hexora_client_dense_count() && !live);
    }
    fail_map=1;fail_host=1;
    assert(hexora_client_dense_register(2,1,32,w,18)<0 && live==1 && !dsp_live);
    fail_host=0;assert(dense_release_all() && !live);
    puts("dense lifecycle: size validation, 100 cycles, failed DSP/host unmap, delayed cleanup PASS");
}
"""
with tempfile.TemporaryDirectory() as td:
    p=Path(td)/"test.c"
    p.write_text(prefix+s[a:b]+s[c:s.index("int hexora_client_hc_mix(",c)]+s[s.index("int hexora_client_dense_release(int handle) {",c):d]+suffix)
    subprocess.run(["cc","-O1","-Wall","-Wextra","-Werror","-fsanitize=undefined",str(p),"-o",td+"/test"],check=True)
    subprocess.run([td+"/test"],check=True)
