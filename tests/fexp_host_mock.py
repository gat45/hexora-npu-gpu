#!/usr/bin/env python3
"""Exercise actual expert-cache policy with real files and mock FastRPC/DSP."""
from pathlib import Path
import tempfile
import subprocess
root=Path(__file__).resolve().parents[1]
src=(root/"npu/hexora_npu_client.c").read_text()
section=src[src.index("#define HEX_FEXP_POOL"):]
prefix=r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
#include <sys/stat.h>
#include <assert.h>
#include <time.h>
#define HEX_DENSE_MAX 1
typedef struct { int used,cols,rows; } DenseEnt;
static DenseEnt g_dense[1] __attribute__((unused));
static inline uint64_t dq_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
#define HEX_RPCMEM_HEAP 25
#define HEX_RPCMEM_FLAGS 1
#define FASTRPC_MAP_FD_DELAYED 0
static int g_h=1,g_domain=3;
static unsigned char* mapping[1024]; static int next_slot=0, fail_dsp, fail_host; static unsigned writes[1024];
static int hexora_client_open(void){g_h=1;return 0;}
static void* rpcmem_alloc2(int h,int f,size_t n){(void)h;(void)f;return aligned_alloc(4096,n);}
static void rpcmem_free(void*p){free(p);}
static int rpcmem_to_fd(void*p){ for(int i=0;i<1024;i++) if(!mapping[i]){mapping[i]=p;writes[i]=0;next_slot++;return i;}abort(); }
static int fastrpc_mmap(int d,int f,void*p,int o,size_t n,int flags){(void)d;(void)f;(void)p;(void)o;(void)n;(void)flags;return 0;}
static int fastrpc_munmap(int d,int f,void*p,size_t n){(void)d;(void)n;assert(mapping[f]==p);if(fail_host)return -1;mapping[f]=NULL;return 0;}
static int hexora_npu_dense_map_nc(int h,int fd,uint64_t sz,uint32_t*slot){(void)h;(void)sz;*slot=fd;return 0;}
static int hexora_npu_dense_unmap(int h,int s,uint64_t z){(void)h;(void)s;(void)z;return fail_dsp?-1:0;}
static int hexora_npu_dense_ffn576(int h,int s,const float*x,int e,float*y,int el,uint32_t ee,uint32_t ff){(void)h;(void)x;(void)e;(void)el;(void)ee;(void)ff;y[0]=mapping[s][0];return 0;}
static void dense_flush_range(void*p,size_t n){(void)n;for(int i=0;i<1024;i++)if(mapping[i]==p){writes[i]++;return;}/* pre-map flush: buffer not published yet */}
"""
suffix=r"""int main(void){
 char name[]="/tmp/hx-cache-test-XXXXXX";int fd=mkstemp(name);assert(fd>=0);
 unsigned char w[1728];float x[32]={0},y[32]={0};
 for(int i=0;i<3;i++){memset(w,10+i,sizeof w);assert(write(fd,w,sizeof w)==sizeof w);}
 setenv("HEXORA_FEXP_SLOTS","2",1);
 assert(!hexora_client_expert_file_ffn(name,0,sizeof w,x,32,32,y)&&y[0]==10);
 assert(!hexora_client_expert_file_ffn(name,0,sizeof w,x,32,32,y)&&y[0]==10);
 assert(!hexora_client_expert_file_ffn(name,1728,sizeof w,x,32,32,y)&&y[0]==11);
 assert(!hexora_client_expert_file_ffn(name,3456,sizeof w,x,32,32,y)&&y[0]==12);
 assert(!hexora_client_expert_file_ffn(name,0,sizeof w,x,32,32,y)&&y[0]==10);
 assert(fexp_hits==1&&fexp_misses==4&&fexp_bytes==4*sizeof w);
 memset(w,33,sizeof w);assert(pwrite(fd,w,sizeof w,0)==sizeof w);
 assert(!hexora_client_expert_file_ffn(name,0,sizeof w,x,32,32,y)&&y[0]==33);
 assert(fexp_hits==1&&fexp_misses==5&&fexp_bytes==5*sizeof w);
 assert(hexora_client_expert_file_ffn(name,9000,sizeof w,x,32,32,y)!=0);
 fexp_release_all();assert(fexp_capacity==-1);
 unsetenv("HEXORA_FEXP_SLOTS");
 assert(!hexora_client_expert_file_ffn(name,0,sizeof w,x,32,32,y)&&y[0]==33);
 assert(!hexora_client_expert_file_ffn(name,0,sizeof w,x,32,32,y)&&y[0]==33);
 assert(fexp_hits==0&&fexp_misses==2);
 fail_dsp=1;
 assert(hexora_client_expert_file_ffn(name,1728,sizeof w,x,32,32,y)==-8);
 assert(g_fexp[0].used==1 && !g_fexp[0].valid);
 fail_dsp=0;fail_host=1;
 assert(hexora_client_expert_file_ffn(name,1728,sizeof w,x,32,32,y)==-8);
 assert(g_fexp[0].used==2 && !g_fexp[0].valid);
 fail_host=0;
 assert(!hexora_client_expert_file_ffn(name,1728,sizeof w,x,32,32,y)&&y[0]==11);
 fexp_release_all();close(fd);unlink(name);
 puts("LRU host mock: hit, eviction, changed file, range rejection, default disabled, cleanup: PASS");return 0;
}
"""
with tempfile.TemporaryDirectory(prefix="hx-cache-") as tmp:
    test=Path(tmp)/"test.c"; binary=Path(tmp)/"test"
    test.write_text(prefix+section+suffix)
    subprocess.run(["cc","-O1","-g","-fsanitize=undefined","-std=c11","-Wall","-Wextra","-Werror",str(test),"-o",str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
