"""Compile the actual host queue path with a fault-injected SDK ABI."""
from pathlib import Path
import tempfile
import subprocess

source = (Path(__file__).resolve().parents[1] / "npu/hexora_npu_client.c").read_text()
globals_code = source[source.index("static remote_handle64 g_h"):source.index("int hexora_client_open(void)")]
queue_code = source[source.index("static int dq_shutdown(void);"):source.index("int hexora_client_close(void)")]
prefix = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <unistd.h>
#include <time.h>
typedef uint64_t remote_handle64;
typedef void *dspqueue_t;
#define CDSP_DOMAIN_ID 3
#define HEX_RPCMEM_HEAP 25
#define HEX_RPCMEM_FLAGS 1
#define HEX_DQ_BYTES (4u * 1024u * 1024u)
#define FASTRPC_MAP_FD 0
#define DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER 1
#define DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT 2
struct dspqueue_buffer {uint32_t fd,size,offset,flags;void *ptr;};
static int running,mapped,allocated,stop_fail,status_fail,unmap_fail,close_fail,alloc_fail;
static int block_calls,poll_calls,empty,read_fail,bad_seq,write_fail;
static uint32_t reply_len=192; static uint64_t seq;
static int hexora_client_open(void){return -1;}
static int dspqueue_create(int d,int a,int b,int c,void *x,void *y,void *z,dspqueue_t *q){*q=(void*)1;return 0;}
static int dspqueue_export(dspqueue_t q,uint64_t *id){*id=1;return 0;}
static int hexora_npu_queue_start(remote_handle64 h,uint64_t id){running=1;return 0;}
static int hexora_npu_queue_stop(remote_handle64 h){if(stop_fail)return -1;running=0;return 0;}
static int hexora_npu_queue_status(remote_handle64 h,uint32_t *msgs,int32_t *rc,uint32_t *run){if(status_fail)return -1;*run=running;return 0;}
static int dspqueue_close(dspqueue_t q){assert(!running);return close_fail?-1:0;}
static void* rpcmem_alloc2(int h,int f,size_t n){if(alloc_fail)return NULL;allocated++;return calloc(1,n);}
static void rpcmem_free(void *p){assert(!running&&!mapped&&allocated==1);allocated--;free(p);}
static int rpcmem_to_fd(void*p){return 9;}
static int fastrpc_mmap(int d,int fd,void*p,int off,size_t n,int flags){mapped=1;return 0;}
static int fastrpc_munmap(int d,int fd,void*p,size_t n){assert(!running&&mapped);if(unmap_fail)return -1;mapped=0;return 0;}
static int dspqueue_write(dspqueue_t q,int f,int n,struct dspqueue_buffer*b,size_t len,uint8_t*m,int t){memcpy(&seq,m,8);return write_fail?-1:0;}
static int read_reply(uint32_t *len,uint8_t *m){if(read_fail)return 0x204;memset(m,0,192);uint64_t s=seq+bad_seq;uint32_t status=1;memcpy(m,&s,8);memcpy(m+24,&status,4);*len=reply_len;return 0;}
static int dspqueue_read_noblock(dspqueue_t q,uint32_t*f,int max,uint32_t*n,struct dspqueue_buffer*b,size_t cap,uint32_t*len,uint8_t*m){poll_calls++;if(empty-->0)return 0x204;return read_reply(len,m);}
static int dspqueue_read(dspqueue_t q,uint32_t*f,int max,uint32_t*n,struct dspqueue_buffer*b,size_t cap,uint32_t*len,uint8_t*m,uint32_t timeout){assert(timeout==2000000u);block_calls++;return read_reply(len,m);}
"""
suffix = r"""
int main(void){
    g_h=1; uint8_t rsp[192];
    unsetenv("HEXORA_DSPQUEUE_WAIT");
    empty=5;assert(!dq_call(1,0,0,0,0,128,rsp)&&poll_calls==6&&block_calls==0);
    setenv("HEXORA_DSPQUEUE_WAIT","block",1);
    assert(!dq_call(1,0,0,0,0,128,rsp)&&block_calls==1&&poll_calls==6);
    memset(rsp,0xaa,sizeof(rsp));reply_len=24;
    assert(dq_call(1,0,0,0,0,128,rsp)==-2&&g_dq_state==-1&&rsp[0]==0xaa);
    assert(dq_call(1,0,0,0,0,128,rsp)==-1&&block_calls==2);
    stop_fail=1;assert(dq_shutdown()==-1&&allocated&&mapped&&running);
    stop_fail=0;status_fail=1;assert(dq_shutdown()==-1&&allocated&&mapped);
    status_fail=0;unmap_fail=1;assert(dq_shutdown()==-1&&allocated&&mapped);
    unmap_fail=0;close_fail=1;assert(dq_shutdown()==-1&&allocated&&!mapped);
    close_fail=0;assert(!dq_shutdown()&&!allocated&&!g_dq);
    reply_len=192;bad_seq=1;assert(dq_call(1,0,0,0,0,128,rsp)==-3&&g_dq_state==-1);
    assert(!dq_shutdown());bad_seq=0;read_fail=1;
    int before=block_calls;assert(dq_call(1,0,0,0,0,128,rsp)==-4&&block_calls==before+1);
    assert(!dq_shutdown());read_fail=0;write_fail=1;
    assert(dq_call(1,0,0,0,0,128,rsp)==-1&&g_dq_state==-1);
    assert(!dq_shutdown());write_fail=0;alloc_fail=1;
    assert(dq_init()==-1&&!running&&!allocated&&!g_dq);
    puts("queue legacy/block, frame length, seq, timeout, write failure, teardown/rollback PASS");
}
"""
with tempfile.TemporaryDirectory() as d:
    p = Path(d)
    (p / "test.c").write_text(prefix + globals_code + queue_code + suffix)
    subprocess.run(["cc", "-std=gnu11", "-O2", "-fsanitize=undefined", str(p / "test.c"), "-o", str(p / "test")], check=True)
    subprocess.run([str(p / "test")], check=True)
