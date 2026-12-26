// Fixed 1-D DMA descriptors for the 32-bit v81 address space.
// Only immutable, host-cleaned registered weights enter this pipeline.
#ifndef HX_DMA_TEST
#include <HAP_compute_res.h>
typedef struct {
    unsigned lease;
    uint8_t* mem;
    volatile uint32_t desc[4] __attribute__((aligned(128)));
} HxTransfer;
static int hx_open(HxTransfer* t,unsigned bytes,int with_hmx) {
    compute_res_attr_t a;
    HAP_compute_res_attr_init(&a);
    HAP_compute_res_attr_set_vtcm_param_v2(&a,bytes,bytes,bytes);
    if (with_hmx) HAP_compute_res_attr_set_hmx_param(&a,1);
    t->lease=HAP_compute_res_acquire(&a,1000);
    if (!t->lease) return 0;
    void* ptr=NULL;
    unsigned got=0;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&a,&ptr,&got) || !ptr ||
        got<bytes || ((uintptr_t)ptr&127u)) {
        HAP_compute_res_release(t->lease);
        return 0;
    }
    t->mem=ptr;
    return 1;
}
static void hx_close(HxTransfer* t){ HAP_compute_res_release(t->lease); }
#define HX_HALF_BYTES (1024u*1024u)
// One persistent VTCM arena shared by every sequential DSP operation:
// two 2 MiB buffers. dense_batch / dense_matvec stream in the first one
// (split as 2 x 1 MiB), routed_group ping-pongs whole experts in both.
static HxTransfer g_hx_vt[2];
static int g_hx_vtn = -1;
static int hx_vt_init(void) {
    if (g_hx_vtn >= 0) return g_hx_vtn;
    g_hx_vtn = 0;
    if (hx_open(&g_hx_vt[0], 2u*HX_HALF_BYTES, 1)) {
        g_hx_vtn = 1;
        if (hx_open(&g_hx_vt[1], 2u*HX_HALF_BYTES, 0)) g_hx_vtn = 2;
    }
    return g_hx_vtn;
}
static void hx_start(HxTransfer* t,uint8_t* dst,const uint8_t* src,unsigned size) {
    t->desc[0]=0;
    t->desc[1]=0x30000000u | size;
    t->desc[2]=(uint32_t)(uintptr_t)src;
    t->desc[3]=(uint32_t)(uintptr_t)dst;
    __asm__ volatile("syncht\n\tdmstart(%0)"::"r"(t->desc):"memory");
}
static int hx_wait(HxTransfer* t) {
    unsigned status;
    __asm__ volatile("%0 = dmwait\n\tsyncht":"=r"(status)::"memory");
    // dmwait returns 0 on completed transfer; descriptor done bit must also
    // be set. Any other status is a DMA error and must fail the batch.
    if (status != 0) return 0;
    return (t->desc[1] >> 31) != 0;
}
#endif
static int hx_project(const uint8_t* w,const Q8XBlock* q,float* y,
                      uint32 rows,uint32 cols,uint32 kind) {
    return run_prepared(w,NULL,q,y,NULL,rows,cols,kind==2,kind==1?8:0,kind==0);
}
static int hx_stream(HxTransfer* t,const uint8_t* w,const Q8XBlock* q,
                     float* y,uint32 rows,uint32 cols,uint32 kind) {
    uint64_t stride=(uint64_t)(cols/32u)*(kind==2?1152u:640u);
    if (!stride || stride>HX_HALF_BYTES) return 0;
    // Small whole matrix (<= 2 MiB VTCM): one DMA and one HVX pool dispatch
    // instead of several chunk dispatches.
    uint64_t total=(uint64_t)((rows+31u)/32u)*stride;
    if (total <= 2u*HX_HALF_BYTES) {
        hx_start(t,t->mem,w,(unsigned)total);
        if (!hx_wait(t)) return 0;
        return hx_project(t->mem,q,y,rows,cols,kind);
    }
    unsigned tiles=HX_HALF_BYTES/(unsigned)stride;
    if (tiles>=4) tiles-=tiles%4;
    unsigned chunk=tiles*32u;
    unsigned first=rows<chunk?rows:chunk;
    hx_start(t,t->mem,w,(unsigned)(((first+31u)/32u)*stride));
    unsigned bank=0;
    for (unsigned base=0;base<rows;) {
        if (!hx_wait(t)) return 0;
        unsigned n=rows-base<chunk?rows-base:chunk;
        unsigned next=base+n;
        if (next<rows) {
            unsigned k=rows-next<chunk?rows-next:chunk;
            hx_start(t,t->mem+(1-bank)*HX_HALF_BYTES,w+(next/32u)*stride,
                     (unsigned)(((k+31u)/32u)*stride));
        }
        if (!hx_project(t->mem+bank*HX_HALF_BYTES,q,y+base,n,cols,kind)) {
            if (next<rows) (void)hx_wait(t);
            return 0;
        }
        base=next; bank^=1;
    }
    return 1;
}
AEEResult __QAIC_IMPL(hexora_npu_dense_batch)(remote_handle64 h,const uint32* plan,
        int words,const float* x,int cols,float* results,int len,uint32 dma) {
    (void)h;
    if (!plan || !x || !results || cols<=0 || (cols&31) || len<=0 ||
        words<6 || words>24 || words%3 || dma>1) return AEE_EBADPARM;
    uint32 left=(uint32)len;
    for (int j=0;j<words;j+=3) {
        uint32 s=plan[j],r=plan[j+1],k=plan[j+2];
        uint64_t bytes;
        if (s>=HEXORA_NDENSE_MAP || !g_dense_va[s] || k>4 || r>left) return AEE_EBADPARM;
        if (k==3) bytes=(uint64_t)r*(uint64_t)cols*4u;
        else if (k==4) bytes=(uint64_t)r*(uint64_t)(cols/256u)*144u;
        else if (!hx_tile_bytes(r,cols,k==2?1152:640,1,&bytes)) return AEE_EBADPARM;
        if (bytes>g_dense_sz[s] || bytes>UINT32_MAX) return AEE_EBADPARM;
        left-=r;
    }
    if (left) return AEE_EBADPARM;
    Q8XBlock* q=prepare_x(x,cols);
    if (!q) return AEE_EFAILED;
    HxTransfer* t = (dma && hx_vt_init() >= 1) ? &g_hx_vt[0] : NULL;
    int ok=1;
    for (int j=0;j<words && ok;j+=3) {
        const uint8_t* w=g_dense_va[plan[j]];
        uint32 r=plan[j+1],k=plan[j+2];
        if (k==3) {
            ok=dense_matvec_f32_any((const float*)w,x,results,r,cols);
        } else if (k==4) {
            ok=dense_matvec_q4k_exact_f32(w,x,results,r,cols);
        } else {
            ok=t?hx_stream(t,w,q,results,r,cols,k):hx_project(w,q,results,r,cols,k);
        }
        results+=r;
    }
    free(q);
    return ok?AEE_SUCCESS:AEE_EFAILED;
}
