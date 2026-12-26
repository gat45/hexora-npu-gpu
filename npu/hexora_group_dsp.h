// Keep the output matrix in router order. Rust retains the original reduction.
AEEResult __QAIC_IMPL(hexora_npu_routed_group)(remote_handle64 h,
        const uint32* slots,int n,const uint64* versions,int vn,
        const float* x,int nx,float* y,int ny,uint32 embd,uint32 ff) {
    (void)h;
    uint64_t required;
    if (!slots || !versions || !x || !y || n<1 || n>8 || vn!=n ||
        nx<=0 || ny<=0 || (uint32)nx!=embd || (uint64_t)n*embd!=(uint32)ny ||
        !ff || (ff&31u) || !embd || (embd&31u) ||
        !hx_tile_bytes(ff,embd,576,3,&required) || required>0x7fffffffu)
        return AEE_EBADPARM;
    const uint8_t* wp[8];
    for (int i=0;i<n;i++) {
        uint32 s=slots[i];
        wp[i]=0;
        if (!versions[i]) return AEE_EBADPARM;
        if (s & 0x80000000u) {
            uint32 slab=s&0xffffu, sub=(s>>16)&0x7fffu;
            if (slab>=HEXORA_NDENSE_MAP || !g_dense_va[slab]) return AEE_EBADPARM;
            uint64_t stride=((uint64_t)required+8191u)&~(uint64_t)4095u;
            uint64_t off=(uint64_t)sub*stride;
            if (off+required>g_dense_sz[slab]) return AEE_EBADPARM;
            wp[i]=g_dense_va[slab]+off;
        } else {
            if (s>=HEXORA_NDENSE_MAP || !g_dense_va[s] || g_dense_sz[s]<required)
                return AEE_EBADPARM;
            wp[i]=g_dense_va[s];
        }
        for (int j=0;j<i;j++) if (slots[j]==s) return AEE_EBADPARM;
    }
    // One conservative global maintenance operation for the entire transaction.
    qurt_mem_cache_clean((qurt_addr_t)0,(qurt_size_t)0,
        QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL,QURT_MEM_DCACHE);
    for (int i=0;i<n;i++) {
        const uint8_t* w=wp[i];
        for (size_t j=0;j<required;j+=64) Q6_dccleaninva_A((void*)(w+j));
    }
    HX_GROUP_SYNC();
    Q8XBlock* q=prepare_x(x,embd);
    float* tmp=(float*)malloc((size_t)ff*2*sizeof(float));
    if (!q || !tmp) { free(q); free(tmp); return AEE_EFAILED; }
    float* up=tmp+ff;
    size_t span=(size_t)(required/3);
    // Copy the whole expert (3 matrices) into VTCM once, then run gate/up
    // and down from VTCM instead of loading every weight vector from DDR.
    // Falls back to direct mapped reads if VTCM is unavailable.
    HxTransfer* ta = &g_hx_vt[0];
    HxTransfer* tb = &g_hx_vt[1];
    int vtcm = 0;
    if (required <= 2u*HX_HALF_BYTES) {
        int have = hx_vt_init();
        if (have >= 1) vtcm = 1;
        if (have >= 2) vtcm = 2;
    }
    if (vtcm >= 1) hx_start(ta, ta->mem, wp[0], (unsigned)required);
    int ok=1;
    for (int i=0;i<n && ok;i++) {
        const uint8_t* w=wp[i];
        if (vtcm == 2) {
            HxTransfer* cur = (i & 1) ? tb : ta;
            if (!hx_wait(cur)) { vtcm = 0; }
            else {
                w = cur->mem;
                if (i + 1 < n) {
                    HxTransfer* nxt = ((i + 1) & 1) ? tb : ta;
                    hx_start(nxt, nxt->mem, wp[i+1], (unsigned)required);
                }
            }
        } else if (vtcm == 1) {
            if (i > 0) hx_start(ta, ta->mem, w, (unsigned)required);
            if (!hx_wait(ta)) vtcm = 0;
            else w = ta->mem;
        }
        ok=run_prepared(w,w+span,q,tmp,up,ff,embd,2,8,0);
        if (!ok) break;
        for (uint32 j=0;j<ff;j++) tmp[j]=silu_f32(tmp[j])*up[j];
        ok=dense_matvec_expert576_hvx(w+2*span,tmp,y+(size_t)i*embd,embd,ff);
    }
    free(tmp); free(q);
    return ok?AEE_SUCCESS:AEE_EFAILED;
}
