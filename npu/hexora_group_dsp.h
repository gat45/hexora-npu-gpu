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
    // Weights are immutable between version changes.  Remember which
    // (handle, version) ranges are already visible to the DSP so repeated
    // expert calls do not re-clean ~1.7 MiB per expert every token.
    static struct { uint32_t handle; uint64_t version; } cleaned[512];
    static int cleaned_next = 0;
    int need_sync = 0;
    for (int i=0;i<n;i++) {
        uint32_t h = slots[i];
        uint64_t ver = versions[i];
        int found = 0;
        for (int k=0;k<512;k++) {
            if (cleaned[k].handle == h) {
                found = 1;
                if (cleaned[k].version != ver) {
                    const uint8_t* w = wp[i];
                    for (size_t j=0;j<required;j+=64) Q6_dccleaninva_A((void*)(w+j));
                    cleaned[k].version = ver;
                    need_sync = 1;
                }
                break;
            }
        }
        if (!found) {
            const uint8_t* w = wp[i];
            for (size_t j=0;j<required;j+=64) Q6_dccleaninva_A((void*)(w+j));
            int slot = cleaned_next++ & 511;
            cleaned[slot].handle = h;
            cleaned[slot].version = ver;
            need_sync = 1;
        }
    }
    if (need_sync) HX_GROUP_SYNC();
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
    const char *novt = getenv("HEXORA_GROUP_NO_VTCM");
    if (!(novt && *novt && strcmp(novt, "0") != 0) && required <= 2u*HX_HALF_BYTES) {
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
