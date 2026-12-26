// One serialized transaction per routed layer. Rust holds LOCK until RPC returns.
// The legacy pool supplies mappings, but never owns or evicts a live group.
#define HX_ROUTES 8
static uint64_t hx_version[HEX_FEXP_POOL], hx_serial;
static uint64_t hx_read_bytes, hx_hits, hx_groups;
static int hx_width, hx_item;
static int hx_prefetch;
static void hx_reset_plan(void) {
    hx_width=hx_item=0;
    hx_read_bytes=hx_hits=hx_groups=0;
    memset(hx_version,0,sizeof hx_version);
}

static int hx_plan(int bytes, int count) {
    if (hx_width) return hx_item==bytes && hx_width>=count;
    const char* s=getenv("HEXORA_BANK_MIB");
    if (!s || !*s) return 0;
    char* end;
    long mib=strtol(s,&end,10);
    if (*end || mib<=0 || mib>4096) return 0;
    uint64_t size=((uint64_t)bytes+8191u)&~(uint64_t)4095;
    uint64_t cap=((uint64_t)mib<<20)/size;
    if (cap<(unsigned)count) return 0;
    // Do not mix ownership with the old LRU or grow past the selected budget.
    for (int i=0;i<HEX_FEXP_POOL;i++) if (g_fexp[i].used) return 0;
    hx_width=cap>HEX_FEXP_POOL?HEX_FEXP_POOL:(int)cap;
    hx_item=bytes;
    const char* pf=getenv("HEXORA_BANK_PREFETCH");
    hx_prefetch=pf && !strcmp(pf,"1");
    return 1;
}

static int hx_map_entry(FEnt* e,int bytes) {
    if (e->used) return e->size>=(uint64_t)bytes;
    size_t size=((size_t)bytes+8191u)&~(size_t)4095;
    void* ptr=rpcmem_alloc2(HEX_RPCMEM_HEAP,HEX_RPCMEM_FLAGS,size);
    if (!ptr) return 0;
    int fd=rpcmem_to_fd(ptr);
    if (fd<0 || fastrpc_mmap(g_domain,fd,ptr,0,size,FASTRPC_MAP_FD_DELAYED)) {
        rpcmem_free(ptr); return 0;
    }
    uint32_t slot;
    if (hexora_npu_dense_map_nc(g_h,fd,size,&slot)) {
        fastrpc_munmap(g_domain,fd,ptr,size); rpcmem_free(ptr); return 0;
    }
    e->fd=fd; e->base=ptr; e->size=size; e->used=1; e->dsp_slot=slot;
    return 1;
}

int hexora_client_group(const char* path,int layer,int layers,const uint32_t* ids,
                        int count,int bytes,const float* x,int embd,int ff,float* y) {
    if (!g_h || !path || !ids || !x || !y || layer<0 || layer>=layers ||
        count<1 || count>HX_ROUTES || bytes<=0 || embd<32 || ff<32 ||
        embd>INT_MAX/count || (embd&31) || (ff&31) ||
        (uint64_t)(embd/32)*(ff/32)*1728u!=(uint64_t)bytes) return -1;
    fexp_init();
    if (fexp_capacity || !hx_plan(bytes,count)) return -2;
    // A window of complete layer banks rotates when the budget is small.
    int banks=hx_width/count;
    if (banks>layers) banks=layers;
    int bank=layer%banks;
    int first=hx_width*bank/banks, limit=hx_width*(bank+1)/banks;
    int fd=open(path,O_RDONLY);
    if (fd<0) return -3;
    struct stat before,after;
    int rc=-4;
    if (fstat(fd,&before) || !S_ISREG(before.st_mode) || before.st_size<bytes) goto done;
    uint32_t slots[HX_ROUTES];
    uint64 versions[HX_ROUTES];
    unsigned char pinned[HEX_FEXP_POOL]={0};
    int pick[HX_ROUTES];
    // Reserve all hits before selecting any victims. Hint only known misses.
    for (int r=0;r<count;r++) {
        uint64_t off=(uint64_t)ids[r]*bytes;
        if (off>(uint64_t)before.st_size-bytes) goto done;
        for (int j=0;j<r;j++) if (ids[j]==ids[r]) goto done;
        pick[r]=-1;
        for (int i=first;i<limit;i++) {
            FEnt* e=&g_fexp[i];
            if (e->valid && e->off==(long long)off && e->bytes==bytes &&
                hx_version[i] && same_file(&before,&e->identity)) {
                pick[r]=i; pinned[i]=1; ++hx_hits; break;
            }
        }
        if (pick[r]<0 && hx_prefetch)
            (void)posix_fadvise(fd,(off_t)off,bytes,POSIX_FADV_WILLNEED);
    }
    for (int r=0;r<count;r++) {
        int i=pick[r];
        if (i<0) {
            for (int j=first;j<limit;j++) if (!pinned[j]) {
                if (!g_fexp[j].valid) { i=j; break; }
                if (i<0 || g_fexp[j].stamp<g_fexp[i].stamp) i=j;
            }
            if (i<0) goto done;
            pinned[i]=1;
            FEnt* e=&g_fexp[i];
            e->valid=0;
            if (!hx_map_entry(e,bytes)) goto done;
            off_t offset=(off_t)((uint64_t)ids[r]*bytes);
            int have=0;
            while (have<bytes) {
                ssize_t got=pread(fd,(char*)e->base+have,bytes-have,offset+have);
                if (got<0 && errno==EINTR) continue;
                if (got<=0) goto done;
                have+=(int)got; hx_read_bytes+=(uint64_t)got;
            }
            dense_flush_range(e->base,bytes);
            e->identity=before; e->off=offset; e->bytes=bytes;
            hx_version[i]=++hx_serial; e->valid=1;
        }
        g_fexp[i].stamp=++g_fexp_clock;
        slots[r]=g_fexp[i].dsp_slot; versions[r]=hx_version[i];
    }
    if (fstat(fd,&after) || !same_file(&before,&after)) goto done;
    rc=hexora_npu_routed_group(g_h,slots,count,versions,count,x,embd,y,embd*count,embd,ff);
    if (!rc) ++hx_groups;
    if (fexp_profile && layer==layers-1)
        fprintf(stderr,"HEXORA_BANK groups=%llu hits=%llu bytes=%llu banks=%d capacity=%d\n",
            (unsigned long long)hx_groups,(unsigned long long)hx_hits,
            (unsigned long long)hx_read_bytes,banks,hx_width);
done:
    close(fd);
    if (rc) for (int i=first;i<limit;i++) g_fexp[i].valid=0;
    return rc;
}
