// One serialized transaction per routed layer. Rust holds LOCK until RPC returns.
// The legacy pool supplies mappings, but never owns or evicts a live group.
#define HX_ROUTES 8
static uint64_t hx_version[HEX_FEXP_POOL], hx_serial;
static uint64_t hx_read_bytes, hx_hits, hx_groups;
static int hx_width, hx_item;
static int hx_prefetch, hx_ahead;
#define HX_HISTORY 128
typedef struct {
    int fd_plus_one, n;
    unsigned issued, matched, misses, pause;
    struct stat identity;
    off_t offsets[HX_ROUTES];
} HxHistory;
static HxHistory hx_recent[HX_HISTORY];
static uint64_t hx_hits_ahead,hx_hints,hx_advice_errors;

static int hx_router;
#include "hexora_forecast.h"
// Advice only. Never publish speculative data to a mapped slot.
static void hx_predict(int layer,int layers,int bytes) {
    if (!hx_ahead || hx_router || layers>HX_HISTORY) return;
    HxHistory* h=&hx_recent[(layer+1)%layers];
    h->issued=h->matched=0;
    if (h->pause) { --h->pause; return; }
    if (!h->fd_plus_one) return;
    int fd=h->fd_plus_one-1;
    struct stat st;
    if (fstat(fd,&st) || !same_file(&st,&h->identity)) return;
    for (int j=0;j<h->n;j++) {
        if (posix_fadvise(fd,h->offsets[j],bytes,POSIX_FADV_WILLNEED)) ++hx_advice_errors;
        else { ++hx_hints; h->issued|=1u<<j; }
    }
}
static void hx_remember(int layer,int layers,int fd,const struct stat* st,
                        const uint32_t* ids,int count,int keep,int bytes) {
    if (!hx_ahead || layers>HX_HISTORY) return;
    HxHistory* h=&hx_recent[layer];
    if (h->fd_plus_one && !same_file(st,&h->identity)) {
        close(h->fd_plus_one-1); memset(h,0,sizeof *h);
    }
    if (h->matched) h->misses=0;
    else if (h->issued && ++h->misses>=2) {
        h->pause=8; h->misses=0;
    }
    h->n=0; h->issued=0;
    if (hx_router || keep>=count) return;
    if (!h->fd_plus_one) {
        int copy=fcntl(fd,F_DUPFD_CLOEXEC,0);
        if (copy<0) return;
        h->fd_plus_one=copy+1;
        h->identity=*st;
    }
    // Predict only the first two overflow routes from the previous token.
    for (int i=keep;i<count && h->n<2;i++)
        h->offsets[h->n++]=(off_t)((uint64_t)ids[i]*bytes);
}
static void hx_reset_plan(void) {
    for (int i=0;i<HX_HISTORY;i++)
        if (hx_recent[i].fd_plus_one) close(hx_recent[i].fd_plus_one-1);
    memset(hx_recent,0,sizeof hx_recent);
    hx_hits_ahead=hx_hints=hx_advice_errors=0;
    hx_fc_reset(); hx_router=0;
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
    const char* ahead=getenv("HEXORA_BANK_AHEAD");
    const char* router=getenv("HEXORA_ROUTER_AHEAD");
    hx_router=router && !strcmp(router,"1");
    hx_ahead=hx_router || (ahead && !strcmp(ahead,"1"));
    hx_prefetch=pf && !strcmp(pf,"1");
    return 1;
}

static int hx_map_entry(FEnt* e,int bytes) {
    if (!fexp_retire(e)) return 0;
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
    // With less than one group per layer, reserve a private prefix for
    // every layer and use the remainder as shared staging for overflow.
    int banks=layers, keep=count;
    int first,limit,shared=hx_width;
    if (hx_width/count<layers) {
        keep=(hx_width-count)/(layers-1);
        shared=keep*layers;
        first=layer*keep; limit=first+keep;
    } else {
        first=hx_width*layer/layers; limit=hx_width*(layer+1)/layers;
    }
    int candidates[HEX_FEXP_POOL],nc=0;
    for (int j=first;j<limit;j++) candidates[nc++]=j;
    for (int j=shared;j<hx_width;j++) candidates[nc++]=j;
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
        for (int k=0;k<nc;k++) {
            int i=candidates[k];
            FEnt* e=&g_fexp[i];
            if (e->valid && e->off==(long long)off && e->bytes==bytes &&
                hx_version[i] && same_file(&before,&e->identity)) {
                pick[r]=i; pinned[i]=1; ++hx_hits; break;
            }
        }
        if (pick[r]<0) {
            int predicted=0;
            if (hx_ahead && layers<=HX_HISTORY) {
                HxHistory* h=&hx_recent[layer];
                if (h->issued && same_file(&before,&h->identity))
                    for (int j=0;j<h->n;j++)
                        if ((h->issued&(1u<<j)) && h->offsets[j]==(off_t)off) {
                            ++hx_hits_ahead; h->matched=1; predicted=1; h->issued&=~(1u<<j);
                        }
            }
            if (!predicted && hx_prefetch && posix_fadvise(fd,(off_t)off,bytes,POSIX_FADV_WILLNEED))
                ++hx_advice_errors;
        }
    }
    for (int r=0;r<count;r++) {
        int i=pick[r];
        if (i<0) {
            for (int k=0;k<nc;k++) {
                int j=candidates[k];
                if (k==limit-first && i>=0) break;
                if (pinned[j]) continue;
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
    hx_predict(layer,layers,bytes);
    rc=hexora_npu_routed_group(g_h,slots,count,versions,count,x,embd,y,embd*count,embd,ff);
    if (!rc) {
        ++hx_groups;
        hx_remember(layer,layers,fd,&before,ids,count,keep,bytes);
    }
    if (fexp_profile && hx_router && layer==layers-1)
        fprintf(stderr,"HX_FORECAST scored=%llu corrected=%llu overlap=%llu guesses=%llu\n",
            (unsigned long long)hx_scored,(unsigned long long)hx_corrected,
            (unsigned long long)hx_overlap,(unsigned long long)hx_guesses);
    if (fexp_profile && layer==layers-1)
        fprintf(stderr,"HEXORA_BANK groups=%llu hits=%llu bytes=%llu banks=%d capacity=%d keep=%d hints=%llu predicted_misses=%llu advice_errors=%llu\n",
            (unsigned long long)hx_groups,(unsigned long long)hx_hits,
            (unsigned long long)hx_read_bytes,banks,hx_width,keep,(unsigned long long)hx_hints,(unsigned long long)hx_hits_ahead,(unsigned long long)hx_advice_errors);
done:
    close(fd);
    if (rc) for (int i=0;i<nc;i++) g_fexp[candidates[i]].valid=0;
    return rc;
}
