// One serialized transaction per routed layer. Rust holds LOCK until RPC returns.
// The legacy pool supplies mappings, but never owns or evicts a live group.
#define HX_ROUTES 8
#define HX_HISTORY 128
static uint64_t hx_version[HEX_FEXP_POOL], hx_serial;
static uint64_t hx_read_bytes, hx_hits, hx_groups;
static int hx_width, hx_item;
static int hx_prefetch, hx_ahead;
static int hx_async, hx_layers, hx_count;
static int hx_direct;
#define HX_MAX_PINS 8
static int hx_pin_n[HX_HISTORY];
static uint32_t hx_pin_e[HX_HISTORY][HX_MAX_PINS];
static int hx_pin_loaded;
static void hx_load_pins(void) {
    if (hx_pin_loaded) return;
    hx_pin_loaded = 1;
    const char *f = getenv("HEXORA_PLACEMENT_FILE");
    if (!f || !*f) return;
    FILE *fp = fopen(f, "r");
    if (!fp) return;
    char line[128];
    while (fgets(line, sizeof(line), fp)) {
        int layer = -1, exp = -1;
        if (sscanf(line, " %d , %d", &layer, &exp) != 2) continue;
        if (layer < 0 || layer >= HX_HISTORY || exp < 0 || hx_pin_n[layer] >= HX_MAX_PINS) continue;
        int dup = 0;
        for (int i = 0; i < hx_pin_n[layer]; i++) if (hx_pin_e[layer][i] == (uint32_t)exp) dup = 1;
        if (!dup) hx_pin_e[layer][hx_pin_n[layer]++] = (uint32_t)exp;
    }
    fclose(fp);
}
static int hx_is_pinned(int layer, long long off, int bytes) {
    if (layer < 0 || layer >= HX_HISTORY || bytes <= 0 || hx_pin_n[layer] == 0) return 0;
    uint64_t e = (uint64_t)off / (uint64_t)bytes;
    for (int i = 0; i < hx_pin_n[layer]; i++)
        if (hx_pin_e[layer][i] == e) return 1;
    return 0;
}
static int hx_pf_depth = 4;
static int hx_pf_governor, hx_pf_gov_tokens;
static uint64_t hx_pf_waste_bytes, hx_pf_needed_waits, hx_pf_priority_hits;
static int hx_pf_pause;
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
// Optional decaying-LFU replacement: hot experts stay across layers instead
// of each layer owning a small LRU slice of the cache.
static int hx_lfu;
static uint32_t hx_uses[HEX_FEXP_POOL];
static uint32_t hx_accesses;
// Instrumentation of the host-side miss path.
static uint64_t hx_t_map, hx_t_read, hx_t_flush, hx_n_miss;
typedef struct {
    int fd_plus_one, n;
    unsigned issued, matched, misses, pause;
    struct stat identity;
    off_t offsets[HX_ROUTES];
} HxHistory;
static HxHistory hx_recent[HX_HISTORY];
static uint64_t hx_hits_ahead,hx_hints,hx_advice_errors;
// Look-ahead advice from the Rust predictor (top-k + residual momentum).
// Advice only hints the page cache and never changes cache contents or picks
// experts.  Only successful fadvise calls are recorded; already-resident bank
// experts are filtered out.  Counters separate requested/submitted/failed,
// resident skips, matched misses, ready hits and wasted bytes (matched alone
// does not prove any time was saved).
typedef struct {
    int n, pending;
    dev_t dev; ino_t ino;
    off_t offsets[HX_ROUTES];   // >=0 pending, -1 consumed
    int fd_plus_one;            // cached read-only fd for advice
    struct stat identity;
} HxPrediction;
static HxPrediction hx_pred[HX_HISTORY];
static uint64_t hx_pred_requested, hx_pred_submitted, hx_pred_failed, hx_pred_resident;
static uint64_t hx_pred_matched, hx_pred_ready, hx_pred_late;
static uint64_t hx_pred_wasted_bytes, hx_pred_wait_ns, hx_pred_advice_errors;
static uint64_t hx_pred_prefetched, hx_pred_prefetch_bytes;
static uint64_t hx_pred_unused_loaded, hx_pred_evicted_unused, hx_pred_dup_skipped;
static uint64_t hx_pred_late_wait_ns;
static void hx_pf_schedule(int layer, int bytes);

int hexora_client_advise(const char* path,int layer,int layers,const uint32_t* ids,
                         int count,int bytes) {
    if (!path || !ids || layer<0 || layers<=0 || layer>=layers || layers>HX_HISTORY ||
        count<1 || count>HX_ROUTES || bytes<=0) return -1;
    HxPrediction* p=&hx_pred[layer];
    // Previous prediction for this layer that was not used is wasted.
    for (int j=0;j<p->n;j++)
        if (p->offsets[j]>=0) hx_pred_wasted_bytes += (uint64_t)bytes;
    p->n=p->pending=0;
    int fd=-1;
    struct stat st;
    if (p->fd_plus_one>0) {
        fd=p->fd_plus_one-1;
        if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<(off_t)bytes) {
            close(fd); p->fd_plus_one=0; fd=-1;
        }
    }
    if (fd<0) {
        fd=open(path,O_RDONLY|(hx_direct?O_DIRECT:0));
        if (fd<0 && hx_direct) fd=open(path,O_RDONLY);
        if (fd<0) return -2;
        if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<(off_t)bytes) {
            close(fd); return -3;
        }
        p->fd_plus_one=fd+1;
    }
    p->identity=st;
    p->dev=st.st_dev; p->ino=st.st_ino;
    for (int i=0;i<count;i++) {
        uint64_t off=(uint64_t)ids[i]*bytes;
        if (off>(uint64_t)st.st_size-(uint64_t)bytes) continue;
        off_t o=(off_t)off;
        ++hx_pred_requested;
        int dup=0;
        for (int j=0;j<p->n;j++) if (p->offsets[j]==o) { dup=1; break; }
        if (dup) continue;
        int resident=0;
        for (int k=0;k<HEX_FEXP_POOL;k++) {
            const FEnt* e=&g_fexp[k];
            if (e->used==1 && e->valid && e->bytes==bytes && e->off==(long long)off &&
                same_file(&st,&e->identity)) { resident=1; break; }
        }
        if (resident) { ++hx_pred_resident; continue; }
        if (!hx_direct && posix_fadvise(fd,o,bytes,POSIX_FADV_WILLNEED)) {
            ++hx_pred_failed; ++hx_pred_advice_errors; continue;
        }
        ++hx_pred_submitted;
        p->offsets[p->n++]=o;
    }
    p->pending=p->n>0;
    hx_pf_schedule(layer, bytes);
    return 0;
}

// Advice only. Never publish speculative data to a mapped slot.
static void hx_predict(int layer,int layers,int bytes) {
    if (!hx_ahead || layers>HX_HISTORY) return;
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
    if (keep>=count) return;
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
    for (int i=0;i<HX_HISTORY;i++) {
        if (hx_recent[i].fd_plus_one) close(hx_recent[i].fd_plus_one-1);
        if (hx_pred[i].fd_plus_one) close(hx_pred[i].fd_plus_one-1);
    }
    memset(hx_recent,0,sizeof hx_recent);
    memset(hx_pred,0,sizeof hx_pred);
    hx_pred_requested=hx_pred_submitted=hx_pred_failed=hx_pred_resident=0;
    hx_pred_matched=hx_pred_ready=hx_pred_late=0;
    hx_pred_wasted_bytes=hx_pred_wait_ns=hx_pred_advice_errors=0;
    hx_pred_prefetched=hx_pred_prefetch_bytes=0;
    hx_pred_unused_loaded=hx_pred_evicted_unused=hx_pred_dup_skipped=0;
    hx_pred_late_wait_ns=0;
    hx_pf_waste_bytes=0; hx_pf_needed_waits=0; hx_pf_priority_hits=0;
    hx_pf_gov_tokens=0;
    hx_hits_ahead=hx_hints=hx_advice_errors=0;
    hx_width=hx_item=0;
    hx_read_bytes=hx_hits=hx_groups=0;
    hx_accesses=0;
    hx_t_map=hx_t_read=hx_t_flush=hx_n_miss=0;
    memset(hx_version,0,sizeof hx_version);
    memset(hx_uses,0,sizeof hx_uses);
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
    hx_ahead=ahead && !strcmp(ahead,"1");
    hx_prefetch=pf && !strcmp(pf,"1");
    const char* pol=getenv("HEXORA_BANK_POLICY");
    hx_lfu=pol && !strcmp(pol,"lfu");
    const char* asy=getenv("HEXORA_LOOKAHEAD_PREFETCH");
    if (!asy) asy=getenv("HEXORA_BANK_ASYNC");
    // MobiInfer's lookahead prefetch is on by default with the bank/chunk
    // path; HEXORA_LOOKAHEAD_PREFETCH=0 disables it.
    hx_async = (asy && *asy) ? (strcmp(asy,"0") != 0) : 1;
    const char* dep=getenv("HEXORA_LOOKAHEAD_PREFETCH_DEPTH");
    if (dep && *dep) {
        int d=atoi(dep);
        if (d>=0 && d<=8) hx_pf_depth=d;
    }
    const char* gov=getenv("HEXORA_IO_GOVERNOR");
    hx_pf_governor = gov && !strcmp(gov,"1");
    hx_load_pins();
    const char* dir=getenv("HEXORA_BANK_DIRECT");
    hx_direct=dir && !strcmp(dir,"1");
    hx_count=count;
    return 1;
}

// Expert slabs: one rpcmem buffer + one host/DSP mapping for
// HX_SLAB_EXPERTS expert slots. FastRPC/DSP mapping count is bounded
// (observed ~1280 mappings before fastrpc_mmap fails), so one mapping per
// expert capped the bank near 750 slots on top of 525 dense mappings.
// Slabs keep the mapping count small (~width/16 + dense maps) and mirror
// MobiInfer's slab/chunk model.
#define HX_SLAB_EXPERTS 16
#define HX_SLAB_TAG 0x80000000u
#define HX_MAX_SLABS ((HEX_FEXP_POOL + HX_SLAB_EXPERTS - 1) / HX_SLAB_EXPERTS)
typedef struct {
    void* base;
    int fd;
    uint64_t size;
    uint32_t dsp_slot;
    int used;
} HxSlab;
static HxSlab g_slabs[HX_MAX_SLABS];
static void hx_release_slabs(void) {
    for (int i=0;i<HX_MAX_SLABS;i++) {
        HxSlab* s=&g_slabs[i];
        if (!s->used) continue;
        (void)hexora_npu_dense_unmap(g_h,s->dsp_slot,s->size);
        (void)fastrpc_munmap(g_domain,s->fd,s->base,s->size);
        rpcmem_free(s->base);
        memset(s,0,sizeof(*s));
    }
}
static int hx_map_entry(FEnt* e,int bytes) {
    if (!fexp_retire(e)) return 0;
    size_t stride=((size_t)bytes+8191u)&~(size_t)4095;
    int idx=(int)(e-g_fexp);
    int slab_i=idx/HX_SLAB_EXPERTS;
    int sub=idx%HX_SLAB_EXPERTS;
    if (slab_i>=HX_MAX_SLABS) return 0;
    HxSlab* sl=&g_slabs[slab_i];
    if (!sl->used) {
        size_t total=stride*(size_t)HX_SLAB_EXPERTS;
        void* ptr=rpcmem_alloc2(HEX_RPCMEM_HEAP,HEX_RPCMEM_FLAGS,total);
        if (!ptr) return 0;
        int fd=rpcmem_to_fd(ptr);
        if (fd<0 || fastrpc_mmap(g_domain,fd,ptr,0,total,FASTRPC_MAP_FD_DELAYED)) {
            rpcmem_free(ptr); return 0;
        }
        uint32_t slot;
        if (hexora_npu_dense_map_nc(g_h,fd,total,&slot)) {
            (void)fastrpc_munmap(g_domain,fd,ptr,total); rpcmem_free(ptr); return 0;
        }
        sl->base=ptr; sl->fd=fd; sl->size=total; sl->dsp_slot=slot; sl->used=1;
    }
    e->fd=sl->fd;
    e->base=(uint8_t*)sl->base+(size_t)sub*stride;
    e->size=stride;
    e->dsp_slot=sl->dsp_slot;
    e->dsp_handle=HX_SLAB_TAG|((uint32_t)sub<<16)|(sl->dsp_slot&0xffffu);
    e->slab=slab_i+1;
    e->used=1;
    return 1;
}

// ---- Look-ahead prefetch into bank slots (MobiInfer lookahead_prefetch) ----
// Reproduces the documented MobiInfer mechanism: predicted experts for the
// next layer are loaded into cached slots ahead of the routed call instead of
// only hinting the page cache.  Opt-in via HEXORA_LOOKAHEAD_PREFETCH=1; the
// depth limits how many predicted experts are prefetched per advice.
#include <pthread.h>
typedef struct HxPfJob {
    int slot, layer, bytes, needed;
    off_t off;
    int fd;
    struct stat identity;
    struct HxPfJob* next;
} HxPfJob;
static HxPfJob* hx_pf_cur;
static int hx_pf_needed;
static pthread_mutex_t hx_bank_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t hx_pf_cv = PTHREAD_COND_INITIALIZER;
static pthread_t hx_pf_tid;
static int hx_pf_started, hx_pf_stop;
static HxPfJob* hx_pf_head;
static HxPfJob* hx_pf_tail;
static int hx_pf_pending[HX_HISTORY];

static void* hx_pf_worker(void* arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&hx_bank_mu);
        while (!hx_pf_stop && (!hx_pf_head || hx_pf_pause))
            pthread_cond_wait(&hx_pf_cv, &hx_bank_mu);
        if (!hx_pf_head && hx_pf_stop) { pthread_mutex_unlock(&hx_bank_mu); break; }
        if (hx_pf_pause) { pthread_mutex_unlock(&hx_bank_mu); continue; }
        HxPfJob* j = hx_pf_head;
        hx_pf_head = j->next;
        if (!hx_pf_head) hx_pf_tail = NULL;
        hx_pf_cur = j;
        pthread_mutex_unlock(&hx_bank_mu);
        uint8_t* dst = (uint8_t*)g_fexp[j->slot].base;
        int ok = 1;
        int have = 0;
        while (have < j->bytes) {
            ssize_t got = pread(j->fd, dst + have, (size_t)(j->bytes - have), j->off + have);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) { ok = 0; break; }
            have += (int)got;
        }
        if (ok) dense_flush_range(dst, (size_t)j->bytes);
        pthread_mutex_lock(&hx_bank_mu);
        FEnt* e = &g_fexp[j->slot];
        if (ok) {
            e->identity = j->identity;
            e->off = (long long)j->off;
            e->bytes = j->bytes;
            hx_version[j->slot] = ++hx_serial;
            e->stamp = ++g_fexp_clock;
            e->valid = 1;
            e->prefetched = 1;
            hx_pred_prefetched++;
            hx_pred_prefetch_bytes += (uint64_t)j->bytes;
        } else {
            e->valid = 0;
        }
        e->busy = 0;
        e->pend_off = 0;
        if (j->needed) {
            j->needed = 0;
            if (hx_pf_needed > 0) hx_pf_needed--;
        }
        hx_pf_cur = NULL;
        if (j->layer >= 0 && j->layer < HX_HISTORY && hx_pf_pending[j->layer] > 0)
            hx_pf_pending[j->layer]--;
        pthread_cond_broadcast(&hx_pf_cv);
        pthread_mutex_unlock(&hx_bank_mu);
        close(j->fd);
        free(j);
    }
    return NULL;
}

static void hx_pf_shutdown(void) {
    pthread_mutex_lock(&hx_bank_mu);
    if (hx_pf_started) {
        hx_pf_stop = 1;
        pthread_cond_broadcast(&hx_pf_cv);
    }
    pthread_mutex_unlock(&hx_bank_mu);
    if (hx_pf_started) {
        pthread_join(hx_pf_tid, NULL);
        hx_pf_started = 0;
        hx_pf_stop = 0;
    }
    HxPfJob* j = hx_pf_head;
    while (j) {
        HxPfJob* n = j->next;
        if (j->slot >= 0 && j->slot < HEX_FEXP_POOL) g_fexp[j->slot].busy = 0;
        close(j->fd);
        free(j);
        j = n;
    }
    hx_pf_head = hx_pf_tail = NULL;
    hx_pf_cur = NULL;
    hx_pf_needed = 0;
    memset(hx_pf_pending, 0, sizeof(hx_pf_pending));
}

static void hx_pf_schedule(int layer, int bytes) {
    if (!hx_async || hx_lfu || !hx_width || hx_layers <= 0 || layer < 0 ||
        layer >= HX_HISTORY || hx_layers > HX_HISTORY) return;
    HxPrediction* p = &hx_pred[layer];
    if (!p->pending || p->n <= 0 || p->fd_plus_one <= 0) return;
    if (hx_width / hx_count < hx_layers) return; // shared/private slices overlap
    int first = hx_width * layer / hx_layers;
    int limit = hx_width * (layer + 1) / hx_layers;
    if (limit <= first) return;
    if (hx_pf_depth <= 0) return;
    pthread_mutex_lock(&hx_bank_mu);
    if (!hx_pf_started) {
        if (pthread_create(&hx_pf_tid, NULL, hx_pf_worker, NULL) != 0) {
            pthread_mutex_unlock(&hx_bank_mu);
            return;
        }
        hx_pf_started = 1;
    }
    int made = 0;
    for (int j = 0; j < p->n && made < hx_pf_depth; j++) {
        off_t off = p->offsets[j];
        if (off < 0) continue;
        int resident = 0;
        for (int k = first; k < limit; k++) {
            FEnt* e = &g_fexp[k];
            if (e->valid && e->off == (long long)off && e->bytes == bytes &&
                same_file(&p->identity, &e->identity)) { resident = 1; break; }
        }
        if (resident) continue;
        int dup_inflight = 0;
        for (int k = first; k < limit; k++) {
            FEnt* e = &g_fexp[k];
            if (e->busy && e->pend_off == (long long)off) { dup_inflight = 1; break; }
        }
        if (dup_inflight) { ++hx_pred_dup_skipped; continue; }
        int victim = -1;
        uint64_t best = UINT64_MAX;
        for (int k = first; k < limit; k++) {
            FEnt* e = &g_fexp[k];
            if (e->busy) continue;
            if (e->valid && hx_is_pinned(layer, e->off, e->bytes)) continue;
            int protected = 0;
            if (e->valid)
                for (int t = 0; t < p->n; t++)
                    if (p->offsets[t] >= 0 && e->off == (long long)p->offsets[t] &&
                        same_file(&p->identity, &e->identity)) { protected = 1; break; }
            if (protected) continue;
            if (!e->valid) { victim = k; break; }
            if (e->stamp < best) { best = e->stamp; victim = k; }
        }
        if (victim < 0) break;
        FEnt* e = &g_fexp[victim];
        if (!e->used) {
            if (!hx_map_entry(e, bytes)) continue;
        }
        if (e->valid && e->prefetched) {
            ++hx_pred_evicted_unused;
            hx_pred_wasted_bytes += (uint64_t)e->bytes;
        }
        int fd = dup(p->fd_plus_one - 1);
        if (fd < 0) continue;
        HxPfJob* job = (HxPfJob*)malloc(sizeof(*job));
        if (!job) { close(fd); continue; }
        e->valid = 0;
        e->prefetched = 0;
        e->busy = 1;
        e->pend_off = (long long)off;
        job->slot = victim; job->layer = layer; job->bytes = bytes; job->needed = 0;
        job->off = off; job->fd = fd; job->identity = p->identity; job->next = NULL;
        if (hx_pf_tail) hx_pf_tail->next = job; else hx_pf_head = job;
        hx_pf_tail = job;
        hx_pf_pending[layer]++;
        made++;
    }
    if (made > 0) pthread_cond_signal(&hx_pf_cv);
    pthread_mutex_unlock(&hx_bank_mu);
}

typedef struct {
    int fd, count, bytes, rc, fallback;
    int slots[HX_ROUTES];
    uint64_t offsets[HX_ROUTES];
    unsigned long long done;
    const char* path;
} HxMissReadJob;

static void* hx_miss_reader(void* arg) {
    HxMissReadJob* j = (HxMissReadJob*)arg;
    int fd = j->fd;
    int fallback = 0;
    j->rc = 0;
    for (int r = 0; r < j->count; r++) {
        uint8_t* dst = (uint8_t*)g_fexp[j->slots[r]].base;
        int have = 0;
        while (have < j->bytes) {
            ssize_t got = pread(fd, dst + have, (size_t)(j->bytes - have),
                                (off_t)(j->offsets[r] + (uint64_t)have));
            if (got < 0 && errno == EINTR) continue;
            if (got < 0 && hx_direct && !fallback &&
                (errno == EINVAL || errno == EFAULT || errno == EOPNOTSUPP)) {
                // O_DIRECT vers rpcmem peut echouer : repli bufferise local au
                // thread pour ne pas modifier le fd partage pendant la lecture.
                int bfd = open(j->path, O_RDONLY);
                if (bfd < 0) { j->rc = -1; return NULL; }
                fd = bfd;
                fallback = 1;
                have = 0;
                continue;
            }
            if (got <= 0) { j->rc = -1; break; }
            have += (int)got;
            j->done += (uint64_t)got;
        }
        if (j->rc) break;
    }
    if (fallback) { j->fallback = 1; close(fd); }
    return NULL;
}

static int hx_dispatch_part(uint32_t* slots, uint64* versions, int count,
                            const float* x, int embd, int ff, float* y) {
#ifdef HX_DSPQUEUE
    if (dspqueue_enabled()) {
        uint64_t need = (uint64_t)HEX_DQ_YOFF + (uint64_t)count * (uint64_t)embd * sizeof(float);
        uint64_t xneed = (uint64_t)HEX_DQ_XOFF + (uint64_t)embd * sizeof(float);
        if (xneed > need) need = xneed;
        if (need <= HEX_DQ_BYTES && dq_init() == 0) {
            memcpy(g_dqbuf, slots, (size_t)count * sizeof(uint32_t));
            memcpy((uint8_t*)g_dqbuf + 64, versions, (size_t)count * sizeof(uint64_t));
            memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, x, (size_t)embd * sizeof(float));
            uint8_t rsp[192];
            if (dq_call(2u, (uint32_t)count, (uint32_t)embd, (uint32_t)ff, 0u,
                        (uint32_t)need, rsp) == 0) {
                memcpy(y, (uint8_t*)g_dqbuf + HEX_DQ_YOFF,
                       (size_t)count * (size_t)embd * sizeof(float));
                return 0;
            }
        }
    }
    if (g_dq_state < 0 && g_dq_worker_started) return -6;
#endif
    return (int)hexora_npu_routed_group(g_h, slots, count, versions, count,
                                        x, embd, y, embd * count, embd, ff);
}

static int hx_dispatch_shared(const DenseEnt* sde, const float* sh_x, int shared_cols,
                              int shared_rows, float* sh_y) {
    if (!sde || !sh_x || !sh_y) return -1;
#ifndef HX_DSPQUEUE
    (void)sde; (void)sh_x; (void)shared_cols; (void)shared_rows; (void)sh_y;
    return -1;
#else
    if (dspqueue_enabled()) {
        uint64_t need = (uint64_t)HEX_DQ_YOFF + (uint64_t)shared_rows * sizeof(float);
        uint64_t xneed = (uint64_t)HEX_DQ_XOFF + (uint64_t)shared_cols * sizeof(float);
        if (xneed > need) need = xneed;
        if (need <= HEX_DQ_BYTES && dq_init() == 0) {
            memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, sh_x, (size_t)shared_cols * sizeof(float));
            uint8_t rsp[192];
            if (dq_call(3u, (uint32_t)sde->dsp_slot, (uint32_t)shared_cols,
                        (uint32_t)shared_rows, (uint32_t)sde->kind, (uint32_t)need, rsp) == 0) {
                memcpy(sh_y, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)shared_rows * sizeof(float));
                return 0;
            }
        }
    }
    if (g_dq_state < 0 && g_dq_worker_started) return -6;
    return (int)hexora_npu_dense_matvec(g_h, sde->dsp_slot, sh_x, sde->cols, sh_y,
                                        sde->rows, (uint32_t)sde->rows, (uint32_t)sde->cols,
                                        (uint32_t)sde->kind);
#endif
}

static int hx_group_call(const char* path,int layer,int layers,const uint32_t* ids,
                        int count,int bytes,const float* x,int embd,int ff,float* y,
                        int shared_handle,int shared_cols,int shared_rows,
                        const float* sh_x,float* sh_y) {
#ifdef HX_DSPQUEUE
    if (g_dq_state < 0 && g_dq_worker_started) return -6;
#endif
    if (!g_h || !path || !ids || !x || !y || layer<0 || layer>=layers ||
        count<1 || count>HX_ROUTES || bytes<=0 || embd<32 || ff<32 ||
        embd>INT_MAX/count || (embd&31) || (ff&31) ||
        (uint64_t)(embd/32)*(ff/32)*1728u!=(uint64_t)bytes) return -1;
    const DenseEnt* sde = NULL;
    if (shared_handle >= 0) {
        if (shared_handle >= HEX_DENSE_MAX || !sh_x || !sh_y || shared_cols < 32 ||
            (shared_cols & 31) || shared_rows < 1) return -1;
        sde = &g_dense[shared_handle];
        if (sde->used != 1 || sde->cols != shared_cols || sde->rows != shared_rows) return -1;
    }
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
    if (hx_lfu) {
        for (int j=0;j<hx_width;j++) candidates[nc++]=j;
    } else {
        for (int j=first;j<limit;j++) candidates[nc++]=j;
        for (int j=shared;j<hx_width;j++) candidates[nc++]=j;
    }
    int fd=open(path,O_RDONLY|(hx_direct?O_DIRECT:0));
    if (fd<0 && hx_direct) fd=open(path,O_RDONLY);
    if (fd<0) return -3;
    struct stat before,after;
    int rc=-4;
    int locked=0;
    if (fstat(fd,&before) || !S_ISREG(before.st_mode) || before.st_size<bytes) goto done;
    hx_layers=layers;
    pthread_mutex_lock(&hx_bank_mu); locked=1;
    if (hx_async && layer>=0 && layer<HX_HISTORY &&
        (hx_pf_pending[layer]>0 || (hx_pf_cur && hx_pf_cur->layer==layer))) {
        // Promotion des requetes necessaires: seuls les experts reellement
        // demandes par le routeur passent en tete et sont attendus; les
        // prefetchs errones restent derriere (needed_prefetch MobiInfer).
        int sfirst = hx_width * layer / hx_layers;
        int slimit = hx_width * (layer + 1) / hx_layers;
        for (int r = 0; r < count; r++) {
            uint64_t off = (uint64_t)ids[r] * (uint64_t)bytes;
            for (int k = sfirst; k < slimit; k++) {
                FEnt* e = &g_fexp[k];
                if (e->busy && e->pend_off == (long long)off) { ++hx_pred_late; break; }
            }
        }
        // Reordonne la file: jobs correspondant a (layer, offset demande) en tete;
        // les prefetchs errones de cette couche sont annules pour liberer leurs slots.
        HxPfJob *need_h=NULL,*need_t=NULL,*oth_h=NULL,*oth_t=NULL;
        for (HxPfJob* j=hx_pf_head;j; ) {
            HxPfJob* nx=j->next; j->next=NULL;
            int want=0;
            if (j->layer==layer) {
                for (int r=0;r<count;r++)
                    if (j->off==(off_t)((uint64_t)ids[r]*(uint64_t)bytes)) { want=1; break; }
            }
            if (j->layer==layer && !want) {
                FEnt* e=&g_fexp[j->slot];
                e->busy=0; e->pend_off=0;
                if (hx_pf_pending[layer]>0) hx_pf_pending[layer]--;
                close(j->fd); free(j);
                j=nx; continue;
            }
            if (want && !j->needed) { j->needed=1; ++hx_pf_priority_hits; }
            if (want) { if(need_t) need_t->next=j; else need_h=j; need_t=j; }
            else { if(oth_t) oth_t->next=j; else oth_h=j; oth_t=j; }
            j=nx;
        }
        int needed=0;
        for (HxPfJob* j=need_h;j;j=j->next) if(j->needed) ++needed;
        HxPfJob* cur_wait=NULL;
        if (hx_pf_cur && hx_pf_cur->layer==layer) {
            HxPfJob* j=hx_pf_cur;
            int want=0;
            for (int r=0;r<count;r++)
                if (j->off==(off_t)((uint64_t)ids[r]*(uint64_t)bytes)) { want=1; break; }
            if (want) {
                if (!j->needed) { j->needed=1; ++hx_pf_priority_hits; }
                ++needed;
            } else {
                cur_wait=j;
            }
        }
        hx_pf_head=need_h; hx_pf_tail=need_t;
        if (oth_h) {
            if (need_t) need_t->next=oth_h; else hx_pf_head=oth_h;
            if (!oth_t) oth_t=oth_h;
            hx_pf_tail=oth_t;
        }
        if (needed>0 || cur_wait) {
            hx_pf_needed=needed;
            pthread_cond_signal(&hx_pf_cv);
            uint64_t w0=dq_now_ns();
            while (hx_pf_needed>0 || (cur_wait && hx_pf_cur==cur_wait))
                pthread_cond_wait(&hx_pf_cv,&hx_bank_mu);
            uint64_t dw=dq_now_ns()-w0;
            hx_pred_late_wait_ns+=dw;
            if (dw>0) ++hx_pf_needed_waits;
        }
    }
    // Demand loads (this group call) take priority over starting new
    // look-ahead prefetch reads; the worker resumes when we release the
    // bank lock for the DSP transaction.
    hx_pf_pause=1;
    uint32_t slots[HX_ROUTES];
    uint64 versions[HX_ROUTES];
    unsigned char pinned[HEX_FEXP_POOL]={0};
    if (!hx_lfu) {
        int pf = hx_width * layer / layers;
        int pl = hx_width * (layer + 1) / layers;
        for (int k = pf; k < pl; k++) {
            FEnt* e = &g_fexp[k];
            if (e->valid && hx_is_pinned(layer, e->off, e->bytes)) pinned[k] = 1;
        }
    }
    unsigned char pred_wait_flag[HX_ROUTES]={0};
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
                pick[r]=i; pinned[i]=1; ++hx_hits;
                if (hx_uses[i] < 0x3fffffffu) ++hx_uses[i];
                if (g_fexp[i].prefetched) g_fexp[i].prefetched=0;
                break;
            }
        }
        if (pick[r]>=0) {
            HxPrediction* pr=&hx_pred[layer];
            if (pr->pending && pr->dev==before.st_dev && pr->ino==before.st_ino)
                for (int j=0;j<pr->n;j++)
                    if (pr->offsets[j]==(off_t)off) {
                        ++hx_pred_ready; pr->offsets[j]=-1; break;
                    }
        }
        if (pick[r]<0) {
            HxPrediction* pr=&hx_pred[layer];
            int predicted=0;
            if (pr->pending && pr->dev==before.st_dev && pr->ino==before.st_ino)
                for (int j=0;j<pr->n;j++)
                    if (pr->offsets[j]==(off_t)off) {
                        ++hx_pred_matched; pr->offsets[j]=-1; predicted=1;
                        pred_wait_flag[r]=1; break;
                    }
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
    hx_pred[layer].pending=0;
    // Prefetched slots in this layer slice that the actual routes did not
    // request: loaded but never demanded (count once, then clear the flag).
    if (hx_async) {
        int sfirst = hx_width * layer / hx_layers;
        int slimit = hx_width * (layer + 1) / hx_layers;
        for (int k = sfirst; k < slimit; k++) {
            FEnt* e = &g_fexp[k];
            if (e->valid && e->prefetched) {
                ++hx_pred_unused_loaded;
                hx_pred_wasted_bytes += (uint64_t)e->bytes;
                e->prefetched = 0;
            }
        }
    }
    const char* ov_env = getenv("HEXORA_MOE_OVERLAP");
    int nh_pre = 0;
    for (int r = 0; r < count; r++) if (pick[r] >= 0) nh_pre++;
    int overlap = (nh_pre > 0 && nh_pre < count &&
                   (!ov_env || !*ov_env || strcmp(ov_env,"0") != 0)) ? 1 : 0;
    int nh = 0, nm = 0, overlap_finished = 0;
    uint32_t hit_slots[HX_ROUTES], miss_slots[HX_ROUTES], miss_dsp[HX_ROUTES];
    uint64 hit_vers[HX_ROUTES], miss_vers[HX_ROUTES];
    int hit_pos[HX_ROUTES], miss_pos[HX_ROUTES];
    for (int r=0;r<count;r++) {
        int i=pick[r];
        if (i<0) {
            if (hx_lfu) {
                for (int k=0;k<nc;k++) {
                    int j=candidates[k];
                    if (pinned[j] || g_fexp[j].busy) continue;
                    if (!g_fexp[j].valid) { i=j; break; }
                    if (i<0 || hx_uses[j]<hx_uses[i] ||
                        (hx_uses[j]==hx_uses[i] && g_fexp[j].stamp<g_fexp[i].stamp)) i=j;
                }
            } else {
                for (int k=0;k<nc;k++) {
                    int j=candidates[k];
                    if (k==limit-first && i>=0) break;
                    if (pinned[j] || g_fexp[j].busy) continue;
                    if (!g_fexp[j].valid) { i=j; break; }
                    if (i<0 || g_fexp[j].stamp<g_fexp[i].stamp) i=j;
                }
            }
            if (i<0) goto done;
            pinned[i]=1;
            FEnt* e=&g_fexp[i];
            if (e->valid && e->prefetched) {
                ++hx_pred_evicted_unused;
                hx_pred_wasted_bytes += (uint64_t)e->bytes;
            }
            e->valid=0;
            e->prefetched=0;
            hx_uses[i]=1;
            uint64_t t0 = dq_now_ns();
            // A slot keeps its rpcmem buffer and DSP mapping for the whole
            // run; an eviction only rewrites the bytes in place and flushes.
            if (e->used != 1) {
                e->valid = 0;
                if (!hx_map_entry(e, bytes)) goto done;
            }
            if (overlap) {
                // Charge differee : on reserve le slot ici, le thread lecteur
                // demodera les misses pendant que le DSP calcule les hits.
                miss_slots[nm] = (uint32_t)i;
                miss_pos[nm] = r;
                nm++;
                hx_t_map += dq_now_ns() - t0;
                pick[r] = -2; // marqueur : slot reserve, pas encore lu
                continue;
            }
            uint8_t* dst = (uint8_t*)e->base;
            uint64_t t1 = dq_now_ns();
            off_t offset=(off_t)((uint64_t)ids[r]*bytes);
            int have=0;
            int direct_failed=0;
            while (have<bytes) {
                ssize_t got=pread(fd,(char*)dst+have,bytes-have,offset+have);
                if (got<0 && errno==EINTR) continue;
                if (got<0 && hx_direct && !direct_failed &&
                    (errno==EINVAL || errno==EFAULT || errno==EOPNOTSUPP)) {
                    direct_failed=1;
                    if (getenv("HEXORA_BANK_DEBUG"))
                        fprintf(stderr,"HEXORA_BANK direct fallback errno=%d va=%p off=%lld len=%d\n",
                            errno,(void*)dst,(long long)offset,bytes);
                    close(fd);
                    fd=open(path,O_RDONLY);
                    if (fd<0) goto done;
                    hx_direct=0;
                    have=0;
                    continue;
                }
                if (got<=0) goto done;
                have+=(int)got; hx_read_bytes+=(uint64_t)got;
            }
            uint64_t t2 = dq_now_ns();
            dense_flush_range(dst,bytes);
            uint64_t t3 = dq_now_ns();
            hx_t_map += t1 - t0; hx_t_read += t2 - t1; hx_t_flush += t3 - t2; hx_n_miss++;
            if (pred_wait_flag[r]) hx_pred_wait_ns += t3 - t1;
            e->identity=before; e->off=offset; e->bytes=bytes;
            hx_version[i]=++hx_serial; e->valid=1;
        }
        g_fexp[i].stamp=++g_fexp_clock;
        slots[r]=g_fexp[i].dsp_handle; versions[r]=hx_version[i];
        if (pick[r] >= 0) {
            // collecte des hits pour le chemin recouvre
            if (overlap) { hit_slots[nh]=slots[r]; hit_vers[nh]=versions[r]; hit_pos[nh]=r; nh++; }
        }
    }
    if (overlap && nm > 0) {
        HxMissReadJob job;
        memset(&job, 0, sizeof(job));
        job.fd = fd; job.count = nm; job.bytes = bytes; job.path = path;
        for (int k = 0; k < nm; k++) {
            int r = miss_pos[k];
            job.slots[k] = (int)miss_slots[k];
            job.offsets[k] = (uint64_t)ids[r] * (uint64_t)bytes;
        }
        pthread_t th;
        uint64_t tio0 = dq_now_ns();
        int th_ok = (pthread_create(&th, NULL, hx_miss_reader, &job) == 0);
        float* tmp = (float*)malloc((size_t)count * (size_t)embd * sizeof(float));
        int hit_rc = 0;
        if (tmp && nh > 0) {
            hit_rc = hx_dispatch_part(hit_slots, hit_vers, nh, x, embd, ff, tmp);
            if (hit_rc == 0)
                for (int k = 0; k < nh; k++)
                    memcpy(y + (size_t)hit_pos[k] * embd, tmp + (size_t)k * embd,
                           (size_t)embd * sizeof(float));
        }
        // Le down shared est independant du routage : il s'execute sur le DSP
        // pendant que le thread lecteur charge encore les misses.
        if (hit_rc == 0 && shared_handle >= 0)
            hit_rc = hx_dispatch_shared(sde, sh_x, shared_cols, shared_rows, sh_y);
        if (!th_ok) {
            // Pas de thread : repli synchrone pour les misses.
            for (int k = 0; k < nm; k++) {
                int i = (int)miss_slots[k];
                uint8_t* dst = (uint8_t*)g_fexp[i].base;
                uint64_t off = job.offsets[k];
                int have = 0;
                while (have < bytes) {
                    ssize_t got = pread(fd, dst + have, bytes - have, (off_t)(off + (uint64_t)have));
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) { hit_rc = -1; break; }
                    have += (int)got;
                }
                if (hit_rc) break;
                job.done += (uint64_t)bytes;
            }
        } else {
            pthread_join(th, NULL);
            if (job.rc) hit_rc = -1;
            if (job.fallback) hx_direct = 0;
        }
        uint64_t tio1 = dq_now_ns();
        hx_read_bytes += job.done;
        hx_t_read += tio1 - tio0;
        hx_n_miss += (uint32_t)nm;
        if (hit_rc == 0) {
            for (int k = 0; k < nm; k++) {
                int r = miss_pos[k];
                int i = (int)miss_slots[k];
                FEnt* e = &g_fexp[i];
                uint64_t tf0 = dq_now_ns();
                dense_flush_range(e->base, (size_t)bytes);
                hx_t_flush += dq_now_ns() - tf0;
                e->identity = before;
                e->off = (long long)job.offsets[k];
                e->bytes = bytes;
                hx_version[i] = ++hx_serial;
                e->valid = 1;
                g_fexp[i].stamp = ++g_fexp_clock;
                slots[r] = e->dsp_handle;
                versions[r] = hx_version[i];
                miss_dsp[k] = e->dsp_handle;
                miss_vers[k] = hx_version[i];
                pick[r] = i;
            }
            if (tmp) {
                int miss_rc = hx_dispatch_part(miss_dsp, miss_vers, nm,
                                               x, embd, ff, tmp);
                if (miss_rc == 0)
                    for (int k = 0; k < nm; k++)
                        memcpy(y + (size_t)miss_pos[k] * embd, tmp + (size_t)k * embd,
                               (size_t)embd * sizeof(float));
                if (miss_rc) hit_rc = miss_rc;
            } else hit_rc = -1;
        }
        free(tmp);
        if (hit_rc != 0) { rc = hit_rc; goto done; }
        overlap_finished = 1;
    }
    if (hx_lfu) {
        hx_accesses += (uint32_t)count;
        if (hx_accesses >= 8192u) {
            hx_accesses = 0;
            for (int j=0;j<hx_width;j++) hx_uses[j] >>= 1;
        }
    }
    if (fstat(fd,&after) || !same_file(&before,&after)) goto done;
    hx_predict(layer,layers,bytes);
    rc = overlap_finished ? 0 : -1;
    hx_pf_pause=0;
    pthread_cond_broadcast(&hx_pf_cv);
    pthread_mutex_unlock(&hx_bank_mu); locked=0;
    if (!overlap_finished) {
    int total=count, width=count;
    const char *frag=getenv("HEXORA_MOE_FRAGMENT");
    if (shared_handle<0 && frag && frag[0]>='1' && frag[0]<='8' && !frag[1] &&
        frag[0]-'0'<width) width=frag[0]-'0';
    for (int base=0;base<total;base+=width) {
        count=total-base<width?total-base:width;
        uint32_t *slot_part=slots+base;
        uint64 *version_part=versions+base;
        float *out_part=y+(size_t)base*embd;
        rc=-1;
#ifdef HX_DSPQUEUE
        if (dspqueue_enabled()) {
            uint64_t need = (uint64_t)HEX_DQ_YOFF + (uint64_t)count * (uint64_t)embd * sizeof(float);
            uint64_t xneed = (uint64_t)HEX_DQ_XOFF + (uint64_t)embd * sizeof(float);
            if (xneed > need) need = xneed;
            if (shared_handle < 0 && need <= HEX_DQ_BYTES && dq_init() == 0) {
                memcpy(g_dqbuf, slot_part, (size_t)count * sizeof(uint32_t));
                memcpy((uint8_t*)g_dqbuf + 64, version_part, (size_t)count * sizeof(uint64_t));
                memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, x, (size_t)embd * sizeof(float));
                uint8_t rsp[192];
                if (dq_call(2u, (uint32_t)count, (uint32_t)embd, (uint32_t)ff, 0u, (uint32_t)need, rsp) == 0) {
                    memcpy(out_part, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)count * (size_t)embd * sizeof(float));
                    rc = 0;
                }
            } else if (shared_handle >= 0 && dq_init() == 0) {
                // One opbatch (op 5) executes the routed experts and the shared
                // expert down projection back to back in a single dspqueue roundtrip.
                uint64_t slots_off = 256u, vers_off = 320u, xg_off = 512u;
                uint64_t xs_off = (xg_off + (uint64_t)embd * 4u + 63u) & ~(uint64_t)63u;
                uint64_t yg_off = (xs_off + (uint64_t)shared_cols * 4u + 63u) & ~(uint64_t)63u;
                uint64_t ys_off = (yg_off + (uint64_t)count * (uint64_t)embd * 4u + 63u) & ~(uint64_t)63u;
                uint64_t need2 = ys_off + (uint64_t)shared_rows * 4u;
                if (need2 <= HEX_DQ_BYTES) {
                    uint8_t* buf = (uint8_t*)g_dqbuf;
                    memset(buf, 0, 512);
                    uint32_t nops = 2u;
                    uint32_t d0[10] = { 2u, (uint32_t)count, (uint32_t)embd, (uint32_t)ff, 0u,
                        (uint32_t)xg_off, (uint32_t)yg_off, (uint32_t)slots_off, (uint32_t)vers_off, 0u };
                    uint32_t d1[10] = { 3u, (uint32_t)sde->dsp_slot, (uint32_t)shared_cols, (uint32_t)shared_rows,
                        (uint32_t)sde->kind, (uint32_t)xs_off, (uint32_t)ys_off, 0u, 0u, 0u };
                    memcpy(buf, &nops, 4);
                    memcpy(buf + 32u, d0, 40u);
                    memcpy(buf + 96u, d1, 40u);
                    memcpy(buf + slots_off, slot_part, (size_t)count * sizeof(uint32_t));
                    memcpy(buf + vers_off, version_part, (size_t)count * sizeof(uint64_t));
                    memcpy(buf + xg_off, x, (size_t)embd * sizeof(float));
                    memcpy(buf + xs_off, sh_x, (size_t)shared_cols * sizeof(float));
                    uint8_t rsp[192];
                    if (dq_call(5u, 2u, 2u, 0u, 0u, (uint32_t)need2, rsp) == 0) {
                        memcpy(out_part, buf + yg_off, (size_t)count * (size_t)embd * sizeof(float));
                        memcpy(sh_y, buf + ys_off, (size_t)shared_rows * sizeof(float));
                        rc = 0;
                    }
                }
            }
        }
        if (g_dq_state < 0 && g_dq_worker_started) { rc=-6; break; }
#endif
        if (rc != 0 && shared_handle < 0)
            rc=hexora_npu_routed_group(g_h,slot_part,count,version_part,count,x,embd,out_part,embd*count,embd,ff);
        if (rc) break;
    }
    count=total;
    if (fexp_profile && width<total)
        fprintf(stderr,"HX_FRAGMENT layer=%d width=%d parts=%d rc=%d\n",layer,width,(total+width-1)/width,rc);
    } // !overlap_finished
    pthread_mutex_lock(&hx_bank_mu); locked=1;
    if (rc == 0) {
        ++hx_groups;
        hx_remember(layer,layers,fd,&before,ids,count,keep,bytes);
        // Gouverneur conjoint UFS/DDR/DSP: adapte la profondeur de prefetch
        // selon le gaspillage (experts charges jamais utilises) et les
        // attentes de requetes necessaires, avec hysteresis par token.
        if (hx_pf_governor && hx_async && layer==layers-1) {
            ++hx_pf_gov_tokens;
            if ((hx_pf_gov_tokens & 1u) == 0u && hx_pf_depth > 0) {
                uint64_t pb = hx_pred_prefetch_bytes;
                double waste = pb ? (double)hx_pred_wasted_bytes / (double)pb : 0.0;
                if (waste > 0.25 || hx_pred_evicted_unused > 0) {
                    if (hx_pf_depth > 1) --hx_pf_depth;
                } else if (hx_pred_late > 0 && hx_pf_depth < 8) {
                    ++hx_pf_depth;
                } else if (waste < 0.05 && hx_pred_unused_loaded == 0 &&
                           hx_pred_matched > 0 && hx_pf_depth < 8) {
                    ++hx_pf_depth;
                }
            }
        }
    }
    if (fexp_profile && layer==layers-1)
        fprintf(stderr,"HEXORA_BANK_MISS map_ms=%llu read_ms=%llu flush_ms=%llu misses=%llu\n",
            (unsigned long long)(hx_t_map/1000000ull),(unsigned long long)(hx_t_read/1000000ull),
            (unsigned long long)(hx_t_flush/1000000ull),(unsigned long long)hx_n_miss);
    if (fexp_profile && layer==layers-1)
        fprintf(stderr,"HEXORA_BANK groups=%llu hits=%llu bytes=%llu banks=%d capacity=%d keep=%d hints=%llu predicted_misses=%llu advice_errors=%llu pred_requested=%llu pred_submitted=%llu pred_failed=%llu pred_resident=%llu pred_matched=%llu pred_ready=%llu pred_late=%llu pred_wasted_bytes=%llu pred_wait_us=%llu pred_errors=%llu pred_prefetched=%llu pred_prefetch_bytes=%llu pred_unused_loaded=%llu pred_evicted_unused=%llu pred_dup_skipped=%llu pred_late_wait_us=%llu\n",
            (unsigned long long)hx_groups,(unsigned long long)hx_hits,
            (unsigned long long)hx_read_bytes,banks,hx_width,keep,(unsigned long long)hx_hints,(unsigned long long)hx_hits_ahead,(unsigned long long)hx_advice_errors,
            (unsigned long long)hx_pred_requested,(unsigned long long)hx_pred_submitted,
            (unsigned long long)hx_pred_failed,(unsigned long long)hx_pred_resident,
            (unsigned long long)hx_pred_matched,(unsigned long long)hx_pred_ready,
            (unsigned long long)hx_pred_late,(unsigned long long)hx_pred_wasted_bytes,
            (unsigned long long)(hx_pred_wait_ns/1000ull),(unsigned long long)hx_pred_advice_errors,
            (unsigned long long)hx_pred_prefetched,(unsigned long long)hx_pred_prefetch_bytes,
            (unsigned long long)hx_pred_unused_loaded,(unsigned long long)hx_pred_evicted_unused,
            (unsigned long long)hx_pred_dup_skipped,(unsigned long long)(hx_pred_late_wait_ns/1000ull));
    if (fexp_profile && layer==layers-1)
        fprintf(stderr,"HEXORA_GOV depth=%d priority_hits=%llu needed_waits=%llu governor=%d\n",
            hx_pf_depth,(unsigned long long)hx_pf_priority_hits,
            (unsigned long long)hx_pf_needed_waits,hx_pf_governor);
done:
    if (locked) {
        if (rc) for (int i=0;i<nc;i++) g_fexp[candidates[i]].valid=0;
        hx_pf_pause=0;
        pthread_cond_broadcast(&hx_pf_cv);
        pthread_mutex_unlock(&hx_bank_mu);
    }
    close(fd);
    return rc;
}

int hexora_client_group(const char* path,int layer,int layers,const uint32_t* ids,
                        int count,int bytes,const float* x,int embd,int ff,float* y) {
    return hx_group_call(path,layer,layers,ids,count,bytes,x,embd,ff,y,-1,0,0,NULL,NULL);
}

int hexora_client_group_shared(const char* path,int layer,int layers,const uint32_t* ids,
                               int count,int bytes,const float* x,int embd,int ff,
                               int shared_handle,int shared_cols,int shared_rows,
                               const float* sh_x,float* y,float* sh_y) {
    return hx_group_call(path,layer,layers,ids,count,bytes,x,embd,ff,y,
                         shared_handle,shared_cols,shared_rows,sh_x,sh_y);
}



