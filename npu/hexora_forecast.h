// Advisory path only. Called under the same lock as the group RPC.
// One independent residual per destination router, no writes to the model.
#include <math.h>
#define HX_EXPERTS 256
typedef struct {
    float raw[HX_EXPERTS], correction[HX_EXPERTS];
    int ids[HX_ROUTES], k, n, pending;
    uint64_t position;
} HxForecast;
static HxForecast hx_fc[HX_HISTORY];
static uint64_t hx_guesses,hx_overlap,hx_scored,hx_corrected;

static void hx_fc_reset(void) {
    memset(hx_fc,0,sizeof hx_fc);
    hx_guesses=hx_overlap=hx_scored=hx_corrected=0;
}

static int hx_rank(HxForecast* s,const float* raw,int n,int k,uint64_t pos) {
    float best[HX_ROUTES];
    int corrected=s->n==n && s->position+1==pos && !s->pending;
    s->pending=0;
    for (int i=0;i<n;++i) {
        float score=raw[i]+(corrected?0.5f*s->correction[i]:0.f);
        if (!isfinite(score)) { s->n=0; return 0; }
        int j=i<k?i:k;
        while (j && score>best[j-1]) {
            if (j<k) { best[j]=best[j-1]; s->ids[j]=s->ids[j-1]; }
            --j;
        }
        if (j<k) { best[j]=score; s->ids[j]=i; }
    }
    memcpy(s->raw,raw,(size_t)n*sizeof(float));
    s->position=pos; s->k=k; s->n=n; s->pending=1;
    hx_scored++; hx_corrected+=corrected;
    return 1;
}

// Called after the real router has already selected ids. Scores are never
// returned to the caller. A missing projection only disables the next hint.
int hexora_client_forecast(int layer,int layers,uint64_t pos,const float* actual,
        int n,const uint32_t* ids,int k,const float* raw,const char* path,int bytes) {
    if (layer<0 || layer>=layers || layers>HX_HISTORY || !actual || !ids ||
        k<=0 || k>HX_ROUTES || n<k || n>HX_EXPERTS || bytes<=0) return -1;
    if (!layer && !pos) {
        hx_fc_reset();
        for (int i=0;i<HX_HISTORY;i++) {
            hx_recent[i].issued=hx_recent[i].matched=0;
            hx_recent[i].pause=hx_recent[i].misses=0;
        }
    }
    HxForecast* here=&hx_fc[layer];
    if (here->pending && here->position==pos && here->n==n && here->k==k) {
        for (int i=0;i<n;i++) {
            float delta=actual[i]-here->raw[i];
            here->correction[i]=isfinite(delta)?delta:0;
        }
        for (int i=0;i<k;i++) for (int j=0;j<k;j++)
            if ((uint32_t)here->ids[i]==ids[j]) { ++hx_overlap; break; }
        hx_guesses+=k;
        here->pending=0;
    } else here->n=0;
    if (layer+1>=layers || !raw || !path) return 0;
    HxForecast* next=&hx_fc[layer+1];
    HxHistory* h=&hx_recent[layer+1];
    h->issued=h->matched=0;
    if (!hx_rank(next,raw,n,k,pos)) return -2;
    if (h->pause) { --h->pause; return 1; }
    int fd=open(path,O_RDONLY);
    if (fd<0) return -3;
    struct stat st;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<(off_t)n*bytes) {
        close(fd); return -4;
    }
    h->identity=st; h->n=0;
    for (int r=0;r<k && h->n<2;r++) {
        off_t off=(off_t)next->ids[r]*bytes;
        int cached=0;
        for (int i=0;i<hx_width;i++) {
            FEnt* e=&g_fexp[i];
            if (e->valid && e->bytes==bytes && e->off==off && same_file(&st,&e->identity)) {
                cached=1; break;
            }
        }
        if (cached) continue;
        int j=h->n++;
        h->offsets[j]=off;
        if (posix_fadvise(fd,off,bytes,POSIX_FADV_WILLNEED)) ++hx_advice_errors;
        else { h->issued|=1u<<j; ++hx_hints; }
    }
    close(fd);
    return 1;
}
