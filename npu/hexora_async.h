// One bounded read-ahead job. Only the serialized host owns DSP mappings.
// Worker publishes complete rows under the mutex, never writes live slots.
#include <pthread.h>
static pthread_mutex_t hx_mu=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t hx_cv=PTHREAD_COND_INITIALIZER;
static pthread_t hx_thread;
static struct {
    int started, stop, busy, fd, n, bytes;
    struct stat identity;
    off_t offsets[HX_ROUTES];
    unsigned ready, taken;
    uint8_t *data;
    uint64_t submitted, read_bytes, copied, errors, late, skipped;
} hx_io;

static void *hx_reader(void *unused) {
    (void)unused;
    pthread_mutex_lock(&hx_mu);
    for (;;) {
        while (!hx_io.busy && !hx_io.stop) pthread_cond_wait(&hx_cv,&hx_mu);
        if (hx_io.stop && !hx_io.busy) break;
        for (int i=0;i<hx_io.n && !hx_io.stop;i++) {
            pthread_mutex_unlock(&hx_mu);
            int have=0;
            while (have<hx_io.bytes) {
                ssize_t got=pread(hx_io.fd,hx_io.data+(size_t)i*hx_io.bytes+have,
                                  hx_io.bytes-have,hx_io.offsets[i]+have);
                if (got<0 && errno==EINTR) continue;
                if (got<=0) break;
                have+=(int)got;
            }
            struct stat after;
            int valid=have==hx_io.bytes && !fstat(hx_io.fd,&after)
                       && same_file(&after,&hx_io.identity);
            pthread_mutex_lock(&hx_mu);
            hx_io.read_bytes+=have;
            if (valid) hx_io.ready|=1u<<i;
            else hx_io.errors++;
        }
        close(hx_io.fd);
        hx_io.busy=0;
        pthread_cond_broadcast(&hx_cv);
    }
    pthread_mutex_unlock(&hx_mu);
    return NULL;
}
static int hx_submit(int fd,const struct stat *st,const off_t *offsets,int n,int bytes) {
    if (!n) return 0;
    int accepted=0;
    pthread_mutex_lock(&hx_mu);
    if (hx_io.busy || bytes>(64<<20)/n) {
        hx_io.skipped+=n;
        goto out;
    }
    if (!hx_io.started) {
        if (pthread_create(&hx_thread,NULL,hx_reader,NULL)) goto fail;
        hx_io.started=1;
    }
    int copy=fcntl(fd,F_DUPFD_CLOEXEC,0);
    if (copy<0) goto fail;
    uint8_t *data=realloc(hx_io.data,(size_t)n*bytes);
    if (!data) { close(copy); goto fail; }
    hx_io.data=data;
    hx_io.fd=copy;
    hx_io.identity=*st;
    memcpy(hx_io.offsets,offsets,n*sizeof(*offsets));
    hx_io.n=n;
    hx_io.bytes=bytes;
    hx_io.ready=hx_io.taken=0;
    accepted=1;
    hx_io.submitted+=n;
    hx_io.busy=1;
    pthread_cond_signal(&hx_cv);
    goto out;
fail:
    hx_io.errors++;
out:
    pthread_mutex_unlock(&hx_mu);
    return accepted;
}
static int hx_take(const struct stat *st,off_t off,uint8_t *dst,int bytes) {
    if (!hx_io.started) return 0;
    int have=0;
    pthread_mutex_lock(&hx_mu);
    if (bytes==hx_io.bytes && same_file(st,&hx_io.identity)) {
        for (int i=0;i<hx_io.n;i++) {
            unsigned bit=1u<<i;
            if (off!=hx_io.offsets[i] || (hx_io.taken&bit)) continue;
            hx_io.taken|=bit;
            if (hx_io.ready&bit) {
                memcpy(dst,hx_io.data+(size_t)i*bytes,bytes);
                have=bytes;
                hx_io.copied+=bytes;
                hx_pred_useful++;
            } else hx_io.late++;
            break;
        }
    }
    pthread_mutex_unlock(&hx_mu);
    return have;
}
static void hx_async_stop(void) {
    if (hx_io.started) {
        pthread_mutex_lock(&hx_mu);
        hx_io.stop=1;
        pthread_cond_signal(&hx_cv);
        pthread_mutex_unlock(&hx_mu);
        pthread_join(hx_thread,NULL);
    }
    free(hx_io.data);
    memset(&hx_io,0,sizeof hx_io);
}
static void hx_async_report(void) {
    pthread_mutex_lock(&hx_mu);
    fprintf(stderr,"HX_ASYNC submitted=%llu read_bytes=%llu copied_bytes=%llu unconsumed_bytes=%llu late=%llu skipped=%llu errors=%llu busy=%d\n",
        (unsigned long long)hx_io.submitted,(unsigned long long)hx_io.read_bytes,
        (unsigned long long)hx_io.copied,(unsigned long long)(hx_io.read_bytes-hx_io.copied),
        (unsigned long long)hx_io.late,(unsigned long long)hx_io.skipped,
        (unsigned long long)hx_io.errors,hx_io.busy);
    pthread_mutex_unlock(&hx_mu);
}
