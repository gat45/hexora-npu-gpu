// One bounded read-ahead job. Only the serialized host owns DSP mappings.
// Worker publishes complete rows under the mutex, never writes live slots.
#include <pthread.h>
static pthread_mutex_t hx_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t hx_cv = PTHREAD_COND_INITIALIZER;
static pthread_t hx_thread;
enum { HX_IO_QUEUED = 0, HX_IO_READY = 1, HX_IO_FAILED = 2, HX_IO_CANCELLED = 3 };
static struct {
    int started, stop, busy, fd, n, bytes;
    struct stat identity;
    off_t offsets[HX_ROUTES];
    unsigned char state[HX_ROUTES];
    unsigned taken;
    uint8_t *data;
    uint64_t submitted, read_bytes, copied, errors, late, skipped, failed, cancelled;
} hx_io;

static void hx_reader_reset_locked(void) {
    if (hx_io.data) { free(hx_io.data); hx_io.data = NULL; }
    hx_io.stop = 0;
    hx_io.busy = 0;
    hx_io.fd = -1;
    hx_io.n = 0;
    hx_io.bytes = 0;
    hx_io.taken = 0;
    memset(hx_io.state, 0, sizeof hx_io.state);
}

static void *hx_reader(void *unused) {
    (void)unused;
    pthread_mutex_lock(&hx_mu);
    for (;;) {
        while (!hx_io.busy && !hx_io.stop) pthread_cond_wait(&hx_cv, &hx_mu);
        if (hx_io.stop && !hx_io.busy) break;
        int n = hx_io.n;
        for (int i = 0; i < n; i++) {
            if (hx_io.stop) break;
            int already = hx_io.state[i] != HX_IO_QUEUED;
            pthread_mutex_unlock(&hx_mu);
            int have = 0;
            if (!already) {
                while (have < hx_io.bytes) {
                    ssize_t got = pread(hx_io.fd,
                        hx_io.data + (size_t)i * hx_io.bytes + have,
                        (size_t)(hx_io.bytes - have), hx_io.offsets[i] + have);
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) break;
                    have += (int)got;
                }
            }
            struct stat after;
            int valid = !already && have == hx_io.bytes && !fstat(hx_io.fd, &after)
                        && same_file(&after, &hx_io.identity);
            pthread_mutex_lock(&hx_mu);
            if (!already) {
                hx_io.read_bytes += (uint64_t)have;
                if (valid) hx_io.state[i] = HX_IO_READY;
                else { hx_io.state[i] = HX_IO_FAILED; hx_io.errors++; }
            }
        }
        close(hx_io.fd);
        hx_io.fd = -1;
        hx_io.busy = 0;
        pthread_cond_broadcast(&hx_cv);
    }
    pthread_mutex_unlock(&hx_mu);
    return NULL;
}

static int hx_submit(int fd, const struct stat *st, const off_t *offsets,
                     int n, int bytes) {
    if (!n) return 0;
    int accepted = 0;
    pthread_mutex_lock(&hx_mu);
    if (hx_io.busy || bytes > (64 << 20) / n) {
        hx_io.skipped += (uint64_t)n;
        goto out;
    }
    if (!hx_io.started) {
        hx_io.stop = 0;
        if (pthread_create(&hx_thread, NULL, hx_reader, NULL)) goto fail;
        hx_io.started = 1;
    }
    int copy = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (copy < 0) goto fail;
    uint8_t *data = realloc(hx_io.data, (size_t)n * (size_t)bytes);
    if (!data) { close(copy); goto fail; }
    hx_io.data = data;
    hx_io.fd = copy;
    hx_io.identity = *st;
    memcpy(hx_io.offsets, offsets, (size_t)n * sizeof(*offsets));
    hx_io.n = n;
    hx_io.bytes = bytes;
    memset(hx_io.state, HX_IO_QUEUED, sizeof hx_io.state);
    hx_io.taken = 0;
    accepted = 1;
    hx_io.submitted += (uint64_t)n;
    hx_io.busy = 1;
    pthread_cond_signal(&hx_cv);
    goto out;
fail:
    hx_io.errors++;
out:
    pthread_mutex_unlock(&hx_mu);
    return accepted;
}

// Returns 1 when ready and copied, 0 otherwise; *state distinguishes:
// 0 = queued/in flight, 1 = ready, 2 = failed, 3 = cancelled, 4 = absent/consumed.
static int hx_take(const struct stat *st, off_t off, uint8_t *dst, int bytes,
                   int *out_state) {
    int have = 0;
    if (out_state) *out_state = 4;
    pthread_mutex_lock(&hx_mu);
    if (!hx_io.started || bytes != hx_io.bytes ||
        !same_file(st, &hx_io.identity)) {
        pthread_mutex_unlock(&hx_mu);
        return 0;
    }
    for (int i = 0; i < hx_io.n; i++) {
        unsigned bit = 1u << i;
        if (off != hx_io.offsets[i]) continue;
        if (hx_io.taken & bit) { if (out_state) *out_state = 4; break; }
        unsigned char state = hx_io.state[i];
        if (state == HX_IO_READY) {
            hx_io.taken |= bit;
            memcpy(dst, hx_io.data + (size_t)i * (size_t)bytes, (size_t)bytes);
            have = bytes;
            hx_io.copied += (uint64_t)bytes;
            hx_pred_useful++;
            if (out_state) *out_state = HX_IO_READY;
        } else if (state == HX_IO_FAILED) {
            hx_io.taken |= bit;
            hx_io.failed++;
            if (out_state) *out_state = HX_IO_FAILED;
        } else if (state == HX_IO_CANCELLED) {
            hx_io.taken |= bit;
            hx_io.cancelled++;
            if (out_state) *out_state = HX_IO_CANCELLED;
        } else {
            // Still in flight: do not consume it; caller can fall back to
            // synchronous demand read and a later demand may still take it.
            hx_io.late++;
            if (out_state) *out_state = HX_IO_QUEUED;
        }
        break;
    }
    pthread_mutex_unlock(&hx_mu);
    return have;
}

static void hx_async_stop(void) {
    pthread_mutex_lock(&hx_mu);
    int started = hx_io.started;
    if (started) {
        hx_io.stop = 1;
        pthread_cond_broadcast(&hx_cv);
    }
    pthread_mutex_unlock(&hx_mu);
    if (started) pthread_join(hx_thread, NULL);
    pthread_mutex_lock(&hx_mu);
    if (started) {
        for (int i = 0; i < hx_io.n; i++) {
            if (hx_io.state[i] == HX_IO_QUEUED) {
                hx_io.state[i] = HX_IO_CANCELLED;
                hx_io.cancelled++;
            }
        }
        hx_io.started = 0;
    }
    // Ne jamais reinitialiser mutex/cond POSIX par memset : seuls les champs
    // de donnees sont remis a zero, les synchronisations restent valides.
    hx_reader_reset_locked();
    pthread_mutex_unlock(&hx_mu);
}

static void hx_async_report(void) {
    pthread_mutex_lock(&hx_mu);
    fprintf(stderr,
        "HX_ASYNC submitted=%llu read_bytes=%llu copied_bytes=%llu unconsumed_bytes=%llu late=%llu skipped=%llu errors=%llu failed=%llu cancelled=%llu busy=%d\n",
        (unsigned long long)hx_io.submitted, (unsigned long long)hx_io.read_bytes,
        (unsigned long long)hx_io.copied,
        (unsigned long long)(hx_io.read_bytes - hx_io.copied),
        (unsigned long long)hx_io.late, (unsigned long long)hx_io.skipped,
        (unsigned long long)hx_io.errors, (unsigned long long)hx_io.failed,
        (unsigned long long)hx_io.cancelled, hx_io.busy);
    pthread_mutex_unlock(&hx_mu);
}
