// Hexora NPU client: minimal C ABI loaded by the Rust engine (src/npu.rs).
// Routed experts stay in the compact 576-byte layout through all host paths.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
#include <sys/stat.h>
#include <time.h>
#include <pthread.h>
#include <hexora_npu.h>
#include <remote.h>
#include <rpcmem.h>
#include <dspqueue.h>
#define HX_DSPQUEUE 1
#define HEX_RPCMEM_HEAP 25
#define HEX_RPCMEM_FLAGS 1
#define HEX_DQ_BYTES (4u * 1024u * 1024u)
#define HEX_DQ_XOFF 128u
#define HEX_DQ_YOFF (128u + 65536u)

static remote_handle64 g_h = 0;
static int g_open_rc = -1;
static int g_domain = 3;
static dspqueue_t g_dq = NULL;
static void* g_dqbuf = NULL;
static uint32_t g_dqsize = 0;
static int g_dqfd = -1;
static uint64_t g_dqseq = 0;
static uint64_t g_dq_calls = 0, g_dq_ok = 0, g_dq_fail = 0;
static uint64_t g_dq_ns[8] = {0};
static uint64_t g_dq_nops[8] = {0};
static int g_dq_worker_started = 0, g_dq_mapped = 0;
static int g_dq_state = 0; // 0=off, 1=ready, -1=failed
static uint64_t dq_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static int dspqueue_enabled(void) {
    const char* v = getenv("HEXORA_DSPQUEUE");
    return v && *v && strcmp(v, "0") != 0;
}

int hexora_client_open(void) {
    if (g_h != 0) return 0;
    const char *dom = "cdsp";
    int domain_id = 3;
    struct remote_rpc_effective_domain_id eff;
    memset(&eff, 0, sizeof(eff));
    eff.domain_name = (char *)dom;
    eff.domain_name_len = (int)strlen(dom);
    int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff));
    if (err == 0) domain_id = eff.effective_domain_id;
    g_domain = domain_id;
    struct remote_rpc_control_unsigned_module u;
    memset(&u, 0, sizeof(u));
    u.domain = domain_id;
    u.enable = 1;
    err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
    if (err != 0) { g_open_rc = -2; return -2; }
    fastrpc_manage_dsp_lib_path p;
    memset(&p, 0, sizeof(p));
    p.effec_domain_id = domain_id;
    p.type = FASTRPC_SET_PATH;
    p.path = (char *)"/data/local/tmp";
    p.pathlen = (int)strlen(p.path) + 1;
    (void)remote_session_control(FASTRPC_MANAGE_DSP_LIBRARY_PATH, &p, sizeof(p));
    char uri[256];
    snprintf(uri, sizeof(uri), "%s&_dom=%s&_session=0", hexora_npu_URI, dom);
    remote_handle64 h = 0;
    int oerr = hexora_npu_open(uri, &h);
    if (oerr != 0) { g_open_rc = -3; return -3; }
    g_h = h;
    g_open_rc = 0;
    return 0;
}

static int fexp_release_all(void);
static int dense_release_all(void);

static int dq_shutdown(void);

static int dq_init(void) {
    if (g_dq_state == 1) return 0;
    if (g_dq_state < 0) return -1;
    if (g_h == 0 && hexora_client_open() != 0) { g_dq_state = -1; return -1; }
    if (dspqueue_create(CDSP_DOMAIN_ID, 0, 0, 0, NULL, NULL, NULL, &g_dq) != 0 || !g_dq) {
        g_dq = NULL; g_dq_state = -1; return -1;
    }
    uint64_t qid = 0;
    if (dspqueue_export(g_dq, &qid) != 0 || hexora_npu_queue_start(g_h, qid) != 0) {
        dspqueue_close(g_dq); g_dq = NULL; g_dq_state = -1; return -1;
    }
    g_dq_worker_started = 1;
    usleep(200000); // let the DSP worker import the queue
    g_dqbuf = rpcmem_alloc2(HEX_RPCMEM_HEAP, HEX_RPCMEM_FLAGS, HEX_DQ_BYTES);
    if (!g_dqbuf) goto fail;
    memset(g_dqbuf, 0, HEX_DQ_BYTES);
    g_dqfd = rpcmem_to_fd(g_dqbuf);
    if (g_dqfd < 0) goto fail;
    if (fastrpc_mmap(g_domain, g_dqfd, g_dqbuf, 0, HEX_DQ_BYTES, FASTRPC_MAP_FD) != 0) goto fail;
    g_dq_mapped = 1;
    g_dqsize = HEX_DQ_BYTES;
    g_dq_state = 1;
    return 0;
fail:
    (void)dq_shutdown();
    g_dq_state = -1;
    return -1;
}

static int dq_shutdown(void) {
    if (dspqueue_enabled() && g_dq_calls) {
        fprintf(stderr, "HEXORA_DSPQUEUE calls=%llu ok=%llu failed=%llu batch=%llu/%llums matvec=%llu/%llums grp=%llu/%llums\n",
            (unsigned long long)g_dq_calls, (unsigned long long)g_dq_ok,
            (unsigned long long)(g_dq_calls - g_dq_ok),
            (unsigned long long)g_dq_nops[1], (unsigned long long)(g_dq_ns[1]/1000000ull),
            (unsigned long long)g_dq_nops[3], (unsigned long long)(g_dq_ns[3]/1000000ull),
            (unsigned long long)g_dq_nops[2], (unsigned long long)(g_dq_ns[2]/1000000ull));
    }
    g_dq_state = -1; // No more submissions while stopping.
    if (g_dq_worker_started) {
        if (hexora_npu_queue_stop(g_h) != 0) return -1;
        uint32_t run = 1, msgs = 0;
        int32_t worker_rc = 0;
        for (unsigned attempt = 0; attempt < 200; ++attempt) {
            if (hexora_npu_queue_status(g_h, &msgs, &worker_rc, &run) != 0) return -1;
            if (!run) break;
            usleep(1000);
        }
        if (run) return -1; // Keep mapping and handle alive; retry close.
        g_dq_worker_started = 0;
    }
    if (g_dq_mapped) {
        if (fastrpc_munmap(g_domain, g_dqfd, g_dqbuf, HEX_DQ_BYTES) != 0) return -1;
        g_dq_mapped = 0;
    }
    if (g_dq) {
        if (dspqueue_close(g_dq) != 0) return -1;
        g_dq = NULL;
    }
    if (g_dqbuf) rpcmem_free(g_dqbuf);
    g_dqbuf = NULL; g_dqfd = -1; g_dqsize = 0;
    g_dq_state = 0;
    return 0;
}

/* Submit one 32-byte request message referencing g_dqbuf and wait for the
 * 192-byte response. payload_size is the referenced buffer size. */
static int dq_call(uint32_t op, uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                   uint32_t payload_size, uint8_t* rsp_out) {
    ++g_dq_calls;
    uint64_t t0 = dq_now_ns();
    if (dq_init() != 0 || payload_size > g_dqsize) return -1;
    uint8_t msg[32];
    memset(msg, 0, sizeof(msg));
    uint64_t seq = ++g_dqseq;
    memcpy(msg + 0, &seq, 8);
    memcpy(msg + 8, &op, 4);
    memcpy(msg + 12, &a, 4);
    memcpy(msg + 16, &b, 4);
    memcpy(msg + 20, &c, 4);
    memcpy(msg + 24, &d, 4);
    struct dspqueue_buffer ob;
    memset(&ob, 0, sizeof(ob));
    ob.fd = (uint32_t)g_dqfd;
    ob.size = payload_size;
    ob.offset = 0;
    ob.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    ob.ptr = g_dqbuf;
    int rc = dspqueue_write(g_dq, 0, 1, &ob, sizeof(msg), msg, 200000);
    if (rc != 0) { g_dq_state = -1; return -1; }
    uint8_t rmsg[192];
    const char* wait = getenv("HEXORA_DSPQUEUE_WAIT");
    const int blocking = wait && strcmp(wait, "block") == 0;
    for (uint32_t polls = 0; polls < 2000000u; ++polls) {
        uint32_t flags = 0, nbufs = 0, mlen = 0;
        struct dspqueue_buffer rb;
        memset(&rb, 0, sizeof(rb));
        rc = blocking ? dspqueue_read(g_dq, &flags, 1, &nbufs, &rb, sizeof(rmsg), &mlen, rmsg, 2000000u)
                      : dspqueue_read_noblock(g_dq, &flags, 1, &nbufs, &rb, sizeof(rmsg), &mlen, rmsg);
        if (rc == 0) {
            if (mlen != sizeof(rmsg)) { g_dq_state = -1; return -2; }
            uint64_t rseq = 0; uint32_t status = 0;
            memcpy(&rseq, rmsg, 8);
            memcpy(&status, rmsg + 24, 4);
            if (rseq != seq) { g_dq_state = -1; return -3; }
            if (status != 1) return -3;
            if (rsp_out) memcpy(rsp_out, rmsg, sizeof(rmsg));
            ++g_dq_ok;
            if (op < 8) { g_dq_ns[op] += dq_now_ns() - t0; g_dq_nops[op]++; }
            return 0;
        }
        if (blocking || rc != 0x204) { g_dq_state = -1; return -4; }
        // Tight poll like the observed host loop; no sleep on the hot path.
        #if defined(__aarch64__)
        if ((polls & 4095u) == 0) __asm__ volatile("yield" ::: "memory");
        #endif
    }
    g_dq_state = -1;
    return -5;
}

int hexora_client_close(void) {
    if (g_h != 0) {
        if (dq_shutdown() != 0) {
            fprintf(stderr, "HEXORA_DSPQUEUE: close postponed; live queue or mapping\n");
            return -1;
        }
        if (!dense_release_all()) {
            fprintf(stderr, "HEXORA_DENSE: close postponed; live mapping\n");
            return -1;
        }
        if (!fexp_release_all()) {
            fprintf(stderr, "HEXORA_EXPERT: close postponed; live mapping\n");
            return -1;
        }
        hexora_npu_close(g_h);
        g_h = 0;
        g_open_rc = -1;
    }
    return 0;
}

int hexora_client_is_open(void) { return g_h != 0 ? 1 : 0; }
int hexora_client_open_rc(void) { return g_open_rc; }

int hexora_client_queue_start(uint64_t queue_id) {
    if (g_h == 0 && hexora_client_open() != 0) return -1;
    return (int)hexora_npu_queue_start(g_h, queue_id);
}
int hexora_client_queue_stop(void) {
    if (g_h == 0) return -1;
    return (int)hexora_npu_queue_stop(g_h);
}
int hexora_client_queue_status(uint32_t* msgs, int32_t* rc_out, uint32_t* run) {
    if (g_h == 0) return -1;
    return (int)hexora_npu_queue_status(g_h, msgs, rc_out, run);
}

static void dense_flush_range(void* p, size_t n);

// ---------------------------------------------------------------------------
// Dense NPU tensor path (hexora-dense): host tiles a GGUF quantized tenso
// into Hexora tiles inside an rpcmem block, maps it zero-copy into the DSP
// via dense_map(fd), and runs dense_matvec by slot id.
// ---------------------------------------------------------------------------

// Unified DSP mapping budget: 768 slots for dense tensors (0..767) and
// 511 expert slots + 1 compact staging (512..1023) on the DSP side.
#define HEX_DENSE_MAX 768

typedef struct {
    void* base;
    int fd;
    uint64_t size;
    uint32_t dsp_slot;
    int rows;
    int cols;
    int kind;
    int used;
} DenseEnt;

static DenseEnt g_dense[HEX_DENSE_MAX];
static uint64_t g_dense_bytes;

static void dense_flush_range(void* p, size_t n) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)63u;
    uintptr_t e = (uintptr_t)p + n;
    for (; a < e; a += 64u) {
        __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    }
    __asm__ volatile("dsb ish" ::: "memory");
    __asm__ volatile("isb" ::: "memory");
}

static float dense_f16(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, o;
    if (e == 0) {
        if (m == 0) o = s;
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu; o = s | (e << 23) | (m << 13); }
    } else if (e == 31) o = s | 0x7f800000u | (m << 13);
    else o = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &o, 4); return f;
}
static uint16_t dense_f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - e;
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) { m++; if (m == 0x400u) { m = 0; e++; if (e >= 31) return (uint16_t)(sign | 0x7c00u); } }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}

static int dense_tile_tensor(uint8_t* dst, int kind, int rows, int cols, const uint8_t* src) {
    uint32_t nk = (uint32_t)(cols / 32);
    if (kind == 0) { // Q4_K, block 256 -> 144 B
        if (cols % 256) return -1;
        int blocks = cols / 256;
        size_t row_bytes = (size_t)blocks * 144u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = src + (size_t)r * row_bytes;
            int ct = r >> 5, rl = r & 31;
            for (int b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + (size_t)b * 144u;
                float d = dense_f16((uint16_t)(blk[0] | (blk[1] << 8)));
                float dmin = dense_f16((uint16_t)(blk[2] | (blk[3] << 8)));
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                for (int t = 0; t < 8; ++t) {
                    uint32_t sc, mn;
                    if (t < 4) { sc = scales[t] & 63u; mn = scales[t + 4] & 63u; }
                    else {
                        sc = (uint32_t)(scales[t + 4] & 0x0f) | ((uint32_t)(scales[t - 4] >> 6) << 4);
                        mn = (uint32_t)(scales[t + 4] >> 4) | ((uint32_t)(scales[t] >> 6) << 4);
                    }
                    uint32_t kt = (uint32_t)b * 8u + (uint32_t)t;
                    uint8_t* tile = dst + ((size_t)ct * nk + kt) * 640u;
                    uint16_t sf = dense_f32_to_f16(d * (float)sc);
                    uint16_t bf = dense_f32_to_f16(dmin * (float)mn);
                    memcpy(tile + 512u + 2u * rl, &sf, 2);
                    memcpy(tile + 576u + 2u * rl, &bf, 2);
                    int j = t >> 1, high = t & 1;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t byte = qs[j * 32 + l];
                        uint8_t nib = high ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0f);
                        tile[(size_t)(l >> 1) * 32u + (size_t)rl] |= (uint8_t)(nib << ((l & 1) * 4));
                    }
                }
            }
        }
        return 0;
    } else if (kind == 1) { // Q4_0, block 32 -> 18 B
        size_t row_bytes = (size_t)nk * 18u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = src + (size_t)r * row_bytes;
            int ct = r >> 5, rl = r & 31;
            for (uint32_t kt = 0; kt < nk; ++kt) {
                const uint8_t* blk = row + (size_t)kt * 18u;
                uint8_t* tile = dst + ((size_t)ct * nk + kt) * 640u;
                memcpy(tile + 512u + 2u * rl, blk, 2);
                const uint8_t* qs = blk + 2;
                for (int l = 0; l < 32; ++l) {
                    uint8_t byte = qs[l & 15];
                    uint8_t nib = (l < 16) ? (uint8_t)(byte & 0x0f) : (uint8_t)(byte >> 4);
                    tile[(size_t)(l >> 1) * 32u + (size_t)rl] |= (uint8_t)(nib << ((l & 1) * 4));
                }
            }
        }
        return 0;
    } else if (kind == 2) { // Q6_K, block 256 -> 210 B
        if (cols % 256) return -1;
        int blocks = cols / 256;
        size_t row_bytes = (size_t)blocks * 210u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = src + (size_t)r * row_bytes;
            int ct = r >> 5, rl = r & 31;
            for (int b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + (size_t)b * 210u;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = (const int8_t*)(blk + 192);
                float d = dense_f16((uint16_t)(blk[208] | (blk[209] << 8)));
                for (int t = 0; t < 8; ++t) {
                    int h = t >> 2, tt = t & 3;
                    const uint8_t* qlh = ql + h * 64;
                    const uint8_t* qhh = qh + h * 32;
                    int sb = h * 8 + 2 * tt;
                    uint32_t kt = (uint32_t)b * 8u + (uint32_t)t;
                    uint8_t* tile = dst + ((size_t)ct * nk + kt) * 1152u;
                    uint16_t slo = dense_f32_to_f16(d * (float)sc[sb]);
                    uint16_t shi = dense_f32_to_f16(d * (float)sc[sb + 1]);
                    memcpy(tile + 1024u + 2u * rl, &slo, 2);
                    memcpy(tile + 1088u + 2u * rl, &shi, 2);
                    for (int l = 0; l < 32; ++l) {
                        uint8_t q6;
                        if (tt == 0) q6 = (uint8_t)((qlh[l] & 0x0f) | ((qhh[l] & 3) << 4));
                        else if (tt == 1) q6 = (uint8_t)((qlh[l + 32] & 0x0f) | (((qhh[l] >> 2) & 3) << 4));
                        else if (tt == 2) q6 = (uint8_t)((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4));
                        else q6 = (uint8_t)((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4));
                        tile[(size_t)(l >> 2) * 128u + (size_t)rl * 4u + (size_t)(l & 3)] = q6;
                    }
                }
            }
        }
        return 0;
    }
    return -1;
}

int hexora_client_dense_register(int ty, int rows, int cols, const void* src, int len) {
    if (g_h == 0 && hexora_client_open() != 0) return -100;
    if (!src || len <= 0 || rows <= 0 || cols <= 0 || (cols & 31)) return -101;
    int kind = -1;
    int tile_bytes = 0;
    if (ty == 12) { if (rows < 32) { kind = 4; tile_bytes = 0; } else { kind = 0; tile_bytes = 640; } }
    else if (ty == 2) { kind = 1; tile_bytes = 640; }
    else if (ty == 14) { kind = 2; tile_bytes = 1152; }
    else if (ty == 0) { kind = 3; tile_bytes = 4; }
    else return -102;
    if ((kind == 0 || kind == 2 || kind == 4) && (cols % 256)) return -103;
    uint64_t expected;
    if (kind == 3) expected = (uint64_t)(unsigned)rows * (unsigned)cols * 4u;
    else if (kind == 4) expected = (uint64_t)(unsigned)rows * (unsigned)(cols / 256) * 144u;
    else {
        unsigned block = kind == 1 ? 32u : 256u;
        unsigned encoded = kind == 1 ? 18u : kind == 0 ? 144u : 210u;
        expected = (uint64_t)(unsigned)rows * (unsigned)(cols / block) * encoded;
    }
    if (expected != (uint64_t)(unsigned)len) return -110;
    int free_idx = -1;
    for (int i = 0; i < HEX_DENSE_MAX; ++i) { if (!g_dense[i].used) { free_idx = i; break; } }
    if (free_idx < 0) return -104;
    uint32_t nk = (uint32_t)(cols / 32);
    uint32_t nct = ((uint32_t)rows + 31u) / 32u;
    uint64_t bytes = kind == 3 ? (uint64_t)rows * (uint64_t)cols * 4u
                    : kind == 4 ? (uint64_t)rows * (uint64_t)(cols / 256) * 144u
                               : (uint64_t)nct * nk * (uint64_t)tile_bytes;
    uint64_t alloc = (bytes + 128u + 4095u) & ~(uint64_t)4095u;
    if (alloc < bytes || alloc > (uint64_t)SIZE_MAX - 4096u) return -110;
    void* base = rpcmem_alloc2(HEX_RPCMEM_HEAP, HEX_RPCMEM_FLAGS, (size_t)alloc);
    if (!base) { fprintf(stderr, "HEXORA_DENSE: rpcmem_alloc2(%llu) failed (live=%llu)\n", (unsigned long long)alloc, (unsigned long long)g_dense_bytes); return -105; }
    memset(base, 0, (size_t)alloc);
    if (kind == 4) {
        memcpy(base, src, (size_t)rows * (size_t)(cols / 256) * 144u);
    } else if (kind == 3) {
        const float* s = (const float*)src;
        float* d = (float*)base;
        if ((rows & 31) == 0) {
            // transposed [cols][rows] so HVX can compute 32 rows in parallel
            // while keeping the exact per-row c-order summation.
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    d[(size_t)c * (size_t)rows + (size_t)r] = s[(size_t)r * (size_t)cols + (size_t)c];
        } else {
            memcpy(base, src, (size_t)rows * (size_t)cols * 4u);
        }
    } else if (dense_tile_tensor((uint8_t*)base, kind, rows, cols, (const uint8_t*)src) != 0) {
        rpcmem_free(base); return -106;
    }
    int fd = rpcmem_to_fd(base);
    if (fd < 0) { fprintf(stderr, "HEXORA_DENSE: rpcmem_to_fd failed\n"); rpcmem_free(base); return -107; }
    int mrc = fastrpc_mmap(g_domain, fd, base, 0, (size_t)alloc, FASTRPC_MAP_FD_DELAYED);
    if (mrc != 0) { fprintf(stderr, "HEXORA_DENSE: fastrpc_mmap rc=%d fd=%d size=%llu live=%llu\n", mrc, fd, (unsigned long long)alloc, (unsigned long long)g_dense_bytes); rpcmem_free(base); return -109; }
    dense_flush_range(base, (size_t)alloc);
    uint32_t slot = 0;
    int rc = (int)hexora_npu_dense_map(g_h, fd, alloc, &slot);
    if (rc != 0) {
        fprintf(stderr, "HEXORA_DENSE: dense_map rc=%d size=%llu\n", rc, (unsigned long long)alloc);
        if (!fastrpc_munmap(g_domain, fd, base, (size_t)alloc)) rpcmem_free(base);
        else {
            DenseEnt* q = &g_dense[free_idx];
            q->base = base; q->fd = fd; q->size = alloc; q->used = 2;
        }
        return -108;
    }
    DenseEnt* e = &g_dense[free_idx];
    e->base = base; e->fd = fd; e->size = alloc; e->dsp_slot = slot;
    e->rows = rows; e->cols = cols; e->kind = kind; e->used = 1;
    g_dense_bytes += alloc;
    return free_idx;
}

int hexora_client_dense_matvec(int handle, const float* x, float* y) {
    if (handle < 0 || handle >= HEX_DENSE_MAX || g_dense[handle].used != 1) return -1;
    DenseEnt* e = &g_dense[handle];
    if (g_h == 0 && hexora_client_open() != 0) return -2;
#ifdef HX_DSPQUEUE
    if (dspqueue_enabled() && e->cols >= 32 && e->cols <= 16384 && (e->cols & 31) == 0) {
        uint64_t need = (uint64_t)HEX_DQ_YOFF + (uint64_t)e->rows * sizeof(float);
        uint64_t xneed = (uint64_t)HEX_DQ_XOFF + (uint64_t)e->cols * sizeof(float);
        if (xneed > need) need = xneed;
        if (need <= HEX_DQ_BYTES && dq_init() == 0) {
            memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, x, (size_t)e->cols * sizeof(float));
            uint8_t rsp[192];
            uint32_t dkind = (uint32_t)e->kind;
            const char* hmx = getenv("HEXORA_HMX");
            if ((e->kind == 0 || e->kind == 1) && hmx && *hmx && strcmp(hmx, "0") != 0)
                dkind += 8u;
            if (dq_call(3u, e->dsp_slot, (uint32_t)e->cols, (uint32_t)e->rows,
                        dkind, (uint32_t)need, rsp) == 0) {
                memcpy(y, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)e->rows * sizeof(float));
                return 0;
            }
        }
    }
    if (g_dq_state < 0 && g_dq_worker_started) return -6;
#endif
    return (int)hexora_npu_dense_matvec(g_h, e->dsp_slot, x, e->cols, y, e->rows,
                                        (uint32_t)e->rows, (uint32_t)e->cols, (uint32_t)e->kind);
}

int hexora_client_hc_mix(int down_h, int up_h, const float* xn, int dm, int hc, float* mix) {
    if (down_h < 0 || down_h >= HEX_DENSE_MAX || up_h < 0 || up_h >= HEX_DENSE_MAX) return -1;
    if (g_dense[down_h].used != 1 || g_dense[up_h].used != 1) return -1;
    if (!xn || !mix || dm < 1 || dm > 2048 || hc < 1 || hc > 4) return -2;
    DenseEnt* de = &g_dense[down_h]; DenseEnt* ue = &g_dense[up_h];
    uint64_t d = (uint64_t)dm * (uint64_t)hc;
    if ((uint64_t)de->cols != d || (uint64_t)ue->rows != d || ue->cols != de->rows ||
        de->rows < 1 || de->rows > 512) return -3;
    uint64_t need = (uint64_t)HEX_DQ_YOFF + (uint64_t)dm * sizeof(float);
    if (need > HEX_DQ_BYTES || dq_init() != 0) return -4;
    uint32_t hdr[7];
    hdr[0] = (uint32_t)dm; hdr[1] = (uint32_t)hc; hdr[2] = de->dsp_slot;
    hdr[3] = ue->dsp_slot; hdr[4] = (uint32_t)de->rows;
    hdr[5] = (uint32_t)de->kind; hdr[6] = (uint32_t)ue->kind;
    memcpy(g_dqbuf, hdr, sizeof(hdr));
    memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, xn, (size_t)d * sizeof(float));
    uint8_t rsp[192];
    if (dq_call(4u, (uint32_t)dm, (uint32_t)hc, (uint32_t)de->rows, 0u, (uint32_t)need, rsp) != 0) return -5;
    memcpy(mix, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)dm * sizeof(float));
    return 0;
}

int hexora_client_hc_mix_inj(int down_h, int up_h, int inj_h, const float* xn,
                             int dm, int hc, float* mix, float* inj) {
    if (down_h < 0 || down_h >= HEX_DENSE_MAX || up_h < 0 || up_h >= HEX_DENSE_MAX ||
        inj_h < 0 || inj_h >= HEX_DENSE_MAX) return -1;
    if (g_dense[down_h].used != 1 || g_dense[up_h].used != 1 || g_dense[inj_h].used != 1) return -1;
    if (!xn || !mix || !inj || dm < 1 || dm > 2048 || hc < 1 || hc > 4) return -2;
    DenseEnt* de = &g_dense[down_h]; DenseEnt* ue = &g_dense[up_h]; DenseEnt* ie = &g_dense[inj_h];
    uint64_t d = (uint64_t)dm * (uint64_t)hc;
    if ((uint64_t)de->cols != d || (uint64_t)ue->rows != d || ue->cols != de->rows ||
        de->rows < 1 || de->rows > 512) return -3;
    if ((uint64_t)ie->cols != d || ie->rows != hc || ie->kind != 4) return -3;
    uint64_t y2off = ((uint64_t)HEX_DQ_YOFF + (uint64_t)dm * 4u + 63u) & ~(uint64_t)63u;
    uint64_t need = y2off + (uint64_t)hc * 4u;
    if (need > HEX_DQ_BYTES || dq_init() != 0) return -4;
    uint8_t hdr[128];
    memset(hdr, 0, sizeof(hdr));
    uint32_t w[11] = { (uint32_t)dm, (uint32_t)hc, de->dsp_slot, ue->dsp_slot,
                       (uint32_t)de->rows, (uint32_t)de->kind, (uint32_t)ue->kind,
                       ie->dsp_slot, (uint32_t)ie->rows, (uint32_t)ie->kind, (uint32_t)y2off };
    memcpy(hdr, w, sizeof(w));
    uint32_t magic = 0x48434d58u;
    memcpy(hdr + 100, &magic, 4);
    memcpy(g_dqbuf, hdr, sizeof(hdr));
    memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, xn, (size_t)d * sizeof(float));
    uint8_t rsp[192];
    if (dq_call(4u, (uint32_t)dm, (uint32_t)hc, (uint32_t)de->rows, 0u, (uint32_t)need, rsp) != 0) return -5;
    memcpy(mix, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)dm * sizeof(float));
    memcpy(inj, (uint8_t*)g_dqbuf + y2off, (size_t)hc * sizeof(float));
    return 0;
}

int hexora_client_hc_mix_g(int down_h, int up_h, const float* xn, int dm, int hc, float* g) {
    if (down_h < 0 || down_h >= HEX_DENSE_MAX || up_h < 0 || up_h >= HEX_DENSE_MAX) return -1;
    if (g_dense[down_h].used != 1 || g_dense[up_h].used != 1) return -1;
    if (!xn || !g || dm < 1 || dm > 2048 || hc < 1 || hc > 4) return -2;
    DenseEnt* de = &g_dense[down_h]; DenseEnt* ue = &g_dense[up_h];
    uint64_t d = (uint64_t)dm * (uint64_t)hc;
    if ((uint64_t)de->cols != d || (uint64_t)ue->rows != d || ue->cols != de->rows ||
        de->rows < 1 || de->rows > 512) return -3;
    uint64_t need = (uint64_t)HEX_DQ_YOFF + d * sizeof(float);
    if (need > HEX_DQ_BYTES || dq_init() != 0) return -4;
    uint8_t hdr[128];
    memset(hdr, 0, sizeof(hdr));
    uint32_t w[7] = { (uint32_t)dm, (uint32_t)hc, de->dsp_slot, ue->dsp_slot,
                      (uint32_t)de->rows, (uint32_t)de->kind, (uint32_t)ue->kind };
    uint32_t magic = 0x48434d59u;
    memcpy(hdr, w, sizeof(w));
    memcpy(hdr + 100, &magic, 4);
    memcpy(g_dqbuf, hdr, sizeof(hdr));
    memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, xn, (size_t)d * sizeof(float));
    uint8_t rsp[192];
    if (dq_call(4u, (uint32_t)dm, (uint32_t)hc, (uint32_t)de->rows, 0u, (uint32_t)need, rsp) != 0) return -5;
    memcpy(g, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)d * sizeof(float));
    return 0;
}

int hexora_client_hc_mix_inj_g(int down_h, int up_h, int inj_h, const float* xn,
                               int dm, int hc, float* g, float* inj) {
    if (down_h < 0 || down_h >= HEX_DENSE_MAX || up_h < 0 || up_h >= HEX_DENSE_MAX ||
        inj_h < 0 || inj_h >= HEX_DENSE_MAX) return -1;
    if (g_dense[down_h].used != 1 || g_dense[up_h].used != 1 || g_dense[inj_h].used != 1) return -1;
    if (!xn || !g || !inj || dm < 1 || dm > 2048 || hc < 1 || hc > 4) return -2;
    DenseEnt* de = &g_dense[down_h]; DenseEnt* ue = &g_dense[up_h]; DenseEnt* ie = &g_dense[inj_h];
    uint64_t d = (uint64_t)dm * (uint64_t)hc;
    if ((uint64_t)de->cols != d || (uint64_t)ue->rows != d || ue->cols != de->rows ||
        de->rows < 1 || de->rows > 512) return -3;
    if ((uint64_t)ie->cols != d || ie->rows != hc || ie->kind != 4) return -3;
    uint64_t y2off = ((uint64_t)HEX_DQ_YOFF + d * 4u + 63u) & ~(uint64_t)63u;
    uint64_t need = y2off + (uint64_t)hc * 4u;
    if (need > HEX_DQ_BYTES || dq_init() != 0) return -4;
    uint8_t hdr[128];
    memset(hdr, 0, sizeof(hdr));
    uint32_t w[11] = { (uint32_t)dm, (uint32_t)hc, de->dsp_slot, ue->dsp_slot,
                       (uint32_t)de->rows, (uint32_t)de->kind, (uint32_t)ue->kind,
                       ie->dsp_slot, (uint32_t)ie->rows, (uint32_t)ie->kind, (uint32_t)y2off };
    uint32_t magic = 0x48434d5au;
    memcpy(hdr, w, sizeof(w));
    memcpy(hdr + 100, &magic, 4);
    memcpy(g_dqbuf, hdr, sizeof(hdr));
    memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, xn, (size_t)d * sizeof(float));
    uint8_t rsp[192];
    if (dq_call(4u, (uint32_t)dm, (uint32_t)hc, (uint32_t)de->rows, 0u, (uint32_t)need, rsp) != 0) return -5;
    memcpy(g, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)d * sizeof(float));
    memcpy(inj, (uint8_t*)g_dqbuf + y2off, (size_t)hc * sizeof(float));
    return 0;
}

int hexora_client_gdn_init(int layer, int dc, int cc, int ds, int nv, int nkh, int inner,
                           const float* conv_w, const float* norm_w,
                           const float* dt_bias, const float* a) {
    if (layer < 0 || layer >= 64 || dc < 1 || cc < 1 || ds < 1 || nv < 1 || nkh < 1 || inner < 1 ||
        !conv_w || !norm_w || !dt_bias || !a) return -1;
    if (g_h == 0 && hexora_client_open() != 0) return -2;
    uint64_t cw_bytes = (uint64_t)dc * (uint64_t)cc * 4u;
    uint64_t off = 64u + cw_bytes;
    uint64_t need = off + (uint64_t)ds * 4u + (uint64_t)nv * 8u;
    if (need > HEX_DQ_BYTES) return -3;
    uint8_t* buf = (uint8_t*)g_dqbuf;
    memset(buf, 0, 64);
    uint32_t h[16] = {0};
    h[0] = (uint32_t)dc; h[1] = (uint32_t)cc; h[2] = (uint32_t)ds;
    h[3] = (uint32_t)nv; h[4] = (uint32_t)nkh; h[14] = (uint32_t)inner;
    memcpy(buf, h, 64);
    memcpy(buf + 64u, conv_w, (size_t)cw_bytes);
    memcpy(buf + off, norm_w, (size_t)ds * 4u); off += (uint64_t)ds * 4u;
    memcpy(buf + off, dt_bias, (size_t)nv * 4u); off += (uint64_t)nv * 4u;
    memcpy(buf + off, a, (size_t)nv * 4u);
    uint8_t rsp[192];
    if (dq_call(6u, (uint32_t)layer, 0u, 0u, 0u, (uint32_t)need, rsp) != 0) return -4;
    return 0;
}

int hexora_client_gdn_step_fused(int layer, const float* xn, int embd, int cc, int inner, int nv,
                                 int qkv_h, int gate_h, int beta_h, int alpha_h, int out_h,
                                 float eps, float* out) {
    if (layer < 0 || layer >= 64 || !xn || !out || embd < 32 || (embd & 31)) return -1;
    int hs[4] = { qkv_h, gate_h, beta_h, alpha_h };
    int erows[4] = { cc, inner, nv, nv };
    for (int i = 0; i < 4; ++i) {
        if (hs[i] < 0 || hs[i] >= HEX_DENSE_MAX || g_dense[hs[i]].used != 1) return -2;
        const DenseEnt* e = &g_dense[hs[i]];
        if (e->cols != embd || e->rows != erows[i]) return -3;
    }
    if (out_h < 0 || out_h >= HEX_DENSE_MAX || g_dense[out_h].used != 1) return -4;
    const DenseEnt* oe = &g_dense[out_h];
    if (oe->cols != inner || oe->rows != embd) return -5;
    if (g_h == 0 && hexora_client_open() != 0) return -6;
    uint64_t xn_off = 128u;
    uint64_t y_off = (xn_off + (uint64_t)embd * 4u + 63u) & ~(uint64_t)63u;
    uint64_t need = y_off + (uint64_t)embd * 4u;
    if (need > HEX_DQ_BYTES) return -7;
    uint8_t* buf = (uint8_t*)g_dqbuf;
    memset(buf, 0, 128);
    uint32_t h[32] = {0};
    h[0] = (uint32_t)xn_off; h[1] = (uint32_t)y_off; h[2] = (uint32_t)embd;
    h[3] = (uint32_t)inner; h[4] = (uint32_t)nv;
    memcpy(&h[13], &eps, 4);
    h[14] = (uint32_t)inner; h[15] = (uint32_t)embd;
    const DenseEnt* de[5] = { &g_dense[qkv_h], &g_dense[gate_h], &g_dense[beta_h], &g_dense[alpha_h], oe };
    for (int i = 0; i < 5; ++i) {
        int b = 16 + i * 3;
        h[b] = (uint32_t)de[i]->dsp_slot;
        h[b + 1] = (uint32_t)de[i]->rows;
        h[b + 2] = (uint32_t)de[i]->kind;
    }
    memcpy(buf, h, 128);
    memcpy(buf + xn_off, xn, (size_t)embd * 4u);
    uint8_t rsp[192];
    if (dq_call(6u, (uint32_t)layer, 3u, 0u, 0u, (uint32_t)need, rsp) != 0) return -8;
    memcpy(out, buf + y_off, (size_t)embd * 4u);
    return 0;
}

int hexora_client_gdn_step(int layer, const float* mixed, int cc, const float* z, int inner,
                           const float* beta, const float* alpha, int nv, float eps,
                           int ssm_out_handle, float* out, int embd) {
    if (layer < 0 || layer >= 64 || !mixed || !z || !beta || !alpha || !out) return -1;
    if (ssm_out_handle < 0 || ssm_out_handle >= HEX_DENSE_MAX || g_dense[ssm_out_handle].used != 1) return -2;
    const DenseEnt* e = &g_dense[ssm_out_handle];
    if (e->cols != inner || e->rows != embd) return -3;
    if (g_h == 0 && hexora_client_open() != 0) return -4;
    uint64_t mixed_off = 64u;
    uint64_t z_off = (mixed_off + (uint64_t)cc * 4u + 63u) & ~(uint64_t)63u;
    uint64_t beta_off = (z_off + (uint64_t)inner * 4u + 63u) & ~(uint64_t)63u;
    uint64_t alpha_off = (beta_off + (uint64_t)nv * 4u + 63u) & ~(uint64_t)63u;
    uint64_t y_off = (alpha_off + (uint64_t)nv * 4u + 63u) & ~(uint64_t)63u;
    uint64_t need = y_off + (uint64_t)embd * 4u;
    if (need > HEX_DQ_BYTES) return -5;
    uint8_t* buf = (uint8_t*)g_dqbuf;
    uint32_t h[16] = {0};
    h[6] = (uint32_t)mixed_off; h[7] = (uint32_t)z_off; h[8] = (uint32_t)beta_off;
    h[9] = (uint32_t)alpha_off; h[10] = (uint32_t)y_off;
    h[11] = (uint32_t)e->dsp_slot; h[12] = (uint32_t)e->kind;
    memcpy(&h[13], &eps, 4);
    h[14] = (uint32_t)inner; h[15] = (uint32_t)embd;
    memcpy(buf, h, 64);
    memcpy(buf + mixed_off, mixed, (size_t)cc * 4u);
    memcpy(buf + z_off, z, (size_t)inner * 4u);
    memcpy(buf + beta_off, beta, (size_t)nv * 4u);
    memcpy(buf + alpha_off, alpha, (size_t)nv * 4u);
    uint8_t rsp[192];
    if (dq_call(6u, (uint32_t)layer, 1u, 0u, 0u, (uint32_t)need, rsp) != 0) return -6;
    memcpy(out, buf + y_off, (size_t)embd * 4u);
    return 0;
}

int hexora_client_attn_init(int layer, int nh, int nkv, int hd, int vd, int cap,
                            const float* q_norm, const float* k_norm) {
    if (layer < 0 || layer >= 64 || nh < 1 || nkv < 1 || hd < 1 || vd < 1 || cap < 1 || !q_norm || !k_norm) return -1;
    if (g_h == 0 && hexora_client_open() != 0) return -2;
    uint64_t need = 128u + (uint64_t)hd * 8u;
    if (need > HEX_DQ_BYTES) return -3;
    uint8_t* buf = (uint8_t*)g_dqbuf;
    memset(buf, 0, 128);
    uint32_t h[32] = {0};
    h[0] = (uint32_t)nh; h[1] = (uint32_t)nkv; h[2] = (uint32_t)hd; h[3] = (uint32_t)vd; h[4] = (uint32_t)cap;
    memcpy(buf, h, 128);
    memcpy(buf + 128u, q_norm, (size_t)hd * 4u);
    memcpy(buf + 128u + (size_t)hd * 4u, k_norm, (size_t)hd * 4u);
    uint8_t rsp[192];
    if (dq_call(7u, (uint32_t)layer, 0u, 0u, 0u, (uint32_t)need, rsp) != 0) return -4;
    return 0;
}

int hexora_client_attn_step_fused(int layer, const float* xn, int embd, int nh, int nkv, int hd, int vd,
                                  int pos, const float* cosv, const float* sinv, int nrot, float eps,
                                  int q_h, int k_h, int v_h, int out_h, float* out) {
    if (layer < 0 || layer >= 64 || !xn || !out || !cosv || !sinv || embd < 32 || (embd & 31)) return -1;
    int hs[4] = { q_h, k_h, v_h, out_h };
    int er[4] = { 2 * nh * hd, nkv * hd, nkv * vd, embd };
    int ec[4] = { embd, embd, embd, nh * vd };
    for (int i = 0; i < 4; ++i) {
        if (hs[i] < 0 || hs[i] >= HEX_DENSE_MAX || g_dense[hs[i]].used != 1) return -2;
        const DenseEnt* e = &g_dense[hs[i]];
        if (e->cols != ec[i] || e->rows != er[i]) return -3;
    }
    if (g_h == 0 && hexora_client_open() != 0) return -4;
    uint32_t half = (uint32_t)(nrot >> 1);
    uint64_t xn_off = 128u;
    uint64_t cos_off = (xn_off + (uint64_t)embd * 4u + 63u) & ~(uint64_t)63u;
    uint64_t sin_off = (cos_off + (uint64_t)half * 4u + 63u) & ~(uint64_t)63u;
    uint64_t y_off = (sin_off + (uint64_t)half * 4u + 63u) & ~(uint64_t)63u;
    uint64_t need = y_off + (uint64_t)embd * 4u;
    if (need > HEX_DQ_BYTES) return -5;
    uint8_t* buf = (uint8_t*)g_dqbuf;
    memset(buf, 0, 128);
    uint32_t h[32] = {0};
    h[0] = (uint32_t)xn_off; h[1] = (uint32_t)y_off; h[2] = (uint32_t)embd;
    memcpy(&h[3], &eps, 4);
    h[4] = (uint32_t)cos_off; h[5] = (uint32_t)sin_off; h[6] = (uint32_t)nrot; h[7] = (uint32_t)pos;
    for (int i = 0; i < 4; ++i) {
        const DenseEnt* e = &g_dense[hs[i]];
        int b = 16 + i * 3;
        h[b] = (uint32_t)e->dsp_slot;
        h[b + 1] = (uint32_t)e->rows;
        h[b + 2] = (uint32_t)e->kind;
    }
    memcpy(buf, h, 128);
    memcpy(buf + xn_off, xn, (size_t)embd * 4u);
    memcpy(buf + cos_off, cosv, (size_t)half * 4u);
    memcpy(buf + sin_off, sinv, (size_t)half * 4u);
    uint8_t rsp[192];
    if (dq_call(7u, (uint32_t)layer, 1u, 0u, 0u, (uint32_t)need, rsp) != 0) return -6;
    memcpy(out, buf + y_off, (size_t)embd * 4u);
    return 0;
}

int hexora_client_attn_reset(void) {
    if (g_h == 0 && hexora_client_open() != 0) return -1;
    memset(g_dqbuf, 0, 64);
    uint8_t rsp[192];
    if (dq_call(7u, 0u, 2u, 0u, 0u, 512u, rsp) != 0) return -2;
    return 0;
}

int hexora_client_gdn_reset(void) {
    if (g_h == 0 && hexora_client_open() != 0) return -1;
    memset(g_dqbuf, 0, 64);
    uint8_t rsp[192];
    if (dq_call(6u, 0u, 2u, 0u, 0u, 512u, rsp) != 0) return -2;
    return 0;
}

int hexora_client_hmx_probe(const float* x, int k, const float* w, int n, float* y) {
    if (!x || !w || !y || k < 32 || n < 32 || (k & 31) || (n & 31)) return -1;
    if (g_h == 0 && hexora_client_open() != 0) return -2;
    uint64_t woff = (128u + (uint64_t)k * 4u + 63u) & ~(uint64_t)63u;
    uint64_t yoff = (woff + (uint64_t)k * (uint64_t)n * 4u + 63u) & ~(uint64_t)63u;
    uint64_t need = yoff + (uint64_t)n * 4u;
    if (need > HEX_DQ_BYTES || dq_init() != 0) return -3;
    uint8_t* buf = (uint8_t*)g_dqbuf;
    memcpy(buf + 128u, x, (size_t)k * 4u);
    memcpy(buf + woff, w, (size_t)k * (size_t)n * 4u);
    uint8_t rsp[192];
    if (dq_call(10u, (uint32_t)k, (uint32_t)n, (uint32_t)woff, (uint32_t)yoff,
                (uint32_t)need, rsp) != 0) return -4;
    memcpy(y, buf + yoff, (size_t)n * 4u);
    return 0;
}

int hexora_client_hvx_probe(const uint8_t* in, int n, uint32_t test, uint8_t* out) {
    if (!in || !out || n < 256 || n > 1024) return -1;
    if (g_h == 0 && hexora_client_open() != 0) return -2;
    uint64_t need = (uint64_t)HEX_DQ_YOFF + 2048u;
    if (need > HEX_DQ_BYTES || dq_init() != 0) return -3;
    memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, in, (size_t)n);
    uint8_t rsp[192];
    if (dq_call(11u, (uint32_t)n, test, 0u, 0u, (uint32_t)need, rsp) != 0) return -4;
    memcpy(out, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, 2048u);
    return 0;
}

int hexora_client_math_probe(const float* in, int n, float* out) {
    if (!in || !out || n < 1 || n > 4096) return -1;
    if (g_h == 0 && hexora_client_open() != 0) return -2;
    uint64_t need = (uint64_t)HEX_DQ_YOFF + (uint64_t)n * 16u;
    uint64_t xneed = (uint64_t)HEX_DQ_XOFF + (uint64_t)n * 4u;
    if (xneed > need) need = xneed;
    if (need > HEX_DQ_BYTES || dq_init() != 0) return -3;
    memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, in, (size_t)n * 4u);
    uint8_t rsp[192];
    if (dq_call(9u, (uint32_t)n, 0u, 0u, 0u, (uint32_t)need, rsp) != 0) return -4;
    memcpy(out, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)n * 16u);
    return 0;
}

int hexora_client_dense_release(int handle) {
    if (handle < 0 || handle >= HEX_DENSE_MAX || !g_dense[handle].used) return -1;
    DenseEnt* e = &g_dense[handle];
    if (e->used == 1) {
        if (hexora_npu_dense_unmap(g_h, e->dsp_slot, e->size) != 0) return -2;
        e->used = 2;
    }
    if (fastrpc_munmap(g_domain, e->fd, e->base, (size_t)e->size) != 0) return -3;
    rpcmem_free(e->base);
    memset(e, 0, sizeof(*e));
    return 0;
}

static int dense_release_all(void) {
    int ok = 1;
    for (int i = 0; i < HEX_DENSE_MAX; ++i)
        if (g_dense[i].used && hexora_client_dense_release(i)) ok = 0;
    return ok;
}

int hexora_client_dense_count(void) {
    int n = 0;
    for (int i = 0; i < HEX_DENSE_MAX; ++i) if (g_dense[i].used) n++;
    return n;
}







// ---------------------------------------------------------------------------
// Expert file pool: O_DIRECT pread straight from UFS into mapped rpcmem
// slots (576-byte hexagon-tiled-v1 tiles, no host padding copy), then
// dense_ffn576. Falls back to buffered pread if O_DIRECT is refused.
// ---------------------------------------------------------------------------
// Unified DSP map budget: 512 dense slots (0..511) + 511 expert slots +
// 1 compact staging, matching HEXORA_NDENSE_MAP=4096.
#define HEX_FEXP_POOL 3519
typedef struct {
    void* base;
    int fd;
    uint64_t size;
    uint32_t dsp_slot;   // dense-map slot (direct entry or slab)
    uint32_t dsp_handle; // value passed to DSP (slab tag + sub + slab slot)
    int slab;            // 0 = direct mapping, else slab index + 1
    unsigned char busy, prefetched;
    long long pend_off;  // target offset while a prefetch job is in flight
    struct stat identity;
    int valid;
    long long off;
    int bytes;
    uint64_t stamp;
    int used;
} FEnt;
static FEnt g_fexp[HEX_FEXP_POOL];
static uint64_t g_fexp_clock = 0;
static uint64_t fexp_hits, fexp_misses, fexp_bytes;
static int fexp_capacity = -1;
static int fexp_profile;
static void fexp_init(void) {
    if (fexp_capacity >= 0) return;
    fexp_capacity = 0; /* safe default: single staging slot, no retention */
    const char* value = getenv("HEXORA_FEXP_SLOTS");
    if (value && *value) {
        char* end = NULL; long n = strtol(value, &end, 10);
        if (end != value && !*end && n >= 1 && n <= HEX_FEXP_POOL) fexp_capacity = (int)n;
    }
    const char* profile = getenv("HEXORA_FEXP_PROFILE");
    fexp_profile = profile && strcmp(profile,"1") == 0;
}
static int same_file(const struct stat* a, const struct stat* b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino &&
        a->st_size == b->st_size && a->st_mtim.tv_sec == b->st_mtim.tv_sec &&
        a->st_mtim.tv_nsec == b->st_mtim.tv_nsec && a->st_ctim.tv_sec == b->st_ctim.tv_sec &&
        a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}
static void fexp_report(void) {
    if (fexp_profile && (fexp_hits+fexp_misses)%320u == 0)
        fprintf(stderr,"HEXORA_FEXP hits=%llu misses=%llu read_bytes=%llu slots=%d\n",
            (unsigned long long)fexp_hits,(unsigned long long)fexp_misses,
            (unsigned long long)fexp_bytes,fexp_capacity);
}
#ifdef HX_GROUP_RPC
static void hx_reset_plan(void);
static void hx_release_slabs(void);
static void hx_pf_shutdown(void);
#endif
// A live DSP mapping has one payload for its entire lifetime.
// On failure quarantine the entry. Never free memory still visible to DSP.
static int fexp_retire(FEnt* e) {
    e->valid=0;
    if (!e->used) return 1;
    if (e->slab) {
        // Slab-backed bank slot: the slab mapping is released once in
        // hx_release_slabs() after all slots have been retired.
        memset(e,0,sizeof(*e));
        return 1;
    }
    if (e->used==1) {
        if (hexora_npu_dense_unmap(g_h,e->dsp_slot,e->size)!=0) return 0;
        e->used=2; // host mapping only
    }
    if (fastrpc_munmap(g_domain,e->fd,e->base,(size_t)e->size)!=0) return 0;
    rpcmem_free(e->base);
    memset(e,0,sizeof(*e));
    return 1;
}
static FEnt compact_staging;
static int g_direct_state;
static int fexp_release_all(void) {
    int ok=1;
    g_direct_state=0;
    if (!fexp_retire(&compact_staging)) { fprintf(stderr,"HEXORA: staging unmap failed\n"); ok=0; }
#ifdef HX_GROUP_RPC
    hx_pf_shutdown();
    hx_reset_plan();
#endif
    for (int i=0;i<HEX_FEXP_POOL;++i) {
        FEnt* e=&g_fexp[i];
        if (!fexp_retire(e)) { fprintf(stderr,"HEXORA_FEXP: could not retire slot %d\n",i); ok=0; }
    }
#ifdef HX_GROUP_RPC
    hx_release_slabs();
#endif
    if (ok) { fexp_capacity=-1; fexp_hits=fexp_misses=fexp_bytes=g_fexp_clock=0; }
    return ok;
}


// A permanent direct-I/O rejection on rpcmem should cost one probe pe
// session. Never serve a partial result. Group reads use buffered I/O.
static int fexp_read(const char* path, void* base, int bytes, long long off) {
    if (g_direct_state>=0) {
        int fd=open(path,O_RDONLY|O_DIRECT);
        int err=errno;
        if (fd>=0) {
            ssize_t n;
            do { n=pread(fd,base,(size_t)bytes,(off_t)off); } while (n<0 && errno==EINTR);
            err=n<0?errno:0;
            close(fd);
            if (n==bytes) { g_direct_state=1; return 0; }
        }
        if (err==EFAULT || err==EINVAL || err==EOPNOTSUPP) {
            g_direct_state=-1;
            if (fexp_profile) fprintf(stderr,"HEXORA_FEXP direct_disabled errno=%d\n",err);
        }
    }
    int fd=open(path,O_RDONLY);
    if (fd<0) return -1;
    int have=0;
    while (have<bytes) {
        ssize_t n=pread(fd,(char*)base+have,(size_t)(bytes-have),(off_t)off+have);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) break;
        have+=(int)n;
    }
    close(fd);
    return have==bytes?0:-2;
}

// Allocate staging, load and validate weights, flush host cache, then map
// into FastRPC and DSP. A failed unmap quarantines the entry (used=2) and the
// buffer is never freed while the DSP may still see it.
static int compact_map_loaded(FEnt* e,uint64_t need,const void* src,size_t len) {
    if (len > need) return -2;
    uint64_t alloc = (need + 4095u) & ~(uint64_t)4095u;
    void* base = rpcmem_alloc2(HEX_RPCMEM_HEAP, HEX_RPCMEM_FLAGS, (size_t)alloc);
    if (!base) return -3;
    if (src && len) memcpy(base, src, len);
    dense_flush_range(base, (size_t)len);
    int fd = rpcmem_to_fd(base);
    if (fd < 0) { rpcmem_free(base); return -4; }
    if (fastrpc_mmap(g_domain, fd, base, 0, (size_t)alloc, FASTRPC_MAP_FD_DELAYED) != 0) { rpcmem_free(base); return -5; }
    uint32_t slot = 0;
    if (hexora_npu_dense_map_nc(g_h, fd, alloc, &slot) != 0) {
        if (!fastrpc_munmap(g_domain, fd, base, (size_t)alloc)) rpcmem_free(base);
        else {
            e->base = base; e->fd = fd; e->size = alloc; e->used = 2;
        }
        return -6;
    }
    e->base = base; e->fd = fd; e->size = alloc; e->dsp_slot = slot; e->used = 1;
    return 0;
}

// A pointer is not a cache key. Even mmap can reuse the same address.
int hexora_client_ffn(const void* w,int wlen,const float* x,int embd,int ff,float* y) {
    if (!w || !x || !y || wlen<=0 || embd<=0 || ff<=0 || (embd&31) || (ff&31))
        return -2;
    uint64_t tiles=(uint64_t)(embd/32)*(ff/32);
    if (tiles>INT_MAX/1728u || tiles*1728u!=(uint64_t)wlen) return -2;
    if (!g_h && hexora_client_open()) return -1;
    FEnt* e=&compact_staging;
    if (!fexp_retire(e)) return -8;
    int rc=compact_map_loaded(e,(uint64_t)wlen+4096u,w,(size_t)wlen);
    if (rc) return rc;
    return hexora_npu_dense_ffn576(g_h,e->dsp_slot,x,embd,y,embd,(uint32_t)embd,(uint32_t)ff);
}

int hexora_client_expert_file_ffn(const char* path, long long off, int bytes,
                                  const float* x, int embd, int ff, float* y) {
    if (g_h == 0 && hexora_client_open() != 0) return -1;
    if (!path || !x || !y || off < 0 || bytes <= 0 || off>LLONG_MAX-bytes || embd <= 0 || ff <= 0) return -2;
    if ((embd & 31) || (ff & 31)) return -2;
    uint64_t bpt = (uint64_t)(embd / 32) * (uint64_t)(ff / 32);
    if (bpt > INT_MAX / (3u * 576u) || (uint64_t)bytes != bpt * 3u * 576u) return -2;
    uint64_t need = (uint64_t)bytes + 4096u;
    fexp_init();
    struct stat before, after;
    int cacheable = fexp_capacity > 0;
    if (cacheable && (stat(path,&before)!=0 || !S_ISREG(before.st_mode) ||
        (uint64_t)off > (uint64_t)before.st_size || (uint64_t)bytes > (uint64_t)before.st_size-(uint64_t)off)) return -7;
    int pick = -1, free_idx = -1, quarantine_idx = -1;
    int slots = fexp_capacity > 0 ? fexp_capacity : 1; // one staging slot when disabled
    uint64_t oldest = UINT64_MAX;
    for (int i=0;i<slots;++i) {
        FEnt* e=&g_fexp[i];
        if (e->used == 0) { if (free_idx < 0) free_idx = i; continue; }
        if (e->used == 2) { if (quarantine_idx < 0) quarantine_idx = i; continue; }
        if (e->used != 1) continue;
        if (e->valid && e->off==off && e->bytes==bytes && same_file(&before,&e->identity)) {
            e->stamp=++g_fexp_clock; ++fexp_hits; fexp_report();
            int rc=(int)hexora_npu_dense_ffn576(g_h,e->dsp_slot,x,embd,y,embd,(uint32_t)embd,(uint32_t)ff);
            if (rc) e->valid=0;
            return rc;
        }
        if (!e->valid || e->stamp < oldest) { oldest = e->stamp; pick = i; }
    }
    // Prefer FREE, then READY LRU; QUARANTINE only when nothing else exists
    // (allows host-side unmap retry without selecting it ahead of free slots).
    if (free_idx >= 0) pick = free_idx;
    else if (pick < 0 && quarantine_idx >= 0) pick = quarantine_idx;
    if (pick < 0) return -9;
    ++fexp_misses;
    FEnt* e = &g_fexp[pick];
    if (!fexp_retire(e)) return -8;
    // Proposed safe order: allocate, load UFS, validate identity, flush host
    // cache, then publish to FastRPC and DSP.
    uint64_t alloc = (need + 4095u) & ~(uint64_t)4095u;
    void* base = rpcmem_alloc2(HEX_RPCMEM_HEAP, HEX_RPCMEM_FLAGS, (size_t)alloc);
    if (!base) return -3;
    int fd = rpcmem_to_fd(base);
    if (fd < 0) { rpcmem_free(base); return -4; }
    if (fexp_read(path, base, bytes, off) != 0) { rpcmem_free(base); return -7; }
    if (cacheable && (stat(path,&after)!=0 || !same_file(&before,&after))) {
        rpcmem_free(base); return -7;
    }
    dense_flush_range(base, (size_t)bytes);
    if (fastrpc_mmap(g_domain, fd, base, 0, (size_t)alloc, FASTRPC_MAP_FD_DELAYED) != 0) {
        rpcmem_free(base); return -5;
    }
    uint32_t slot = 0;
    if (hexora_npu_dense_map_nc(g_h, fd, alloc, &slot) != 0) {
        if (!fastrpc_munmap(g_domain, fd, base, (size_t)alloc)) rpcmem_free(base);
        else { e->base = base; e->fd = fd; e->size = alloc; e->used = 2; }
        return -6;
    }
    e->base = base; e->fd = fd; e->size = alloc; e->dsp_slot = slot; e->used = 1;
    fexp_bytes += (uint64_t)bytes; fexp_report();
    e->off = off; e->bytes = bytes; e->stamp = ++g_fexp_clock;
    int rc = (int)hexora_npu_dense_ffn576(g_h, e->dsp_slot, x, embd, y, embd, (uint32_t)embd, (uint32_t)ff);
    if (!rc && cacheable) { e->identity=before; e->valid=1; }
    return rc == 0 ? 0 : rc;
}

#ifdef HX_GROUP_RPC
#include "hexora_banks.h"
#endif

#ifdef HX_DENSE_BATCH
int hexora_client_dense_batch(const int* handles,int count,const float* x,int cols,
                              float* y,int len,int dma) {
    if (!g_h || !handles || !x || !y || count<2 || count>8 || cols<=0 || len<=0) return -1;
    uint32 plan[24];
    int left=len;
    for (int i=0;i<count;i++) {
        int h=handles[i];
        if (h<0 || h>=HEX_DENSE_MAX) return -2;
        const DenseEnt* e=&g_dense[h];
        if (e->used!=1 || e->cols!=cols || e->rows<=0 || e->rows>left) return -3;
        plan[3*i]=e->dsp_slot;
        plan[3*i+1]=e->rows;
        plan[3*i+2]=e->kind;
        left-=e->rows;
    }
    if (left) return -4;
#ifdef HX_DSPQUEUE
    if (dspqueue_enabled()) {
        uint64_t need = (uint64_t)HEX_DQ_YOFF + (uint64_t)len * sizeof(float);
        uint64_t xneed = (uint64_t)HEX_DQ_XOFF + (uint64_t)cols * sizeof(float);
        if (xneed > need) need = xneed;
        if (need <= HEX_DQ_BYTES && dq_init() == 0) {
            uint32_t words = (uint32_t)(3 * count);
            // plan is local int[24]; write as uint32 words
            uint32_t* pbuf = (uint32_t*)g_dqbuf;
            for (int i = 0; i < 3 * count; ++i) pbuf[i] = (uint32_t)plan[i];
            memcpy((uint8_t*)g_dqbuf + HEX_DQ_XOFF, x, (size_t)cols * sizeof(float));
            uint8_t rsp[192];
            if (dq_call(1u, words, (uint32_t)cols, (uint32_t)len, (uint32_t)dma, (uint32_t)need, rsp) == 0) {
                memcpy(y, (uint8_t*)g_dqbuf + HEX_DQ_YOFF, (size_t)len * sizeof(float));
                return 0;
            }
        }
    }
    if (g_dq_state < 0 && g_dq_worker_started) return -6;
#endif
    return hexora_npu_dense_batch(g_h,plan,3*count,x,cols,y,len,(uint32)dma);
}
#endif







