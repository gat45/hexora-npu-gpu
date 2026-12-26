// Hexora NPU client: minimal C ABI loaded by the Rust engine (src/npu.rs).
// Opens our unsigned-PD skeleton once, keeps host-prepadded 640-byte tiles in
// DSP slab slots (LRU) so repeated experts skip the 1.77 MB FastRPC weight copy,
// and falls back to the direct tiled_ffn path if slab allocation is refused.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
#include <sys/stat.h>
#include <hexora_npu.h>
#include <remote.h>
#include <rpcmem.h>
#define HEX_RPCMEM_HEAP 25
#define HEX_RPCMEM_FLAGS 1

#define HEX_CACHE 16
typedef struct {
    int valid;
    const void *key;
    int wlen;
    int embd;
    int ff;
    int slot;
    uint64_t stamp;
} CacheEnt;

static remote_handle64 g_h = 0;
static int g_open_rc = -1;
static CacheEnt g_cache[HEX_CACHE];
static uint64_t g_clock = 0;
static int g_slab_ok = -1; // -1 unknown, 0 refused (use direct path), 1 ok
static int g_domain = 3;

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

static void fexp_release_all(void);
void hexora_client_close(void) {
    if (g_h != 0) {
        fexp_release_all();
        hexora_npu_close(g_h);
        g_h = 0;
    }
}

int hexora_client_is_open(void) { return g_h != 0 ? 1 : 0; }
int hexora_client_open_rc(void) { return g_open_rc; }

static void dense_flush_range(void* p, size_t n);

#define HEX_EXP_POOL 256
typedef struct {
    void* base;
    int fd;
    uint64_t size;
    uint32_t dsp_slot;
    const void* key;
    int wlen;
    int embd;
    int ff;
    uint64_t stamp;
    int used;
} ExpEnt;
static ExpEnt g_exp[HEX_EXP_POOL];
static uint64_t g_exp_clock = 0;

static int exp_pool_ffn(const void* w, int wlen, const float* x, int embd, int ff, float* y) {
    uint32_t bpt = (uint32_t)(embd / 32) * (uint32_t)(ff / 32);
    uint32_t ntiles = 3u * bpt;
    uint64_t need = (uint64_t)ntiles * 640u + 128u;
    if (wlen < (int)((uint64_t)ntiles * 576u)) return -1;
    for (int i = 0; i < HEX_EXP_POOL; ++i) {
        ExpEnt* e = &g_exp[i];
        if (e->used && e->key == w && e->wlen == wlen && e->embd == embd && e->ff == ff) {
            e->stamp = ++g_exp_clock;
            return (int)hexora_npu_dense_ffn(g_h, e->dsp_slot, x, embd, y, embd, (uint32_t)embd, (uint32_t)ff);
        }
    }
    int pick = -1; uint64_t oldest = ~0ull;
    for (int i = 0; i < HEX_EXP_POOL; ++i) {
        ExpEnt* e = &g_exp[i];
        if (!e->used) { pick = i; break; }
        if (e->stamp < oldest) { oldest = e->stamp; pick = i; }
    }
    ExpEnt* e = &g_exp[pick];
    if (e->used) {
        (void)hexora_npu_dense_unmap(g_h, e->dsp_slot, e->size);
        (void)fastrpc_munmap(g_domain, e->fd, e->base, (size_t)e->size);
        rpcmem_free(e->base);
        e->used = 0; e->base = 0;
    }
    if (!e->base) {
        uint64_t alloc = (need + 4095u) & ~(uint64_t)4095u;
        void* base = rpcmem_alloc2(HEX_RPCMEM_HEAP, HEX_RPCMEM_FLAGS, (size_t)alloc);
        if (!base) return -2;
        int fd = rpcmem_to_fd(base);
        if (fd < 0) { rpcmem_free(base); return -3; }
        if (fastrpc_mmap(g_domain, fd, base, 0, (size_t)alloc, FASTRPC_MAP_FD_DELAYED) != 0) { rpcmem_free(base); return -4; }
        uint32_t slot = 0;
        if (hexora_npu_dense_map(g_h, fd, alloc, &slot) != 0) { fastrpc_munmap(g_domain, fd, base, (size_t)alloc); rpcmem_free(base); return -5; }
        e->base = base; e->fd = fd; e->size = alloc; e->dsp_slot = slot; e->used = 1;
    }
    const uint8_t* src = (const uint8_t*)w;
    uint8_t* dst = (uint8_t*)e->base;
    for (uint32_t i = 0; i < ntiles; ++i) {
        memcpy(dst + (size_t)i * 640u, src + (size_t)i * 576u, 576u);
        memset(dst + (size_t)i * 640u + 576u, 0, 64u);
    }
    dense_flush_range(e->base, (size_t)ntiles * 640u);
    e->key = w; e->wlen = wlen; e->embd = embd; e->ff = ff; e->stamp = ++g_exp_clock;
    int rc = (int)hexora_npu_dense_ffn(g_h, e->dsp_slot, x, embd, y, embd, (uint32_t)embd, (uint32_t)ff);
    return rc == 0 ? 0 : -6;
}

int hexora_client_ffn(const void* w, int wlen, const float* x, int embd, int ff, float* y) {
    if (g_h == 0 && hexora_client_open() != 0) return -1;
    if (embd > 0 && ff > 0 && (embd & 31) == 0 && (ff & 31) == 0) {
        int rc = exp_pool_ffn(w, wlen, x, embd, ff, y);
        if (rc == 0) return 0;
    }
    int rc = (int)hexora_npu_tiled_ffn(g_h, (const uint8*)w, wlen, x, embd, y, embd,
                                       (uint32)embd, (uint32)ff);
    return rc == 0 ? 0 : rc;
}

// ---------------------------------------------------------------------------
// Dense NPU tensor path (hexora-dense): host tiles a GGUF quantized tensor
// into Hexora tiles inside an rpcmem block, maps it zero-copy into the DSP
// via dense_map(fd), and runs dense_matvec by slot id.
// ---------------------------------------------------------------------------

#define HEX_DENSE_MAX 2048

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
    if (!src || rows <= 0 || cols <= 0 || (cols & 31)) return -101;
    int kind = -1;
    int tile_bytes = 0;
    if (ty == 12) { kind = 0; tile_bytes = 640; }
    else if (ty == 2) { kind = 1; tile_bytes = 640; }
    else if (ty == 14) { kind = 2; tile_bytes = 1152; }
    else return -102;
    if ((kind == 0 || kind == 2) && (cols % 256)) return -103;
    int free_idx = -1;
    for (int i = 0; i < HEX_DENSE_MAX; ++i) { if (!g_dense[i].used) { free_idx = i; break; } }
    if (free_idx < 0) return -104;
    uint32_t nk = (uint32_t)(cols / 32);
    uint32_t nct = (uint32_t)((rows + 31) / 32);
    uint64_t bytes = (uint64_t)nct * nk * (uint64_t)tile_bytes;
    uint64_t alloc = (bytes + 128u + 4095u) & ~(uint64_t)4095u;
    (void)len;
    void* base = rpcmem_alloc2(HEX_RPCMEM_HEAP, HEX_RPCMEM_FLAGS, (size_t)alloc);
    if (!base) { fprintf(stderr, "HEXORA_DENSE: rpcmem_alloc2(%llu) failed\n", (unsigned long long)alloc); return -105; }
    memset(base, 0, (size_t)alloc);
    if (dense_tile_tensor((uint8_t*)base, kind, rows, cols, (const uint8_t*)src) != 0) {
        rpcmem_free(base); return -106;
    }
    int fd = rpcmem_to_fd(base);
    if (fd < 0) { fprintf(stderr, "HEXORA_DENSE: rpcmem_to_fd failed\n"); rpcmem_free(base); return -107; }
    int mrc = fastrpc_mmap(g_domain, fd, base, 0, (size_t)alloc, FASTRPC_MAP_FD_DELAYED);
    if (mrc != 0) { fprintf(stderr, "HEXORA_DENSE: fastrpc_mmap rc=%d fd=%d size=%llu\n", mrc, fd, (unsigned long long)alloc); rpcmem_free(base); return -109; }
    dense_flush_range(base, (size_t)alloc);
    uint32_t slot = 0;
    int rc = (int)hexora_npu_dense_map(g_h, fd, alloc, &slot);
    if (rc != 0) { fprintf(stderr, "HEXORA_DENSE: dense_map rc=%d size=%llu\n", rc, (unsigned long long)alloc); fastrpc_munmap(g_domain, fd, base, (size_t)alloc); rpcmem_free(base); return -108; }
    DenseEnt* e = &g_dense[free_idx];
    e->base = base; e->fd = fd; e->size = alloc; e->dsp_slot = slot;
    e->rows = rows; e->cols = cols; e->kind = kind; e->used = 1;
    return free_idx;
}

int hexora_client_dense_matvec(int handle, const float* x, float* y) {
    if (handle < 0 || handle >= HEX_DENSE_MAX || !g_dense[handle].used) return -1;
    DenseEnt* e = &g_dense[handle];
    if (g_h == 0 && hexora_client_open() != 0) return -2;
    return (int)hexora_npu_dense_matvec(g_h, e->dsp_slot, x, e->cols, y, e->rows,
                                        (uint32_t)e->rows, (uint32_t)e->cols, (uint32_t)e->kind);
}

int hexora_client_dense_release(int handle) {
    if (handle < 0 || handle >= HEX_DENSE_MAX || !g_dense[handle].used) return -1;
    DenseEnt* e = &g_dense[handle];
    (void)hexora_npu_dense_unmap(g_h, e->dsp_slot, e->size);
    (void)fastrpc_munmap(g_domain, e->fd, e->base, (size_t)e->size);
    rpcmem_free(e->base);
    memset(e, 0, sizeof(*e));
    return 0;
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
#define HEX_FEXP_POOL 512
typedef struct {
    void* base;
    int fd;
    uint64_t size;
    uint32_t dsp_slot;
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
#endif
// A live DSP mapping has one payload for its entire lifetime.
// On failure quarantine the entry. Never free memory still visible to DSP.
static int fexp_retire(FEnt* e) {
    e->valid=0;
    if (!e->used) return 1;
    if (e->used==1) {
        if (hexora_npu_dense_unmap(g_h,e->dsp_slot,e->size)!=0) return 0;
        e->used=2; // host mapping only
    }
    if (fastrpc_munmap(g_domain,e->fd,e->base,(size_t)e->size)!=0) return 0;
    rpcmem_free(e->base);
    memset(e,0,sizeof(*e));
    return 1;
}
static void fexp_release_all(void) {
#ifdef HX_GROUP_RPC
    hx_reset_plan();
#endif
    for (int i=0;i<HEX_FEXP_POOL;++i) {
        FEnt* e=&g_fexp[i];
        if (!fexp_retire(e)) fprintf(stderr,"HEXORA_FEXP: could not retire slot %d\n",i);
    }
    fexp_capacity=-1; fexp_hits=fexp_misses=fexp_bytes=g_fexp_clock=0;
}


static int g_direct_state = 0;
static int fexp_read(const char* path, void* base, int bytes, long long off) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        ssize_t r = pread(fd, base, (size_t)bytes, (off_t)off);
        close(fd);
        if (r == (ssize_t)bytes) {
            if (g_direct_state == 0) { g_direct_state = 1; fprintf(stderr, "HEXORA_DENSE: expert pool O_DIRECT actif (base=%p off=%lld)\n", base, off); }
            return 0;
        }
        if (g_direct_state == 0) { g_direct_state = -1; fprintf(stderr, "HEXORA_DENSE: O_DIRECT refuse errno=%d align=%llu r=%d -> pread bufferise\n", errno, (unsigned long long)((uintptr_t)base & 4095u), (int)r); }
    } else if (g_direct_state == 0) { g_direct_state = -1; fprintf(stderr, "HEXORA_DENSE: open O_DIRECT errno=%d -> pread bufferise\n", errno); }
    fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t r = pread(fd, base, (size_t)bytes, (off_t)off);
    close(fd);
    return r == (ssize_t)bytes ? 0 : -2;
}

int hexora_client_expert_file_ffn(const char* path, long long off, int bytes,
                                  const float* x, int embd, int ff, float* y) {
    if (g_h == 0 && hexora_client_open() != 0) return -1;
    if (!path || !x || !y || off < 0 || bytes <= 0 || embd <= 0 || ff <= 0) return -2;
    if ((embd & 31) || (ff & 31)) return -2;
    uint64_t bpt = (uint64_t)(embd / 32) * (uint64_t)(ff / 32);
    if (bpt > INT_MAX / (3u * 576u) || (uint64_t)bytes != bpt * 3u * 576u) return -2;
    uint64_t need = (uint64_t)bytes + 4096u;
    fexp_init();
    struct stat before, after;
    int cacheable = fexp_capacity > 0;
    if (cacheable && (stat(path,&before)!=0 || !S_ISREG(before.st_mode) ||
        (uint64_t)off > (uint64_t)before.st_size || (uint64_t)bytes > (uint64_t)before.st_size-(uint64_t)off)) return -7;
    int pick = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i=0;i<fexp_capacity;++i) {
        FEnt* e=&g_fexp[i];
        if (e->valid && e->off==off && e->bytes==bytes && same_file(&before,&e->identity)) {
            e->stamp=++g_fexp_clock; ++fexp_hits; fexp_report();
            int rc=(int)hexora_npu_dense_ffn576(g_h,e->dsp_slot,x,embd,y,embd,(uint32_t)embd,(uint32_t)ff);
            if (rc) e->valid=0;
            return rc;
        }
        if (!e->valid) { if (oldest != 0) { pick=i; oldest=0; } }
        else if (oldest!=0 && e->stamp<oldest) { oldest=e->stamp; pick=i; }
    }
    ++fexp_misses;
    FEnt* e = &g_fexp[pick];
    if (!fexp_retire(e)) return -8;
    if (!e->base) {
        uint64_t alloc = (need + 4095u) & ~(uint64_t)4095u;
        void* base = rpcmem_alloc2(HEX_RPCMEM_HEAP, HEX_RPCMEM_FLAGS, (size_t)alloc);
        if (!base) return -3;
        int fd = rpcmem_to_fd(base);
        if (fd < 0) { rpcmem_free(base); return -4; }
        if (fastrpc_mmap(g_domain, fd, base, 0, (size_t)alloc, FASTRPC_MAP_FD_DELAYED) != 0) { rpcmem_free(base); return -5; }
        uint32_t slot = 0;
        if (hexora_npu_dense_map_nc(g_h, fd, alloc, &slot) != 0) { fastrpc_munmap(g_domain, fd, base, (size_t)alloc); rpcmem_free(base); return -6; }
        e->base = base; e->fd = fd; e->size = alloc; e->dsp_slot = slot; e->used = 1;
    }
    if (fexp_read(path, e->base, bytes, off) != 0) {
        /* Mapping remains allocated; never mark it free while retaining base. */
        e->off = -1; e->bytes = 0;
        return -7;
    }
    fexp_bytes += (uint64_t)bytes; fexp_report();
    if (cacheable && (stat(path,&after)!=0 || !same_file(&before,&after))) return -7;
    dense_flush_range(e->base, (size_t)bytes);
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
        if (!e->used || e->cols!=cols || e->rows<=0 || e->rows>left) return -3;
        plan[3*i]=e->dsp_slot;
        plan[3*i+1]=e->rows;
        plan[3*i+2]=e->kind;
        left-=e->rows;
    }
    if (left) return -4;
    return hexora_npu_dense_batch(g_h,plan,3*count,x,cols,y,len,(uint32)dma);
}
#endif
