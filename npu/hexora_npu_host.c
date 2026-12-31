// Host test for our unsigned-PD Hexagon skeleton, now with real model ops:
//   hexora_npu_host [<expert_blob> <x.bin> <yref.bin> [embd] [ff]]
// Runs ping, correctness of tiled Q4_0 matvec + expert FFN against the Rust
// CPU reference, and measures throughput over several calls.
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hexora_npu.h"
#include "remote.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static double f16val(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, o;
    if (e == 0) { if (m == 0) o = s; else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu; o = s | (e << 23) | (m << 13); } }
    else if (e == 31) o = s | 0x7f800000u | (m << 13);
    else o = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &o, 4); return (double)f;
}
static void *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    void *p = malloc((size_t)n);
    if (p && fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); fclose(f); return NULL; }
    fclose(f);
    *len = (size_t)n;
    return p;
}

int main(int argc, char **argv) {
    const char *dom = "cdsp";
    int domain_id = 3;
    struct remote_rpc_effective_domain_id eff;
    memset(&eff, 0, sizeof(eff));
    eff.domain_name = (char *)dom;
    eff.domain_name_len = (int)strlen(dom);
    int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff));
    if (err == 0) domain_id = eff.effective_domain_id;
    printf("DOMAIN rc=0x%x id=%d\n", err, domain_id);

    struct remote_rpc_control_unsigned_module u;
    memset(&u, 0, sizeof(u));
    u.domain = domain_id;
    u.enable = 1;
    err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
    if (err != 0) { printf("UNSIGNED_PD rc=0x%x\n", err); return 1; }

    fastrpc_manage_dsp_lib_path p;
    memset(&p, 0, sizeof(p));
    p.effec_domain_id = domain_id;
    p.type = FASTRPC_SET_PATH;
    p.path = (char *)"/data/local/tmp";
    p.pathlen = (int)strlen(p.path) + 1;
    err = remote_session_control(FASTRPC_MANAGE_DSP_LIBRARY_PATH, &p, sizeof(p));
    printf("DSP_PATH rc=0x%x\n", err);

    remote_handle64 h = 0;
    char uri[256];
    snprintf(uri, sizeof(uri), "%s&_dom=%s&_session=0", hexora_npu_URI, dom);
    int oerr = hexora_npu_open(uri, &h);
    printf("OPEN rc=%d handle=%llx\n", oerr, (unsigned long long)h);
    if (oerr != 0) return 2;

    uint32_t v = 41, outv = 0;
    int prc = hexora_npu_ping(h, v, &outv);
    printf("PING rc=%d in=%u out=%u\n", prc, (unsigned)v, (unsigned)outv);

    {
        // synthetic single column-tile test (ne0=64, ne1=32, 2 k-tiles), scales = 1.0
        uint32_t ne0 = 64, ne1 = 32, nk = 2;
        size_t nb = (size_t)ne0 * ne1 / 32 * 18;
        uint8_t *W = (uint8_t *)aligned_alloc(128, ((nb + 127) / 128) * 128);
        float *xx = (float *)aligned_alloc(128, ne0 * sizeof(float));
        float *yy = (float *)aligned_alloc(128, 128);
        if (!W || !xx || !yy) return 4;
        memset(W, 0, ((nb + 127) / 128) * 128);
        for (uint32_t kt = 0; kt < nk; ++kt) {
            uint8_t *tile = W + (size_t)kt * 576;
            for (uint32_t p = 0; p < 16; ++p)
                for (uint32_t r = 0; r < 32; ++r)
                    tile[p * 32 + r] = (uint8_t)((r * 7 + p * 5 + kt * 11 + 3) & 0xff);
            for (uint32_t r = 0; r < 32; ++r) {
                tile[512 + 2 * r] = 0x00; tile[512 + 2 * r + 1] = 0x3c; // 1.0
            }
        }
        for (uint32_t i = 0; i < ne0; ++i) xx[i] = 0.01f * (float)((int)((i * 3) % 11) - 5);
        float ref[32];
        for (uint32_t row = 0; row < ne1; ++row) {
            uint32_t ct = row >> 5, r = row & 31; (void)ct;
            float acc = 0.0f;
            for (uint32_t kt = 0; kt < nk; ++kt) {
                const uint8_t *tile = W + (size_t)kt * 576;
                float s = 0.0f;
                for (uint32_t p = 0; p < 16; ++p) {
                    uint8_t b = tile[p * 32 + r];
                    s += (float)((int)(b & 15) - 8) * xx[kt * 32 + 2 * p];
                    s += (float)((int)(b >> 4) - 8) * xx[kt * 32 + 2 * p + 1];
                }
                acc += s;
            }
            ref[row] = acc;
        }
        int rc = hexora_npu_tiled_matvec(h, W, (int)nb, xx, (int)ne0, yy, (int)ne1, ne0, ne1);
        printf("SYNTH rc=%d\n", rc);
        printf("  npu:"); for (int i = 0; i < 32; ++i) printf(" %.4f", yy[i]); printf("\n");
        printf("  ref:"); for (int i = 0; i < 32; ++i) printf(" %.4f", ref[i]); printf("\n");
        
        float maxe = 0; int bad = 0;
        for (int i = 0; i < 32; ++i) { float e = fabsf(yy[i] - ref[i]); if (e > maxe) maxe = e; if (e > 1e-4f) bad++; }
        printf("SYNTH maxerr=%.6g bad=%d/32\n", maxe, bad);
        free(W); free(xx); free(yy);
    }    if (argc == 1) {
        uint32_t pin[32], pout[192];
        float fv[32]; for (int i = 0; i < 32; ++i) fv[i] = (float)i;
        memcpy(pin, fv, 128);
        memset(pout, 0, sizeof(pout));
        int rcp = hexora_npu_hvx_probe(h, pin, 32, pout, 192);
        printf("HVX_GATHER rc=%d\n", rcp);
        for (int mu = 0; mu < 4; ++mu) {
            printf("mu%d:", mu);
            for (int i = 0; i < 8; ++i) printf(" %.0f", ((float *)(pout + 32 * mu))[i]);
            printf("\n");
        }
    }    if (argc >= 4) {
        uint32_t embd = argc >= 5 ? (uint32_t)atoi(argv[4]) : 2048u;
        uint32_t ff = argc >= 6 ? (uint32_t)atoi(argv[5]) : 512u;
        size_t wlen = 0, xlen = 0, ylen = 0;
        uint8_t *w = (uint8_t *)read_file(argv[1], &wlen);
        float *x = (float *)read_file(argv[2], &xlen);
        float *yref = (float *)read_file(argv[3], &ylen);
        if (!w || !x || !yref) return 4;
        if (!embd || !ff || embd % 32 || ff % 32 || wlen > INT_MAX ||
            (uint64_t)embd*ff/32 > INT_MAX/54u ||
            wlen < (uint64_t)embd*ff/32*54 || xlen < (uint64_t)embd*sizeof(float) ||
            ylen < (uint64_t)embd*sizeof(float)) return 4;
        uint32_t nk = embd / 32;
        size_t bpt = (size_t)embd * ff / 32 * 18;
        printf("LOAD w=%zu x=%zu yref=%zu embd=%u ff=%u bpt=%zu\n", wlen, xlen, ylen, embd, ff, bpt);

        // --- single tiled matvec on gate tensor: y[ff] ---
        float *y = (float *)calloc(embd > ff ? embd : ff, sizeof(float));
        if (!y) return 4;
        int rc = hexora_npu_tiled_matvec(h, w, (int)wlen, x, (int)(embd), y, (int)ff, embd, ff);
        printf("TILED_MATVEC rc=%d y0=%.6f y1=%.6f\n", rc, y[0], y[1]);
        // full expert FFN: gate/up -> silu(g)*up -> down
        memset(y, 0, (size_t)embd * sizeof(float));
        rc = hexora_npu_tiled_ffn(h, w, (int)wlen, x, (int)embd, y, (int)embd, embd, ff);
        double maxerr = 0.0, refn = 0.0, errn = 0.0;
        for (uint32_t i = 0; i < embd; ++i) {
            double d = (double)y[i] - (double)yref[i];
            if (fabs(d) > maxerr) maxerr = fabs(d);
            errn += d * d;
            refn += (double)yref[i] * (double)yref[i];
        }
        double rel = sqrt(errn / (refn > 0 ? refn : 1.0));
        printf("TILED_FFN rc=%d maxerr=%.6g rel_l2=%.6g out0=%.6f ref0=%.6f\n",
               rc, maxerr, rel, y[0], yref[0]);

        // timing: 8 calls of FFN, then 8 calls of gate matvec
        const int ITERS = 8;
        double t0 = now_ms();
        for (int it = 0; it < ITERS; ++it) {
            rc |= hexora_npu_tiled_ffn(h, w, (int)wlen, x, (int)embd, y, (int)embd, embd, ff);
        }
        double ms_ffn = (now_ms() - t0) / ITERS;
        double flops_ffn = 6.0 * (double)embd * (double)ff;
        printf("BENCH_FFN rc=%d ms=%.3f gflops=%.3f bytes_per_call=%zu\n",
               rc, ms_ffn, flops_ffn / (ms_ffn * 1e6), wlen);

        t0 = now_ms();
        for (int it = 0; it < ITERS; ++it) {
            rc |= hexora_npu_tiled_matvec(h, w, (int)(bpt), x, (int)embd, y, (int)ff, embd, ff);
        }
        double ms_mv = (now_ms() - t0) / ITERS;
        double flops_mv = 2.0 * (double)embd * (double)ff;
        printf("BENCH_MATVEC rc=%d ms=%.3f gflops=%.3f weight_bytes=%zu\n",
               rc, ms_mv, flops_mv / (ms_mv * 1e6), bpt);
        {
            const uint32_t RIT = 16;
            double tr0 = now_ms();
            int rrc = hexora_npu_tiled_ffn_rep(h, w, (int)wlen, x, (int)embd, y, (int)embd, embd, ff, RIT);
            double tr = (now_ms() - tr0) / RIT;
            printf("REP_FFN rc=%d ms_per_iter=%.3f gflops=%.3f\n", rrc, tr, flops_ffn / (tr * 1e6));
            double tg0 = now_ms();
            int grc = hexora_npu_tiled_matvec(h, w, (int)wlen, x, (int)embd, y, (int)embd, embd, ff);
            printf("ONCE_MATVEC rc=%d ms=%.3f\n", grc, now_ms() - tg0);
        }
        (void)nk;
        free(w); free(x); free(yref); free(y);
    }

    hexora_npu_close(h);
    return (prc == 0 && outv == 42) ? 0 : 3;
}







