// On-device parity + speed probe for Hexora dense NPU kernels.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "hexora_npu.h"
#include "remote.h"

int hexora_client_open(void);
int hexora_client_dense_register(int ty, int rows, int cols, const void* src, int len);
int hexora_client_dense_matvec(int handle, const float* x, float* y);
int hexora_client_dense_release(int handle);

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static float f16v(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, o;
    if (e == 0) { if (m == 0) o = s; else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu; o = s | (e << 23) | (m << 13); } }
    else if (e == 31) o = s | 0x7f800000u | (m << 13);
    else o = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &o, 4); return f;
}
static uint64_t rng_state = 0x123456789abcdef0ull;
static uint32_t rnd(void) { rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(rng_state >> 32); }

// CPU reference dot over one row, decoded exactly like the GGUF formats.
static float ref_dot(int ty, const uint8_t* row, const float* x, int cols) {
    double acc = 0.0;
    if (ty == 2) {
        for (int b = 0; b < cols / 32; ++b) {
            const uint8_t* blk = row + b * 18;
            float d = f16v((uint16_t)(blk[0] | (blk[1] << 8)));
            for (int l = 0; l < 16; ++l) {
                uint8_t q = blk[2 + l];
                acc += (double)(((int)(q & 15) - 8) * d) * x[b * 32 + l];
                acc += (double)(((int)(q >> 4) - 8) * d) * x[b * 32 + l + 16];
            }
        }
    } else if (ty == 12) {
        for (int b = 0; b < cols / 256; ++b) {
            const uint8_t* blk = row + b * 144;
            float d = f16v((uint16_t)(blk[0] | (blk[1] << 8)));
            float dmin = f16v((uint16_t)(blk[2] | (blk[3] << 8)));
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + 16;
            for (int t = 0; t < 8; ++t) {
                uint32_t s, m;
                if (t < 4) { s = sc[t] & 63u; m = sc[t + 4] & 63u; }
                else { s = (sc[t + 4] & 15u) | ((uint32_t)(sc[t - 4] >> 6) << 4); m = (sc[t + 4] >> 4) | ((uint32_t)(sc[t] >> 6) << 4); }
                float sv = d * (float)s, mv = dmin * (float)m;
                int j = t >> 1, high = t & 1;
                for (int l = 0; l < 32; ++l) {
                    uint8_t byte = qs[j * 32 + l];
                    int nib = high ? (byte >> 4) : (byte & 15);
                    acc += (double)(sv * nib - mv) * x[b * 256 + t * 32 + l];
                }
            }
        }
    } else if (ty == 14) {
        for (int b = 0; b < cols / 256; ++b) {
            const uint8_t* blk = row + b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = (const int8_t*)(blk + 192);
            float d = f16v((uint16_t)(blk[208] | (blk[209] << 8)));
            for (int half = 0; half < 2; ++half) {
                const uint8_t* qlh = ql + half * 64;
                const uint8_t* qhh = qh + half * 32;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((qlh[l] & 15) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((qlh[l + 32] & 15) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                    int base = b * 256 + half * 128;
                    acc += (double)(d * (float)sc[half * 8 + is + 0] * q1) * x[base + l];
                    acc += (double)(d * (float)sc[half * 8 + is + 2] * q2) * x[base + l + 32];
                    acc += (double)(d * (float)sc[half * 8 + is + 4] * q3) * x[base + l + 64];
                    acc += (double)(d * (float)sc[half * 8 + is + 6] * q4) * x[base + l + 96];
                }
            }
        }
    }
    return (float)acc;
}

static int test_type(int ty, int rows, int cols, const char* name) {
    int blk_bytes = (ty == 2) ? 18 : (ty == 12 ? 144 : 210);
    int blk = (ty == 2) ? 32 : 256;
    int blocks = cols / blk;
    size_t nbytes = (size_t)rows * blocks * blk_bytes;
    uint8_t* src = (uint8_t*)malloc(nbytes);
    for (size_t i = 0; i < nbytes; ++i) src[i] = (uint8_t)(rnd() & 0xff);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint8_t* p = src + ((size_t)r * blocks + b) * blk_bytes;
            if (ty == 2) { p[0] = 0x00; p[1] = 0x24; } // d ~ 0.0625
            else if (ty == 12) { p[0] = 0x00; p[1] = 0x20; p[2] = 0x00; p[3] = 0x1c; }
            else { p[208] = 0x00; p[209] = 0x20; }
        }
    }
    float* x = (float*)malloc((size_t)cols * sizeof(float));
    for (int i = 0; i < cols; ++i) x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) * 1e-3f;
    float* y = (float*)malloc((size_t)rows * sizeof(float));
    int h = hexora_client_dense_register(ty, rows, cols, src, (int)nbytes);
    if (h < 0) { printf("DENSE %s REGISTER_FAIL h=%d\n", name, h); free(src); free(x); free(y); return 1; }
    double t0 = now_ms();
    int rc = hexora_client_dense_matvec(h, x, y);
    double dt = now_ms() - t0;
    if (rc != 0) { printf("DENSE %s MATVEC_FAIL rc=%d\n", name, rc); hexora_client_dense_release(h); free(src); free(x); free(y); return 2; }
    double num = 0, den = 0, mx = 0;
    int ncheck = rows < 128 ? rows : 128;
    for (int r = 0; r < ncheck; ++r) {
        const uint8_t* row = src + (size_t)r * blocks * blk_bytes;
        float ref = ref_dot(ty, row, x, cols);
        double d = (double)y[r] - (double)ref;
        num += d * d; den += (double)ref * (double)ref;
        if (fabs(d) > mx) mx = fabs(d);
    }
    double rel = sqrt(num / (den > 1e-30 ? den : 1.0));
    printf("DENSE %s rows=%d cols=%d rc=%d first_ms=%.2f rel_l2=%.3e maxabs=%.3e y0=%.6f\n", name, rows, cols, rc, dt, rel, mx, y[0]);
    // timing loop
    int iters = rows * cols > 4000000 ? 8 : 50;
    double t1 = now_ms();
    for (int it = 0; it < iters; ++it) {
        x[0] += 1e-7f * (float)it;
        (void)hexora_client_dense_matvec(h, x, y);
    }
    double ms = (now_ms() - t1) / (double)iters;
    double gflop = 2.0 * (double)rows * (double)cols / (ms * 1e6);
    printf("DENSE %s PERF %.3f ms/matvec %.2f GFLOP/s\n", name, ms, gflop);
    hexora_client_dense_release(h);
    free(src); free(x); free(y);
    return (rel < 3e-2) ? 0 : 3;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    int rc = hexora_client_open();
    printf("DENSE_OPEN rc=%d\n", rc);
    if (rc != 0) return 10;
    int frc = 0;
    frc |= test_type(12, 48, 512, "Q4_K_small");
    frc |= test_type(2, 48, 256, "Q4_0_small");
    frc |= test_type(14, 48, 512, "Q6_K_small");
    frc |= test_type(12, 2048, 2048, "Q4_K_2048x2048");
    frc |= test_type(14, 2048, 2048, "Q6_K_2048x2048");
    printf("DENSE_PROBE_DONE rc=%d\n", frc);
    return frc;
}
