#ifndef HEXORA_Q4_ADAPTIVE_H
#define HEXORA_Q4_ADAPTIVE_H
#include <stddef.h>
#include <stdint.h>
enum hx_q4_mode { HX_REPACK = 0, HX_DIRECT = 1, HX_HYBRID = 2 };
/* Contract: contiguous 32x32 tiles, 512 nibble bytes + 32 LE f16 scales.
 * Exact reference accumulation: j then j+16, scale once per block.
 * Input, weights and output must not overlap. Returns 0 on success. */
int hx_q4_matvec(int mode, const uint8_t *weights, size_t bytes,
                 size_t cols, size_t rows, const float *x, float *y);
const char *hx_q4_backend(void);
#endif
