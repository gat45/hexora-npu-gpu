#ifndef HX55_SIZES_H
#define HX55_SIZES_H
#include <stdint.h>
#include <limits.h>
#include <stddef.h>

static inline int hx55_fits_floats(uint32_t x, uint32_t y, int count) {
    uint64_t n = (uint64_t)x * y;
    return n && count >= 0 && n <= (uint64_t)count && n <= SIZE_MAX / sizeof(float);
}
static inline int hx55_slab_bytes(uint32_t tiles, int count, size_t *out) {
    uint64_t n = (uint64_t)tiles * 640u;
    if (!tiles || count < 0 || n > (uint64_t)count || n > SIZE_MAX - 128u) return 0;
    *out = (size_t)n;
    return 1;
}
#endif
