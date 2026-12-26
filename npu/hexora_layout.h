#ifndef HEXORA_LAYOUT_H
#define HEXORA_LAYOUT_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Four 32-byte planes become two arrays of 32 row words.
 * Destination byte 4*r+k selects weight k for row r. The shuffle is
 * specified by the on-disk format, independent of HVX shuffle instructions. */
typedef unsigned char hx_bytes128 __attribute__((vector_size(128)));

static inline __attribute__((always_inline)) void hx_unpack_four_planes(
    const void *input, void *first, void *second) {
    hx_bytes128 packed, low, high, a, b;
    memcpy(&packed, input, sizeof packed);
    low = packed & 15;
    high = packed >> 4;
    a = __builtin_shufflevector(low, high,
        0, 128, 32, 160, 1, 129, 33, 161, 2, 130, 34, 162, 3, 131, 35, 163,
        4, 132, 36, 164, 5, 133, 37, 165, 6, 134, 38, 166, 7, 135, 39, 167,
        8, 136, 40, 168, 9, 137, 41, 169, 10, 138, 42, 170, 11, 139, 43, 171,
        12, 140, 44, 172, 13, 141, 45, 173, 14, 142, 46, 174, 15, 143, 47, 175,
        16, 144, 48, 176, 17, 145, 49, 177, 18, 146, 50, 178, 19, 147, 51, 179,
        20, 148, 52, 180, 21, 149, 53, 181, 22, 150, 54, 182, 23, 151, 55, 183,
        24, 152, 56, 184, 25, 153, 57, 185, 26, 154, 58, 186, 27, 155, 59, 187,
        28, 156, 60, 188, 29, 157, 61, 189, 30, 158, 62, 190, 31, 159, 63, 191);
    b = __builtin_shufflevector(low, high,
        64, 192, 96, 224, 65, 193, 97, 225, 66, 194, 98, 226, 67, 195, 99, 227,
        68, 196, 100, 228, 69, 197, 101, 229, 70, 198, 102, 230, 71, 199, 103, 231,
        72, 200, 104, 232, 73, 201, 105, 233, 74, 202, 106, 234, 75, 203, 107, 235,
        76, 204, 108, 236, 77, 205, 109, 237, 78, 206, 110, 238, 79, 207, 111, 239,
        80, 208, 112, 240, 81, 209, 113, 241, 82, 210, 114, 242, 83, 211, 115, 243,
        84, 212, 116, 244, 85, 213, 117, 245, 86, 214, 118, 246, 87, 215, 119, 247,
        88, 216, 120, 248, 89, 217, 121, 249, 90, 218, 122, 250, 91, 219, 123, 251,
        92, 220, 124, 252, 93, 221, 125, 253, 94, 222, 126, 254, 95, 223, 127, 255);
    memcpy(first, &a, sizeof a);
    memcpy(second, &b, sizeof b);
}

/* Safe only when all 128 output rows exist; otherwise use tail path. */
static inline int hx_full_four_tiles(uint32_t tile, uint32_t rows) {
    return (uint64_t)tile + 4u <= rows / 32u;
}
static inline int hx_tile_bytes(uint32_t rows, uint32_t cols, uint32_t stride,
                                uint32_t matrices, uint64_t *result) {
    if (!rows || !cols || cols % 32 || !stride || !matrices || !result) return 0;
    uint64_t tiles = ((uint64_t)rows + 31u) / 32u * (cols / 32u);
    if (tiles > UINT64_MAX / stride / matrices) return 0;
    *result = tiles * stride * matrices;
    return 1;
}
#endif
