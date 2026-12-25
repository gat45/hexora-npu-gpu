#include "hexora_npu.h"

int __QAIC_IMPL(hexora_npu_open)(const char* uri, remote_handle64* h) {
    (void)uri;
    *h = (remote_handle64)0x48584e50ULL;
    return 0;
}
int __QAIC_IMPL(hexora_npu_close)(remote_handle64 h) { (void)h; return 0; }
AEEResult __QAIC_IMPL(hexora_npu_ping)(remote_handle64 h, uint32 value, uint32* out_value) {
    (void)h;
    if (!out_value) return AEE_EBADPARM;
    *out_value = value + 1u;
    return AEE_SUCCESS;
}
AEEResult __QAIC_IMPL(hexora_npu_add)(remote_handle64 h, const float* a, int aLen,
                                      const float* b, int bLen, float* c, int cLen) {
    (void)h;
    if (!a || !b || !c || aLen != bLen || cLen < aLen) return AEE_EBADPARM;
    for (int i = 0; i < aLen; ++i) c[i] = a[i] + b[i];
    return AEE_SUCCESS;
}
