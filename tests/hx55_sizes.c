#include "../npu/hx55_sizes.h"
#include <assert.h>
int main(void) {
    size_t n = 0;
    assert(hx55_fits_floats(64,32,2048));
    assert(!hx55_fits_floats(64,32,2047));
    assert(!hx55_fits_floats(UINT32_MAX,UINT32_MAX,INT_MAX));
    assert(!hx55_fits_floats(1,1,-1));
    assert(hx55_slab_bytes(2,1280,&n) && n==1280);
    assert(!hx55_slab_bytes(2,1279,&n));
    assert(!hx55_slab_bytes(UINT32_MAX,INT_MAX,&n));
    assert(!hx55_slab_bytes(0,0,&n));
}
