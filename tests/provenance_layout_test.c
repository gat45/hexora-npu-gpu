#include "../npu/hexora_layout.h"
#include <assert.h>
#include <stdio.h>
static uint32_t state=45;
static uint32_t rnd(void){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
int main(void){
    unsigned char src[128], a[128], b[128];
    /* Every possible byte at every source lane (one changing lane). */
    for(unsigned lane=0;lane<128;lane++) for(unsigned val=0;val<256;val++){
        memset(src,0,sizeof src);src[lane]=(unsigned char)val;
        hx_unpack_four_planes(src,a,b);
        for(unsigned r=0;r<32;r++)for(unsigned k=0;k<8;k++){
            unsigned char q=src[(k/2)*32+r];
            assert((k<4?a:b)[r*4+(k%4)]==((q>>(4*(k%2)))&15));
        }
    }
    for(unsigned i=0;i<10000;i++){
        for(unsigned j=0;j<128;j++)src[j]=(unsigned char)rnd();
        hx_unpack_four_planes(src,a,b);
        for(unsigned r=0;r<32;r++)for(unsigned k=0;k<8;k++)
            assert((k<4?a:b)[4*r+k%4]==((src[(k/2)*32+r]>>(4*(k%2)))&15));
    }
    uint64_t n;
    assert(hx_tile_bytes(512,2048,576,3,&n)&&n==1769472);
    assert(hx_tile_bytes(100,32,640,1,&n)&&n==2560);
    assert(!hx_tile_bytes(100,31,640,1,&n));
    assert(!hx_full_four_tiles(0,100));assert(hx_full_four_tiles(0,128));
    assert(!hx_full_four_tiles(4,255));assert(hx_full_four_tiles(4,256));
    puts("10948608 exact lane comparisons; bounds checks passed");
}
