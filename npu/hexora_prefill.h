// Opcode 12: three independent MoE projections per causal input row.
// Reuse the exact single-row dense batch kernels, including DMA policy.
// Layout: 9 plan words, padding to 128, M input rows, M output rows.
static inline uint64_t hx_prefill_size(uint32_t m,uint32_t cols,uint32_t rows) {
    if (m<2 || m>32 || !cols || cols>16384 || cols%32 || !rows || rows>131072 || rows%32)
        return 0;
    return 128ull+4ull*m*(cols+rows);
}
#ifdef HX_PREFILL_DSP
static int hx_prefill_execute(uint8_t *buf,uint64_t size,uint32_t m,uint32_t cols,
                              uint32_t rows,uint32_t dma) {
    uint64_t need=hx_prefill_size(m,cols,rows);
    if (!buf || !need || need>size || dma>1) return 0;
    const uint32_t *plan=(const uint32_t*)buf;
    if ((uint64_t)plan[1]+plan[4]+plan[7]!=rows) return 0;
    const float *x=(const float*)(buf+128);
    float *y=(float*)(buf+128)+m*cols;
    for (uint32_t t=0;t<m;t++) {
        if (hexora_npu_dense_batch(0,plan,9,x+t*cols,(int)cols,y+t*rows,
                                   (int)rows,dma)!=AEE_SUCCESS) return 0;
    }
    return 1;
}
#endif
