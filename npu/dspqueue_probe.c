/* Host probe for Qualcomm dspqueue API on CPH2747.
 * Creates/exports a queue, maps one rpcmem buffer, publishes a 32-byte
 * htp_opbatch-like message and polls read_noblock to observe 0x204 empty.
 * No DSP consumer is attached: read returns EWOULDBLOCK (0x204) as in trace.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <rpcmem.h>
#include <remote.h>
#include <dspqueue.h>

int main(void) {
    const char* dom = "cdsp";
    struct remote_rpc_effective_domain_id eff;
    memset(&eff, 0, sizeof(eff));
    eff.domain_name = (char*)dom;
    eff.domain_name_len = (int)strlen(dom);
    int domain = 3;
    if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == 0)
        domain = eff.effective_domain_id;
    struct remote_rpc_control_unsigned_module u;
    memset(&u, 0, sizeof(u));
    u.domain = domain; u.enable = 1;
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
    printf("domain=%d unsigned_rc=%d\n", domain, err);

    dspqueue_t q = NULL;
    err = dspqueue_create(domain, 0, 0, 0, NULL, NULL, NULL, &q);
    printf("dspqueue_create rc=%d q=%p\n", err, (void*)q);
    if (err != 0 || !q) return 1;
    uint64_t qid = 0;
    err = dspqueue_export(q, &qid);
    printf("dspqueue_export rc=%d id=0x%llx\n", err, (unsigned long long)qid);
    if (err != 0) { dspqueue_close(q); return 1; }

    const uint32_t sz = 4096;
    void* p = rpcmem_alloc2(25, 1, sz);
    printf("rpcmem_alloc2 %p\n", p);
    if (p) {
        memset(p, 0, sz);
        int fd = rpcmem_to_fd(p);
        int mrc = fastrpc_mmap(domain, fd, p, 0, sz, 0);
        printf("fd=%d fastrpc_mmap rc=%d\n", fd, mrc);
        if (mrc == 0) {
            struct dspqueue_buffer b;
            memset(&b, 0, sizeof(b));
            b.fd = (uint32_t)fd; b.size = 64; b.offset = 0;
            b.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
            b.ptr = p;
            uint8_t msg[32] = {0};
            uint64_t seq = 0x1234;
            memcpy(msg, &seq, 8);
            uint32_t nb = 1, nt = 0, no = 0;
            memcpy(msg + 8, &nb, 4); memcpy(msg + 12, &nt, 4); memcpy(msg + 16, &no, 4);
            err = dspqueue_write(q, 0, 1, &b, 32, msg, 1000);
            printf("dspqueue_write rc=%d\n", err);

            uint32_t flags = 0, nbufs = 0, mlen = 0;
            struct dspqueue_buffer rb; memset(&rb, 0, sizeof(rb));
            uint8_t rmsg[192]; memset(rmsg, 0, sizeof(rmsg));
            int polls = 0, last = 0;
            for (; polls < 100; ++polls) {
                last = (int)dspqueue_read_noblock(q, &flags, 1, &nbufs, &rb, sizeof(rmsg), &mlen, rmsg);
                if (last == 0) break;
                if (last != 0x204) break;
            }
            printf("read_noblock polls=%d last=%d flags=%u nbufs=%u mlen=%u\n", polls, last, flags, nbufs, mlen);
            fastrpc_munmap(domain, fd, p, sz);
        }
        rpcmem_free(p);
    }
    err = dspqueue_close(q);
    printf("dspqueue_close rc=%d\n", err);
    return 0;
}
