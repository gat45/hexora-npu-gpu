/* Host probe: dspqueue_create/export + Hexora DSP queue worker echo.
 * Opens libhexora_npu_client.so (same skeleton), creates a dspqueue, sends a
 * 32-byte htp_opbatch_req-like message with one mapped buffer, waits for the
 * DSP worker's 192-byte response, then stops/closes.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <dlfcn.h>
#include <rpcmem.h>
#include <remote.h>
#include <dspqueue.h>

typedef int (*open_fn)(void);
typedef int (*close_fn)(void);
typedef int (*qstart_fn)(uint64_t);
typedef int (*qstop_fn)(void);

int main(void) {
    void* lib = dlopen("/data/local/tmp/libhexora_npu_client.so", RTLD_NOW);
    if (!lib) { printf("dlopen fail %s\n", dlerror()); return 1; }
    open_fn c_open = (open_fn)dlsym(lib, "hexora_client_open");
    close_fn c_close = (close_fn)dlsym(lib, "hexora_client_close");
    qstart_fn c_qstart = (qstart_fn)dlsym(lib, "hexora_client_queue_start");
    qstop_fn c_qstop = (qstop_fn)dlsym(lib, "hexora_client_queue_stop");
    printf("client_open=%p qstart=%p qstop=%p\n", (void*)c_open, (void*)c_qstart, (void*)c_qstop);
    if (!c_open || !c_qstart || !c_qstop) return 1;
    int err = c_open();
    printf("hexora_client_open rc=%d\n", err);
    if (err != 0) return 1;

    const char* dom = "cdsp";
    struct remote_rpc_effective_domain_id eff;
    memset(&eff, 0, sizeof(eff));
    eff.domain_name = (char*)dom;
    eff.domain_name_len = (int)strlen(dom);
    int domain = 3;
    if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == 0)
        domain = eff.effective_domain_id;

    dspqueue_t q = NULL;
    err = dspqueue_create(CDSP_DOMAIN_ID, 0, 0, 0, NULL, NULL, NULL, &q);
    printf("dspqueue_create rc=%d q=%p\n", err, (void*)q);
    if (err != 0 || !q) return 1;
    uint64_t qid = 0;
    err = dspqueue_export(q, &qid);
    printf("dspqueue_export rc=%d id=0x%llx\n", err, (unsigned long long)qid);
    if (err != 0) { dspqueue_close(q); return 1; }

    err = c_qstart(qid);
    printf("queue_start rc=%d\n", err);
    if (err != 0) { dspqueue_close(q); return 1; }
    usleep(200000); /* let the DSP worker import the queue before the first write */

    const uint32_t sz = 4096;
    void* p = rpcmem_alloc2(25, 1, sz);
    printf("rpcmem_alloc2 %p\n", p);
    if (p) {
        memset(p, 0, sz);
        uint8_t pattern[16];
        for (int i = 0; i < 16; ++i) pattern[i] = (uint8_t)(0x30 + i);
        memcpy(p, pattern, 16);
        int fd = rpcmem_to_fd(p);
        int mrc = fastrpc_mmap(domain, fd, p, 0, sz, FASTRPC_MAP_FD);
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
            uint32_t nb = 1, nt = 7, no = 3;
            memcpy(msg + 8, &nb, 4); memcpy(msg + 12, &nt, 4); memcpy(msg + 16, &no, 4);
            err = dspqueue_write(q, 0, 1, &b, 32, msg, 100000);
            printf("dspqueue_write rc=%d\n", err);

            uint32_t flags = 0, nbufs = 0, mlen = 0;
            struct dspqueue_buffer rb; memset(&rb, 0, sizeof(rb));
            uint8_t rmsg[192]; memset(rmsg, 0, sizeof(rmsg));
            int polls = 0, last = 0;
            for (; polls < 200000; ++polls) {
                last = (int)dspqueue_read_noblock(q, &flags, 1, &nbufs, &rb, sizeof(rmsg), &mlen, rmsg);
                if (last == 0) break;
                if (last != 0x204) break;
                if ((polls & 1023) == 0) usleep(100);
            }
            uint64_t rseq = 0; uint32_t status = 0, rmagic = 0;
            if (last == 0 && mlen >= 92) {
                memcpy(&rseq, rmsg, 8); memcpy(&status, rmsg + 24, 4); memcpy(&rmagic, rmsg + 88, 4);
            }
            uint32_t qmsgs = 0, qrun = 0; int32_t qrc = 0;
            typedef int (*qstatus_fn)(uint32_t*, int32_t*, uint32_t*);
            qstatus_fn c_qstatus = (qstatus_fn)dlsym(lib, "hexora_client_queue_status");
            if (c_qstatus) {
                int sr = c_qstatus(&qmsgs, &qrc, &qrun);
                printf("queue_status rc=%d msgs=%u dsp_rc=%d run=%u\n", sr, qmsgs, qrc, qrun);
            }
            printf("read_noblock polls=%d last=%d flags=%u nbufs=%u mlen=%u rseq=0x%llx status=%u magic=0x%x\n",
                   polls, last, flags, nbufs, mlen, (unsigned long long)rseq, status, rmagic);
            if (last == 0 && mlen >= 112) {
                uint32_t mark = 0;
                memcpy(&mark, (uint8_t*)p + 16, 4);
                printf("buf_roundtrip rsp96=%.16s host_mark=0x%x rb_fd=%u rb_size=%u rb_off=%u rb_flags=0x%x\n",
                       (char*)rmsg + 96, mark, rb.fd, rb.size, rb.offset, rb.flags);
            }
            fastrpc_munmap(domain, fd, p, sz);
        }
        rpcmem_free(p);
    }
    printf("queue_stop rc=%d\n", c_qstop());
    usleep(20000);
    printf("dspqueue_close rc=%d\n", dspqueue_close(q));
    if (c_close) c_close();
    return 0;
}

