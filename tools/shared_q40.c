// CPH2747 Q4_0 profile from gat45/rvs-snap reverse/PROBE_QWEN4_CPH2747.md.
// Build with Android NDK aarch64-linux-android26-clang -O2 shared_q40.c -o shared_q40
// No privilege changes. Run only with an already authorized, stable bundle.
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void fail(const char *msg) { perror(msg); exit(1); }
static void require(int ok, const char *what) {
    if (!ok) { fprintf(stderr, "Invalid %s\n", what); exit(2); }
}
static void join(char *out, const char *dir, const char *file) {
    int n = snprintf(out, PATH_MAX, "%s/%s", dir, file);
    require(n > 0 && n < PATH_MAX, "path");
}
static int directory(int parent, const char *name) {
    int fd = openat(parent, name, O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
    if (fd < 0) fail(name);
    return fd;
}
static void probe(int parent, const char *name, off_t size, int gguf) {
    int fd = openat(parent, name, O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd < 0) fail(name);
    struct stat st;
    if (fstat(fd, &st)) fail(name);
    require(S_ISREG(st.st_mode) && st.st_size == size, name);
    unsigned char head[24], tail;
    require(pread(fd,head,sizeof head,0)==sizeof head && pread(fd,&tail,1,size-1)==1,name);
    if (gguf) {
        // GGUF v3, 902 tensors, 62 metadata entries, little endian
        const unsigned char expected[24] = {'G','G','U','F',3,0,0,0,134,3,0,0,0,0,0,0,62};
        require(!memcmp(head,expected,sizeof head),"GGUF header");
    }
    close(fd);
}
int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr,"shared_q40 /absolute/bundle [/absolute/qwen4_serve]\n");
        return 2;
    }
    require(argv[1][0]=='/',"bundle");
    int root = directory(AT_FDCWD,argv[1]), models = directory(root,"models");
    const char *file = "qwen4-les-hexagon.gguf";
    probe(models,file,13408242336LL,1);
    const char *dirname = "experts-htp-tiled";
    struct stat st;
    int nested = fstatat(root,dirname,&st,AT_SYMLINK_NOFOLLOW)!=0;
    if (nested && errno!=ENOENT) fail(dirname);
    int experts = directory(nested ? models : root,dirname);
    for (int i=0;i<40;i++) {
        char name[32];
        snprintf(name,sizeof name,"layer_%03d.bin",i);
        probe(experts,name,452984832,0);
    }
    close(experts); close(models); close(root);
    puts("Q40_READ_OK files=41 bytes=31527635616");
    if (argc==2) return 0;
    const char *key=getenv("MOTEUR_API_KEY");
    require(key && strlen(key)==64 && strspn(key,"0123456789abcdef")==64,"MOTEUR_API_KEY (64 lowercase hex)");
    require(argv[2][0]=='/' && !strcmp(strrchr(argv[2],'/'),"/qwen4_serve"),"Hexora binary");
    char model[PATH_MAX], layers[PATH_MAX];
    join(model,argv[1],"models/qwen4-les-hexagon.gguf");
    join(layers,argv[1],nested ? "models/experts-htp-tiled" : dirname);
    fflush(stdout);
    execl(argv[2],argv[2],model,layers,"8081",(char *)NULL);
    fail("exec qwen4_serve");
}
