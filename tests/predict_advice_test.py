"""Host mock: look-ahead advice issues page-cache hints, counts useful
predictions on cache misses, and never alters group results."""
from pathlib import Path
import tempfile, subprocess
root = Path(__file__).resolve().parents[1]
mock = (root / 'tests/fexp_host_mock.py').read_text()
prefix = mock.split('prefix=r"""')[1].split('"""')[0]
src = (root / 'npu/hexora_npu_client.c').read_text()
section = src[src.index('#define HEX_FEXP_POOL'):]
prefix += r"""
#define HX_GROUP_RPC 1
typedef uint64_t uint64;
static int rpc_count;
static int hexora_npu_routed_group(int h,const uint32_t* slots,int n,const uint64_t* versions,
 int vn,const float* x,int e,float* y,int ny,int d,int f) {
 (void)versions;
 assert(h && x && vn==n && ny==n*e && e==d && f==32);
 ++rpc_count;
 for(int i=0;i<n;i++) for(int j=0;j<e;j++) y[i*e+j]=mapping[slots[i]][j];
 return 0;
}
"""
suffix = r"""
int main(void){
 char files[40][64]; float x[32]={0},y[256]={0}; unsigned char w[1728];
 memset(w,17,sizeof w);
 for(int l=0;l<40;l++){
    strcpy(files[l],"/tmp/hexora-pred-test-XXXXXX");
    int fd=mkstemp(files[l]); assert(fd>=0);
    for(int id=0;id<64;id++){
      for(int j=0;j<1728;j++) w[j]=(unsigned char)(l+2*id+j);
      assert(write(fd,w,sizeof w)==sizeof w);
    }
    close(fd);
 }
 setenv("HEXORA_BANK_MIB","2",1);
 setenv("HEXORA_BANK_PREFETCH","1",1);
 setenv("HEXORA_BANK_AHEAD","0",1);
 uint32_t ids[8]={0,1,2,3,4,5,6,7};
 for(int l=0;l<40;l++) assert(!hexora_client_group(files[l],l,40,ids,8,sizeof w,x,32,32,y));
 uint64_t issued0=hx_pred_issued, useful0=hx_pred_useful;
 for(int t=0;t<4;t++){
   for(int l=0;l<39;l++){
     uint32_t pred[8]; for(int r=0;r<8;r++) pred[r]=(uint32_t)(8+((t*4+r)%48));
     assert(!hexora_client_advise(files[l+1],l+1,40,pred,8,sizeof w));
     uint32_t actual[8]; for(int r=0;r<8;r++) actual[r]=(uint32_t)(8+((t*4+r+1)%48));
     assert(!hexora_client_group(files[l],l,40,actual,8,sizeof w,x,32,32,y));
   }
 }
 assert(hx_pred_issued==issued0+4*39*8);
 assert(hx_pred_matched>0 && hx_pred_matched<=hx_pred_issued);
 assert(hx_pred_useful<=hx_pred_matched);
 assert(hx_pred_useful>=useful0);
 assert(hx_pred_advice_errors==0);
 assert(hexora_client_advise(files[0],40,40,ids,8,sizeof w)!=0);
 assert(hexora_client_advise(files[0],0,40,ids,9,sizeof w)!=0);
 assert(hexora_client_advise(files[0],0,40,ids,8,0)!=0);
 assert(hx_pred_useful==0);
 setenv("HEXORA_ASYNC","1",1);
 setenv("HEXORA_MOE_FRAGMENT","3",1);
 uint32_t cold[8]={48,49,50,51,52,53,54,55};
 assert(!hexora_client_advise(files[0],0,40,cold,8,sizeof w));
 pthread_mutex_lock(&hx_mu);
 while(hx_io.busy) pthread_cond_wait(&hx_cv,&hx_mu);
 pthread_mutex_unlock(&hx_mu);
 int prev=rpc_count;
 uint64_t before=hx_read_bytes;
 assert(!hexora_client_group(files[0],0,40,cold,8,sizeof w,x,32,32,y));
 assert(rpc_count==prev+3 && hx_read_bytes==before);
 assert(hx_pred_useful==8 && hx_io.copied==8*sizeof w);
 for(int r=0;r<8;r++) for(int j=0;j<32;j++)
    assert(y[32*r+j]==(unsigned char)(2*cold[r]+j));
 assert(!hexora_client_advise(files[0],0,40,cold,8,sizeof w));
 assert(!hx_pred[0].pending);
 assert(!hexora_client_advise(files[0],0,40,ids,8,sizeof w));
 int fd=open(files[0],O_WRONLY);
 assert(fd>=0 && ftruncate(fd,32*sizeof w)==0);
 memset(w,93,sizeof w);
 assert(pwrite(fd,w,sizeof w,0)==sizeof w);
 close(fd);
 assert(!hexora_client_group(files[0],0,40,ids,8,sizeof w,x,32,32,y));
 assert(y[0]==93);
 fexp_release_all();
 assert(!hx_io.started && !hx_io.data);
 for(int l=0;l<40;l++) unlink(files[l]);
 puts("predict advice mock: issued, matched, useful, bounds, cleanup: PASS");
 return 0;
}
"""
with tempfile.TemporaryDirectory() as td:
    test = Path(td) / 'test.c'
    test.write_text(prefix + section + suffix)
    subprocess.run(['cc', '-I', str(root / 'npu'), '-std=c11', '-O1', '-Wall', '-Wextra', '-Werror',
                    '-fsanitize=undefined', str(test), '-o', td + '/test'], check=True)
    subprocess.run([td + '/test'], check=True)
