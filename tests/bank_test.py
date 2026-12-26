"""Use the baseline mock ABI with actual client policy, files and RPC counters."""
from pathlib import Path
import tempfile, subprocess
root=Path(__file__).resolve().parents[1]
mock=(root/'tests/fexp_host_mock.py').read_text()
prefix=mock.split('prefix=r"""')[1].split('"""')[0]
src=(root/'npu/hexora_npu_client.c').read_text()
section=src[src.index('#define HEX_FEXP_POOL'):]
prefix+=r"""
static int direct_attempts;
static int test_open(const char* path,int flags){
    if (flags&O_DIRECT){++direct_attempts;errno=EFAULT;return -1;}
    return open(path,flags);
}
#define open test_open
#define HX_GROUP_RPC 1
typedef uint64_t uint64;
#define HEX_DENSE_MAX 1
typedef struct { int used, cols, rows, kind, dsp_slot; } DenseEnt;
static DenseEnt g_dense[1];
static uint64_t dq_now_ns(void){ return 1000; }
static int rpc_count;
static int hexora_npu_routed_group(int h,const uint32_t* slots,int n,const uint64_t* versions,
 int vn,const float* x,int e,float* y,int ny,int d,int f) {
 assert(h && x && vn==n && ny==n*e && e==d && f==32);
 ++rpc_count;
 for(int i=0;i<n;i++){
   assert(versions[i]>0);
   for(int j=0;j<i;j++)assert(slots[j]!=slots[i]);
   uint32_t s=slots[i]; const unsigned char* src;
   if(s&0x80000000u) src=mapping[s&0xffffu]+(size_t)((s>>16)&0x7fffu)*8192u;
   else src=mapping[s];
   for(int j=0;j<e;j++)y[i*e+j]=src[j];
 }
 return 0;
}
"""
suffix=r"""
int main(void){
 char files[40][64]; float x[32]={0},y[256]={0}; unsigned char w[1728];
 memset(w,13,sizeof w);
 assert(!hexora_client_ffn(w,sizeof w,x,32,32,y) && y[0]==13);
 assert(!memcmp(mapping[compact_staging.dsp_slot],w,sizeof w));
 memset(w,90,sizeof w);
 assert(!hexora_client_ffn(w,sizeof w,x,32,32,y) && y[0]==90);
 assert(!memcmp(mapping[compact_staging.dsp_slot],w,sizeof w));
 assert(hexora_client_ffn(w,sizeof w-1,x,32,32,y)==-2);
 fexp_release_all();
 for(int l=0;l<40;l++){
    strcpy(files[l],"/tmp/hexora-bank-test-XXXXXX");
    int fd=mkstemp(files[l]);assert(fd>=0);
    for(int id=0;id<64;id++){
      for(int j=0;j<1728;j++)w[j]=(unsigned char)(l+3*id+j);
      assert(write(fd,w,sizeof w)==sizeof w);
    }
    close(fd);
 }
 setenv("HEXORA_BANK_MIB","3",1);
 setenv("HEXORA_BANK_PREFETCH","1",1);
 uint32_t ids[8];
 for(int mode=0;mode<7;mode++){
    setenv("HEXORA_BANK_AHEAD",mode>=3 && mode!=5 && mode!=6?"1":"0",1);
    if(mode>=3)setenv("HEXORA_BANK_MIB","2",1);
    uint64_t baseline=0; int original_calls=0;
    for(int pass=0;pass<2;pass++){
      next_slot=0;rpc_count=0;direct_attempts=0;
      setenv("HEXORA_FEXP_SLOTS",pass?"0":(mode>=3?"256":"384"),1);
      for(int t=0;t<12;t++)for(int l=0;l<40;l++){
        for(int r=0;r<8;r++) ids[r]=(mode==0 || mode==3 || mode==5)?r:mode==1?(r==0?8+t:r-1):(t*8+r)%64;
        if(pass)assert(!hexora_client_group(files[l],l,40,ids,8,sizeof w,x,32,32,y));
        else for(int r=0;r<8;r++){
          assert(!hexora_client_expert_file_ffn(files[l],ids[r]*sizeof w,sizeof w,x,32,32,y+r*32));
          ++rpc_count;
        }
        for(int r=0;r<8;r++)for(int j=0;j<(pass?32:1);j++)
          assert(y[r*32+j]==(unsigned char)(l+3*ids[r]+j));
      }
      if(pass) {
        int mapped=0;
        for(int i=0;i<HX_MAX_SLABS;i++)mapped+=g_slabs[i].used;
        assert(next_slot==mapped && mapped>0);
        assert(hx_read_bytes==hx_n_miss*sizeof w && hx_hits+hx_n_miss==3840);
      } else assert((uint64_t)next_slot==fexp_bytes/sizeof w);
      if(!pass){baseline=fexp_bytes;original_calls=rpc_count+2*next_slot;}
      else {
        int split=getenv("HEXORA_MOE_OVERLAP") && strcmp(getenv("HEXORA_MOE_OVERLAP"),"0");
        assert(rpc_count==480+(split && (mode==1 || mode==3 || mode==5)?440:0) && hx_groups==480);
        printf("mode=%d LRU_bytes=%llu bank_bytes=%llu reduction=%.3f%% calls=3840->%d\n",
         mode,(unsigned long long)baseline,(unsigned long long)hx_read_bytes,100.0*(1.-(double)hx_read_bytes/baseline),rpc_count);
        if(mode>=3){
          assert(hx_read_bytes==(uint64_t)(mode==4 || mode==6?3840:1200)*sizeof w);
          assert(hx_hints==(mode>=5?0:mode==4?242:882) && !hx_advice_errors);
          assert(hx_hits_ahead==(mode==3?880:0));
          printf("ahead=%llu matched=%llu\n",(unsigned long long)hx_hints,(unsigned long long)hx_hits_ahead);
        }
        int total=rpc_count+2*next_slot;
        printf("including one DSP map and unmap per mapping through teardown: %d -> %d (%.2f%% fewer)\n",original_calls,total,100.0*(1.-(double)total/original_calls));
        ids[0]=ids[1];assert(hexora_client_group(files[0],0,40,ids,8,sizeof w,x,32,32,y)!=0);
        ids[0]=64;assert(hexora_client_group(files[0],0,40,ids,8,sizeof w,x,32,32,y)!=0);
      }
      assert(direct_attempts==(pass?0:1));
      fexp_release_all();
      for(int i=0;i<1024;i++)assert(!mapping[i]);
      for(int i=0;i<HX_HISTORY;i++)assert(!hx_recent[i].fd_plus_one);
    }
 }
 for(int l=0;l<40;l++)unlink(files[l]);
}
"""
with tempfile.TemporaryDirectory() as td:
    test=Path(td)/'test.c'
    test.write_text(prefix+section+suffix)
    subprocess.run(['cc','-I',str(root/'npu'),'-std=c11','-O1','-Wall','-Wextra','-Werror','-fsanitize=undefined',str(test),'-o',td+'/test'],check=True)
    import os
    for overlap in ("0","1"):
        subprocess.run([td+'/test'],check=True,env={**os.environ,"HEXORA_MOE_OVERLAP":overlap,"HEXORA_LOOKAHEAD_PREFETCH":"0"})
