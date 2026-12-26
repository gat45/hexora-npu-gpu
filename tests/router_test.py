"""A/B advisory policies on reduced real files, mock RPC. No model timing."""
from pathlib import Path
import tempfile, subprocess
root=Path(__file__).resolve().parents[1]
def prefix(name):
    return (root/'tests'/name).read_text().split('prefix'+('+' if name=='bank_test.py' else '')+'=r"""')[1].split('"""')[0]
src=(root/'npu/hexora_npu_client.c').read_text()
body=prefix('fexp_host_mock.py')+prefix('bank_test.py')+src[src.index('#define HEX_FEXP_POOL'):]+r"""
#include <time.h>
static void route(int t,int l,int mode,float* z,uint32_t* ids){
    memset(z,0,64*sizeof(float));
    int start=(mode==0?0:((t+l)%7)*8);
    for(int i=0;i<8;i++){ids[i]=start+i; z[start+i]=1.0f;}
}
#ifndef BASELINE
// Synthetic current state, independent of next-layer route labels.
// A one-hot phase drives a 64 x 8 linear probe with one biased row.
static void probe(int t,int l,int mode,float* raw){
    float hidden[8]={0};
    hidden[mode==0?6:(t+l)%7]=1.f; hidden[7]=1.f;
    for(int i=0;i<64;i++){
        float sum=0;
        for(int j=0;j<7;j++){
            float weight=i/8==(j+1+(mode==2?3:0))%7?1.f:0.f;
            sum+=weight*hidden[j];
        }
        raw[i]=sum+(i==63?1.25f:0.f)*hidden[7];
    }
}
#endif
int main(void){
    char files[40][64];
    unsigned char w[1728];
    float x[32]={0},y[256],actual[64],raw[64];
    uint32_t ids[8];
    for(int l=0;l<40;l++){
        strcpy(files[l],"/tmp/hexora-router-XXXXXX");
        int fd=mkstemp(files[l]);assert(fd>=0);
        for(int i=0;i<64;i++){
            for(int j=0;j<1728;j++) w[j]=(unsigned char)(l+3*i+j);
            assert(write(fd,w,sizeof w)==sizeof w);
        }
        close(fd);
    }
    setenv("HEXORA_BANK_MIB","2",1);
    setenv("HEXORA_BANK_AHEAD","1",1);
    setenv("HEXORA_FEXP_SLOTS","0",1);
    for(int mode=0;mode<3;mode++){
        for(int policy=0;policy<3;policy++){
#ifdef BASELINE
            if(policy)continue;
#endif
            setenv("HEXORA_ROUTER_AHEAD",policy?"1":"0",1);
            uint64_t oracle=0;
            clock_t start=clock();
            for(int t=0;t<12;t++)for(int l=0;l<40;l++){
                route(t,l,mode,actual,ids);
#ifndef BASELINE
                if(policy){
                    probe(t,l,mode,raw);
                    if(policy==1 && l<39) hx_fc[l+1].n=0;
                    int rc=hexora_client_forecast(l,40,t,actual,64,ids,8,l<39?raw:NULL,
                                    l<39?files[l+1]:NULL,sizeof w);
                    assert(rc==(l<39));
                }
#else
                (void)raw;
#endif
                assert(!hexora_client_group(files[l],l,40,ids,8,sizeof w,x,32,32,y));
                for(int r=0;r<8;r++)for(int j=0;j<32;j++){
                    assert(y[r*32+j]==(unsigned char)(l+3*ids[r]+j));
                    oracle++;
                }
            }
            printf("mode=%d policy=%d oracle=%llu reads=%llu hints=%llu matched=%llu host_ms=%.2f", mode,policy,
                (unsigned long long)oracle,(unsigned long long)(hx_read_bytes/sizeof w),
                (unsigned long long)hx_hints,(unsigned long long)hx_hits_ahead,
                (clock()-start)*1000./CLOCKS_PER_SEC);
#ifndef BASELINE
            if(policy) {
                assert(hx_scored==468 && hx_guesses==3744 && hx_corrected==(policy==2?429:0));
                if(mode!=2)assert(hx_overlap==(policy==2?3705:3276));
                printf(" overlap=%llu/%llu",(unsigned long long)hx_overlap,(unsigned long long)hx_guesses);
            }
#endif
            puts("");
            fexp_release_all();
        }
    }
#ifndef BASELINE
    assert(!hx_scored && !hx_guesses);
    HxForecast f={0};
    float vals[]={0,0,0,0};
    assert(hx_rank(&f,vals,4,2,0)&&f.ids[0]==0&&f.ids[1]==1);
    vals[2]=NAN;
    assert(!hx_rank(&f,vals,4,2,1)&&!f.pending);
#endif
    for(int l=0;l<40;l++)unlink(files[l]);
}
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'router.c'
    f.write_text(body)
    flags=['-DBASELINE'] if not (root/'npu/hexora_forecast.h').exists() else []
    subprocess.run(['cc','-I',str(root/'npu'),'-std=c11','-O2','-Wall','-Wextra','-Werror',
                    '-fsanitize=undefined',*flags,str(f),'-o',d+'/router'],check=True)
    subprocess.run([d+'/router'],check=True)
