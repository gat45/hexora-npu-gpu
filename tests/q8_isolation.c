#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include <time.h>
#include "hexora_q8_prepare.h"
static uint32_t state=42;
static float rnd(void){state=1664525u*state+1013904223u;return (float)(state>>8)/16777216.f;}
static void test(int cols,int sparse) {
    double den=0,errors[4]={0};
    float x[2048];Q8XBlock q[64];
    for(int it=0;it<512;it++){
        for(int i=0;i<cols;i++)x[i]=(rnd()-.5f)*(sparse&&i%32==0?32.f:1.f);
        assert(dense_quantize_x(x,q,cols/32));
        for(int row=0;row<32;row++){
            double ref=0,pack=0,act=0,full=0,center=0;
            for(int b=0;b<cols/32;b++){
                float s=(float)(_Float16)(0.0003f+rnd()*.0001f)*(25+(int)(rnd()*16));
                float m=(float)(_Float16)(.0024f+rnd()*.0008f)*(25+(int)(rnd()*16));
                float half_s=(float)(_Float16)s,half_m=(float)(_Float16)m;
                double sx=0,raw=0;int dot=0;
                _Float16 d;memcpy(&d,&q[b].d_f16,2);
                for(int j=0;j<32;j++){
                    int w=(int)(rnd()*16.f);
                    sx+=x[32*b+j];raw+=w*(double)x[32*b+j];dot+=w*q[b].q[j];
                }
                ref+=s*raw-m*sx;
                pack+=half_s*raw-half_m*sx;
                act+=s*(double)d*dot-m*sx;
                full+=half_s*(double)d*dot-half_m*sx;
                center+=half_s*(double)d*(dot-8*q[b].sum_q)+(8*half_s-half_m)*sx;
            }
            den+=ref*ref;
            double variants[]={pack,act,full,center};
            for(int i=0;i<4;i++){double err=variants[i]-ref;errors[i]+=err*err;}
        }
    }
    printf("cols=%d outliers=%d relative L2 %% FP16-only=%.5f Q8-only=%.5f combined=%.5f centered=%.5f\n",cols,sparse,100*sqrt(errors[0]/den),100*sqrt(errors[1]/den),100*sqrt(errors[2]/den),100*sqrt(errors[3]/den));
    assert(den>0 && isfinite(errors[2]));
}
int main(void){for(int i=0;i<2;i++){test(256,i);test(2048,i);}}
