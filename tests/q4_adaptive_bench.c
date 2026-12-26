#define _POSIX_C_SOURCE 200809L
#include "../npu/q4_adaptive.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
static uint32_t rng=45;
static uint32_t next(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static volatile float sink;
static int check(size_t c,size_t r,unsigned rounds,int bench) {
    size_t nb=(c/32)*(r/32)*576;
    uint8_t *w=malloc(nb);float *x=malloc(c*4),*y[3];
    for(int m=0;m<3;m++)y[m]=malloc(r*4);
    if(!w||!x||!y[0]||!y[1]||!y[2]) return 1;
    for(unsigned z=0;z<rounds;z++){
        for(size_t i=0;i<nb;i+=576){
            for(size_t k=0;k<512;k++)w[i+k]=(uint8_t)next();
            for(size_t k=0;k<32;k++){
                /* Include subnormals, signed zero, normal values and max finite. */
                static const uint16_t s[]={0,0x8000,1,0x8001,0x0400,0x3c00,0xbc00,0x3555,0x7bff};
                uint16_t v=s[next()%(sizeof s/sizeof s[0])];
                w[i+512+k*2]=(uint8_t)v;w[i+513+k*2]=(uint8_t)(v>>8);
            }
        }
        for(size_t i=0;i<c;i++)x[i]=(float)((int)(next()%100001)-50000)/8192.0f;
        for(int m=0;m<3;m++)if(hx_q4_matvec(m,w,nb,c,r,x,y[m]))return 1;
        if(memcmp(y[0],y[1],r*4)||memcmp(y[0],y[2],r*4)){
            fprintf(stderr,"mismatch %zu x %zu round %u\n",c,r,z);return 1;}
    }
    printf("exact,%zu,%zu,%u,%zu\n",c,r,rounds,(size_t)rounds*r*2);
    if(bench){
        double ns[3][7];
        unsigned reps=(c*r<10000)?300:12;
        for(int sample=0;sample<7;sample++){
            for(int j=0;j<3;j++){
                int m=(j+sample)%3;
                hx_q4_matvec(m,w,nb,c,r,x,y[m]);double t=now();
                for(unsigned n=0;n<reps;n++){hx_q4_matvec(m,w,nb,c,r,x,y[m]);sink+=y[m][n%r];}
                ns[m][sample]=(now()-t)*1e9/reps;
            }
        }
        double med[3];
        for(int m=0;m<3;m++){
            for(int i=1;i<7;i++)for(int j=i;j>0&&ns[m][j]<ns[m][j-1];j--){double q=ns[m][j];ns[m][j]=ns[m][j-1];ns[m][j-1]=q;}
            med[m]=ns[m][3];
        }
        int best=0;for(int m=1;m<3;m++)if(med[m]<med[0]*0.95&&med[m]<med[best])best=m;
        printf("bench,%zu,%zu,%.1f,%.1f,%.1f,%d,%.3f,%.3f\n",c,r,med[0],med[1],med[2],best,100*(med[0]/med[best]-1),100*(1-med[best]/med[0]));
    }
    free(w);free(x);for(int m=0;m<3;m++)free(y[m]);return 0;
}
int main(void){
    printf("backend,%s\n",hx_q4_backend());
    float x[32]={0},y[32];uint8_t w[576]={0};
    if(hx_q4_matvec(0,w,575,32,32,x,y)==0 || hx_q4_matvec(0,w,576,31,32,x,y)==0 || hx_q4_matvec(3,w,576,32,32,x,y)==0) return 1;
    return check(32,32,1000,1)||check(64,64,100,1)||check(2048,512,16,1)||check(512,2048,16,1);
}
