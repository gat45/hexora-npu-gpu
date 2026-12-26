#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "hexora_q8_prepare.h"
static float x[2048];
static Q8XBlock q[64];
static volatile int sink;
static double run(int copies){
    clock_t start=clock();
    for(int i=0;i<2000;i++){
        x[0]=(float)(i%100)*.001f;
        for(int j=0;j<copies;j++){
            if(!dense_quantize_x(x,q,64))abort();
            sink=q[i%64].sum_q;
        }
    }
    return 1e6*(clock()-start)/CLOCKS_PER_SEC/2000;
}
static int cmp(const void *p,const void *q){
    double a=*(const double*)p,b=*(const double*)q;
    return (a>b)-(a<b);
}
int main(void){
    for(int i=0;i<2048;i++)x[i]=sinf(i);
    run(1);
    for(int n=2;n<=3;n++){
        double a[9],b[9];
        for(int i=0;i<9;i++){
            if(i%2){b[i]=run(1);a[i]=run(n);}
            else{a[i]=run(n);b[i]=run(1);}
        }
        qsort(a,9,sizeof(double),cmp);qsort(b,9,sizeof(double),cmp);
        printf("host prepare only %d to 1: median %.3f -> %.3f us, latency reduction %.2f%%\n",n,a[4],b[4],100*(1-b[4]/a[4]));
    }
}
