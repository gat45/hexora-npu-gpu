// Isolate host copy cost. Excludes mapping, cache maintenance and DSP.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { tiles=3072, packed=tiles*576, padded=tiles*640 };
static unsigned char src[packed],a[padded],b[packed];
static double run(int compact) {
    clock_t start=clock();
    for(int r=0;r<100;r++){
        if(compact) memcpy(b,src,packed);
        else for(int i=0;i<tiles;i++){
            memcpy(a+640*i,src+576*i,576);
            memset(a+640*i+576,0,64);
        }
        __asm__ volatile("":::"memory");
    }
    return (clock()-start)*1e4/CLOCKS_PER_SEC;
}
static int cmp(const void*p,const void*q){
    double x=*(const double*)p,y=*(const double*)q;
    return (x>y)-(x<y);
}
int main(void){
    for(int i=0;i<packed;i++)src[i]=(unsigned char)(rand()%256);
    double old[9],now[9];
    run(0);run(1);
    for(int r=0;r<9;r++){
        if(r%2){old[r]=run(0);now[r]=run(1);}
        else{now[r]=run(1);old[r]=run(0);}
    }
    assert(!memcmp(src,b,packed));
    for(int i=0;i<tiles;i++)assert(!memcmp(a+640*i,b+576*i,576));
    qsort(old,9,sizeof(double),cmp);qsort(now,9,sizeof(double),cmp);
    printf("host median us per expert %.2f -> %.2f (%.2f%% less)\n",old[4],now[4],100*(1-now[4]/old[4]));
}
