#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <time.h>
#include <xmmintrin.h>

typedef void leaf(const float *,const float *,float *);
extern leaf c_final,c_prefix,intrinsic_final,intrinsic_prefix,asm_final,asm_prefix,raw_final,raw_prefix;
extern int verify_call(const float *,const float *,float *,leaf *);
static leaf *const entries[8]={asm_final,asm_prefix,c_final,c_prefix,
                               raw_final,raw_prefix,intrinsic_final,intrinsic_prefix};

#define CHECK(x) do { if (!(x)) { printf("FAIL at line %d\n",__LINE__); exit(1); } } while (0)
enum { PAGE=4096, N=256, TICKS=20000 };
typedef struct { float a[64], b[64], expected[8]; } Vector;
static Vector data[N];

static void *guarded(void) {
    unsigned char *p=mmap(NULL,3*PAGE,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    CHECK(p!=MAP_FAILED);
    return p+PAGE;
}

static float *input(void *p,float *values,int tail) {
    CHECK(mprotect(p,PAGE,PROT_READ|PROT_WRITE)==0);
    float *x=(float *)p+(tail ? PAGE/4-64:0);
    memcpy(x,values,64*sizeof(float));
    CHECK(mprotect(p,PAGE,PROT_READ)==0);
    return x;
}

static uint64_t ns(void) {
    struct timespec t;
    CHECK(!clock_gettime(CLOCK_MONOTONIC_RAW,&t));
    return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;
}

int main(void) {
    if(getuid()!=65534 || prctl(PR_GET_NO_NEW_PRIVS,0,0,0,0)!=1) return 2;
    CHECK(sysconf(_SC_PAGESIZE)==PAGE);
    char line[512],mode[8];
    FILE *maps=fopen("/proc/self/maps","r");
    CHECK(maps);
    while(fgets(line,sizeof(line),maps)) {
        CHECK(sscanf(line,"%*s %7s",mode)==1);
        CHECK(!(strchr(mode,'w') && strchr(mode,'x')));
    }
    fclose(maps);
    FILE *f=fopen("/vectors","rb");
    CHECK(f && fread(data,sizeof(Vector),N,f)==N && fgetc(f)==EOF);
    fclose(f);
    void *left=guarded(),*right=guarded();
    unsigned char *page=guarded();
    CHECK(mprotect(page,PAGE,PROT_READ|PROT_WRITE)==0);
    unsigned before=_mm_getcsr();
    CHECK(!(before&0xe040u));
    for(int end=0;end<2;end++) {
        for(int i=0;i<N;i++) {
            Vector *v=&data[i];
            float *a=input(left,v->a,end),*b=input(right,v->b,end);
            for(int k=0;k<8;k++) {
                int bytes=k%2?32:4;
                int pos=end?PAGE-bytes:0;
                memset(page,0xa5,PAGE);
                float *out=(float *)(page+pos);
                CHECK(verify_call(a,b,out,entries[k]));
                CHECK(((_mm_getcsr()^before)&~0x3fu)==0);
                CHECK(!memcmp(out,v->expected+(k%2?0:7),bytes));
                for(int j=0;j<PAGE;j++) if(j<pos || j>=pos+bytes) CHECK(page[j]==0xa5);
            }
        }
    }
    printf("ORACLE PASS vectors=%d guarded_calls=%d mxcsr=%x/%x abi=pass wx=absent\n",
           N,N*16,before,_mm_getcsr());
    float out[8];
    unsigned state=640001;
    for(int r=-4;r<31;r++) {
        int order[]={0,1,2,3,4,5,6,7};
        for(int j=7;j>0;j--) {
            state=state*1664525u+1013904223u;
            int p=(state>>8)%(j+1),tmp=order[j];
            order[j]=order[p];
            order[p]=tmp;
        }
        for(int j=0;j<8;j++) {
            int k=order[j];
            leaf *fn=entries[k];
            uint64_t first=ns();
            for(int i=0;i<TICKS;i++) fn(data[i%N].a,data[i%N].b,out);
            uint64_t elapsed=ns()-first;
            CHECK(!memcmp(out,data[(TICKS-1)%N].expected+(k%2?0:7),k%2?32:4));
            if(r>=0) printf("TIME %d %d %d %llu\n",r,k,TICKS,(unsigned long long)elapsed);
        }
    }
    puts("DOT64 PASS");
    return 0;
}
