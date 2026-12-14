#include <xmmintrin.h>
#define KERNEL __attribute__((noinline,aligned(64)))
#define ARGS const float *a, const float *b, float *out
KERNEL void c_final(ARGS) {
    float sum=0;
    for(int i=0;i<64;i++) sum+=a[i]*b[i];
    *out=sum;
}
KERNEL void c_prefix(ARGS) {
    float sum=0;
    for(int i=0;i<64;i++) {
        sum+=a[i]*b[i];
        if(i%8==7) out[i/8]=sum;
    }
}
KERNEL void intrinsic_final(ARGS) {
    __m128 sum=_mm_setzero_ps();
    for(int i=0;i<64;i++)
        sum=_mm_add_ss(sum,_mm_mul_ss(_mm_load_ss(a+i),_mm_load_ss(b+i)));
    _mm_store_ss(out,sum);
}
KERNEL void intrinsic_prefix(ARGS) {
    __m128 sum=_mm_setzero_ps();
    for(int i=0;i<64;i++) {
        sum=_mm_add_ss(sum,_mm_mul_ss(_mm_load_ss(a+i),_mm_load_ss(b+i)));
        if(i%8==7) _mm_store_ss(out+i/8,sum);
    }
}
