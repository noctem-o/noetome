#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/kvm.h>
#include <linux/perf_event.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifdef __x86_64__
#include <cpuid.h>
#include <immintrin.h>
__attribute__((target("xsave"))) static uint64_t xstate(void) { return _xgetbv(0); }
#endif

int main(void) {
#ifdef __x86_64__
    unsigned a, b, c, d;
    if (__get_cpuid(1, &a, &b, &c, &d) && (c & bit_OSXSAVE))
        printf("XCR0=0x%" PRIx64 " AVX_OS=%d MXCSR=0x%x\n", xstate(),
               !!(c & bit_AVX) && (xstate() & 6) == 6, _mm_getcsr());
#endif
    int kvm = open("/dev/kvm", O_RDWR | O_CLOEXEC);
    if (kvm < 0)
        perror("/dev/kvm");
    else {
        printf("KVM_GET_API_VERSION=%d\n", ioctl(kvm, KVM_GET_API_VERSION, 0));
        close(kvm);
    }
    const int codes[] = {PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_CACHE_REFERENCES,
                         PERF_COUNT_HW_CACHE_MISSES, PERF_COUNT_HW_INSTRUCTIONS};
    const char *names[] = {"cycles", "cache-references", "cache-misses", "instructions"};
    for (int i = 0; i < 4; i++) {
        struct perf_event_attr attr = {.type = PERF_TYPE_HARDWARE,
                                       .size = sizeof(attr),
                                       .config = codes[i],
                                       .exclude_kernel = 1,
                                       .exclude_hv = 1,
                                       .disabled = 1};
        int fd = syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
        if (fd < 0)
            perror(names[i]);
        else {
            printf("%s available for this user thread\n", names[i]);
            close(fd);
        }
    }
}
