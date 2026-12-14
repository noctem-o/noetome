/* Prevalidated fixtures from benchmark.py. Measure only the unmodified nt_run. */
#define _GNU_SOURCE
#include "core.h"
#include <errno.h>
#include <inttypes.h>
#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <emmintrin.h>

typedef struct {
    uint64_t count, enabled, running;
} Reading;
static uint64_t ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) exit(2);
    return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}

static int counter(int event) {
    struct perf_event_attr attr = {.type = PERF_TYPE_HARDWARE,
                                   .size = sizeof(attr),
                                   .config = event,
                                   .exclude_kernel = 1,
                                   .exclude_hv = 1,
                                   .disabled = 1,
                                   .read_format =
                                       PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING};
    return syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
}

static void evict(const float *weights) {
    for (int j = 0; j < NT_WORDS; j += 16)
        _mm_clflush(weights + j);
    _mm_mfence();
}

static long peak(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long kib = -1;
    if (!f) return -1;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "VmHWM: %ld", &kib) == 1) break;
    fclose(f);
    return kib;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int n = atoi(argv[1]), mode = atoi(argv[2]);
    if (n < 1 || n > 512 || mode < 0 || mode > 4) return 2;
    size_t cap = mode == 4 ? (128u << 20) : 4096u;
    float *w = aligned_alloc(64, NT_WORDS * sizeof(float)), *y = malloc(n * V * sizeof(float));
    unsigned char *raw = malloc(cap);
    int32_t ids[512];
    if (!w || !y || !raw || fread(w, sizeof(float), NT_WORDS, stdin) != NT_WORDS ||
        fread(ids, sizeof(int32_t), n, stdin) != (size_t)n || fgetc(stdin) != EOF)
        return 3;
    const int events[] = {PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS,
                          PERF_COUNT_HW_CACHE_REFERENCES, PERF_COUNT_HW_CACHE_MISSES};
    for (int round = -2; round < 11; round++) {
        int fds[4], errors[4] = {0};
        for (int j = 0; j < 4; j++) {
            fds[j] = counter(events[j]);
            if (fds[j] < 0) errors[j] = errno;
        }
        FPState env[2];
        Tape trace = {raw, cap, 0, (1u << SITE_COUNT) - 1, -1, -1, -1, -1, 0};
        if (mode == 3) {
            trace.sites = 1u << MIX;
            trace.layer = 0;
            trace.pos = n - 1;
            trace.head = 3;
        }
        Edit edit = {.site = MIX, .pos = n - 1, .layer = 0, .unit = 3, .op = SCALE, .width = A};
        if (mode == 1) evict(w);
        for (int j = 0; j < 4; j++)
            if (fds[j] >= 0 && ioctl(fds[j], PERF_EVENT_IOC_ENABLE, 0)) return 5;
        uint64_t t = ns();
        int rc = nt_run(w, NT_WORDS, ids, n, mode == 2 ? &edit : NULL, mode >= 3 ? &trace : NULL, y,
                        n * V, env, 0);
        uint64_t elapsed = ns() - t;
        for (int j = 0; j < 4; j++)
            if (fds[j] >= 0 && ioctl(fds[j], PERF_EVENT_IOC_DISABLE, 0)) return 5;
        if (rc) return 4;
        fprintf(stderr,
                "{\"round\":%d,\"ns\":%" PRIu64 ",\"event_bytes\":%zu,\"peak_kib\":%ld,\"events\":[",
                round, elapsed, trace.used, peak());
        for (int j = 0; j < 4; j++) {
            Reading r = {0};
            if (fds[j] >= 0) {
                if (read(fds[j], &r, sizeof(r)) != sizeof(r)) return 5;
                close(fds[j]);
            }
            fprintf(stderr, "%s[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%d]", j ? "," : "", r.count,
                    r.enabled, r.running, errors[j]);
        }
        fprintf(stderr, "]}\n");
        if (fwrite(y, sizeof(float), n * V, stdout) != (size_t)n * V) return 6;
    }
    free(w);
    free(y);
    free(raw);
    return 0;
}
