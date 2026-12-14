/* R1 only. One validated decimal token per argument. No candidate headers. */
#include <stdint.h>
#include <fenv.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <xmmintrin.h>
#include <sys/resource.h>
#include <time.h>

#define TESTING
#ifdef CAPTURE
static FILE *stream;
static void copy_row(int pos, int layer, int site, int head, const float *x, int n) {
    int32_t header[5] = {pos, layer, site, head, n};
    if (fwrite(header, sizeof(int32_t), 5, stream) != 5 ||
        fwrite(x, sizeof(float), n, stream) != (size_t)n)
        exit(3);
}
#define SNAP(layer, site, head, x, n) copy_row(pos, layer, site, head, x, n)
#include "observed.c"
#else
#include "upstream/run.c"
#endif

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 515) return 2;
    int ids[512];
    for (int i = 3; i < argc; i++) {
        char *end;
        errno = 0;
        long id = strtol(argv[i], &end, 10);
        if (errno || *end || end == argv[i] || id < 0 || id >= 512) return 2;
        ids[i - 3] = (int)id;
    }
    unsigned before = _mm_getcsr();
    if (fegetround() != FE_TONEAREST || (before & 0xe040u)) return 4;
#ifdef CAPTURE
    stream = fopen(argv[2], "wbx");
    if (!stream) return 3;
#endif
    /* Only call upstream on files already authenticated by the harness. */
    Transformer model;
    build_transformer(&model, argv[1]);
    double start = seconds();
    for (int i = 0; i < argc - 3; i++) {
        float *row = forward(&model, ids[i], i);
        if (fwrite(row, sizeof(float), 512, stdout) != 512) return 3;
    }
    if (fflush(stdout)) return 3;
#ifdef CAPTURE
    if (fclose(stream)) return 3;
#endif
    double elapsed = seconds() - start;
    unsigned after = _mm_getcsr();
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    fprintf(stderr, "{\"mxcsr_entry\":%u,\"mxcsr_exit\":%u,\"wall_s\":%.9g,\"peak_kib\":%ld}\n", before,
            after, elapsed, r.ru_maxrss);
    free_transformer(&model);
    return fegetround() != FE_TONEAREST || (after & 0xe040u) ? 4 : 0;
}
