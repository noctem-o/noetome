/* Linux worker boundary only. No arrays, codecs or model logic. */
#ifndef DYN_GUARD_H
#define DYN_GUARD_H
#include <fenv.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xmmintrin.h>

#define CHECK(x)                                                                                        \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "guard %d failed\n", __LINE__);                                             \
            exit(2);                                                                                    \
        }                                                                                               \
    } while (0)
typedef struct {
    fenv_t saved;
    unsigned mx;
    int cpu;
} Environment;

static inline void policy(void) {
    CHECK(!fegetexcept() && fegetround() == FE_TONEAREST && (_mm_getcsr() & 0xffc0) == 0x1f80);
}

static inline Environment enter(void) {
    cpu_set_t mask;
    struct stat in, out;
    CHECK(!fstat(STDIN_FILENO, &in) && !fstat(STDOUT_FILENO, &out));
    CHECK(in.st_dev != out.st_dev || in.st_ino != out.st_ino);
    CHECK(!sched_getaffinity(0, sizeof(mask), &mask) && CPU_COUNT(&mask) == 1);
    Environment e;
    e.cpu = sched_getcpu();
    CHECK(e.cpu >= 0 && CPU_ISSET(e.cpu, &mask));
    policy();
    CHECK(!fegetenv(&e.saved) && !feclearexcept(FE_ALL_EXCEPT));
    e.mx = _mm_getcsr();
    return e;
}

static inline void finish(Environment *e, const char *detail) {
    policy();
    CHECK(sched_getcpu() == e->cpu);
    unsigned mx = _mm_getcsr();
    int flags = fetestexcept(FE_ALL_EXCEPT);
    fprintf(
        stderr,
        "DYN "
        "{\"cpu\":%d,\"detail\":[%s],\"entry\":[0,%u,0],\"exit\":[0,%u,%d],\"pid\":%d,\"threads\":1}\n",
        e->cpu, detail, e->mx, mx, flags, (int)getpid());
    CHECK(!fesetenv(&e->saved));
}
#endif
