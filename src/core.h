#ifndef NOETOME_CORE_H
#define NOETOME_CORE_H
#include <stddef.h>
#include <stdint.h>

/* The same schedule and edit/trace boundaries in two scalar precisions.
   Weights arrive in working precision after lossless binary32 promotion. */
#ifdef NT_FP64
typedef double NtReal;
/* Keep binary32 entry points byte-compatible. Reject precision mixups at symbol lookup. */
#define nt_run nt_run_f64
#define nt_phase nt_phase_f64
#define nt_dot nt_dot_f64
#define nt_norm nt_norm_f64
#define nt_softmax nt_softmax_f64
#else
typedef float NtReal;
#endif

enum { D = 64, M = 172, H = 8, G = 4, A = 8, K = 32, L = 5, V = 512, NT_MAX = 512, NT_WORDS = 264128 };
enum Site {
    EMBED,
    PRE,
    RMS1,
    QUERY,
    KEY,
    VALUE,
    QR,
    KR,
    SCORE,
    PROB,
    MIX,
    OUT,
    SKIP,
    FF_IN,
    RMS2,
    W1,
    W3,
    PRODUCT,
    W2,
    POST,
    FINAL,
    LOGITS,
    SITE_COUNT
};
enum Op { REPLACE = 1, ZERO, ADD, SCALE };
typedef struct {
    int32_t site, layer, pos, unit, op, width;
    NtReal operand[D], before[D], after[D];
    int32_t applied;
} Edit;

/* Private, bounded event stream. C copies values before any scratch reuse.
   Selectors are exact or -1. Python turns events into named rectangular files. */
typedef struct {
    unsigned char *data;
    size_t capacity, used;
    uint32_t sites;
    int32_t pos, layer, head, group, error;
} Tape;

typedef struct {
    uint32_t rounding, mxcsr, exceptions;
} FPState;

int nt_run(const NtReal *weights, size_t words, const int32_t *ids, int n, Edit *edit, Tape *tape,
           NtReal *logits, size_t out_words, FPState env[2], int fault);
void nt_phase(int pos, NtReal out[A]);
NtReal nt_dot(const NtReal *a, const NtReal *b, int n);
void nt_norm(NtReal y[D], const NtReal x[D], const NtReal weights[D]);
void nt_softmax(NtReal *scores, int n);
#endif
