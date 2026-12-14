#include "core.h"
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE__
#include <xmmintrin.h>
#endif

#ifdef NT_FP64
_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && FLT_EVAL_METHOD == 0 &&
                   sizeof(NtReal) == 8,
               "binary64 operations required");
#define NT_SQRT sqrt
#define NT_EXP exp
#define NT_EPS 1.e-5
#define NT_MIN DBL_MIN
#else
#define NT_SQRT sqrtf
#define NT_EXP expf
#define NT_EPS 1.e-5f
#define NT_MIN FLT_MIN
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && FLT_EVAL_METHOD == 0 &&
                   sizeof(NtReal) == 4,
               "binary32 operations required");
#endif
#ifdef __FAST_MATH__
#error fast math violates the reference contract
#endif

size_t nt_scalar_bytes(void) { return sizeof(NtReal); }

typedef struct {
    const NtReal *embedding, *att_norm, *q, *k, *v, *o, *ff_norm, *w1, *w2, *w3, *final;
} Weights;

static Weights view(const NtReal *p) {
    Weights w;
    w.embedding = p;
    w.att_norm = w.embedding + V * D;
    w.q = w.att_norm + L * D;
    w.k = w.q + L * D * D;
    w.v = w.k + L * K * D;
    w.o = w.v + L * K * D;
    w.ff_norm = w.o + L * D * D;
    w.w1 = w.ff_norm + L * D;
    w.w2 = w.w1 + L * M * D;
    w.w3 = w.w2 + L * D * M;
    w.final = w.w3 + L * M * D;
    return w;
}

static int environment(FPState *s) {
    s->rounding = fegetround();
    s->exceptions = fetestexcept(FE_ALL_EXCEPT);
    s->mxcsr = 0;
#ifdef __SSE__
    s->mxcsr = _mm_getcsr();
    if ((s->mxcsr & 0x1f80u) != 0x1f80u) return 0;
#endif
    volatile NtReal tiny = NT_MIN;
    volatile NtReal half = tiny * 0.5f;
    return s->rounding == FE_TONEAREST && !(s->mxcsr & 0xe040u) && half > 0.0f && half + half == tiny;
}

/* Fail on newly raised invalid, divide-by-zero or overflow, even if a later
   operation masks the damage. Preserve the caller's sticky flags. Underflow
   and inexact rounding are recorded separately and are legal. */
static int start_fp(FPState *entry, fenv_t *caller) {
    if (fegetenv(caller)) return 0;
    if (!environment(entry) || feclearexcept(FE_ALL_EXCEPT)) {
        fesetenv(caller);
        return 0;
    }
    return 1;
}

static int stop_fp(FPState *exit_state, const fenv_t *caller) {
    int valid = environment(exit_state);
    if (fesetenv(caller) || !valid) return 2;
    return exit_state->exceptions & (FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO) ? 7 : 0;
}

NtReal nt_dot(const NtReal *a, const NtReal *b, int n) {
    NtReal sum = 0.0f;
#ifdef NT_REVERSE
    for (int j = n - 1; j >= 0; --j)
#else
    for (int j = 0; j < n; ++j)
#endif
        sum += a[j] * b[j];
    return sum;
}

static void project(NtReal *y, const NtReal *w, const NtReal *x, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        y[i] = nt_dot(w + i * cols, x, cols);
}

void nt_norm(NtReal y[D], const NtReal x[D], const NtReal weights[D]) {
    NtReal factor = 1.0f / NT_SQRT(nt_dot(x, x, D) / (NtReal)D + NT_EPS);
    for (int i = 0; i < D; i++)
        y[i] = weights[i] * (factor * x[i]);
}

#ifdef NT_FP64
void nt_phase(int pos, double out[A]) {
    for (int j = 0; j < A; j += 2) {
        double frequency = 1.0 / pow(10000.0, (double)j / A);
        double angle = (double)pos * frequency;
        out[j] = cos(angle);
        out[j + 1] = sin(angle);
    }
}
#else
void nt_phase(int pos, float out[A]) {
    for (int j = 0; j < A; j += 2) {
        float frequency = 1.0f / powf(10000.0f, (float)j / A);
        float angle = (float)pos * frequency;
        out[j] = cosf(angle);
        out[j + 1] = sinf(angle);
    }
}
#endif

static void rotate(NtReal *x, int rows, const NtReal phase[A]) {
    for (int i = 0; i < rows; i++, x += A) {
        for (int j = 0; j < A; j += 2) {
            NtReal a = x[j], b = x[j + 1], c = phase[j], s = phase[j + 1];
            x[j] = a * c - b * s;
            x[j + 1] = a * s + b * c;
        }
    }
}

void nt_softmax(NtReal *x, int n) {
    NtReal maximum = x[0], mass = 0.0f;
    for (int i = 1; i < n; i++)
        if (x[i] > maximum) maximum = x[i];
    for (int i = 0; i < n; i++) {
        x[i] = NT_EXP(x[i] - maximum);
        mass += x[i];
    }
    for (int i = 0; i < n; i++)
        x[i] /= mass;
}

static int valid_edit(const Edit *e, int n) {
    if (!e) return 1;
    if (e->pos < 0 || e->pos >= n || e->layer < 0 || e->layer >= L || e->applied || e->op < REPLACE ||
        e->op > SCALE)
        return 0;
    if (e->site == PRE) {
        if (e->width != D || e->unit != -1) return 0;
    } else if (e->site == VALUE || e->site == MIX) {
        if (e->width != A || e->unit < 0 || e->unit >= (e->site == VALUE ? G : H)) return 0;
    } else
        return 0;
    for (int i = 0; i < e->width; i++)
        if (!isfinite(e->operand[i])) return 0;
    return 1;
}

static void edit_at(Edit *e, int site, int t, int l, int h, NtReal *x) {
    if (!e || e->site != site || e->pos != t || e->layer != l) return;
    if (site == MIX && h != e->unit) return;
    if (site == VALUE) x += A * e->unit;
    for (int i = 0; i < e->width; i++) {
        e->before[i] = x[i];
        switch (e->op) {
        case REPLACE:
            x[i] = e->operand[i];
            break;
        case ZERO:
            x[i] = 0.0f;
            break;
        case ADD:
            x[i] += e->operand[i];
            break;
        case SCALE:
            x[i] *= e->operand[0];
            break;
        }
        e->after[i] = x[i];
    }
    e->applied++;
}

static void save(Tape *r, int t, int l, int site, int h, const NtReal *x, int n) {
    if (!r || !(r->sites & (1u << site)) || (r->pos >= 0 && t != r->pos) ||
        (l >= 0 && r->layer >= 0 && l != r->layer) || (h >= 0 && r->head >= 0 && h != r->head))
        return;
    int unit = -1;
    if (site == QUERY || site == QR) unit = r->head;
    if (site == KEY || site == KR || site == VALUE) unit = r->group;
    if (unit >= 0) {
        x += unit * A;
        n = A;
        h = unit;
    }
    int32_t key[5] = {t, l, site, h, n};
    size_t len = sizeof(key) + (size_t)n * sizeof(NtReal);
    if (r->used > r->capacity || len > r->capacity - r->used) {
        r->error = 1;
        return;
    }
    unsigned char *dst = r->data + r->used;
    memcpy(dst, key, sizeof(key));
    memcpy(dst + sizeof(key), x, n * sizeof(NtReal));
    r->used += len;
}

static void attention(const NtReal *q, const NtReal *keys, const NtReal *values, int t, int l,
                      NtReal mixed[D], Tape *trace, Edit *edit, int fault) {
    NtReal row[NT_MAX];
    for (int h = 0; h < H; h++) {
        int group = fault == 1 ? h % G : h / 2;
        for (int s = 0; s <= t; s++)
            row[s] = nt_dot(q + A * h, keys + s * K + group * A, A) / NT_SQRT((NtReal)A);
        save(trace, t, l, SCORE, h, row, t + 1);
        nt_softmax(row, t + 1);
        save(trace, t, l, PROB, h, row, t + 1);
        NtReal *z = mixed + A * h;
        for (int j = 0; j < A; j++) {
            NtReal acc = 0.0f;
            for (int s = 0; s <= t; s++)
                acc += row[s] * values[s * K + group * A + j];
            z[j] = acc;
        }
        edit_at(edit, MIX, t, l, h, z);
        save(trace, t, l, MIX, h, z, A);
    }
}

static void block(const Weights *w, NtReal *x, NtReal *keys, NtReal *values, const NtReal phase[A],
                  int t, int l, Edit *edit, Tape *trace, int fault) {
    NtReal u[D], q[D], mix[D], delta[D], gate[M], other[M];
    NtReal *key = keys + K * t, *value = values + K * t;
#define CUT(site, array, count) save(trace, t, l, site, -1, array, count)
    edit_at(edit, PRE, t, l, -1, x);
    CUT(PRE, x, D);
    nt_norm(u, x, w->att_norm + l * D);
    CUT(RMS1, u, D);
    project(q, w->q + l * D * D, u, D, D);
    CUT(QUERY, q, D);
    project(key, w->k + l * K * D, u, K, D);
    CUT(KEY, key, K);
    project(value, w->v + l * K * D, u, K, D);
    edit_at(edit, VALUE, t, l, -1, value);
    CUT(VALUE, value, K);
    rotate(q, H, phase);
    rotate(key, G, phase);
    CUT(QR, q, D);
    CUT(KR, key, K);
    attention(q, keys, values, t, l, mix, trace, edit, fault);
    project(delta, w->o + l * D * D, mix, D, D);
    CUT(OUT, delta, D);
    for (int i = 0; i < D; i++)
        x[i] = fault == 3 ? delta[i] : x[i] + delta[i];
    CUT(SKIP, x, D);
    CUT(FF_IN, x, D);
    nt_norm(u, x, w->ff_norm + l * D);
    CUT(RMS2, u, D);
    project(gate, (fault == 4 ? w->w3 : w->w1) + l * D * M, u, M, D);
    CUT(W1, gate, M);
    project(other, (fault == 4 ? w->w1 : w->w3) + l * D * M, u, M, D);
    CUT(W3, other, M);
    for (int i = 0; i < M; i++) {
        NtReal sigmoid = 1.0f / (1.0f + NT_EXP(-gate[i]));
        gate[i] = (gate[i] * sigmoid) * other[i];
    }
    CUT(PRODUCT, gate, M);
    project(delta, w->w2 + l * M * D, gate, D, M);
    CUT(W2, delta, D);
    for (int i = 0; i < D; i++)
        x[i] += delta[i];
    CUT(POST, x, D);
#undef CUT
}

int nt_run(const NtReal *weights, size_t words, const int32_t *ids, int n, Edit *edit, Tape *tape,
           NtReal *logits, size_t out_words, FPState env[2], int fault) {
#ifndef NT_TEST
    if (fault) return 1;
#endif
    if (!env || !weights || words != NT_WORDS || !ids || n < 1 || n > NT_MAX || !logits ||
        out_words != (size_t)n * V || !valid_edit(edit, n) || fault < 0 || fault > 4)
        return 1;
    for (int t = 0; t < n; t++)
        if (ids[t] < 0 || ids[t] >= V) return 1;
    if (tape && (!tape->data || tape->used || tape->error || tape->head < -1 || tape->head >= H ||
                 tape->group < -1 || tape->group >= G || tape->pos < -1 || tape->pos >= n ||
                 tape->layer < -1 || tape->layer >= L || (tape->sites >> SITE_COUNT)))
        return 1;
    Weights w = view(weights);
    NtReal *cache = calloc(2 * L * n * K, sizeof(NtReal));
    if (!cache) return 3;
    fenv_t caller;
    if (!start_fp(&env[0], &caller)) {
        free(cache);
        return 2;
    }
    for (int t = 0; t < n; t++) {
        NtReal x[D], phase[A], final[D];
        memcpy(x, w.embedding + ids[t] * D, sizeof(x));
        save(tape, t, -1, EMBED, -1, x, D);
        nt_phase(t + (fault == 2), phase);
        for (int l = 0; l < L; l++) {
            NtReal *keys = cache + l * n * K;
            block(&w, x, keys, keys + L * n * K, phase, t, l, edit, tape, fault);
        }
        nt_norm(final, x, w.final);
        save(tape, t, -1, FINAL, -1, final, D);
        project(logits + t * V, w.embedding, final, V, D);
        save(tape, t, -1, LOGITS, -1, logits + t * V, V);
    }
    free(cache);
    int fp_result = stop_fp(&env[1], &caller);
    if (fp_result) return fp_result;
    if (tape && tape->error) return 4;
    if (edit && edit->applied != 1) return 5;
    for (size_t j = 0; j < out_words; j++)
        if (!isfinite(logits[j])) return 6;
    return 0;
}
