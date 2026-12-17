/*
 * DYN-001B Path C. Arithmetic adapted from metrology/oracle.c at
 * ca55d582c22a6c603b72562875298a06e61cd396. Preserve its layer schedule,
 * descending reductions, offsets, groups and rational phase construction.
 * One fresh precision per process, only a final-row PRE add after lookup.
 * No FP64 staging of operands, activations or results.
 */
#define _GNU_SOURCE
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mpfr.h>
#include <openssl/sha.h>
#include "guard.h"

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(float) == 4 && FLT_MANT_DIG == 24,
               "little endian IEEE host required");
#define RN MPFR_RNDN
#define REQUIRE(x)                                                                                      \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "C check failed at %d\n", __LINE__);                                        \
            exit(2);                                                                                    \
        }                                                                                               \
    } while (0)
#define AVAILABLE(x)                                                                                    \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "C representation blocked at %d\n", __LINE__);                              \
            exit(3);                                                                                    \
        }                                                                                               \
    } while (0)

enum { LIMIT = 65536, HEADER = 11, MAX_STRIDE = 57, T = 4, VALID = 29680 };
static struct {
    int n, bits, kind, stride;
    unsigned char data[MAX_STRIDE * 64];
} plan = {.n = T};

/* Validate the entire frame before any MPFR allocation or exponent arithmetic. */
static void request(void) {
    unsigned char header[HEADER];
    uint16_t bits;
    uint32_t count;
    REQUIRE(fread(header, 1, HEADER, stdin) == HEADER && !memcmp(header, "DYI1", 4));
    memcpy(&bits, header + 4, 2);
    memcpy(&count, header + 7, 4);
    REQUIRE(bits == 160 || bits == 200 || bits == 256 || bits == 384);
    plan.kind = header[6];
    REQUIRE((plan.kind == 0 && count == 0) || (plan.kind == 1 && count == 64));
    plan.bits = bits;
    plan.stride = 9 + bits / 8;
    size_t n = count * plan.stride;
    REQUIRE(fread(plan.data, 1, n, stdin) == n && fgetc(stdin) == EOF && !ferror(stdin));
    for (size_t i = 0; i < n; i += plan.stride) {
        const unsigned char *raw = plan.data + i;
        int64_t e;
        memcpy(&e, raw + 1, 8);
        REQUIRE(raw[0] <= 1 && e >= -LIMIT && e <= LIMIT);
        if (!(raw[plan.stride - 1] & 128)) {
            REQUIRE(e == 0);
            for (int j = 9; j < plan.stride; ++j)
                REQUIRE(!raw[j]);
#ifndef DYN_WIRE_TEST
            REQUIRE(!raw[0]);
#endif
        }
    }
}

static void read_scalar(mpfr_ptr x, int channel, mpz_ptr m) {
    const unsigned char *raw = plan.data + channel * plan.stride;
    int64_t e;
    memcpy(&e, raw + 1, 8);
    mpz_import(m, plan.bits / 8, -1, 1, 0, 0, raw + 9);
    if (!mpz_sgn(m)) {
        mpfr_set_zero(x, raw[0] ? -1 : 1);
        return;
    }
    if (raw[0]) mpz_neg(m, m);
    AVAILABLE(mpfr_set_z_2exp(x, m, e, RN) == 0);
}

static void frame(int kind, mpfr_t *values, uint32_t n) {
    unsigned char header[HEADER] = "DYO1";
    uint16_t p = plan.bits;
    memcpy(header + 4, &p, 2);
    header[6] = kind;
    memcpy(header + 7, &n, 4);
    REQUIRE(fwrite(header, 1, HEADER, stdout) == HEADER);
    mpz_t m;
    mpz_init(m);
    for (uint32_t i = 0; i < n; ++i) {
        mpfr_srcptr x = values[i];
        unsigned char raw[MAX_STRIDE] = {0};
        AVAILABLE(mpfr_number_p(x) && mpfr_get_prec(x) == p);
        raw[0] = mpfr_signbit(x) ? 1 : 0;
        if (!mpfr_zero_p(x)) {
            mpfr_exp_t e = mpfr_get_z_2exp(m, x);
            AVAILABLE(e >= -LIMIT && e <= LIMIT);
            int64_t saved = e;
            memcpy(raw + 1, &saved, 8);
            mpz_abs(m, m);
            REQUIRE(mpz_sizeinbase(m, 2) == p);
            size_t count;
            mpz_export(raw + 9, &count, -1, 1, 0, 0, m);
            REQUIRE(count == p / 8 && (raw[plan.stride - 1] & 128));
        }
        REQUIRE(fwrite(raw, 1, plan.stride, stdout) == (size_t)plan.stride);
    }
    mpz_clear(m);
}

#ifdef DYN_WIRE_TEST
/* Isolated codec fixture. No model or mathematical evaluator in this build. */
int main(void) {
    request();
    REQUIRE(plan.kind == 1);
    mpfr_t values[64];
    mpz_t m;
    mpz_init(m);
    for (int i = 0; i < 64; i++) {
        mpfr_init2(values[i], plan.bits);
        read_scalar(values[i], i, m);
    }
    frame(4, values, 64);
    for (int i = 0; i < 64; i++)
        mpfr_clear(values[i]);
    mpz_clear(m);
    return fflush(stdout) ? 2 : 0;
}
#else

enum { SITES = 22, TRAINED = 260032 };
static const int ids[T] = {1, 17, 91, 17};
static const int widths[SITES] = {64, 64, 64, 64, 32,  32,  64,  32, 0,  0,  64,
                                  64, 64, 64, 64, 172, 172, 172, 64, 64, 64, 512};
static struct {
    int32_t header[7];
    float disk[264128];
} image;
_Static_assert(sizeof(image) == 1056540, "checkpoint geometry");

static void weights(void) {
    const int32_t expected[] = {64, 172, 5, 8, 4, 512, 512};
    unsigned char hash[SHA256_DIGEST_LENGTH];
    char hex[65];
    FILE *f = fopen("data/stories260K.bin", "rb");
    REQUIRE(f && fread(&image, 1, sizeof(image), f) == sizeof(image) && fgetc(f) == EOF && !ferror(f));
    REQUIRE(!fclose(f) && !memcmp(image.header, expected, sizeof(expected)));
    REQUIRE(SHA256((unsigned char *)&image, sizeof(image), hash));
    for (int j = 0; j < 32; j++)
        snprintf(hex + 2 * j, 3, "%02x", hash[j]);
    REQUIRE(!strcmp(hex, "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"));
    for (int j = 0; j < 264128; j++)
        REQUIRE(isfinite(image.disk[j]));
}

static int extent(int k) { return widths[k] ? widths[k] : 8 * plan.n; }

typedef struct {
    mpfr_t *p, *x, *history, *cut[SITES], *operand, *before, *after, *archive;
    mpfr_t epsilon, root8, a, b, tmp, angle, cosine, sine;
    int edits;
} Eval;

static mpfr_t *vector(int n, int bits) {
    mpfr_t *v = calloc(n, sizeof(*v));
    REQUIRE(v);
    for (int i = 0; i < n; ++i)
        mpfr_init2(v[i], bits);
    return v;
}

static void release(mpfr_t *v, int n) {
    for (int i = 0; i < n; ++i)
        mpfr_clear(v[i]);
    free(v);
}

static void init(Eval *e, int bits) {
    e->edits = 0;
    e->p = vector(TRAINED, bits);
    for (int i = 0; i < TRAINED; ++i)
        REQUIRE(mpfr_set_flt(e->p[i], image.disk[i], RN) == 0);
    e->x = vector(plan.n * 64, bits);
    e->history = vector(plan.n * 64, bits);
    e->operand = vector(64, bits);
    e->before = vector(64, bits);
    e->after = vector(64, bits);
    e->archive = vector(VALID, bits);
    if (plan.kind) {
        mpz_t m;
        mpz_init(m);
        for (int j = 0; j < 64; ++j)
            read_scalar(e->operand[j], j, m);
        mpz_clear(m);
    }
    for (int k = 0; k < SITES; k++)
        e->cut[k] = vector(extent(k), bits);
    mpfr_inits2(bits, e->epsilon, e->root8, e->a, e->b, e->tmp, e->angle, e->cosine, e->sine,
                (mpfr_ptr)0);
    mpfr_set_ui(e->epsilon, 1, RN);
    mpfr_div_ui(e->epsilon, e->epsilon, 100000, RN);
    mpfr_sqrt_ui(e->root8, 8, RN);
}

static void destroy(Eval *e) {
    release(e->p, TRAINED);
    release(e->x, plan.n * 64);
    release(e->history, plan.n * 64);
    release(e->archive, VALID);
    release(e->after, 64);
    release(e->before, 64);
    release(e->operand, 64);
    for (int k = 0; k < SITES; ++k)
        release(e->cut[k], extent(k));
    mpfr_clears(e->epsilon, e->root8, e->a, e->b, e->tmp, e->angle, e->cosine, e->sine, (mpfr_ptr)0);
}

static void copy(mpfr_t *dest, mpfr_t *src, int n) {
    for (int j = 0; j < n; ++j)
        mpfr_set(dest[j], src[j], RN);
}

/* Descending index, separate nearest products and additions at P bits. */
static void inner(Eval *e, mpfr_ptr y, mpfr_t *u, mpfr_t *v, int count) {
    mpfr_set_zero(y, 1);
    for (int j = count - 1; j >= 0; --j) {
        mpfr_mul(e->tmp, u[j], v[j], RN);
        mpfr_add(y, y, e->tmp, RN);
    }
}

static void dense(Eval *e, mpfr_t *out, mpfr_t *in, int start, int height, int width) {
    REQUIRE(start >= 0 && start + height * width <= TRAINED);
    for (int i = 0; i < height; ++i)
        inner(e, out[i], in, e->p + start + width * i, width);
}

static void rms(Eval *e, mpfr_t *y, mpfr_t *x, int offset) {
    inner(e, e->a, x, x, 64);
    mpfr_div_ui(e->a, e->a, 64, RN);
    mpfr_add(e->a, e->a, e->epsilon, RN);
    mpfr_sqrt(e->a, e->a, RN);
    for (int i = 0; i < 64; i++) {
        mpfr_mul(y[i], x[i], e->p[offset + i], RN);
        mpfr_div(y[i], y[i], e->a, RN);
    }
}

static void rotate(Eval *e, int t) {
    /* 10000^(-pair/4) is exactly 10^(-pair) in this geometry. */
    for (int pair = 0, den = 1; pair < 4; pair++, den *= 10) {
        mpfr_set_ui(e->angle, t, RN);
        mpfr_div_ui(e->angle, e->angle, den, RN);
        mpfr_sin_cos(e->sine, e->cosine, e->angle, RN);
        for (int h = 0; h < 12; h++) {
            int index = 8 * (h < 8 ? h : h - 8) + 2 * pair;
            mpfr_t *in = e->cut[h < 8 ? 3 : 4] + index, *z = e->cut[h < 8 ? 6 : 7] + index;
            mpfr_mul(e->a, in[0], e->cosine, RN);
            mpfr_mul(e->b, in[1], e->sine, RN);
            mpfr_sub(z[0], e->a, e->b, RN);
            mpfr_mul(e->a, in[0], e->sine, RN);
            mpfr_mul(e->b, in[1], e->cosine, RN);
            mpfr_add(z[1], e->a, e->b, RN);
        }
    }
}

static void attend(Eval *e, int t) {
    static const int group[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    int n = t + 1;
    copy(e->history + 64 * t, e->cut[7], 32);
    copy(e->history + 64 * t + 32, e->cut[5], 32);
    for (int h = 0; h < 8; h++) {
        mpfr_t *s = e->cut[8] + n * h, *p = e->cut[9] + n * h;
        mpfr_t *history = e->history + group[h] * 8;
        int best = 0;
        for (int i = 0; i < n; i++) {
            inner(e, s[i], e->cut[6] + h * 8, history + i * 64, 8);
            mpfr_div(s[i], s[i], e->root8, RN);
            if (mpfr_greater_p(s[i], s[best])) best = i;
        }
        mpfr_set_zero(e->a, 1);
        for (int i = t; i >= 0; i--) {
            mpfr_sub(e->b, s[i], s[best], RN);
            mpfr_exp(p[i], e->b, RN);
            mpfr_add(e->a, e->a, p[i], RN);
        }
        REQUIRE(mpfr_sgn(e->a) > 0);
        for (int i = 0; i < n; i++)
            mpfr_div(p[i], p[i], e->a, RN);
        for (int j = 0; j < 8; j++) {
            mpfr_ptr z = e->cut[10][8 * h + j];
            mpfr_set_zero(z, 1);
            for (int i = t; i >= 0; i--) {
                mpfr_mul(e->b, p[i], history[64 * i + 32 + j], RN);
                mpfr_add(z, z, e->b, RN);
            }
        }
    }
}

static void step(Eval *e, int layer, int t, int token) {
    mpfr_t *x = e->x + 64 * t, **r = e->cut;
    if (layer < 0) {
        copy(x, e->p + token * 64, 64);
        copy(r[0], x, 64);
        return;
    }
    if (layer == 5) {
        rms(e, r[20], x, 259968);
        dense(e, r[21], r[20], 0, 512, 64);
        return;
    }
    copy(r[1], x, 64);
    if (plan.kind && layer == 0 && t == plan.n - 1) {
        copy(e->before, r[1], 64);
        for (int i = 0; i < 64; i++)
            AVAILABLE(mpfr_add(r[1][i], e->before[i], e->operand[i], RN) == 0);
        copy(e->after, r[1], 64);
        ++e->edits;
    }
    /* Word offsets in authenticated payload, excluding the seven header ints. */
    rms(e, r[2], r[1], 32768 + layer * 64);
    dense(e, r[3], r[2], 33088 + layer * 4096, 64, 64);
    dense(e, r[4], r[2], 53568 + layer * 2048, 32, 64);
    dense(e, r[5], r[2], 63808 + layer * 2048, 32, 64);
    rotate(e, t);
    attend(e, t);
    dense(e, r[11], r[10], 74048 + layer * 4096, 64, 64);
    for (int j = 0; j < 64; j++)
        mpfr_add(r[12][j], r[1][j], r[11][j], RN);
    copy(r[13], r[12], 64);
    rms(e, r[14], r[13], 94528 + layer * 64);
    dense(e, r[15], r[14], 94848 + layer * 11008, 172, 64);
    dense(e, r[16], r[14], 204928 + layer * 11008, 172, 64);
    for (int i = 0; i < 172; ++i) {
        mpfr_neg(e->a, r[15][i], RN);
        mpfr_exp(e->a, e->a, RN);
        mpfr_add_ui(e->a, e->a, 1, RN);
        mpfr_mul(e->b, r[15][i], r[16][i], RN);
        mpfr_div(r[17][i], e->b, e->a, RN);
    }
    dense(e, r[18], r[17], 149888 + layer * 11008, 64, 172);
    for (int j = 0; j < 64; j++)
        mpfr_add(r[19][j], r[12][j], r[18][j], RN);
    copy(x, r[19], 64);
}

/* Each site occupies one contiguous interval. Inference is layer major, output is not. */
static size_t archive(Eval *e) {
    size_t base[SITES + 1] = {0};
    for (int i = 0; i < SITES; i++) {
        int rows = i == 0 || i >= 20 ? plan.n : 5 * plan.n;
        base[i + 1] = base[i] + rows * (widths[i] ? widths[i] : 4 * (plan.n + 1));
    }
    REQUIRE(base[SITES] == VALID);
    size_t total = 0;
    for (int layer = -1; layer <= 5; layer++) {
        int first = layer < 0 ? 0 : layer == 5 ? 20 : 1;
        int last = layer < 0 ? 0 : layer == 5 ? 21 : 19;
        for (int t = 0; t < plan.n; t++) {
            step(e, layer, t, ids[t]);
            for (int i = first; i <= last; i++) {
                size_t offset;
                int width = widths[i];
                if (!width) {
                    width = 8 * (t + 1);
                    offset = 5 * 8 * t * (t + 1) / 2 + layer * width;
                } else {
                    offset = (i == 0 || i >= 20 ? t : 5 * t + layer) * width;
                }
                REQUIRE(base[i] + offset + width <= base[i + 1]);
                copy(e->archive + base[i] + offset, e->cut[i], width);
                total += width;
            }
        }
    }
    return total;
}

static int64_t now(void) {
    struct timespec t;
    REQUIRE(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/* Keep the C endpoint worker as narrow as the plan. Compare the literal
 * dyadics without staging through any lower-precision host type. */
static void check_operand(Eval *e) {
    if (!plan.kind) return;
    REQUIRE(plan.bits != 200);
    int valid = 1;
    for (int i = 0; i < 64; i++)
        valid &= mpfr_zero_p(e->operand[i]) != 0;
    if (valid) return;
    for (int k = 0; k <= 8; k++)
        for (int sign = -1; sign <= 1; sign += 2) {
            int basis = 1, pattern = 1;
            for (int i = 0; i < 64; i++) {
                basis &= i == 5 ? mpfr_cmp_si_2exp(e->operand[i], sign, -8 - 4 * k) == 0
                                : mpfr_zero_p(e->operand[i]) != 0;
                pattern &= mpfr_cmp_si_2exp(e->operand[i], i % 2 ? -sign : sign, -11 - 4 * k) == 0;
            }
            if (basis || pattern) return;
        }
    REQUIRE(0);
}

int main(int argc, char **argv) {
    (void)argv;
    REQUIRE(argc == 1 && plan.n == T);
    Environment env = enter();
    request();
    REQUIRE(!mpfr_set_emin(-1073741823) && !mpfr_set_emax(1073741823));
    mpfr_clear_flags();
    /* UTC boundary for launch-to-setup accounting. Durations use monotonic time. */
    struct timespec setup;
    REQUIRE(!clock_gettime(CLOCK_REALTIME, &setup));
    int64_t setup_ns = (int64_t)setup.tv_sec * 1000000000 + setup.tv_nsec;
    int64_t start = now();
    weights();
    Eval state;
    init(&state, plan.bits);
    check_operand(&state);
    int64_t ready = now();
    REQUIRE(archive(&state) == VALID && state.edits == plan.kind);
    int64_t evaluated = now();
    frame(3, state.archive, VALID);
    if (plan.kind) {
        frame(4, state.before, 64);
        frame(5, state.after, 64);
    }
    REQUIRE(!fflush(stdout));
    int64_t written = now();
    unsigned flags = mpfr_flags_save();
    char detail[180];
    snprintf(detail, sizeof(detail), "%d,%d,%d,%u,%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64,
             plan.bits, plan.kind, state.edits, flags, setup_ns, ready - start, evaluated - ready,
             written - evaluated);
    destroy(&state);
    mpfr_free_cache();
    finish(&env, detail);
    AVAILABLE(!(flags & ~MPFR_FLAGS_INEXACT));
    return 0;
}
#endif
