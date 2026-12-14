/*
 * Offline mathematical comparator. No candidate or R2 headers, schedule,
 * loader, libm phases, reductions or trace codec. Linux little-endian only.
 * Authenticated stdin is assembled by oracle.py. Never linked to inference.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <mpfr.h>

_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && sizeof(float) == 4 && FLT_MANT_DIG == 24,
               "IEEE host required");
#define RN MPFR_RNDN
#define REQUIRE(x)                                                                                      \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "oracle check failed at %d\n", __LINE__);                                   \
            exit(2);                                                                                    \
        }                                                                                               \
    } while (0)

enum { TOKENS = 512, CHANNELS = 64, SITES = 22, TRAINED = 260032 };
enum { NONE, CLEAR, MUL, ADD, DONATE };
/* One position at a time, layer major. Each current attention row spans
 * all eight heads, with no slots allocated in the stream for future keys. */
static const int widths[SITES] = {64, 64, 64, 64, 32,  32,  64,  32, 4096, 4096, 64,
                                  64, 64, 64, 64, 172, 172, 172, 64, 64,   64,   512};

typedef struct {
    int32_t n, op, site, layer, position, owner, donor_n, id_a, id_b;
} Plan;
static Plan plan;
static int32_t ids[TOKENS], donor_ids[TOKENS];
static double parameter[64];
static float disk[264128];

typedef struct {
    mpfr_t *p, *x, *history, *cut[SITES], *donor;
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
        REQUIRE(mpfr_set_flt(e->p[i], disk[i], RN) == 0);
    e->x = vector(TOKENS * 64, bits);
    e->history = vector(TOKENS * 64, bits);
    e->donor = vector(64, bits);
    for (int k = 0; k < SITES; k++)
        e->cut[k] = vector(widths[k], bits);
    mpfr_inits2(bits, e->epsilon, e->root8, e->a, e->b, e->tmp, e->angle, e->cosine, e->sine,
                (mpfr_ptr)0);
    mpfr_set_ui(e->epsilon, 1, RN);
    mpfr_div_ui(e->epsilon, e->epsilon, 100000, RN);
    mpfr_sqrt_ui(e->root8, 8, RN);
}

static void destroy(Eval *e) {
    release(e->p, TRAINED);
    release(e->x, TOKENS * 64);
    release(e->history, TOKENS * 64);
    release(e->donor, 64);
    for (int k = 0; k < SITES; ++k)
        release(e->cut[k], widths[k]);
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

static void intervene(Eval *e, int site, int layer, int t, int enabled) {
    if (!enabled || plan.op == NONE || layer != plan.layer || site != plan.site || t != plan.position)
        return;
    mpfr_t *z = e->cut[site] + 8 * plan.owner;
    for (int j = 0; j < (site == 1 ? 64 : 8); j++) {
        switch (plan.op) {
        case DONATE:
            mpfr_set(z[j], e->donor[j], RN);
            break;
        case CLEAR:
            mpfr_set_zero(z[j], 1);
            break;
        case MUL:
            mpfr_mul_d(z[j], z[j], parameter[0], RN);
            break;
        case ADD:
            mpfr_add_d(z[j], z[j], parameter[j], RN);
            break;
        default:
            REQUIRE(0);
        }
    }
    ++e->edits;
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

static void step(Eval *e, int layer, int t, int token, int enabled) {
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
    intervene(e, 1, layer, t, enabled);
    /* Word offsets in authenticated payload, excluding the seven header ints. */
    rms(e, r[2], r[1], 32768 + layer * 64);
    dense(e, r[3], r[2], 33088 + layer * 4096, 64, 64);
    dense(e, r[4], r[2], 53568 + layer * 2048, 32, 64);
    dense(e, r[5], r[2], 63808 + layer * 2048, 32, 64);
    intervene(e, 5, layer, t, enabled);
    rotate(e, t);
    attend(e, t);
    intervene(e, 10, layer, t, enabled);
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

static void donation(Eval *e) {
    for (int l = -1; l <= plan.layer; l++)
        for (int t = 0; t < plan.donor_n; t++)
            step(e, l, t, donor_ids[t], 0);
    copy(e->donor, e->cut[plan.site] + 8 * plan.owner, plan.site == 1 ? 64 : 8);
}

static size_t emit(Eval *low, Eval *high, int layer, int t, int site) {
    int width = (site == 8 || site == 9) ? 8 * (t + 1) : widths[site];
    int32_t head[4] = {layer, t, site, width};
    REQUIRE(fwrite(head, sizeof(int32_t), 4, stdout) == 4);
    double output[4096][3];
    for (int i = 0; i < width; i++) {
        mpfr_srcptr x = low->cut[site][i], y = high->cut[site][i];
        REQUIRE(mpfr_number_p(x) && mpfr_number_p(y));
        output[i][0] = mpfr_get_d(x, RN);
        REQUIRE(isfinite(output[i][0]));
        mpfr_sub_d(high->tmp, x, output[i][0], RN);
        output[i][1] = mpfr_get_d(high->tmp, RN);
        /* Convergence is measured before either result is exported to doubles. */
        mpfr_sub(high->tmp, x, y, MPFR_RNDA);
        mpfr_abs(high->tmp, high->tmp, RN);
        output[i][2] = mpfr_get_d(high->tmp, MPFR_RNDU);
    }
    REQUIRE(fwrite(output, sizeof(output[0]), width, stdout) == (size_t)width);
    return width;
}

static void request(void) {
    int32_t header[7], wanted[] = {64, 172, 5, 8, 4, 512, 512};
    REQUIRE(fread(header, sizeof(header), 1, stdin) == 1 && !memcmp(header, wanted, sizeof(header)));
    REQUIRE(fread(disk, sizeof disk, 1, stdin) == 1);
    for (int i = 0; i < 264128; i++)
        REQUIRE(isfinite(disk[i]));
    REQUIRE(fread(&plan, sizeof(plan), 1, stdin) == 1);
    REQUIRE(plan.n >= 1 && plan.n <= 512 && plan.op >= NONE && plan.op <= DONATE);
    REQUIRE(plan.id_a >= 0 && plan.id_a < 512 && plan.id_b >= 0 && plan.id_b < 512 &&
            plan.id_a != plan.id_b);
    REQUIRE(plan.position >= 0 && plan.position < plan.n && plan.layer >= 0 && plan.layer < 5);
    REQUIRE((plan.site == 1 && plan.owner == 0) ||
            (plan.site == 5 && plan.owner >= 0 && plan.owner < 4) ||
            (plan.site == 10 && plan.owner >= 0 && plan.owner < 8));
    REQUIRE(plan.op == DONATE ? plan.donor_n > 0 && plan.donor_n <= 1 + plan.position
                              : plan.donor_n == 0);
    REQUIRE(fread(ids, 4, plan.n, stdin) == (size_t)plan.n);
    REQUIRE(fread(donor_ids, 4, plan.donor_n, stdin) == (size_t)plan.donor_n);
    REQUIRE(fread(parameter, sizeof(parameter), 1, stdin) == 1 && fgetc(stdin) == EOF);
    for (int t = 0; t < plan.n; t++)
        REQUIRE(ids[t] >= 0 && ids[t] < 512);
    for (int t = 0; t < plan.donor_n; t++)
        REQUIRE(donor_ids[t] >= 0 && donor_ids[t] < 512);
    for (int i = 0; i < 64; i++)
        REQUIRE(isfinite(parameter[i]));
}

int main(void) {
    request();
    Eval low, high;
    init(&low, 200);
    init(&high, 256);
    mpfr_clear_flags();
    if (plan.op == DONATE) {
        donation(&low);
        donation(&high);
    }
    size_t count = 0;
    for (int l = -1; l <= 5; l++) {
        for (int t = 0; t < plan.n; t++) {
            step(&low, l, t, ids[t], 1);
            step(&high, l, t, ids[t], 1);
            int start = l < 0 ? 0 : l == 5 ? 20 : 1, end = l < 0 ? 0 : l == 5 ? 21 : 19;
            for (int site = start; site <= end; ++site)
                count += emit(&low, &high, l, t, site);
        }
    }
    REQUIRE(low.edits == (plan.op != NONE) && high.edits == low.edits);
    REQUIRE(!mpfr_underflow_p() && !mpfr_overflow_p() && !mpfr_nanflag_p() && !mpfr_divby0_p() &&
            !mpfr_erangeflag_p());
    REQUIRE(!fflush(stdout));
    mpfr_fprintf(stderr,
                 "{\"version\":\"%s\",\"entries\":%zu,\"p200\":[\"%.84Rg\",\"%.84Rg\"],\"p256\":[\"%."
                 "84Rg\",\"%.84Rg\"]}\n",
                 mpfr_get_version(), count, low.cut[21][plan.id_a], low.cut[21][plan.id_b],
                 high.cut[21][plan.id_a], high.cut[21][plan.id_b]);
    destroy(&low);
    destroy(&high);
    mpfr_free_cache();
}
