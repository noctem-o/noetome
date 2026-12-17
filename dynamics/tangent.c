/*
 * Path A. A single packet is an immutable trace with one locked profile.
 * Local primal checks consume the supplied sites, never propagate a second
 * primal or read the independent AD or MPFR responses.
 */
#define _GNU_SOURCE
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <openssl/sha.h>
#include "guard.h"

enum { T = 4, L = 5, D = 64, K = 32, M = 172, H = 8, V = 512, W = 264128, ND = 3 };
typedef struct {
    double embedding[T][D];
    double pre[T][L][D], rms1[T][L][D], q[T][L][D], k[T][L][K], v[T][L][K];
    double qr[T][L][D], kr[T][L][K];
    double score[T][L][H][T], prob[T][L][H][T];
    double mix[T][L][D], out[T][L][D], skip[T][L][D], ff[T][L][D], rms2[T][L][D];
    double w1[T][L][M], w3[T][L][M], product[T][L][M];
    double w2[T][L][D], post[T][L][D], final[T][D], logits[T][V];
} Tape;
typedef struct {
    unsigned char profile[8], order[32], native[32];
    struct {
        int32_t ids[T];
        double seed[ND][D], probe[D];
    } body;
    struct {
        Tape x;
        double plain[T][V];
    } observation;
} Packet;
typedef struct {
    Tape tangent[ND];
    double phase[T][8], factors[T][L][2], final[T], sigmoid[T][L][M];
    double shift[T][L][H][T], before[ND][D], after[ND][D], slope[ND];
} Output;
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(double) == 8 && DBL_MANT_DIG == 53 &&
                   sizeof(float) == 4 && FLT_MANT_DIG == 24,
               "IEEE layout");
_Static_assert(sizeof(Tape) == 30160 * 8 && sizeof(Packet) == 72 + 2064 + (30160 + 2048) * 8 &&
                   sizeof(Output) == (3 * 30160 + 32 + 40 + 4 + 3440 + 640 + 384 + 3) * 8,
               "unexpected padding");

static void validate(int condition, int line) {
    if (!condition) {
        fprintf(stderr, "A input or coefficient check failed at %d\n", line);
        exit(4);
    }
}
#define VALID(x) validate(!!(x), __LINE__)

static void match(const void *a, const void *b, size_t bytes) { VALID(!memcmp(a, b, bytes)); }
static void bits(double a, double b) { match(&a, &b, sizeof(a)); }

static void hash_is(const void *data, size_t length, const char *claimed) {
    unsigned char hash[32];
    char hex[65];
    CHECK(SHA256(data, length, hash));
    for (int j = 0; j < 32; j++)
        snprintf(hex + 2 * j, 3, "%02x", hash[j]);
    VALID(!strcmp(hex, claimed));
}
static void check_fields(const Packet *packet, const char *trusted) {
    hash_is(packet, sizeof(*packet), trusted);
    match(packet->profile, "DYA1f64", 8);
    const unsigned char order[32] = {0xfa, 0xb7, 0x73, 0xd3, 0xee, 0x1d, 0x8d, 0xa1, 0x2c, 0x21, 0x3b,
                                     0x4f, 0x56, 0xe7, 0x82, 0x32, 0x81, 0xe7, 0x94, 0x16, 0x79, 0x87,
                                     0x73, 0x5c, 0x46, 0x68, 0x9e, 0x88, 0x2e, 0x5b, 0x83, 0x09};
    match(packet->order, order, 32);
    hash_is(&packet->body, sizeof(packet->body),
            "26fb213c5db9340f59d9febf2f3170dea70dff9878bf66234aea1fb28d62bbad");
    unsigned char observed[32];
    CHECK(SHA256((const unsigned char *)&packet->observation, sizeof(packet->observation), observed));
    match(observed, packet->native, 32);
    const Tape *p = &packet->observation.x;
    match(packet->observation.plain, p->logits, sizeof(p->logits));
    match(p->skip, p->ff, sizeof(p->ff));
    for (size_t i = 0; i < sizeof(*p); i += 8) {
        double x;
        memcpy(&x, (const unsigned char *)p + i, 8);
        VALID(isfinite(x));
    }
    for (int t = 0; t < T; t++)
        for (int l = 0; l < L; l++)
            for (int h = 0; h < H; h++)
                for (int s = t + 1; s < T; s++) {
                    bits(p->score[t][l][h][s], 0.);
                    bits(p->prob[t][l][h][s], 0.);
                }
}

/* Matrices are contiguous output rows of the exact binary32 lift. */
typedef struct {
    const double *embed, *att, *q, *k, *v, *o, *ff, *up, *down, *other, *final;
} Weights;
static Weights weights(void) {
    static double data[W];
    static unsigned char bytes[1056540];
    FILE *f = fopen("data/stories260K.bin", "rb");
    CHECK(f);
    VALID(fread(bytes, 1, sizeof(bytes), f) == sizeof(bytes) && fgetc(f) == EOF && !ferror(f));
    CHECK(!fclose(f));
    hash_is(bytes, sizeof(bytes), "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696");
    for (int j = 0; j < W; j++) {
        float x;
        memcpy(&x, bytes + 28 + 4 * j, 4);
        data[j] = x;
    }
    hash_is(data, sizeof(data), "8a3f80010cfa3b72ecbc9a1d6cc1ec2d6ab8a156f8516169b09eb11102120fcf");
    Weights w;
    w.embed = data;
    w.att = w.embed + V * D;
    w.q = w.att + L * D;
    w.k = w.q + L * D * D;
    w.v = w.k + L * K * D;
    w.o = w.v + L * K * D;
    w.ff = w.o + L * D * D;
    w.up = w.ff + L * D;
    w.down = w.up + L * M * D;
    w.other = w.down + L * D * M;
    w.final = w.other + L * M * D;
    VALID(w.final + D == data + 260032);
    return w;
}

static double dot(const double *a, const double *b, int n) {
    double z = 0;
    for (int i = 0; i < n; i++)
        z += a[i] * b[i];
    return z;
}

/* Check the recorded output against its own inputs. Propagate only dx. */
static void linear(int rows, int width, const double *matrix, const double *x, const double *y,
                   const double *dx, double *dy) {
    for (int i = 0; i < rows; i++) {
        const double *w = matrix + i * width;
        bits(dot(w, x, width), y[i]);
        dy[i] = dot(w, dx, width);
    }
}

static void skip(const double *base, const double *branch, const double *sum, const double *dx,
                 const double *dz, double *dy) {
    for (int i = 0; i < D; i++) {
        bits(base[i] + branch[i], sum[i]);
        dy[i] = dx[i] + dz[i];
    }
}

static double norm(const double *gain, const double *x, const double *y, const double *dx, double *dy) {
    double f = 1.0 / sqrt(dot(x, x, D) / 64.0 + 1.e-5);
    double q = (dot(x, dx, D) / 64.0) * (f * f);
    for (int i = 0; i < D; i++) {
        bits(gain[i] * (f * x[i]), y[i]);
        dy[i] = gain[i] * (f * (dx[i] - x[i] * q));
    }
    return f;
}

static void phases(int t, double *phase) {
    for (int j = 0; j < 8; j += 2) {
        double theta = (double)t * (1.0 / pow(10000.0, (double)j / 8.0));
        phase[j] = cos(theta);
        phase[j + 1] = sin(theta);
    }
}

static void rotate(int width, const double *phase, const double *x, const double *y, const double *dx,
                   double *dy) {
    for (int j = 0; j < width; j += 2) {
        double c = phase[j % 8], s = phase[j % 8 + 1];
        bits(x[j] * c - x[j + 1] * s, y[j]);
        bits(x[j] * s + x[j + 1] * c, y[j + 1]);
        double a = dx[j], b = dx[j + 1];
        dy[j] = a * c - b * s;
        dy[j + 1] = a * s + b * c;
    }
}

static void softmax(int n, const double *p, const double *ds, double *dp) {
    double centre = dot(p, ds, n);
    for (int i = 0; i < n; i++)
        dp[i] = p[i] * (ds[i] - centre);
}

static void head(int t, int l, int h, const Tape *p, Tape *d, double *shift) {
    const int g = h / 2, key = 8 * g, query = 8 * h;
    const double *q = p->qr[t][l] + query, *dq = d->qr[t][l] + query;
    const double *s = p->score[t][l][h], *prob = p->prob[t][l][h];
    double *ds = d->score[t][l][h], *dp = d->prob[t][l][h];
    double peak = s[0], mass = 0, raw[T], one[T];
    for (int i = 0; i <= t; i++) {
        const double *k = p->kr[i][l] + key, *dk = d->kr[i][l] + key;
        bits(dot(q, k, 8) / sqrt(8.0), s[i]);
        ds[i] = (dot(dq, k, 8) + dot(q, dk, 8)) / sqrt(8.0);
        if (s[i] > peak) peak = s[i];
    }
    for (int i = 0; i <= t; i++) {
        raw[i] = exp(s[i] - peak);
        mass += raw[i];
        one[i] = 1.0;
    }
    for (int i = 0; i <= t; i++)
        bits(raw[i] / mass, prob[i]);
    softmax(t + 1, prob, ds, dp);
    softmax(t + 1, prob, one, shift);
    for (int j = 0; j < 8; j++) {
        double x = 0, dx = 0;
        for (int i = 0; i <= t; i++) {
            double v = p->v[i][l][key + j], dv = d->v[i][l][key + j];
            x += prob[i] * v;
            dx += (dp[i] * v + prob[i] * dv);
        }
        bits(x, p->mix[t][l][query + j]);
        d->mix[t][l][query + j] = dx;
    }
}

static double gate(double a, double c, double y, double da, double dc, double *out) {
    double s = 1.0 / (1.0 + exp(-a));
    double g = a * s;
    bits(g * c, y);
    double dg = (s + g * (1.0 - s)) * da;
    *out = dg * c + g * dc;
    return s;
}

/* The complete past and current K,V tangents are the cache. The tape
 * is position-major within each site, so attention reads only i <= t. */
static void propagate(const Packet *in, const Weights *w, Output *result, int seed) {
    const Tape *p = &in->observation.x;
    Tape *d = result->tangent + seed;
    for (int t = 0; t < T; t++) {
        const double *x = p->embedding[t], *dx = d->embedding[t];
        match(x, w->embed + D * in->body.ids[t], D * sizeof(double));
        phases(t, result->phase[t]);
        for (int l = 0; l < L; l++) {
            match(x, p->pre[t][l], D * sizeof(double));
            double *pre = d->pre[t][l];
            memcpy(pre, dx, D * sizeof(double));
            if (l == 0 && t == T - 1) {
                memcpy(result->before[seed], pre, D * sizeof(double));
                for (int j = 0; j < D; j++)
                    pre[j] += in->body.seed[seed][j];
                memcpy(result->after[seed], pre, D * sizeof(double));
            }
            const double *u = p->rms1[t][l];
            double *du = d->rms1[t][l];
            result->factors[t][l][0] = norm(w->att + l * D, p->pre[t][l], u, pre, du);
            linear(D, D, w->q + l * D * D, u, p->q[t][l], du, d->q[t][l]);
            linear(K, D, w->k + l * K * D, u, p->k[t][l], du, d->k[t][l]);
            linear(K, D, w->v + l * K * D, u, p->v[t][l], du, d->v[t][l]);
            rotate(D, result->phase[t], p->q[t][l], p->qr[t][l], d->q[t][l], d->qr[t][l]);
            rotate(K, result->phase[t], p->k[t][l], p->kr[t][l], d->k[t][l], d->kr[t][l]);
            for (int h = 0; h < H; h++)
                head(t, l, h, p, d, result->shift[t][l][h]);
            linear(D, D, w->o + l * D * D, p->mix[t][l], p->out[t][l], d->mix[t][l], d->out[t][l]);
            skip(p->pre[t][l], p->out[t][l], p->skip[t][l], pre, d->out[t][l], d->skip[t][l]);
            memcpy(d->ff[t][l], d->skip[t][l], D * sizeof(double));
            const double *r = p->rms2[t][l];
            double *dr = d->rms2[t][l];
            result->factors[t][l][1] = norm(w->ff + l * D, p->ff[t][l], r, d->ff[t][l], dr);
            linear(M, D, w->up + l * M * D, r, p->w1[t][l], dr, d->w1[t][l]);
            linear(M, D, w->other + l * M * D, r, p->w3[t][l], dr, d->w3[t][l]);
            for (int j = 0; j < M; j++)
                result->sigmoid[t][l][j] = gate(p->w1[t][l][j], p->w3[t][l][j], p->product[t][l][j],
                                                d->w1[t][l][j], d->w3[t][l][j], &d->product[t][l][j]);
            linear(D, M, w->down + l * D * M, p->product[t][l], p->w2[t][l], d->product[t][l],
                   d->w2[t][l]);
            skip(p->skip[t][l], p->w2[t][l], p->post[t][l], d->skip[t][l], d->w2[t][l], d->post[t][l]);
            x = p->post[t][l];
            dx = d->post[t][l];
        }
        result->final[t] = norm(w->final, x, p->final[t], dx, d->final[t]);
        linear(V, D, w->embed, p->final[t], p->logits[t], d->final[t], d->logits[t]);
    }
    result->slope[seed] = d->logits[T - 1][7] - d->logits[T - 1][19];
}

int main(int argc, char **argv) {
    static Packet packet;
    static Output result; /* distinct objects, embedding tangents and dense tails start at +0 */
    if (argc != 2) return 2;
    Environment env = enter();
    VALID(fread(&packet, 1, sizeof(packet), stdin) == sizeof(packet) && fgetc(stdin) == EOF &&
          !ferror(stdin));
    check_fields(&packet, argv[1]);
    Weights w = weights();
    for (int seed = 0; seed < ND; seed++)
        propagate(&packet, &w, &result, seed);
    finish(&env, "44,16,3440");
    CHECK(fwrite(&result, 1, sizeof(result), stdout) == sizeof(result) && !fflush(stdout));
    return 0;
}
