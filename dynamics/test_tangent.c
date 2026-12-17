/* White-box unit tests of the companion only. Never linked to inference. */
#define main candidate_main
#include "tangent.c"
#undef main

static void normalization(void) {
    double x[D], y[D], gain[D], dx[D], dy[D];
    const double a[] = {0., sqrt(1e-5), 2.};
    for (int k = 0; k < 3; k++) {
        double r = sqrt(a[k] * a[k] + 1e-5);
        for (int j = 0; j < D; j++) {
            gain[j] = j % 2 ? -2. : 1.;
            x[j] = a[k];
            y[j] = gain[j] * ((1. / r) * x[j]);
        }
        /* Radius above is analytic. Use the ordered primal for the exact
         * coefficient check, compare the push to the analytic action. */
        double f = 1. / sqrt(dot(x, x, D) / D + 1e-5);
        for (int j = 0; j < D; j++)
            y[j] = gain[j] * (f * x[j]);
        for (int radial = 0; radial < 2; radial++) {
            for (int j = 0; j < D; j++)
                dx[j] = (radial || j % 2) ? 1. : -1.;
            norm(gain, x, y, dx, dy);
            for (int j = 0; j < D; j++) {
                double truth = gain[j] * dx[j] * (radial ? 1.e-5 / (r * r * r) : 1. / r);
                CHECK(fabs(dy[j] - truth) < 2.e-12);
                if (k == 1 && radial) CHECK(fabs(gain[j] * dx[j] / r - truth) > 10.);
            }
        }
    }
}

static void queries(void) {
    static Tape p, d;
    double shifts[T];
    const double a = 1. / sqrt(8.);
    p.qr[1][0][0] = p.qr[1][0][1] = 1;
    p.kr[0][0][0] = p.kr[1][0][1] = 1;
    p.v[1][0][0] = 4;
    p.v[1][0][1] = 2;
    p.score[1][0][0][0] = p.score[1][0][0][1] = a;
    p.prob[1][0][0][0] = p.prob[1][0][0][1] = .5;
    p.mix[1][0][0] = 2;
    p.mix[1][0][1] = 1;
    for (int fault = 0; fault <= 3; fault++) {
        d.qr[1][0][0] = fault == 1 ? 0 : 2;
        d.kr[1][0][1] = fault == 2 ? 0 : 3;
        d.v[1][0][0] = fault == 3 ? 0 : 1;
        d.v[1][0][1] = fault == 3 ? 0 : -1;
        head(1, 0, 0, &p, &d, shifts);
        CHECK(shifts[0] == 0 && shifts[1] == 0);
        int exact =
            fabs(d.mix[1][0][0] - (.5 + a)) < 1e-15 && fabs(d.mix[1][0][1] - (-.5 + a / 2)) < 1e-15;
        CHECK(exact == (fault == 0));
    }
}

static void grouping(void) {
    static Tape p, d;
    double shift[T] = {0};
    d.v[1][0][8] = 1;
    for (int t = 0; t < 3; t++)
        for (int h = 0; h < 8; h++) {
            for (int i = 0; i <= t; i++)
                p.prob[t][0][h][i] = 1. / (t + 1);
            head(t, 0, h, &p, &d, shift);
            CHECK(d.mix[t][0][8 * h] == ((h == 2 || h == 3) && t > 0 ? 1. / (t + 1) : 0.));
            CHECK(d.score[t][0][h][t] == 0);
        }
}

static void other(void) {
    double x[D] = {0}, z[D] = {0}, dx[D] = {3, 1}, dz[D] = {-3, -1}, dy[D];
    skip(x, z, z, dx, z, dy);
    CHECK(dy[0] == 3 && dy[1] == 1);
    skip(x, z, z, dx, dz, dy);
    CHECK(dy[0] == 0 && dy[1] == 0);
    double w[6] = {1, -2, .5, 0, 2, 3};
    linear(2, 3, w, x, z, dx, dy);
    CHECK(dy[0] == 1 && dy[1] == 2);
    double phase[8];
    phases(0, phase);
    rotate(8, phase, x, z, dx, dy);
    CHECK(dy[0] == 3 && dy[1] == 1);
    phases(1, phase);
    rotate(8, phase, x, z, dx, dy);
    CHECK(dy[0] == 3 * cos(1.) - sin(1.) && dy[1] == 3 * sin(1.) + cos(1.));
    for (int j = 0; j < 3; j++) {
        double a = j ? 2 : 0, c = j == 1 ? 0 : 3, s = 1. / (1. + exp(-a)), y = (a * s) * c, d;
        gate(a, c, y, 2, 5, &d);
        CHECK(fabs(d - (2 * s * (1 + a * (1 - s)) * c + 5 * a * s)) < 1.e-14);
    }
    double p[2] = {.5, .5}, ds[2] = {-1, 1};
    softmax(2, p, ds, dy);
    CHECK(dy[0] == -.5 && dy[1] == .5);
    p[1] = nextafter(.5, 0);
    p[0] = p[1];
    ds[0] = ds[1] = 1;
    softmax(2, p, ds, dy);
    CHECK(dy[0] > 0 && dy[1] > 0); /* retain measured mass */
    CHECK(gate(0, 0, 0, DBL_MIN, 1, dy) == .5 && dy[0] == 0);
    double tiny;
    gate(0, 1, 0, DBL_MIN, 0, &tiny);
    CHECK(tiny > 0 && tiny < DBL_MIN);
}

int main(int argc, char **argv) {
    if (argc == 2) {
        if (!strcmp(argv[1], "ftz"))
            _mm_setcsr(_mm_getcsr() | 0x8000);
        else if (!strcmp(argv[1], "daz"))
            _mm_setcsr(_mm_getcsr() | 0x40);
        else if (!strcmp(argv[1], "traps"))
            feenableexcept(FE_OVERFLOW);
        else if (!strcmp(argv[1], "round"))
            fesetround(FE_DOWNWARD);
        else
            return 4;
        policy();
        return 1;
    }
    normalization();
    queries();
    grouping();
    other();
    return 0;
}
