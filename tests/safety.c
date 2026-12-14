#include "core.h"
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE__
#include <xmmintrin.h>
#endif

int main(void) {
    FILE *f = fopen("data/stories260K.bin", "rb");
    assert(f && !fseek(f, 28, SEEK_SET));
    NtReal *w = malloc(NT_WORDS * sizeof(NtReal));
    assert(w && nt_scalar_bytes() == sizeof(NtReal));
    for (int i = 0; i < NT_WORDS; ++i) {
        float stored;
        assert(fread(&stored, sizeof(stored), 1, f) == 1);
        w[i] = stored;
    }
    assert(fgetc(f) == EOF);
    fclose(f);
    NtReal *saved = malloc(NT_WORDS * sizeof(NtReal));
    assert(saved);
    memcpy(saved, w, NT_WORDS * sizeof(NtReal));
    FPState env[2];
    int32_t ids[NT_MAX];
    for (int t = 0; t < NT_MAX; t++)
        ids[t] = t % 2 ? 511 : 0;
    size_t count = NT_MAX * V;
    NtReal *result = malloc(count * sizeof(NtReal));
    assert(result);
    size_t capacity = 128u * 1024 * 1024;
    unsigned char *bytes = malloc(capacity);
    assert(bytes);
    int lengths[] = {1, 2, 8, 31, 127, 255, 511, 512};
    int runs = 0;
    for (int i = 0; i < 8; i++) {
        int len = lengths[i];
        Tape tap = {bytes, capacity, 0, (1u << SITE_COUNT) - 1, -1, -1, -1, -1, 0};
        assert(nt_run(w, NT_WORDS, ids, len, NULL, &tap, result, len * V, env, 0) == 0);
        assert(tap.used > 0 && tap.used <= capacity);
        runs++;
        for (int op = REPLACE; op <= SCALE; op++) {
            int sites[] = {PRE, VALUE, MIX};
            for (int j = 0; j < 3; j++) {
                Edit e = {.site = sites[j],
                          .pos = len - 1,
                          .layer = L - 1,
                          .unit = j == 0   ? -1
                                  : j == 1 ? G - 1
                                           : H - 1,
                          .width = j == 0 ? D : A,
                          .op = op};
                for (int k = 0; k < e.width; k++)
                    e.operand[k] = 0.25f;
                tap.used = 0;
                tap.pos = len - 1;
                tap.head = 7;
                tap.group = 3;
                tap.layer = 4;
                assert(nt_run(w, NT_WORDS, ids, len, &e, &tap, result, len * V, env, 0) == 0);
                assert(e.applied == 1);
                runs++;
            }
        }
    }
    Tape tiny = {bytes, 1, 0, 1, -1, -1, -1, -1, 0};
    assert(nt_run(w, NT_WORDS, ids, 1, NULL, &tiny, result, V, env, 0) == 4);
    tiny.group = 4;
    assert(nt_run(w, NT_WORDS, ids, 1, NULL, &tiny, result, V, env, 0) == 1);
    assert(nt_run(w, NT_WORDS, ids, 513, NULL, NULL, result, count, env, 0) == 1);
    assert(nt_run(w, NT_WORDS - 1, ids, 1, NULL, NULL, result, V, env, 0) == 1);
    assert(nt_run(w, NT_WORDS, ids, 1, NULL, NULL, result, V - 1, env, 0) == 1);
    Edit bad = {.site = VALUE, .unit = 4, .op = ZERO, .width = A};
    assert(nt_run(w, NT_WORDS, ids, 1, &bad, NULL, result, V, env, 0) == 1);
    bad.unit = 0;
    bad.operand[0] = NAN;
    assert(nt_run(w, NT_WORDS, ids, 1, &bad, NULL, result, V, env, 0) == 1);
    ids[0] = -1;
    assert(nt_run(w, NT_WORDS, ids, 1, NULL, NULL, result, V, env, 0) == 1);
    ids[0] = 512;
    assert(nt_run(w, NT_WORDS, ids, 1, NULL, NULL, result, V, env, 0) == 1);
    ids[0] = 1;
    assert(!fesetround(FE_DOWNWARD));
    assert(nt_run(w, NT_WORDS, ids, 1, NULL, NULL, result, V, env, 0) == 2);
    assert(!fesetround(FE_TONEAREST));
#ifdef __SSE__
    unsigned mxcsr = _mm_getcsr();
    _mm_setcsr(mxcsr | 0x8040u);
    assert(nt_run(w, NT_WORDS, ids, 1, NULL, NULL, result, V, env, 0) == 2);
    _mm_setcsr(mxcsr);
#endif
    assert(memcmp(saved, w, NT_WORDS * sizeof(NtReal)) == 0);
    free(bytes);
    free(saved);
    free(w);
    free(result);
    printf("PASS %d ordinary and edited trajectories, capacity/domain/FP controls, immutable weights\n",
           runs);
}
