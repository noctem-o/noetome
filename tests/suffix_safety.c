#include "core.h"
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

int nt_suffix(const float *, size_t, const float *, size_t, int, Edit *, float *, size_t, FPState *);

int main(void) {
    FILE *f = fopen("data/stories260K.bin", "rb");
    assert(f && !fseek(f, 28, SEEK_SET));
    float *w = malloc(NT_WORDS * sizeof(float));
    assert(w && fread(w, sizeof(float), NT_WORDS, f) == NT_WORDS);
    fclose(f);
    int count = 0;
    for (int n = 1; n <= 512; n *= 512) {
        size_t words = n * (L * (D + 2 * K) + V);
        /* Synthetic finite parents to exercise extremes under ASan and UBSan.
           Numerical provenance is checked separately against real snapshots. */
        float *base = calloc(words, sizeof(float)), *y = malloc(n * V * sizeof(float));
        assert(base && y);
        FPState env[2];
        for (int l = 0; l < L; l += L - 1) {
            for (int p = 0; p < n; p += n > 1 ? n - 1 : 1) {
                Edit e = {.site = VALUE, .pos = p, .layer = l, .unit = G - 1, .op = ADD, .width = A};
                e.operand[0] = 0.25f;
                assert(nt_suffix(w, NT_WORDS, base, words - 1, n, &e, y, n * V, env) == 1);
                assert(nt_suffix(w, NT_WORDS, base, words, n, &e, y, n * V, env) == 0);
                assert(e.applied == 1);
                assert(!memcmp(base + words - n * V, y, p * V * sizeof(float)));
                count++;
            }
        }
        free(y);
        free(base);
    }
    printf("PASS %d suffix memory controls\n", count);
    free(w);
}
