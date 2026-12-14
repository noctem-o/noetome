/* Exact known-answer attention rows. Use the private kernel without exporting it. */
#include <assert.h>
#include <stdio.h>
#include "../src/core.c"

int main(void) {
    NtReal q[D], k[NT_MAX * K], v[NT_MAX * K], mix[D];
    for (int j = 0; j < D; ++j)
        q[j] = (NtReal)(j + 1);
    for (int t = 0; t < NT_MAX; ++t) {
        for (int j = 0; j < K; ++j) {
            k[t * K + j] = (NtReal)(j - 12);
            v[t * K + j] = (NtReal)(j * 512 + t);
        }
    }
    for (int n = 1; n <= NT_MAX; n *= 2) {
        /* Keys are identical within each group. All scores for a head are equal.
           n is a power of two, so the exact mass is 1/n. The unobserved values
           are deliberately different, including the first excluded row. */
        attention(q, k, v, n - 1, 0, mix, NULL, NULL, 0);
        const int group[] = {0, 0, 1, 1, 2, 2, 3, 3};
        for (int h = 0; h < H; ++h)
            for (int j = 0; j < A; ++j) {
                int channel = group[h] * A + j;
                NtReal expected = (NtReal)(channel * 512) + 0.5f * (n - 1);
                assert(mix[h * A + j] == expected);
            }
    }
    puts("PASS 10 exact identical-key causal means, all 8 heads, through 512 positions");
}
