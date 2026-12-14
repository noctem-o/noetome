/* Optional experiment only. Use the exact same private block implementation in
   this translation unit. The normal inference library never links this entry. */
#include "core.c"

int nt_suffix(const float *weights, size_t words, const float *base, size_t base_words, int n,
              Edit *edit, float *logits, size_t out_words, FPState env[2]) {
    if (!weights || words != NT_WORDS || !base || n < 1 || n > NT_MAX ||
        base_words != (size_t)n * (L * (D + 2 * K) + V) || !edit || !valid_edit(edit, n) ||
        edit->site != VALUE || !logits || out_words != (size_t)n * V || !env)
        return 1;
    const float *pre = base, *bk = pre + n * L * D, *bv = bk + n * L * K, *old = bv + n * L * K;
    Weights w = view(weights);
    float *cache = calloc(2 * L * n * K, sizeof(float));
    if (!cache) return 3;
    fenv_t caller;
    if (!start_fp(&env[0], &caller)) {
        free(cache);
        return 2;
    }
    int p = edit->pos, first = edit->layer;
    memcpy(logits, old, (size_t)p * V * sizeof(float));
    /* The snapshot is [T,L,...]. Only strictly earlier cache rows are valid. */
    for (int l = first; l < L; l++) {
        for (int t = 0; t < p; t++) {
            float *dst = cache + (l * n + t) * K;
            memcpy(dst, bk + (t * L + l) * K, K * sizeof(float));
            memcpy(dst + L * n * K, bv + (t * L + l) * K, K * sizeof(float));
        }
    }
    for (int t = p; t < n; t++) {
        float x[D], phase[A], final[D];
        memcpy(x, pre + (t * L + first) * D, D * sizeof(float));
        nt_phase(t, phase);
        for (int l = first; l < L; l++) {
            float *keys = cache + l * n * K;
            block(&w, x, keys, keys + L * n * K, phase, t, l, edit, NULL, 0);
        }
        nt_norm(final, x, w.final);
        project(logits + t * V, w.embedding, final, V, D);
    }
    free(cache);
    int fp_result = stop_fp(&env[1], &caller);
    if (fp_result) return fp_result;
    if (edit->applied != 1) return 5;
    for (size_t j = 0; j < out_words; j++)
        if (!isfinite(logits[j])) return 6;
    return 0;
}
