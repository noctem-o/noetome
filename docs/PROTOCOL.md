# Preregistered comparison protocol v1

Frozen before inference. The standalone specification and research §§20–23 govern.
A follow-up may explain a failure but may never relax this run's bounds. Keep raw
failures. Separate the portable reference, reuse and native dispositions.

* CPU, one thread (pin logical CPU 2 here). FP32, no contraction, no reassociation,
  ascending scalar sums, intermediate rounding to nearest even, gradual underflow.
  Runtime powf/cosf/sinf. Record flags, MXCSR and libm identity. R1 is the unmodified
  pinned C implementation with separate token driver, also built with a trace-only
  patch. R3 is independently written scalar C. Require bit equality for every R1/R3
  observable and control logits. Match event order, causal ranges and head ownership.
* R2 uses the independently hashed .pt, CPU weights-only load, named tensors,
  vectorized FP64 and complex rotation. Compare every entry. Require absolute error
  ≤ 2e-5 + 2e-5 |R2| for all RMS outputs and residual streams, ≤ 5e-5 + 2e-5 |R2|
  for logits. Other sites outside the residual rule trigger triage with same-input
  R1 replay. Record the first divergent observable and worst indices, sign, ULP
  (R2 rounded once to FP32), RMS, median and p99. A matching R1 same-input replay
  establishes attribution to the arithmetic profile only after checking parent equality.
  Do not apply a local dot bound to the entire network.
* Probability rows finite, nonnegative, excluded tail exactly zero by causal domain,
  sum within 1e-5 in FP64 on every sequence. Maximum absolute R2 difference ≤ 1e-5
  for pilots. Use this also as a diagnostic on longer inputs. Inspect tiny positives
  (<1e-7) by log difference and count underflows separately. For each row compare
  the R2 winner with every competitor using the sum of their two logit allowances.
  If any interval overlaps, report unresolved. Otherwise a different winner fails.
  Report even within-band winner changes and lower-rank order changes.
* Development is the eight published arrays. Boundary suite uses lengths
  1,2,8,31,127,255,511,512, explicit [1], alternating 0/511, repeated 511,
  and seeded uniform IDs. Unseen confirmation uses a disjoint NumPy PCG64 seed
  260032001, four independent draws at each of the eight lengths, without BOS
  insertion. Development random seed 260032000. No tuning on confirmation.
  Repeat full tensors in ten new processes with identical profiles. Perturb future
  tokens and check every earlier observable. Require identity for zero-effect cases.
* Test zero, add, scale and immutable replacement at the pre-block residual,
  pre-O single head and grouped V. One edit per trajectory. Demand exact intended
  edit bytes, prefix invariance, shape/ownership/causal checks and independent
  downstream comparisons. Negative controls must expose wrong GQA at scores,
  shifted RoPE at rotated Q, lost attention skip at attention residual, swapped W1/W3
  at W1, stale higher KV at its first affected cache write, donor alias at snapshot
  or first mutation. Use nondegenerate fixtures. Also test expected no-effect cases.
  For ordinary exact same-input dot products use gamma_n sum |ab|, u = 2^-24.
  Test underflow and extremes separately. Sanitizers are mandatory for the C core.
* A/C use pilot-3 t=20 layer 0 head 3, m=logit[346]−logit[385], pre-O scale 1−α,
  Δ=m(α)−m(0), centred slope at ±1e-4. Report 0..1 in hundredths, FP64, strict
  FP32 and a separate changed order. Inspect finite-difference step sensitivity.
  Claim replication of signs only if the local slope is negative, effects at
  .52/.53 are negative/positive respectively and full removal is positive.
  Do not use pilot magnitudes as acceptance tolerances.
* B uses all pilots × 5 layers × 4 groups × positions 1, floor(T/2), T−1. Add
  BOS minus target V in the working precision. Every replay checked against full
  logits, prefix exactly unchanged. FP32 strict suffix must equal full bits.
  FP64 suffix and isolated final layer last-row value identity require ≤1e-9
  absolute error. Stale higher-layer K/V is a deliberate invalid control with
  diagnostic threshold 1e-9. Last-layer cases have no higher cache to invalidate.
  Counts are outcomes. Readout only, no continuation or reusable mutable sessions.
  Reject unexplained differences and disable the affected optimisation.
* Native is separate and optional after portable testing. Before any experimental
  encoded execution require an actual disposable offline VM, independent reboot,
  reviewed disassembly, bounded resources and unprivileged guest. Only a length-64
  FP32 dot with prefix observation is in scope. No host execution of encoded code.
* Time ordinary controls only after correctness checks. Report distributions and
  scope, include allocation policy and trace bytes. No assumption about cache residency.
  These experiments measure engineered influence on fixed IDs. No claim of natural
  mechanism, generalisation, training quality or independent audit follows.
