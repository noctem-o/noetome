# NOETOME-001C · prospective protocol C1

## Authority and endpoints

This contract applies to a single prospective confirmation on the pinned Ryzen
profile. The original [Protocol v1](PROTOCOL.md) portable gate **failed**. Keep
the [six historical witnesses](../results/witnesses.json), 001A cases, 001B
challenges, sensitivities and pilot 3 outside qualification. Reproduction of a
failure is a separate check. This is an author experiment.

1. Can strict FP32 reproduce the named upstream computation on fixed IDs?
2. Do native FP64 and the named-weight R2 agree with one another and, on the
   scheduled trajectories, a separate mathematical evaluator at 200 bits?
3. Which fixed-margin effects survive a change of arithmetic? Does the phase
   intervention help? Do order and vocabulary predict different discrepancies?

Answers are separate. A missing measurement blocks its gate. An observed
contradiction fails its gate even if other data are missing. No exclusions,
replacement draws, threshold revisions or qualification reruns after seeing a
confirmation outcome. An unchanged diagnostic rerun must identify the first
run, which remains binding. Any revised test needs a newly sealed split.

The experimental base is `c627cfb4ab4a458e67d3d1e4f56df48edbc59a9c`.
The commit introducing this document freezes code, protocol, input construction
and analysis. A subsequent [seal](../results/001c/seal.json) records the actual
commit, tree, commit time, document digest, source, executable, library, table,
model, configuration and numerical identities before generating confirmation.
The run checks the seal and emits its own manifest before inference. Times are
workstation and Git records, without independent time attestation.

## Inputs, blinding and de-duplication

The exact generators are [workload.py](../metrology/workload.py) and
[plan.py](../metrology/plan.py). Use the four [pinned files](../reference/weights.lock.json)
from karpathy/tinyllamas 0bd21da7698eaf29a0d7de3992de8a46ef624add.
No additional tokenization in inference. The selected validation text is
[TinyStories-valid.txt](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt),
19,447,282 bytes, SHA-256 `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`.
These are synthetic stories. Nothing here establishes that the model never
saw them in training.

* Split at literal ASCII `<|endoftext|>`. UTF-8 decode each record, strip
  surrounding whitespace, keep case, tokenize with SentencePiece 0.2.3
  tok512.model deterministic integer encode. Prepend 1, omit EOS. Exclude
  unknown ID 0 in intact records only. Preserve zero-based record index,
  full stripped text digest, original token count, measured IDs and ordered
  little-endian int32 token digest. Raw text and arrays stay local.
* Calibration used only indices [0,5000), seed 260032100. Confirmation uses
  [5000,10000), seed 260032200. Later records remain unused. No outcome
  screening. Traverse one NumPy 2.5.5 PCG64 permutation of 5000 plus the
  respective offset. Take the first eligible records in each disjoint length
  stratum. Calibration quotas were 2, 2, 2, 6. Confirmation quotas are 4, 6,
  6, 32 for 96–255, 256–383, 384–511 and ≥512 tokens including BOS. The
  first three strata supply 16 complete stories. For the last stratum take the first 512
  tokens of one record each, with no stitching.
* For every story, permute all IDs except the leading BOS with PCG64 seeded
  by [split seed, record index, 1]. For the uniform control use [seed, index, 2]
  and independent integers in [0,512), same length and leading BOS. Internal
  BOS/EOS values in this noise control are ordinary inputs. One triplet is
  one paired unit. All bins include their lower endpoint.
* Compare to accepted calibration families and earlier accepted families
  within the split. Reject on ≥50% overlap of the smaller distinct shingle
  set, using either word 4-grams of the full text or token 10-grams of the
  measured window. Words are ASCII letter runs, title case mapped to a common
  marker, others lowercased. Also reject equal-length sequences at Hamming
  distance ≤10% or identical first 16 tokens when both contain at least 16.
  Apply the latter two screens to every arm against accepted arrays and all
  161 known historical inputs, and between arms. Reject the whole triplet
  on collision. Exclusions are input-only. This cannot exclude paraphrases.
* Add eight PCG64 boundary draws of lengths 1, 2, 8, 31, 127, 255, 511 and
  512 from [seed,10,length], no BOS. Use the first eligible draw within 100
  attempts per length, recording the rejection count. Add eight sensitive 512-token
  probes with BOS and 511 draws with replacement from sorted distinct pilot
  IDs using [seed,11,i], zero-based. Calibration used three. Add constant
  231 and alternating 25,445, length 512, instead of calibration's 117 and
  47,499. No retries for sensitive or pattern collisions. A collision, quota
  shortfall or unaccounted unit stops generation and blocks confirmation.

## Inventory and controls

162 unedited trajectories consist of 48 triplets, 8 boundaries, 8 sensitive
and 2 patterns. For each, measure all sites for comparison, run R1 plain and
instrumented, run strict, Phase64 and native FP64 plain and instrumented,
evaluate R2 and perturb the future starting at floor(T/2) by adding 227 modulo 512
on all three native profiles when T>1. Check that the embeddings changed.
Require exact earlier bytes at every site, plain/observed equality, event order
including causal lengths and exact R1/strict bytes including signs of zero.
Check immutable model hashes and the named weight digest after every branch.
Require finite elements, specified shapes and dtypes, nonnegative probabilities,
positive-zero causal tails, and the per-profile sum limits below. Keep all
T × 512 logits. No input-dependent selection of adversarial cases.

Use the first short story, first medium story, all three arms of the first
512-token prefix triplet, the 31-ID boundary and the first sensitive case.
Apply all 15 [edits](../metrology/edits.py) separately to each input in
fresh runs. There are 105 edits and 267 total trajectories. Use working precision
for writes and snapshots, including fresh same-profile replacement of block
2 group 3 V at floor(T/2) from the BOS-only donor, position zero.
Require each changed V vector to affect exactly its two consuming heads
in the layer's mixed values. Own-layer scores and probabilities must stay identical.
The other nontrivial treatments include a two-channel grouped V addition, a
block 1 head 7 addition, a block 3 pre-block residual zero and block 0 head 3 scales.
All head scales use the final row. Use α=1/2, 1 and ±h for h=2⁻¹⁰, 2⁻²⁰,
2⁻³⁰, applying 1−α. Require the intended bytes, exact prefix and matched
observed/unobserved logit bytes for every native edit. Compare every strict V
edit with opt-in checked suffix replay, including the fresh full control. The original CLI keeps strict as default.
Phase64 remains diagnostic only.

* Unit scale and zero addition must preserve the full trace. Clearing a
  final-block mix at the middle row must change that row and preserve all
  later rows. Small doses are **not** null controls.
* Repeat all strict cases and edits in ten distinct fresh processes. In the
  first process also reproduce R1 on unedited cases, all Phase64, native FP64
  and R2 digests, and independently recount every native FP64/R2 exceedance.
* Separately retain the historical suite, its 48 edits, five fault controls,
  deliberate stale-state experiment, 480 strict checked replays, 384 applicable
  divergences and 96 final-block controls. Reproduce the frozen failed decision,
  ten-process repeats, CLI, tamper, arithmetic, input, and sanitizer tests.
  The historical suite's benchmark is excluded from all conclusions.

## Arithmetic and accuracy

All three native profiles share ordered C loops and event boundaries. Strict
retains upstream binary32 including runtime powf, rounded position products,
cosf/sinf and expf. Phase64 changes only phase generation to double before
rounding each pair to binary32. Native FP64 uses losslessly widened model
weights, double intermediates, 1e−5 in binary64, double pow/cos/sin, sqrt and
exp. No reassociation or contraction. R2 uses the separate named archive,
vectorized NumPy FP64 and complex rotation. All profiles use the same
geometry, grouping, intended equations and site definitions.

Use [oracle.c](../metrology/oracle.c) at 200 and 256 bits on both ends of all
selected effect comparisons. Evaluate the first short and first medium story, first 512 triplet,
first sensitive case, constant pattern and boundary 1, 2, 31, 127, 511 and 512
(13 unedited). Include **all** 105 edits on the seven panels, giving 118
paired-precision trajectories. The initial calibration scheduled only 22
edits with the oracle. The available serial budget permits full edit coverage,
including all nulls and both signs of each tiny step. Every valid entry of
every one of the 22 sites is mandatory on each trajectory.

The separate layer-major evaluator authenticates the same binary checkpoint,
uses its own offset table, lifts binary32 exactly and uses MPFR nearest-even.
It sums from the last term to the first, rounds products and additions
separately, divides the position by 10^pair, and forms ε as 1/100000.
It computes both precisions anew and subtracts with outward rounding before
export, including upward rounding of the absolute gap to binary64. These are
precision checks on this implementation. A shared error can survive them.
MPFR200 exports nearest binary64 hi and a rounded residual lo. Compare as
(x−hi)−lo in binary64. A second comparator uses extended subtraction in
the same order on saved arrays. A rounded match alone does not establish exactness. Retain the selected pair at 84 significant
decimal digits per logit and use 96-digit Decimal arithmetic for its contrast.

### Domains and discrepancy

No relative tolerance. All zero, subnormal and small reference values use
the same absolute rule as the rest of their site. Equality at a limit passes.
One exceedance fails that comparison. For length T the domain has
7,220T + 40T(T+1) scalars per execution, counting corresponding repeated
boundaries separately. A row of scores or probabilities has exactly t+1
valid keys. Require the remaining bytes to be positive zero and omit them
from the denominators. No imputation. Reject nonfinite states or discrepancies,
negative probabilities, malformed observations and invalid, zero-divide
or overflow FP flags. Exceptions retain a blocked row and prevent acceptance.
A known invalid output constitutes a scientific failure even if its downstream
comparisons are blocked.

For every pair and site, compute candidate minus reference, absolute maximum,
its signed value and location, RMS, median, 99th percentile and exceedance
count. Use nearest ranks ceil(qN) for within-array absolute percentiles,
a binary64 NumPy reduction for RMS and scalar count weighting across different
lengths. The median of per-trajectory medians and the maximum of their p99s
are labelled as such. Aggregates include edits unless marked as unedited.
Choose a tied peak in C order. Order first hits by token, block, site and
component, interleaving scores, probabilities and mix **per head**. Separate
the first discrepancy from once-rounded R2, the first diagnostic threshold
crossing and the first mandatory crossing. Locate also the first tenth-limit
crossing in binary64 comparisons as a sensitivity diagnostic. Map to the
[22 names and axes](TRACE.md). A first observed difference need not be the
first internal rounding event.

Retain the original diagnostic limits on the *new* strict/Phase64 panels.
Use 2e−5 + 2e−5 |R2| for the seven RMS and residual sites, 5e−5 + 2e−5 |R2|
for logits, 1e−5 absolute for probabilities and the residual formula as a
diagnostic elsewhere. The seven RMS and residual sites plus logits
supply the v1 counts. Use stable descending rank (smallest ID first on ties).
Record all changed slots and winner changes at every position. For R2's
winner, flag a row as unresolved if any gap is at most the sum of those two
logit allowances. This diagnostic cannot establish safety for other rankings.

### Absolute rules chosen on calibration

The first [calibration receipt](../results/001c/calibration.json) used 49
unedited cases, all 105 edits and 34 paired-precision trajectories. Exploratory
limits were 1e−11 for computed states and 4e−11 for the fixed effect. The
provisional effect deadband for the double paths was also 4e−11. Calibration
determines the following C1 rules, fixed even if the larger oracle schedule
exposes a failure. The later rehearsal used the same calibration stimuli.
Its first batch was
interrupted after 20 complete trajectories. Calibration recovery verified
those records and measured the remainder from fresh inputs. This exception
does not authorize any recovery or redraw of the confirmation split.

| Site | Largest of native–P200, R2–P200 and native–R2 in initial calibration | C1 limit |
|---|---:|---:|
| Embedding | 0 | 0 |
| Attention scores | 2.382e−12 | 1e−11 |
| Logits | 4.933e−13 | 5e−12 |
| Q before and after rotation, final RMS | 3.392e−13 | 2e−12 |
| Attention probabilities | 5.877e−14 | 5e−13 |
| Each of the other 15 sites | ≤1.732e−13 | 1e−12 |

Numbers in the calibration column are rounded upward. Lookup must be exact.
Scores, an unbounded scaled inner product, had the largest absolute excursions
among the measured quantities. Scale the other requirements more tightly,
especially the probabilities in [0,1]. For computed sites use round limits
roughly four to eleven times the largest discrepancy in each group, capped
at the original 1e−11 target. They express the resolution requested of this
instrument. They carry no probability guarantee.

Apply each limit separately to all entries of native FP64 versus R2 (267
trajectories), native FP64 versus P200 (118) and R2 versus P200 (118).
For every valid P200/P256 pair require ≤1e−48 absolute. This retains over
eight orders of margin above the observed 7.91e−57 change at calibration
and tests stability far below the double comparisons. All probabilities
must satisfy the domain rules above. For each row sum in binary64, require
absolute deviation from one ≤1e−5 in strict and Phase64, ≤1e−13 in native
FP64 and R2 and ≤1e−14 for P200 exported high parts. Calibration maxima
were respectively 4.07e−6, 4.04e−6, 4.67e−15, 1.12e−15 and 4.45e−16.
The two single-precision profiles retain the historical mass criterion.

On **each** edit use 2e−11 for the fixed margin effect and 1e−11 for each
individual logit effect, for all three binary64/reference comparisons.
These are respectively four and two times the logit allowance to account
for the number of terms. Check the effects directly even if state checks
pass. For the selected margin require P200/P256 effect change ≤4e−48.
The MPFR margin comes from the decimal exports. For the vector comparison
compute each profile's Δ in binary64, subtract the difference of P200 high
parts and then the difference of their low parts in NumPy long double. Only
the fixed pair uses the full decimal contrast. The local platform uses
64 significand bits in long double.

### Independent recomputation

[recheck.py](../metrology/recheck.py) does not import the first comparator
or any inference path. It reads the saved logits for every case and the
full saved trajectories for every MPFR run. It uses a separate shape table
and causal extraction, recomputes hashes, scalar counts, maxima, nearest
ranks, RMS, limit counts and the condition of each measured gate. It also
checks fixed-pair selection, profile contrasts, mass on stored rows, donor
replay logits, edit prefixes and control enumeration. Require matching
threshold decisions and counts. Allow 1e−12 relative or 1e−300 absolute
only when reconciling descriptive reductions with different summation and
subtraction precisions. Full repeated evaluations independently recount
native FP64/R2 exceedances including cases with only logits retained.
Inconsistency between comparators blocks a positive disposition pending
diagnosis. A reproduced excess is still a failure.

## Effect questions

Freeze the two largest native FP64 **unedited** final logits as ordered IDs
(a,b) for each case. Use the same positions and IDs under all edits and
profiles, even if a winner changes. Record ranks as zero-based positions.
Convert each stored value exactly to binary64 first, subtract b from a,
then compute Δ = m(edit) − m(base) within each profile. Compute E = Δ(strict)
− Δ(native FP64) and analogous contrasts for Phase64 and R2. Keep the two
margin errors, Δ, E, absolute values, changes of winner and ranks. Also
compute the vector Δ over **all** T×512 logits and its profile differences.
Contrast signs with the similarly nested MPFR200 effect wherever scheduled.
Measured differences, including the P200/P256 change, describe these runs.
They are neither confidence limits nor bounds on unknown errors.

Classify |Δ| ≤ 2e−5 in strict or Phase64 and ≤ 2e−11 in FP64 or R2 as
**unresolved**. Use no relative effect ratio at or below the FP64 floor.
Keep raw zeros and opposed raw signs. The binary32 screen uses a round value above the 1.57e−5 and 1.48e−5 maximum calibration |E| on fixed
margins. This is a declared resolution policy. It could fail on new inputs.
The binary64 screen is the four-logit allowance.

Exclude the 21 known null controls from sensitivity denominators. On 84
treatments, separately test each of the following finite-panel statements
for strict and Phase64. Require a nonempty eligible set. A contrary observation
fails the respective statement. An empty set is UNTESTED.

* All FP64-resolved signs are also resolved and agree. Predict failure at
  small doses. Also test the narrower safety claim that **when both
  resolve**, no signs oppose. Report the abstention count either way.
* All cases with |Δ(FP64)| > 4e−5 have a resolved, matching sign. This is
  twice the binary32 floor. Predict success. Separately test the empirical
  calibration conjecture that no fixed-margin |E| exceeds 2e−5. Do not
  conflate sign agreement, ranking and magnitude stability.

For scales report the realized binary32 factor and repeat FP64 at the realized
factor if it differs. Decompose E into that FP64 dose change and the remaining
strict arithmetic change. This counterfactual depends on evaluation order.
Report (|m₀|+|m₁|)/|Δ| for nonzero Δ as a cancellation index. For h in the
specified order report [Δ(+h)−Δ(−h)]/(2h) and [Δ(+h)+Δ(−h)]/h² for each
profile. The latter is a second difference divided by h². Treat step variation,
profile spread, dose representability and MPFR contrasts as diagnostics of
uncertainty. Deterministic repeats provide no sampling error estimate.

### Historical pilot

Use pilot 3 and fixed 346−385 as in Protocol v1. [pilot.py](../metrology/pilot.py)
publishes the 101-point grid and auxiliary steps. Require positive initial
margin, negative analytic R2 slope, agreement of MPFR central slope at
h=2⁻³⁰ within 1e−10, negative affine counterfactual and the v1 effect signs
at .52, .53 and 1 across these evaluators. Also test the prior nonzero root
bracket [.52807680, .52807682] for native FP64, R2 and MPFR using the actual
binary64 factors, reporting any failure. A sign bracket refers to a continuous
ideal response under the arithmetic assumptions of [CURVATURE](CURVATURE.md).
No derivative or unique zero of a rounded program follows.

## Distributional claims and competing explanations

The primary statistic per unedited string is RMS of strict minus R2 logits
across all positions and IDs. For the Phase64 contrast substitute Phase64
for strict, keeping R2 fixed. Use RMS(arm A) minus RMS(arm B) on *matched*
triplets. Predict higher error on story than uniform, higher on shuffle
than uniform and a decrease with Phase64 on each arm. After observing the
calibration ordering, predict lower intact error than
shuffled error. Report both directions for every contrast. The intact versus shuffle
contrast conditions on the full token histogram,
including BOS. Uniform comparisons also change the histogram. No randomization
of narrative semantics is assumed.

Report medians across the 48 paired differences and repeat separately for
the 32 prefixes and 16 complete records. Draw 10,000 paired bootstrap
samples of story indices with replacement, fixed stratum counts, PCG64
260032301, sorted by stratum and case as in [report.py](../metrology/report.py).
Use a single stream in order all, prefix, complete, same indices for all
contrasts in each subset. Take linearly interpolated 2.5% and 97.5% quantiles
of the medians. A descriptive interval wholly above +1e−8 means higher,
below −1e−8 means lower, contained in [−1e−8,+1e−8] means compatible with a
practical null, otherwise inconclusive. The band is 1% of a 1e−6 logit
RMS change, below typical calibration RMS but above binary64 disagreement.
Report individual up, down and flat counts with the same band as well as
exact Phase64 win/tie/loss counts. A universal improvement claim fails on any
non-improvement. Summarize mean-square error, maxima and v1 counts separately.
Intervals describe sensitivity to this set of stories. They are exploratory,
unadjusted across contrasts and cannot support population or semantic claims.

For the length check, recompute the first prefix triplet cut to each boundary
length in R1 and the three native profiles and require identical leading logits
(24 prefixes × four paths). Summarize median cumulative RMS at each cut in all
32 prefix triplets. For every unedited trajectory, substitute measured
strict and Phase64 pairs into an otherwise identical R2 evaluation.
Compare the predicted logit shift with the observed one and retain the RMS
of the residual. This isolates a conditional effect. Subsequent rounding
can interact with the changed angles.

Pool strict versus R2 sums of squares by site, layer, position with edges 0, 1, 32, 128,
256, 384, 512 and |R2| with internal edges 1e−7, 1e−3, .1, 1, 10. Assign
an edge to the higher bin. Report lost positive probabilities and absolute log differences on pairs that are both positive with R2
below 1e−7. Also report RMS of rowwise maximum absolute probability discrepancies split by R2 peak ≥.9.
For final RMS decompose the discrepancy into incoming-state difference at
reference scale, scale change on the strict input and local arithmetic.
Check closure and compare channel gains with accumulated input and output
error norms. At each worst logit recompute the final dot on the strict
input using math.fsum on binary64 products. Split propagated and local
parts and measure sum of absolute products divided by absolute sum when
nonzero. These diagnostics are conditional and selected at maxima.

### Interpreting finite differences

Report the three step sizes separately. Use the fixed-pair Decimal P200 and
P256 effects in the same centered stencils, with 96-digit arithmetic before
conversion for reporting. Compare the binary64 and binary32 stencils with
the P200 stencil at the same requested step. Both binary32 factors round
to one at h=2⁻³⁰. A zero difference there only demonstrates a collapsed
dose. For non-dyadic pilot doses retain the realized factors, since unequal
step sizes can contaminate a nominally symmetric second difference.
The separate analytic pilot tangent is a check on the ideal local response.
A new automatic differentiation study is outside C1.

## Evidence, limits and stopping

* Use the sealed x86-64 build and libraries, Ryzen 7 5800X3D, Linux, affinity
  [4], one serial worker. Set OMP, MKL, OpenBLAS, BLIS and NumExpr thread
  variables to one and CUDA_VISIBLE_DEVICES empty. Use CPU tensors only.
  Record configured threads, samples of process tasks and system load. Leave
  actual executing thread count unknown. Require nearest-even, MXCSR control
  bits 0x1f80, gradual underflow, FTZ and DAZ off. Accept inexact and
  underflow flags. Disallow contraction and reassociation in the native build. No speed claim.
* Allocate one confirmation draw. No early stop for a favorable result.
  Before each branch check 10,800 s since panel start, parent peak RSS
  ≤6 GiB and free disk ≥10 GiB. If exceeded record blocked work. Use a
  600 s timeout per MPFR invocation and 1,800 s per repeat process. These
  checks apply at branch boundaries or to individual child processes.
  Postprocessing, repeats and the historical regressions run separately.
* Write a fresh directory, a manifest with exact inputs and branch definitions,
  and an index initialized to UNTESTED. Update it per result. Exception
  traces stay local. An interrupted or missing result remains visible through
  the index and `recheck --census`. Require stable manifest and environment
  and compare all expected paths. Never replace a failed case. Report a
  scientific aggregate only for a complete eligible denominator.
* Private NPZ evidence includes every logit, and all sites on the oracle
  schedule or a failed measured gate. On successful edited branches save
  common non-logit prefix rows only once in the base file. Reconstruct them
  for verification, checking entire original numerical digests. This is
  storage deduplication after independent fresh runs. It confers no right to
  resume a state. Keep model files, literal corpus text, raw tensors and
  private third-party evidence outside Git.
* Publish the actual dates, commit and SHA-256 identities, regenerated input
  and treatment hash, per-trajectory and effect tables and compact summaries.
  Use the earliest event in manifest order for examples of first divergence.
  Keep scope, adverse cases and unresolved readings visible. For a ledger
  with missing rows report all statuses and the reason. A later reproduction
  on a different profile may use `--replication` with the published inventory
  and must identify itself as such. It cannot replace this run.
* Keep historical portability, strict fidelity, each mathematical comparison,
  sign and magnitude claims, distributional statements and the separate
  pilot diagnostics distinct. AEL is optional research only. Reserve
  independent qualification for a later review.
