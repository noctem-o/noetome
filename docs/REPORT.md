# NOETOME-001A · local measurement report

**Portable reference FAIL.** On this workstation the pinned scalar upstream and
the separately mapped FP64 evaluator disagree beyond the frozen limits. Because
R3 must match R1 bit for bit, changing R3 alone cannot satisfy both rules for
these inputs. Every failing value is retained. The [witness command](001B.md)
reproduces them without loading R3. Replay and the isolated native leaf have
separate dispositions in the [acceptance matrix](ACCEPTANCE.md).

This is implementation evidence, awaiting an independent audit. The original
computational archive was unavailable. The [review guide](001B.md) describes the reconstruction. The original pilot used an EPYC environment and
two Python paths, neither running upstream C. The results here used the local
[Arch Ryzen workstation](PERFORMANCE.md). No training or text quality test.

## Identity and protocol

The [pinned Hub files](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K)
matched the locked sizes and SHA-256 values. The binary digest is
`b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`.
Signed little-endian header (64, 172, 5, 8, 4, +512, 512). Positive vocabulary
selects a tied classifier. Every one of the 47 learned arrays matched the named
archive tensor bytes. The separately named output equalled the embedding.
28 + 4 × (260,032 learned + 4,096 legacy) = 1,056,540 bytes. The
offset-by-offset audit records all 49 spans.

R1 compiles the [pinned upstream](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c)
with and without snapshots. R2 loads the hash-verified .pt on CPU, maps by
name and evaluates the masked sequence in FP64. R3 runs sequential scalar C
in FP32. [Decisions](DECISIONS.md) document common assumptions and limits.

[Protocol v1](PROTOCOL.md) was fixed at d1a8aa2. [Replication](ADDENDUM.md)
followed the overflow guard at 3ef215d. Results of the original 65 sequences
remained identical. All indices below start at zero. The eight story openings
share a prefix. Random sequences are probes of arithmetic and causality.
Neither set supplies a population estimate of language behaviour.

## All-entry comparison

The primary run and
clean reproduction have the same
two primary failures. 97 cases, 16,075 positions, 383,226,860 valid site values,
excluding uncomputed future keys. Each length T contributes 7,220T + 40T(T+1)
values. R1 and R3 matched at every cut including zero sign, event order and
both pairs of observed versus unobserved logit controls. All 85 sequences
long enough for a future change preserved their earlier rows.

| Split | Cases | Positions | Max post-block error | Max logit error | Max probability error | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Pilots | 8 | 157 | 6.7641e−6 | 1.6947e−5 | 4.4219e−6 | PASS |
| Boundary | 25 | 4,342 | 2.5153e−5 | 7.2225e−5 | 2.3322e−5 | FAIL |
| First unseen | 32 | 5,788 | 2.2409e−5 | 7.5776e−5 | 3.3364e−5 | PASS |
| Fresh replication | 32 | 5,788 | 2.6499e−5 | 5.3189e−5 | 2.0546e−5 | FAIL |

Errors are absolute R3 versus R2. The founding short-prompt FP32 maxima of
3.10e−6 post-block and 9.36e−6 logit were **not** reproduced numerically.
The short cases did pass the predeclared bounds. The greatest logit error in
the primary suite occurred at confirmation-512-0 [393,299] with reference
7.76904015. It passed the magnitude-dependent limit. Maximum final RMS error
was 3.91989e−5. The largest errors and the threshold breaches are different
questions.

The RMS/residual rule is |x−y| ≤ 2e−5 + 2e−5 |y| and the logit floor is 5e−5
with the same slope, y = R2. An entry fails if it exceeds its own allowance.
The first two rows below are the primary failures. The four others are a
**separate** 16-string phase study.

| Fixture and site | Index | R1 = R3 | R2 | Absolute error | Limit |
|---|---|---:|---:|---:|---:|
| boundary-511-0 logits | 483,310 | 0.018989563 | 0.018938843 | 5.07197e−5 | 5.03788e−5 |
| replication-511-1 final RMS | 405,5 | 0.23307115 | 0.23303776 | 3.33872e−5 | 2.46608e−5 |
| phase-control-10 final RMS | 305,5 | 0.26054507 | 0.26057388 | 2.88035e−5 | 2.52115e−5 |
| phase-control-12 final RMS | 504,5 | −0.009090039 | −0.009111296 | 2.12575e−5 | 2.01822e−5 |
| phase-control-13 attention RMS | 421,4,35 | 0.025547918 | 0.025570845 | 2.29270e−5 | 2.05114e−5 |
| phase-control-15 final RMS | 507,5 | −0.34920025 | −0.34917224 | 2.80131e−5 | 2.69834e−5 |

See [exact input IDs](../tests/fixtures/witnesses.json) and
[full precision results](../results/witnesses.json). The direct R1 control
reads the failed logit from unmodified forward and locates the other five
from the trace-only build with a separate record parser. The extended control
used long double with a 64-bit significand. It corroborated the six R2 values
well within the excess over the thresholds. It shares R2 equations.

### Probability, decisions and first differences

The measured attention domain is causal. All probabilities were finite and
nonnegative, future tails zero. Worst absolute row-sum deviation 3.72983e−6
in strict and 8.882e−16 in FP64. The 1e−5 difference bound applies to pilots
under v1. Longer cases exceeded it at 796 entries, retained as diagnostics.
Of 78,819,054 positive R2 probabilities below 1e−7, 5,210,024 became zero in
FP32. Largest lost reference probability 1.047e−45. For retained positives
the largest absolute natural-log difference was 1.38228. The pilot alone had
one lost value, 1.62018e−46, and maximum retained log difference 4.809e−5.

No winner changed. Ten row decisions remain unresolved because at least one
competitor lay within the sum of the two error allowances. Stable descending
order changed at **558,164 rank positions**. These are distinct row/rank
coordinates, not inversion counts. The `*-rank-changes.npz` files store each
position, rank and both IDs. No rank sorting enters inference.

There were 58 primary cases with provisional alarms. Counts by site are
6 for Q, 99 rotated Q, 38 rotated K, 23,740 scores, 796 probabilities and
1 mix. All triggered R1 replays matched the candidate and every recorded
parent. Largest score difference 0.00122372 on a score near −204.53.
Same-profile agreement rules out a candidate-only divergence at those cuts.
It does not establish a general error bound or excuse mandatory failures.

For example, on boundary-511-0 the first R3 bit difference from R2 rounded
once was the first attention RMS output [0,0,1]. First provisional breach was
score [38,3,4,38]. The mandatory failure occurred much later at [483,310].
Per-case files retain the first rounded difference, first breach, worst indices,
median, p99, RMS, signs and ULP distances. ULP counts against rounded R2 can
be large near zero. They are diagnostic, never used to override v1.

### Separating propagated error from local arithmetic

The failed logit
differed by +5.07197e−5. Recomputing its final same-input dot with exact rational
operands puts the local rounding error at about 4.26e−7, within the absolute
γ₆₄ Σ|ab| bound of 8.47e−5. Substituting R3's measured phase pairs in otherwise
unchanged FP64 arithmetic moved this logit +4.93689e−5. Rounding just the
frequencies gave +4.49e−7. Also rounding the angle multiplication gave +4.56883e−5.
These are conditional effects, not additive percentages.

For the second failure
the phase substitution moved the normalized coordinate +1.72467e−5.
Five norm decompositions isolate changes
to the input channel, row scale and final local rounding. Local rounding was
at most 7.25e−9. Four failures involved channel 5 of the final norm, whose
gain 4.425 is the largest of 64. One involved block 4 attention RMS channel
35 with the second largest gain. A gain ranking from five selected failures
cannot establish a general cause. The extended control differed from FP64 by
at most 7.26e−14 over the two primary failing logit tensors.

Clang strict reproduced all 97 GCC
trajectories. A separate [phase variant](../experiments/phase64.patch) computes
frequencies, angles and trigonometry in double, rounds the resulting pairs to
float, then rotates in FP32. It changed 1,650 of 4,096 phase entries. It had
zero mandatory distance breaches on these 97, with maximum logit error
3.41270e−5. It fails upstream phase identity by construction.

To guard against selection on the two known failures, the
[separate plan](PHASE-CONTROL.md) was committed at 16da9eb before generating
16 new strings of length 512. The alternate phase lowered RMS logit error on
16/16, above the directional criterion of 12. Median per-string RMS dropped
from 3.48914e−6 to 2.82915e−6. R1 still matched strict exactly. Strict exceeded
four norm limits, alternate zero. Feeding the strict phases to FP64 left one
norm failure. This control
implicates phase rounding without attributing every discrepancy to it. The
alternative remains outside strict acceptance.

## A and C · Local versus finite effect

![Response and sign bracket](../results/response.svg)

At t=20 in pilot-3 multiply the pre-O mix of block 0 head 3 by 1−α. For
m = logit[346] − logit[385], report Δ(α) = m(α) − m(0). Estimate slope at
zero by centred differences at ±1e−4. All three profiles retain winner 346
at every sampled dose. The fixed margin's **change** reverses sign.

| Profile | Baseline | Local slope | Δ(0.52) | Δ(0.53) | Δ(1) |
|---|---:|---:|---:|---:|---:|
| FP64 | 0.55490093 | −0.11312484 | −0.00084679 | +0.00020511 | +0.08268494 |
| Strict FP32 | 0.55490303 | −0.07629395 | −0.00084877 | +0.00020218 | +0.08267975 |
| Reversed dots FP32 | 0.55489922 | −0.12397766 | −0.00084305 | +0.00020599 | +0.08269215 |

[101 measured doses per profile](../results/curve.csv). First positive
hundredth 0.53. Additional FP64 sampling brackets a crossing near 0.52807681.
Maximum strict versus FP64 effect gap on this dense grid was 1.058e−5.
The earlier study's 0.0826855 strict effect was about 5.75e−6 higher than
this upstream-matching measurement. Its seven-dose error figure does not
carry over. Reversing the scalar dot loops, including norms, scores and
projections, is a separate arithmetic experiment. Value mixing still proceeds
in ascending key order.

[Step sensitivity](../results/steps.csv) matters. The strict slope estimate is
−0.11330 at step 1e−2, +0.28610 at 1e−5, and zero when both scale factors round
to one at 1e−8. The analytic FP64 tangent is −0.113124840590. The
[normalization test](CURVATURE.md) excludes an affine residual path followed
by the exact final RMS as an explanation of the positive full effect.

Across 320 pilot heads, use each opening's **fixed** top-two FP64 IDs.

| Removed | Median absolute prediction error | Rank ρ on magnitudes | Wrong signs | Largest effect retained |
|---|---:|---:|---:|---:|
| 10% | 0.000154 | 0.9990 | 2 | 7/8 |
| 50% | 0.003856 | 0.9803 | 7 | 4/8 |
| 100% | 0.016042 | 0.9367 | 13 | 4/8 |

Eleven full-removal sign errors had |Δ| > 0.01. The two largest slopes by
magnitude included the largest actual effect on all eight openings. The
screen is exploratory, without held-out
story templates. It is not a validation of an adaptive search method.

## B · Counterfactual replay

At positions 1, floor(T/2) and T−1 for each of 5 layers, 4 groups and 8 pilots,
add the BOS V minus target V in each profile's own precision. The delta is
rounded in that precision. In the edited layer Q and K are unchanged. Each of
the group's two heads changes by a(t,p)δ for t ≥ p in exact arithmetic. Higher
layers can have new K and V. Suffix execution imports only earlier KV and starts
each suffix row at the original edited-layer input. Returned logits include
the prefix. Continuation and stitched internal traces are out of scope.

| Measured check | Result |
|---|---:|
| Strict full versus suffix, every logit | 480/480 bit-identical |
| Worst FP64 suffix difference | 4.26326e−14 |
| Prefix change | 0 |
| Largest direct mix identity residual | 4.44089e−16 |
| Isolated final-layer last-row logit residual, 96 cases | 1.15464e−14 |
| Stale higher-layer KV, error > 1e−9 | 384/384 applicable |
| Stale negative controls with no higher layer | 96/96 exactly unchanged |
| Stale minimum applicable / median including controls / maximum | 0.020851 / 0.172099 / 3.190388 |

All 384 first differences occurred at the higher layer's V write at the
edited position. The stale control injects original V and rotated K while
retaining fresh queries. The largest FP64 suffix difference exceeds the
old pilot's 3.02e−14, still well inside the predetermined 1e−9 diagnostic
threshold. Branch rows and isolation
checks include 480 reversed requests,
eight SIGINT interruptions after the C call before result publication,
duplicates, restored sessions and fresh sessions. No saved-cache import.
[The cost study](PERFORMANCE.md) includes the required full control.

## Coordinate and arithmetic checks

The original QR matrices were missing. On 31 new rotations plus identity,
quantize all V rows of one group at a time onto a simulated 15-level grid
with row step max|vR|/7 and map back. Rank the 20 sites on mean last-row
response over the eight related prompts. Rescale errors to each row's
identity-grid error norm or use isotropic directions of that same norm.

| Median rank correlation with identity | Raw L2 | Centred L2 | Absolute margin change |
|---|---:|---:|---:|
| Rotated grid | 0.465 | 0.502 | 0.182 |
| Matched-length grid error | 0.540 | 0.568 | 0.284 |
| Matched-length noise | 0.592 | 0.620 | 0.250 |

The identity raw leader, layer 4 group 3, remained first 1/31 times, versus
2/31 originally. The centred leader, layer 2 group 2, remained first 2/31
versus the earlier 9/31. Zero of 5,120 grid interventions flipped the winner.
For 1,280 controls on head 0, transporting the projector kept maximum
coordinate error ≤1.12e−15. Holding the coordinate projector fixed gave
median deviation 0.1675 on rotated cases. Rotation data
support sensitivity to the question and coordinates. Matched noise inherits
identity magnitudes. No intrinsic fragility ranking is established.

In 2,560 length-64 O-row dots using rounded FP64 mixes, 163,840 sequential
prefixes matched exact rational rounding. Reverse accumulation changed 2,215
final values. Simulated fused accumulation changed 1,760. Compared to exact
same-input sums, fusion was closer 912 times, farther 848, tied 800. Worst
absolute errors were 2.60732e−7 forward, 2.76737e−7 reverse and 2.37661e−7
fused. All were within the local conditioning bound. Raw arithmetic
records the first fused discrepancy per dot. No fused instructions were enabled
for the strict path.

The evidence supports engineered influence on these inputs. It does not show
natural activation reachability, a faithful semantic circuit or population
behaviour. [Audit and recommended next work](001B.md) keep those questions open.
