# DRAFT · NOETOME-DYN-001 · Prospective measurement protocol

**Unfrozen. No run authorised.** This is a proposal for review against the
[design](DYN-001A.md) at `e20dc046a32a685aa4cf40254e2ca9e3f67815d7`.
There is no implementation seal, calibration result, acceptance tolerance,
confirmation identity or scientific disposition. [DYN-001B](DYN-001B-HANDOFF.md)
ends before numerical qualification.

## 1. Decisions and units of evidence

The target is the derivative of the smooth network with exact lifted
weights and fixed IDs. A is an ordered analytic push on a rounded native
FP64 tape. B is independent CPU FP64 sequence AD. C is a high-precision
primal difference study. Their distinct targets and possible discrepancies
are specified in [the design](DYN-001A.md#which-derivative). Report rounded
secants separately. Never differentiate IDs, winner selection or bits.

| Allocation | Questions to seal together | Dependence |
|---|---|---|
| P | D1 agreement, D2 gain contrast, D4d directional transient | Qualify D1 first. Unlock D2 only with its own derived gates. D4d needs those gains. |
| S | D1 extension to columns, D3 spectra, D4o operator transient | After P qualification. New cases and calibration. D4o needs D3 prefix spectra. |
| F | D1 extension to scale, D5 finite prediction | After P qualification. New cases, anchors and calibration. Independent of S. |

Only P is recommended for the first future qualification. A dependent
question may use the same sealed split if specified before any of its
confirmation outcomes are available. Withhold the dependent result if
its prerequisite fails. Unregistered reuse becomes exploratory. D6,
additional contexts, local eigenspectra, mixed derivatives and shadow
correction have no allocation.

Keep **instrument agreement**, **ability to resolve** and **scientific
hypothesis** in distinct fields. A verified counterexample to a scientific
prediction with a qualified instrument is an informative negative outcome.
A broken checker is an operational incident. Do not count elements,
directions, endpoints or deterministic repeats as independent samples.

## 2. Information separation

1. **Historical.** Exclude Phase I panels, witnesses, pilot 3 and screened
   interventions from calibration and confirmation. Retain the corrected
   sign denominator and dose semantics. Historical diagnostics can explain
   choices but supply no thresholds.
2. **Synthetic.** Public hand-solvable fixtures and intentional faults
   exercise mathematics, evidence and decision code. They never enter
   estimated network error maxima.
3. **Development.** Debug and benchmark only on separately labelled,
   permanently retired cases. Include adverse and abandoned attempts in
   an input-hash registry. No developer access to unseen outcomes.
4. **Calibration.** Lock the implementation, generator, group definitions,
   guard algorithm, utility ceilings, controls and resource rules first.
   Run the assigned calibration panel and its repeat. Derive and publish
   a signed-off comparator table with inputs, maxima, coordinates and
   rationale. An inadequate panel or failed discrimination stops the round.
5. **Confirmation.** A separate custodian commits a fresh secret seed per
   allocation and round, with its digest, before calibration. After the
   calibration seal, generate and hash the hidden inventory **without
   inference**, independently reproduce it, sign the exact case manifest
   and lock it to the code and comparator seal. Only the runner and
   custodian may read it until closure. Use a separate account or
   equivalent access control and an append-only execution log. A public
   deterministic seed by itself provides no blinding.

The independent reviewer checks disjointness and timestamps, including
earliest exposure, before launch. The runner reports only progress,
integrity and resource state until closing the complete index or recording
an abort. Release all outcomes together, then reveal seed, exact IDs,
directions and stable digests to the auditor. A digest binds data but
cannot prove who saw it. If custody, access logs or identities cannot be
established, block prospective status. A revealed, interrupted, failed or
partly inspected panel is spent. Preserve it under its round ID. No
replacement draws, optional stopping, same-panel qualification reruns
or post-outcome changes. A diagnostic replay names the original attempt.
A changed protocol, build, comparator or repaired run requires independent
review, a new ID and disjoint calibration and confirmation panels.

## 3. Proposed case construction

Use the [locked stories260K files](../reference/weights.lock.json).
One split of P or F has six contexts, one each of `distinct` and
`alternate` at $T=4,8,16$. S has just the two length-8 contexts, newly
generated. These short synthetic probes stress changing and repeated
values while allowing full C coverage. There is no natural-text,
long-context or population claim.

A proposed deterministic generator avoids library-specific PRNG state.

- Commit independent 32-byte seeds for each round, allocation and split.
  Use SHA-256 of the raw seed for the commitment. No seeds are drawn here.
  Encode a domain as the ASCII string
  `DYN1/round/allocation/split/T/family/label/index`, substituting
  slash-free identifiers and canonical unsigned decimal numbers. Hash
  raw seed followed by that string, compare digests as unsigned big-endian
  integers and break ties by ascending index.
- Sort IDs 2 through 511 by digest with label `token` and ID as index.
  Start with 1. Append the first $T-1$ sorted IDs for `distinct` or cycle
  the first two for `alternate`, starting with the first. Use literal IDs.
  Never tokenise, append a marker or stop on a drawn ID. Independently
  sort 0 through 511 with label `margin`.
  The first two IDs in this order define the final logit contrast for
  every branch in that context, irrespective of rank.
- For P use $e_j$ where $j$ is the lowest six bits of the `axis` digest
  at index 0. For the other direction use entry $+1/8$ on an even
  `seedvec` digest, $-1/8$ on an odd one, indexed by channel 0 through
  63. Both have exact Euclidean norm one. S uses $e_0,\ldots,e_{63}$
  and the independently generated signed vector. Reuse no scalar RNG
  stream. Use label `probe` for the analogous signed POST covector.
- A P or S direction is added at `residual.pre[T-1,0,:]`, before attention
  RMS and the skip, at base dose zero. F instead scales block 0, last
  position, head 3 MIX by $1-\alpha$. Differentiate in the positive
  removal direction with unit scalar seed at $\alpha=0,1/2$. Reuse the
  preassigned margin at both anchors and at **all** finite doses.
- Hash literal IDs as ordered little-endian int32, directions as ordered
  little-endian binary64, and bind to the full case definition including
  round, cut, owner, parameter, sign convention and fixed conditions.
  Store the canonical manifest bytes too. Require exactly one row per
  planned combination. Reject any exact token-list collision with the
  exclusion registry or another context, duplicated inventory entry,
  wrong mask or invalid seed. No candidate search. A collision stops
  the round before inference. Record which historical inputs were
  checkable. Unknown training overlap cannot be ruled out.

Order contexts by increasing length then `distinct` before `alternate`.
Use the direction order above, then precision ascending, step index
ascending and minus before plus. Fix order independently of completion
time. Include the zero-direction control for each anchor in A and B.
For C its two endpoints are the identical anchor evaluated afresh in the
scheduled repeat. Do not use a zero seed in gain or sign denominators.

## 4. Measurement contract

### Mandatory observations

- Seal a single host profile, CPU affinity, one thread per library, CPU
  tensors only, no autocast, compilation transforms or fused attention,
  no contraction or reassociation in A. Record actual builds, linked
  backends, flags and FP status, including gradual underflow, FTZ/DAZ off
  and nearest-even. Keep path-specific algorithms explicit. Preserve the
  [native order](DYN-001A.md#2-what-the-engine-computes) and B's independent
  graph. A and B have separate baseline calculations. Require native
  plain/full equality and deterministic same-path numerical digests.
- For every case retain full primals, tangents, C endpoints and the
  coefficient and edit records in the [handoff](DYN-001B-HANDOFF.md).
  All 22 sites, positions and valid keys are mandatory. Check structural
  padding for positive zero when dense, then exclude it. At each earlier
  position require zero JVP and unchanged within-path primals under the
  injection. Compare signed zero bits where byte identity is required.
  Check every fixed weight and shape, duplicate boundary, dose, owner,
  valid key count, attention mass, tangent row sum, finiteness and event
  identity. No structural zeros may be imputed from missing evidence.
- Independently check A–B, A–C and B–C on each anchor and every valid
  tangent scalar. Retain all logits and the signed margin slope separately.
  In B pull back each of the five last-row POST covectors (same probe
  vector, one depth per pull) and the final two-logit contrast. Compare
  $w^TJv$ for each A and B push with $(J^Tw)^Tv$ using B. Contract at
  the perturbation domain, retaining the full B gradient for audit.
  A VJP of a full-sequence graph can have earlier nonzero components.
  Only the **input seed** there is zero.
- For a rounded secant control in P, run fresh A primals at both signs
  of steps $k=1,4,8$ below. Keep operands, actual PRE displacements and
  margins. Report nominal quotients. Only call a quotient realised along
  $v$ when both displacements are collinear with it and the scalar span
  resolves. Otherwise keep the two vectors and label the mismatch.
  Those quotients have no vote in smooth-derivative acceptance.

### Independent refinement in C

Propose a rectangular grid, no adaptation. At each
$p\in\lbrace 160,256,384\rbrace$ bits evaluate the anchor and both signs of
$h_k=2^{-(8+4k)}$, $k=0,\ldots,8$, for every direction. With $Y_p(t)$
the entire site tuple at displacement $t$ from that anchor, form

$$
D_{p,k}=\frac{Y_p(h_k)-Y_p(-h_k)}{2h_k},\qquad C_* =D_{384,8}.
$$

Apply the same definition to the signed margin by contrast before
narrowing. Form exact dyadic directions, $h_kv$ or the factor
$1-(\alpha\pm h_k)$ at the target precision. Verify actual operand
values and the before/after result of each rounded write independently.
At the zero removal anchor the negative step amplifies the head slightly.
Use that smooth extension for derivative checks only. Never clip a step.
For PRE require exact intended displacements in C. For scale the factor
must be exact, and the product must be the correctly rounded product of
the recorded mix and factor. Check for lost nonzero displacements,
asymmetry and zero span. An unrepresentable requested perturbation
blocks this reference. A zero input component is an exact null, a
rounded-away change of a nonzero component is not. Keep all operands
and MPFR exception flags. Reject underflow, overflow, invalid, range
and division faults in C. Inexact rounding alone is expected.

Store the exact finite $p$-bit endpoints. Form differences by exact
dyadic subtraction and binary scaling or sufficient guard precision
checked against that subtraction. Do not recover C from rounded FP64
exports. For a smooth output the central truncation term is
$h^2Y'''(0)/6$ when nonzero, while an endpoint error of size $e$ can
contribute $e/h$. Hence refine $p$ at **fixed** $h$ and vice versa
([finite differences and MPFR](DYN-001A-SOURCES.md#arithmetic)).
The finest estimate is eligible only after the following checks.

For each required scalar at the finest three steps define $P$ as the
maximum absolute change between adjacent precisions at matching steps.
Let $d_i=|D_{384,i}-D_{384,i-1}|$ for $i=7,8$. Require

$$
d_8\le d_7/16+8P .
$$

This modest contraction check permits stronger, approximately 256-fold
second-order decay, vanishing leading terms and exact linear plateaus.
Also gate the **sizes** of both changes and the precision spread against
the budgets in §5. Record all earlier ratios including reversals. For
anchors and finite effects check both adjacent precision changes directly.
A stable central value alone cannot detect an incorrect graph. A failed
convergence check leaves the C comparison blocked. Preserve separately
any demonstrated A–B or analytic contradiction. Do not choose a better
step, increase precision or drop a difficult coordinate during confirmation.

## 5. Deriving limits without confirmation data

This is a deterministic **proposal**, not a table of numerical tolerances.
All factors, grids, controls and grouping below are policy choices for
review before calibration. They have no confidence-level interpretation.

### Groups and losses

Separate primal and tangent groups by named site, and keep each of the
following as its own group where applicable. Pool over the scheduled
lengths, cases, seeds, depths and path pairs within a group, never across
allocations. Store each comparison even when pooling.

| Group | Losses and mandatory extras |
|---|---|
| Each primal site, each tangent site | Maximum absolute and mixed element error, plus full valid array 2-norm error. Require all three. No averaging away an isolated defect. |
| Attention mass, tangent mass, shift invariance | Absolute scalar residual to 1 or 0 per legal row. Keep sums of magnitudes too. |
| Margin value, slope, each POST duality residual, margin duality | Separate absolute and mixed losses. Record both contractions and constituent values. Duality uses the B pullback contraction as comparator. |
| Residual length, local gain, cumulative gain | Separate absolute and mixed losses, plus ratio and threshold guards in §6. Relative gains are descriptive unless separately sealed. |
| Matrix columns, direct action, product consistency | Element losses and Frobenius discrepancy per matrix, Euclidean discrepancy per action. Compare ordered product and off-basis push separately. |
| Singular values, solver residuals, orthogonality, condition, entropy rank, projectors | Absolute spectrum error by index and common worst error, reconstruction and triplet norms, both orthogonality norms. Independent scalar or projector allowances only for predeclared, resolved outputs. |
| F effects, predicted changes, remainders, slope differences | Distinct absolute and mixed losses, all from within-path contrasts. Compare predictions **across evaluators** here. Prediction versus observation is a scientific test in §6. |

For a candidate entry $a$ and comparator $c$, take
$L_a=|a-c|$ and $L_m=|a-c|/(s+|c|)$ with $s$ one unit of the
named observable in the sealed coordinates. For arrays also take
$L_n=\Vert a-c\Vert_2$ over all valid entries in that context and
direction. Matrix 2-norm of the flattened entries means Frobenius here.
Use B as comparator for A–B, and C for the two C comparisons. For
invariants use the known answer. Pure relative errors are descriptive
only beyond the absolute resolution floor. A conditioning estimate may
explain a discrepancy, never relax a limit.

Use exact dyadic absolute comparisons where possible, cross-multiply
mixed limits and compare squared norms by exact accumulation for audit.
For other reductions freeze the algorithms and precision, including a
separate higher-precision recheck. If reduction uncertainty straddles a
boundary, withhold that decision. Keep maximum absolute error, maximum
signed threshold excess, counts, coordinates and first divergence.
Break ties within a site by valid C order and across sites by physical
event order. Compare unrounded records. Equality at a limit is allowed.

### Calibration algorithm

1. **Before measuring calibration**, an independent reviewer specifies
   the smallest changes worth distinguishing in the named units and
   hard upper limits $B_{g,j}$ on each loss for group $g$, loss $j$.
   Document the scientific use and the smallest discriminating positive
   control for each. Reject a ceiling that would erase such a control.
   Missing or unjustified ceilings block calibration. These choices,
   reference schedules, minimum coverage and fault expectations may not
   be functions of calibration or confirmation outcomes.
2. First exercise exact fixtures, then collect the entire disjoint
   calibration panel and repeat. Require unambiguous schema, input,
   causal, exact-zero, byte, flag, convergence-shape and custody checks.
   Include every calibration observation, even the worst. Split
   derivative, scalar and derived calculations as in the table.
3. For each loss take $M_{g,j}$ as the largest observed discrepancy
   across all required comparisons. Let $R_{g,j}$ be the largest same-loss
   change in its C reference on the last three steps at 384 bits
   (adjacent pairs) and between adjacent precisions on each of those
   steps. For primals and fixed finite evaluations use precision changes
   only. Include both adjacent-precision changes of each signed endpoint
   and of each one-sided increment at **all** steps in the corresponding
   primal site's drift, with a separate margin group. For a derived C
   output, recompute that output on each matched
   grid slice before taking changes. For mixed losses use the finer
   member as $c$. Include independent reduction or solver drift where
   applicable. For exact targets without a numerical reference set
   reference drift to zero. Missing required references are never zero.
4. Let $Q(x)$ round a positive value upward to the least power of two
   at least $x$, with $Q(0)=0$. Set $U_{g,j}=Q(2R_{g,j})$ and
   $T_{g,j}=Q(\max(2M_{g,j},8U_{g,j}))$.
   The first guard allows one doubling of observed reference drift.
   The second leaves at least an eightfold separation between tolerated
   drift and comparison tolerance. These margins are chosen for ease
   of audit, not fitted reliability. A zero maximum
   and zero drift yield a zero tolerance. Structural identities always
   use exact checks. A group with no eligible calibration observations
   has no comparator. Do not silently substitute another group's value.
5. Reject the design for this round if $T_{g,j}>B_{g,j}$, if a required
   group lacks coverage or if the final checks would accept any targeted
   numerical mutant. No clipping, exclusion or rebinning. Verify correct
   controls and held-back synthetic faults with the candidate table,
   including a just-over-limit perturbation. Repeat the calculation in
   an independent implementation. Seal all inputs, $M,R,U,T,B$, maxima
   and the rules that produced them **before** releasing confirmation.
6. In confirmation require each reference drift at most $U$ and each
   discrepancy at most $T$, in addition to §4. No threshold adapts to
   the case. One valid measured excess defeats its gate. A reference
   unable to support a comparison leaves that comparison incomplete.
   A missing optional derived limit precludes a claim for that quantity
   and must be declared before confirmation.

Apply this algorithm in dependency order. Lock the primitive and array
limits first, then test the calibration Taylor predictions using those
limits. Derive length and matrix budgets next, then the scalar, ratio
and subspace rules on their resolved domains. Freeze eligibility from
the prerequisite gates, never from the error of the quantity being graded.
Report all ineligible rows. If calibration fails a mandatory gate, do
not seal. A new round must justify any revised policy.

### Taylor cross-check

For both A and B derivatives $d$ and each sign use C's lossless
384-bit primals to compute

$$
r_k^\pm=\Vert Y(\pm h_k)-Y(0)\mp h_k d\Vert_2 .
$$

Check the final-row POST at depth 5, logits and fixed margin separately.
For the scalar use absolute value. Use the same norm on all **valid**
output rows when testing the corresponding full site. The initial
zero-tangent rows must contribute zero. First require endpoint and
increment drift within the frozen primal $U$ for that output. Excess
drift blocks the check before it can inflate the noise estimate. Let
$n_k$ be $h_k$ times the **tangent** allowance ($T_n$ for a vector,
$T_a$ for the margin slope) plus twice the largest adjacent-precision
change of that one-sided C increment in the same norm. Retain all steps.
On fixed pairs
$k\to k+1$ for $k=2,3,4$ require

$$
r_{k+1}^\pm\le n_{k+1}+(r_k^\pm+n_k)/16^{3/2}.
$$

This checks decay faster than first order until reaching the empirical
noise range. A smooth nonzero quadratic term would decrease by 256.
Flag a pair as rate-informative only if both residuals exceed their
respective $n$. Report flat, higher-order and floor-limited cases
separately. For each of A and B require at least one informative pair
per nonzero direction at the final POST or logits. Lack of information
blocks a required rate claim even with pointwise agreement. Both signs
must satisfy the inequality on every scheduled output. Known affine
controls must remain within the noise range and the polynomial fixture
must show the expected rate.
A resolved violation falsifies this finite-scale consistency gate. It
can also mean the chosen steps do not reach the local regime. Diagnose
only after preserving the attempt. This test follows the
[Taylor verification principle](DYN-001A-SOURCES.md#differentiation-and-verification)
and does not use a central estimate to grade its own one-sided residual.

## 6. Decisions on the sealed panel

Use the following resolution convention consistently. For a scalar $z$
with absolute allowance $T_a$, use the range from the smallest path value
minus $T_a$ to the largest plus $T_a$. For a norm include the underlying
vector allowance $T_n$ by taking the larger radius. Intersect with known
nonnegativity. These are **empirical resolution ranges**, not enclosures
of real truth. For a sign require the whole range strictly above or below
zero. Keep raw signs, jointly resolved counts, conflicts, ties, zeros and
abstentions against the full planned denominator. Do not equate agreement
among survivors with complete recovery.

For ratios require a strictly positive lower endpoint for the denominator.
Use outward interval arithmetic on the ranges and include the direct
cross-path range for the ratio in their hull. Refuse an unresolved divisor.
For differences and linear combinations propagate the operand ranges
before taking the hull with a direct comparison. Threshold crossings
require strict separation. A touching interval is unresolved.

For a complete ledger, an existential hypothesis is supported by a
resolved witness and contradicted only if every candidate is ruled out.
A universal hypothesis is contradicted by one resolved counterexample
and supported only if all required cases resolve favourably. Otherwise
report unresolved. For a conjunction rule out a case if any required
predicate is definitively false. Never issue positive panel claims from
an incomplete run. Publish verified contradictions even with missing work.

### D1 · Can a specified direction be measured?

Require all six P contexts, both unit directions each, zero controls in
A and B, all specified sites, three pairwise comparisons, all probe pulls,
grid cells, Taylor checks and repeat reconciliation. This means 12
nonzero directional cases, not 12 independent samples. Every valid entry
of every comparison is in scope. Require the exact seed and no earlier
effect, and at least one resolved nonzero downstream POST and one resolved
margin slope in each direction class on each split. A missing positive
resolution control blocks capability, even if raw agreement is excellent.
An opposed resolved sign defeats the sign comparison. Record individual
unresolved slopes as such. The hypothesis is simultaneous agreement within
the approved scope. Structural mistakes, adverse finite values and valid
excesses fail it. A reference, integrity or operations problem prevents a
positive decision. All later allocations repeat these gates on their own
domain, replacing the class labels by basis/off-basis for S and the two
anchors for F.

### D2 · Do two seeds grow differently?

From the same P arrays retain $u_0,\ldots,u_5$, lengths, local and
cumulative gains, signed margin and their pathwise contrasts. Calibrate
the derived losses on P calibration only, including the identity and
zero-path controls. For each of 30 context-depth pairs test whether one
of its two cumulative gain ranges lies above 1 and the other below.
D2 predicts at least one such pair. An unresolved local ratio does not
invalidate a resolved cumulative gain from the known unit input.
An absent contrast does not rule out anisotropy outside the two seeds.

Record a sensitivity analysis with the *same* raw perturbation and a
fixed weight of four on squared channel 0 at **every** boundary. Normalise
by its own seed norm. This diagnostic can defeat a claim of metric
robustness. It cannot change the primary Euclidean decision. If it is
to carry a numerical claim, seal a separate calibration group.

### D3 · What does the complete conditional spectrum resolve?

For each of two new S contexts collect 65 D1 directions including the
off-basis control. Assemble $M_{k:0}$ for each $k=1,\ldots,5$ from
64 pushes in A, B and C. Also form B's full 64 rows per prefix with
independent output-basis pullbacks. No averaging across contexts. Check
all 10 matrix triples, action on the signed vector, orientation on a
shear, and nested consistency against a product of locally seeded
conditional matrices from A and B at the original anchors. Store all
local columns used. These additional consistency checks make no claim
about individual local spectra. A claim for a separately seeded block
would also require its own C schedule.

Use direct binary64 SVD on A and B with pinned LAPACK drivers and a
separate multiprecision direct solver on the exact C columns. Cross-solve
the same matrix too, separating solver error from input error. Freeze
solver implementations, working and check precisions and ordering after
testing on known diagonal, rotated, clustered and deficient cases.
Recompute residuals on the original input, including any conversion.
For every factorisation retain the full input, $U,\Sigma,V$, reconstruction,
orthogonality, and each left and right singular triplet residual. Never
compare raw signed vectors for equality between solvers.

For clarity a proposed solver allowance can be checked without trusting a
solver's own residual report. Put $q_U=\Vert U^TU-I\Vert_F$ and likewise
$q_V$. Require both below one and under their own calibrated limits. Use

$$
b=\Vert M-U\Sigma V^T\Vert_F+
\sigma_1\lbrace q_U(1+q_V)+q_V\rbrace.
$$

In exact arithmetic the distance in operator norm to the nearest
orthogonal factor is at most $q_U$, since $|s-1|\le |s^2-1|$ for each
singular value $s\ge0$. Replace both factors by orthogonal ones, use
the triangle inequality and then [Weyl's bound](DYN-001A-SOURCES.md#finite-operators).
This explains the allowance for **computed** inputs. Evaluate it
independently at increased precision and gate $b$ itself. This reasoning
does not bound shared errors in the supplied matrix.

Calibrate matrix Frobenius discrepancies, individual and worst spectrum
losses, $b$ and solver diagnostics separately. For each sorted singular
value enlarge the across-path range by radius at least the largest of
the spectral absolute allowances and $T_{M,F}+2T_b$, where $T_{M,F}$
is the matrix discrepancy allowance and $T_b$ the absolute allowance
on $b$. Never expand a pass limit using this radius. It limits what
can be interpreted.

- D3 predicts at least one final spectrum with its largest value strictly
  above 1 and smallest strictly below 1. This can resolve with an uncertain
  inverse. Separately report whether a finite condition number is
  reproducible on **both** contexts. Report the smallest resolved singular
  value and its index, unresolved tail and condition status for every prefix.
  Use the ratio rule for condition. An unknown tail is no evidence for
  singularity.
- For effective rank use the full distribution in the [design](DYN-001A.md#finite-horizon-conditioning).
  Propagate positive total-mass ranges to normalised weights, clipped to
  [0,1]. Bound each entropy contribution by endpoints and its possible
  maximum at $1/e$, then exponentiate the summed extremes. Withhold a
  point interpretation if this range exceeds the sealed useful width.
  Report the uncertain tail mass. Never delete small singular values.
- For subspaces merge adjacent overlapping singular ranges transitively.
  Use only clusters separated on both available sides. Compare equal-index
  left and right projectors in Frobenius norm across paths, including
  higher-precision solves. Give no individual direction inside a cluster.
  Condition, entropy and subspace comparisons need their own usable
  calibration examples and limits. If absent, keep the arrays and mark
  the derived claim unavailable. A missing required matrix or failed
  residual check defeats spectrum qualification.
- Check coordinate-rescaling and equal-spectrum transpose controls.
  A correct spectrum can coexist with a wrong orientation. Alignment
  between successive **local** maps and their commutators remains a
  separate extension.

### D4 · Can growth coexist with contraction?

- **D4d** uses P. On each of the 12 fixed directions test for some depth
  1–4 with cumulative gain above 1 and depth 5 below 1. Both must hold
  on the same trajectory and seed. The fixed-direction test makes no
  statement about unsampled directions.
- **D4o** uses S. On each context use the corresponding top singular
  values at the same depths. At least one earlier lower endpoint must
  exceed 1 and the final upper endpoint must be below 1. This tests
  **all-direction** final contraction. If detected, also propagate the
  earlier maximising vector through the stored matrices as a witness,
  disclosing its selection from the spectrum.

Each predicts at least one qualifying case in its own allocation.
Apply the predeclared rule to every candidate, even if a witness occurs
early. Show all five primary gains, uncertainty ranges and transitions.
The scalar schedule, shear and alternating axes in the
[design](DYN-001A.md#growth-over-distinct-blocks) are required controls.
They refute an inference from growth alone to non-normality. The two
allocations neither imply one another on different inputs nor establish
long-time stability.

### D5 · When does local prediction lose practical value?

Use six fresh F contexts. Qualify the parameter derivatives at both
anchors including the $-z_{\rm before}$ injection, all 22 sites and
both signed slopes. Scale controls must include zero incoming tangent
and nonzero operand tangent. For each context run fresh full A, B and C
evaluations at $\alpha=0,2^{-12},2^{-8},2^{-4},1/4,1/2,1$. Use the
same pre-write head, IDs and position throughout. Require identical
within-path state before each write, check the exact requested factor,
record actual rounded products, and compare all finite primals, fixed
effects, predictions and remainders across paths. Preserve the observed
logits and predictions separately.

For $\alpha>0$ define $P=\alpha m'(0)$, $D=m(\alpha)-m(0)$ and
$L=|D|-|D-P|$. The comparator is the concrete alternative of predicting
zero change. A useful prediction must have matching resolved signs
and $L>0$ throughout the propagated ranges. An opposed resolved sign
or strictly negative upper endpoint of $L$ is a loss. Ties and overlapping
ranges are unresolved. **D5 predicts usefulness at the smallest dose
on every context.** For each context also report the first sampled loss,
any intervening unresolved doses, subsequent recoveries and the difference
$m'(1/2)-m'(0)$. A loss need not persist. Do not interpolate a critical
radius or select a convenient crossing. Apply the affine-final-RMS
control only under its sign and fixed-pair assumptions. Distinguish an
unresolved small effect, a resolved prediction miss and a failed
derivative or finite-effect gate.

## 7. Mandatory challenge set

Run applicable controls on each candidate build before calibration,
after limit derivation and with the locked confirmation build. Keep the
good and damaged variants separate from the panel. Require the predicted
failure at the intended stage. A crash or arbitrary rejection is not a
successful numerical fault test.

| Control and deliberate fault | Required observation | Limit of inference |
|---|---|---|
| Zero seed, identity, zero branch, negative identity branch. Delete either skip. | Zero, unchanged, unchanged, cancelled respectively. Omission fails on the identity fixture. | Zero alone can reward an implementation that returns zero everywhere. |
| Compose the two-row maps in §3 of the design. Transpose or project between them. For the order fault change the second matrix to `[[2,0],[5,4]]`. | Original cross-response 11. The modified product gives 17 and the reversed product 11. Check basis and signed probes. | Equal singular values do not verify orientation. |
| Unit-gain RMS at zero, radial and orthogonal inputs, then unequal gains. Omit radial term or epsilon. | Match the three analytic actions. Use $x$ with mean square near epsilon as well as a large radial case. | A single radial check cannot test the full gain layout. |
| One-key and tied two-key softmax, common shift, near-tie, large score spread. Omit self K or V, detach probabilities or remove prefix. | Include both value contrasts in the design. With $q=1$, keys $(0,\sqrt8 z)$, values $(0,4+z)$ recover $3/2$ at zero. Require zero shift response and zero tangent row sum within limits. | One key or equal values alone cannot detect missing score derivatives. |
| Synthetic three-row causal graph, fixed zero scores, one unit V impulse in group 1 at row 1. Substitute head modulo four or stale cache. | Mix derivative only at heads 2 and 3, $1/2$ at row 1 and $1/3$ at row 2. Earlier rows and own-layer scores stay fixed. Repeat with a wrong group in both AD modes. | Checks sharing and forward influence. Cancellation may suppress an effect in a trained network. |
| Rotate basis pairs, compose a gate with a skip, swap W1/W3, drop either product path. | Compare with independent analytic values, using a zero gate and separately a zero multiplier, then unequal nonzero operands. | Saturated tests alone can conceal a missing term. |
| $1+3t+5t^2+7t^3$, constant output, near-equal readout rows. Insert wrong linear coefficient. | Exact central result $3+7h^2$, successive changes shrink by 256. Correct Taylor remainder $5h^2+7h^3$. Wrong slope leaves linear error. Constant outputs have no resolved sign. | Detects stencil and cancellation failures, without proving network convergence. |
| Round binary32 $1\pm2^{-30}$ before the write. Overwrite the requested result with the realised one. | Both factors become 1. Flag collapse, preserve both fields, never count a zero slope. | Does not assess analytic binary32 tangents. |
| Known diagonal matrices with a zero, repeated values and $2^{-55}$, rotated copies, the shear and normal schedules. Force a finite inverse or select a degenerate vector. | Analytic spectra, subspaces and resolution labels match the rule. A zero and a small nonzero value require distinct truth labels. | Synthetic conditioning does not determine the trained map. |
| Delete an unfinished branch, truncate then rehash a completed tensor, reverse owner labels, forge receipts, duplicate JSON keys, use a padded peak or change a sign. | Classify incompleteness separately from integrity faults. A measured one-ulp excess with consistent evidence must remain a measured failure. | Hashes alone cannot detect a consistently fabricated computation. |

Use the [primitive fixtures](DYN-001A.md#cost-and-discriminating-checks)
for unlisted exact operands and write boundaries. Test a future-token
change on an independent full recomputation to check earlier byte
isolation. Require a designed nonzero response inside the cone. Preserve
each mutation, its expected detection rule and the actual evidence.

## 8. Evidence, stopping and independent recheck

Use [the companion format](DYN-001B-HANDOFF.md#evidence-contract).
Initialise one index over the entire expected inventory before execution.
Start each branch UNTESTED, record start, terminal state and reasons,
publish tensor files before the record and atomically update the index.
On interruption preserve all files and mark unfinished work incomplete.
The custodian closes the inventory even after failure. Continue unrelated
scheduled branches after a measured failure unless integrity, safety or
a sealed resource limit prevents it. Do not retry a branch within the run.

For each split require the original execution and **one complete fresh
repeat** of each numerical path, with distinct process identities. A
repeat is planned before outcome release. No selection between executions.
Recheck every stable numerical digest, including coefficients and C
endpoints, against the saved arrays, separately for both executions.
Require one receipt per actual process and exact planned coverage.
Reconcile manifest and binary binding, case labels, status, timestamps,
process identities, digest lists and counts. Require same-path numerical
identity under the fixed build. Keep timing and volatile flags separate.
A consistent measured mismatch fails repeatability. A summary with no
receipts cannot establish repeat corroboration. Report separately what
was recorded, integrity-checked, reconstructed, receipt-reconciled and
freshly reproduced. No claim of external laboratory replication.

Require an independently written read-only verifier that imports no
producer, evaluator or primary comparator. Check the external seal first,
then reconstruct all arrays, masks, counts, coordinates, norms, decisions,
derived reports and receipts. Check raw signed values before display
rounding. Do not equate an inventory scan with numerical verification.
A separate reproduction should regenerate exact inputs from the revealed
seed, rebuild on the sealed profile, then run in a new directory citing
the original allocation. A different toolchain is a labelled portability
study. Neither replaces the original result.

| Exit | Meaning for the declared verifier scope |
|---|---|
| 0 | All required checks in that scope succeeded. A successful inventory is inventory only. |
| 1 | At least one measured numerical or scientific requirement contradicted on valid evidence, even if other rows are incomplete. |
| 2 | Operational or internal failure, e.g. bad CLI, missing requested root, execution exception, unexpected verifier or output serialisation error. |
| 3 | Blocked or incomplete with no measured contradiction, including interrupted work, unqualified reference, absent necessary coverage or an unresolved required decision. |
| 4 | Integrity fault, e.g. malformed evidence, missing bytes from a declared completed branch, hash, domain, schema, decision or receipt contradiction. |

Distinguish a missing scheduled receipt (3) from a falsely claimed,
inconsistent or damaged completed set (4). Preserve cause-specific status
for every gate. If evidence integrity cannot be established, exit 4.
If the checker itself cannot complete reliably, exit 2. On trustworthy
results precedence is 1, then 3, then 0. Keep native status codes in their
own namespace. A captured nonfinite output or forbidden arithmetic flag
under a valid profile violates the finite-output requirement (1).
An unsupported environment before measurement blocks it. Do not map
arbitrary exceptions to a scientific failure. Never swallow an interrupt.
Recheck a stopped run in inventory mode first. Report engineering,
qualification and each hypothesis under named scopes so that a negative
scientific result cannot be misreported as a failed program.

### Freeze checklist

Before calibration, sign off the panel policy, exact approved scope,
calibration identities, exclusion list, hidden seed commitment, ceilings,
mutant expectations, uninformative-rate rules and the complete comparator
algorithm. Before confirmation independently verify an immutable seal over

- protocol and review revisions, parent commit, tree, source and binary
  hashes, toolchain commands, linked library identities, weights, host,
  thread, rounding and affinity configuration
- exact round, allocation, splits, case and direction bytes, masks, anchors,
  ordered readout IDs, doses, steps, precisions, scheduled repeats and
  expected scalar counts
- calibration archive and reconciliation, thresholds, required and optional
  decisions, tie rules, solver settings, analysis code, negative controls
  and independent recheck implementation
- preflight benchmark, fixed per-process and panel timeouts, memory and
  free-disk stops, evidence location, retention capacity, release policy,
  first-attempt ledger, custodian and independent authorisation.

All remain prospective. At a resource stop preserve completed results and
mark remaining work blocked. No partial positive claim, reduced reference
grid or logits-only fallback. Publish the compact gate table including
unresolved cases, code and manifest identities, coverage, deviations and
instructions for authorised independent access to private arrays.
