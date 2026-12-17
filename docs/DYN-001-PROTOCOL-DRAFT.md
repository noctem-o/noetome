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

1. **Historical.** Exclude Phase I inputs, witnesses, pilot curves and
   screened outcomes from calibration and confirmation. Retain the corrected
   sign denominator and dose semantics. F deliberately reuses the pilot's
   block 0 head 3 hypothesis. All 40 head locations were screened. Only
   the contexts and independently assigned contrasts are prospective.
   Historical diagnostics can explain choices but supply no thresholds.
2. **Synthetic.** Public hand-solvable fixtures and intentional faults
   exercise mathematics, evidence and decision code. They never enter
   estimated network error maxima.
3. **Development.** Debug and benchmark only on separately labelled,
   permanently retired cases. Include adverse and abandoned attempts in
   an input-hash registry. No developer access to unseen outcomes.
4. **Calibration.** Lock the implementation, generator, group definitions,
   reference budgets, floors, both kinds of ceiling, controls and resource rules first.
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

**Custody gate before calibration.** The custodian and reviewer must
demonstrate the boundary on dummy files. On the proposed workstation
use a custodian-controlled unprivileged account separate from development,
private directories (0700), files (0600) and a sealed runner without
developer access. Keep secrets out of arguments, shared caches and logs.
Have a separate witness retain a timestamped commitment before calibration,
the sealed inventory digest before launch and an append-only sequence of
signed launch, access, interruption and closure records outside the
runner's control. Reconcile time order, identities and hash links.
Test denied developer reads, premature disclosure and a deleted log entry.
Document administrator, backup and debugger access. A privileged owner
can bypass local permissions. Require explicit review of who is trusted
and separation of those privileges from the blinded developer, or use
independently administered execution. Unverifiable separation blocks
prospective use. A local digest alone cannot establish blinding.

## 3. Proposed case construction

Use the [locked stories260K files](../reference/weights.lock.json).
One split of P or F has six contexts, one each of `distinct` and
`alternate` at $T=4,8,16$. S proposes two fresh length-8 confirmation
contexts. Its two-context calibration example is for costing pending
the allocation gate in §6. These short synthetic probes stress changing and repeated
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
  every branch in that context, irrespective of rank. In F the selection
  rule never consults pilot rankings. An accidental match of a pair of
  IDs on a new context is possible. Record it without redrawing.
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
In C also run two **active writes** at $k=8$ with a zero direction at
each precision on the first context of every split and execution. Use
both signs, PRE add-zero for P/S and unit MIX scale at the zero anchor
for F. Require a write receipt, numerical equality to the anchor and
zero difference at every site. A second unedited run cannot test this
input path. Exclude these six extra endpoints from gain and sign denominators.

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
  position require numerical zero JVP (either zero sign) and unchanged
  within-path primals under the injection. Require bit equality, including
  zero signs, for same-path repeats.
  Check every fixed weight and shape, duplicate boundary, dose, owner,
  valid key count, attention mass, tangent row sum, finiteness and event
  identity. No structural zeros may be imputed from missing evidence.
- Independently check A–B, A–C and B–C on each anchor and every valid
  tangent scalar of each nonzero direction. Check the §3 zero controls
  against exact zero on each scheduled path. Retain all logits and the
  signed margin slope separately.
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

Use the same closed byte layout for C requests and site payloads.
The 11-byte header is ASCII `DYI1` (input) or `DYO1` (output), then
unsigned little-endian `u16 p, u8 kind, u32 count`. No padding or trailing
bytes. One input frame per endpoint, bound to the independent manifest
of IDs, cut, direction, anchor, signed offset and owner. Kind 0 has no
scalars (unedited anchor), 1 has 64 PRE additions $t v_i$ in channel
order, 2 has one MIX factor $1-(\alpha+t)$ including at $t=0$.
Output kind 3 has $7220T+40T(T+1)$ valid site scalars in site-ID then
C-index order, skipping masked keys. For a write also store kinds 4 and 5
(before and after). Both have 64 components for PRE or 8 for MIX.

Each scalar is `u8 sign, i64 e, uint_p M`, little-endian, two's-complement
exponent, exactly $9+p/8$ bytes. Value $(-1)^{\rm sign}M2^e$, sign 0
or 1. For nonzero $M$ require its top bit. For zero require $e=0$,
preserving output sign. Use positive zero for requested zeros except
signed-zero fixtures. Check $-65536\le e\le65536$ before any shift,
absolute value or exponent arithmetic. Check precision, kind, expected
count and length against the sealed request before allocation. Allow only
160, 256 and 384 bits (also 200 for development parity). Pin MPFR
`emin=-1073741823` and `emax=1073741823` separately from the wire limit.
Record `mpfr_signbit`, special-case `mpfr_zero_p` and otherwise store
`mpz_abs` of the signed integer from `mpfr_get_z_2exp`. Never encode the
raw zero exponent. An out-of-format finite result blocks C. A malformed
completed frame is an integrity fault.

Propose a rectangular grid, no adaptation. At each
$p\in\lbrace 160,256,384\rbrace$ bits evaluate the anchor and both signs of
$h_k=2^{-(8+4k)}$, $k=0,\ldots,8$, for every nonzero direction. Use
the separate zero schedule in §3. With $Y_p(t)$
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
Require exact import by integer and power of two. Independently rebuild
each input from the case definition, never via FP64. For PRE require
exact displacement construction and addition (zero MPFR ternary returns).
For scale the factor must be exact and the product correctly rounded from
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

**Precision and step are separate gates.** Apply the loss functions in
§5 at matched steps, with the finer result as comparator. Require every
160 to 256 change within $H_{12}$ and every 256 to 384 change within
$H_{23}$, separately for anchors, endpoints, one-sided increments,
central quotients and required derived outputs on their scheduled grid.
For fixed finite evaluations check precision only. For each quantity
derived from central estimates also require the 384-bit change from
$k=7$ to 8 within its step allowance $S$ in each applicable loss.
All caps are independent of observed calibration discrepancies.

Additionally for **each** tangent scalar, including the margin slope,
let $N=\max_{k=6,7,8}|D_{384,k}-D_{256,k}|$ and
$d_i=|D_{384,i}-D_{384,i-1}|$ for $i=6,7,8$. With $S$ its absolute
step cap, require $d_8\le S$ and either

$$
d_8\le d_7/16+8N
\quad\text{or}\quad
\left(\max(d_7,d_8)\le S/256\quad\text{and}\quad d_8\le d_6/256+8N\right).
$$

Reducing $h$ sixteenfold gives 256-fold decay of a leading quadratic
error. The second branch handles a cancelled $d_7$ only deep inside the
budget with a longer comparison. Record the branch and all earlier
ratios including reversals. Coarse precision loss cannot enlarge either
allowance. Even exact grid agreement cannot certify a derivative. For
example $t\prod_{k=0}^8(1-t^2/h_k^2)$ vanishes at every sampled point
including zero yet has derivative one at zero. A failed
convergence check leaves the C comparison blocked. Preserve separately
any demonstrated A–B or analytic contradiction. Do not choose a better
step, increase precision or drop a difficult coordinate during confirmation.

## 5. Deriving limits without confirmation data

This is a deterministic **proposal**, not a table of numerical tolerances.
All factors, grids, controls and grouping below are policy choices for
review before calibration. They have no confidence-level interpretation.

### Groups and losses

Index each loss by allocation, observable, primal/tangent role, layer
or prefix depth (global where absent), and comparison. Separate A–B,
A–C and B–C, and isolate B-push versus B-pull from A-push versus B-pull
at every probe. Keep per-path identities separate. Only pool scheduled
lengths, cases and seeds within these cells. Keep every comparison.
Reference caps are keyed to the C quantity and loss, common to both C
comparisons. No borrowing between cells with insufficient data.

| Group | Losses and mandatory extras |
|---|---|
| Each primal site, each tangent site | Maximum absolute and mixed element error, plus full valid array 2-norm error. Require all three. No averaging away an isolated defect. |
| `post5.last`, `logits.last`, `margin.last` | Last-row block-4 POST (depth 5, 64 entries), logits (512) and signed margin. Separate primal, tangent and C increment records. Use the three array losses or scalar absolute and mixed losses. |
| Attention mass, tangent mass, shift invariance | Absolute mass residuals to 1 and 0 per valid row. For shift use the largest absolute output of the unit-shift push defined below. Keep sums of magnitudes too. |
| Each POST duality residual, margin duality | Separate absolute and mixed losses. Record both contractions and constituent values. Duality uses the B pullback contraction as comparator. |
| Residual length, local gain, cumulative gain | Separate absolute and mixed losses, plus ratio and threshold guards in §6. Relative gains are descriptive unless separately sealed. |
| Matrix columns, direct action, product consistency | Element losses and Frobenius discrepancy per matrix, Euclidean discrepancy per action. Compare ordered product and off-basis push separately. |
| Singular values, solver residuals, orthogonality, condition, entropy rank, projectors | Absolute spectrum error by index and common worst error, reconstruction and triplet norms, both orthogonality norms. Independent scalar or projector allowances only for predeclared, resolved outputs. |
| F effects, predicted changes, remainders, slope differences and improvement $L$ | Distinct absolute and mixed losses, all from within-path contrasts. Compare predictions **across evaluators** here. Prediction versus observation is a scientific test in §6. |

For a candidate entry $a$ and comparator $c$, take
$L_a=|a-c|$ and $L_m=|a-c|/(s+|c|)$ with $s$ one unit of the
named observable in the sealed coordinates. For arrays also take
$L_n=\Vert a-c\Vert_2$ over all valid entries of that cell in the
context and direction. Matrix 2-norm of the flattened entries means
Frobenius here.
Use B as comparator for A–B, and C for the two C comparisons. For
invariants use the known answer. Pure relative errors are descriptive
only beyond the absolute resolution floor. A conditioning estimate may
explain a discrepancy, never relax a limit.

For the shift control inject $\dot z=\mathbf 1$ **locally** over the
valid keys in each A and B anchor row. Retain the actual push and grade
$L_{\rm shift}=\max_i|\dot p_i|$ against zero, per path. Also recompute
$\max_i|p_i(1-\sum_j p_j)|$ exactly on its recorded probabilities as a
mass diagnostic. A rounded dot or library rule may differ from this
algebraic prediction. A mass-only check would miss a faulty push.

Use exact dyadic absolute comparisons where possible, cross-multiply
mixed limits and compare squared norms by exact accumulation for audit.
For other reductions freeze the algorithms and precision, including a
separate higher-precision recheck. If reduction uncertainty straddles a
boundary, withhold that decision. Keep maximum absolute error, maximum
signed threshold excess, counts, coordinates and first divergence.
Break ties within a site by valid C order and across sites by physical
event order. Compare unrounded records. Equality at a limit is allowed.

### Calibration algorithm

1. **Before calibration** freeze a budget sheet per group and loss.
   Classify structural identities (e.g. unchanged embeddings and legal
   zero tangents) by proof or contract. Only these use exact equality.
   For every computed loss require a justified positive dyadic floor
   $F_0$ for resolution, even if a small panel might give zero error.
   Record the units, scale, sources and two independent upper limits.
   - A numerical reviewer sets $B^{\rm num}$ for implementation accuracy
     from a separate error analysis, e.g. reduction lengths, unit
     roundoff, input scales, cancellation and propagation through the
     specified operations, challenged on analytic and retired fixtures.
     Account for both paths and uncertainty in reference reductions.
     A forward-trace ceiling or candidate's observed worst error is
     insufficient. Justify $F_0$ from the rounding resolution at the
     stated scale, independently of measured panel errors.
   - The experiment owner sets $B^{\rm sci}$ from the smallest useful
     effect and the required positive and negative controls. A number
     can be scientifically useful yet implausibly inaccurate for FP64.
     Document both rationales separately. Missing support blocks the round.
2. Freeze $H_{12},H_{23},S$ from independent reference analysis and
   step and precision fixtures, in the same losses, plus a cap $R_{\rm red}$ on
   independent reduction or solver drift. Require $0<H_{23}<H_{12}$
   where precision is assessed. Require $S>0$ for step tests and
   $8H_{23}\le S/256$ for the scalar shape check in §4. Enforce
   $H_{23}+S+R_{\rm red}\le F_0/8$ where applicable. Omit only inapplicable terms,
   e.g. $S$ for anchors, both precision terms for B-internal duality,
   $R_{\rm red}$ for exact reductions. A required term cannot be omitted for lack
   of evidence. Apply the shared C budget against **both** comparison
   floors. C-only endpoints and increments use dedicated precision
   caps in the corresponding primal units, checked against the primal
   floors. On a Taylor increment also require twice its fine precision
   cap to be at most $h_k/8$ times the smaller matching tangent floor,
   so noisy increments cannot hide a first-order residual. These
   C-only diagnostics have no fitted $M$ or $T$. Recompute
   derived C measurements at matched grid cells on their resolved
   domains. No budget depends on either split's maxima.
3. Exercise exact fixtures, then collect all calibration cases and one
   fresh repeat. Reconcile coverage, process receipts, structure and
   arithmetic status. Require §4 and every applicable budget before using
   a reference. Preserve ineligible comparisons and the reason. Never
   drop a hard case to obtain a seal. A failed reference check blocks
   that comparison, without excusing an independently established fault.
4. For each computed comparison loss let $M$ be the maximum discrepancy across
   the complete eligible calibration cell, including the worst case.
   Set $T=Q(\max(F_0,2M))$, where $Q$ rounds upward to the least power
   of two at least as large as its positive argument. Require
   $T\le\min(B^{\rm num},B^{\rm sci})$. The factor two is a reviewable
   guard, with no confidence interpretation. Neither step changes nor
   precision changes set $T$. Reject an excessive table. No clipping,
   enlarging budgets, rebinning or substituting another group's value.
5. Test the candidate table on correct and damaged synthetic controls
   and on separately labelled mutant copies of the calibration inputs.
   Predeclare mutations, exposed cells, expected detection stage and
   required coverage before calibration. Include an unintended FP32
   intermediate and omitted RMS epsilon on ordinary nonzero activations.
   Require a measured excess in the targeted comparison for each
   numerical mutant, including subtle faults, and a just-over-limit
   check. Exercise paired B-push and B-pull faults that preserve their
   mutual agreement but disagree with A or C. A crash or unrelated
   failure cannot satisfy the test. Mutants never
   enter $M$. A surviving required mutant or missing mandatory coverage
   prevents sealing.
6. Independently reconstruct every limit and decision. Seal the budget
   sheet, evidence, maxima and their coordinates, table and rules before
   confirmation. Apply the same reference gates and every pair's own
   $T$ unchanged to confirmation. A verified excess defeats its gate.
   Missing optional derived limits bar those claims. Identify all optional
   outputs before release.

Apply the algorithm in dependency order. Lock array and readout limits
first, test Taylor predictions, then derive length and matrix budgets,
then ratios and subspaces. Determine eligibility from prerequisite gates
before grading the derived error. Include all ineligible rows in coverage.
A failed mandatory gate requires a new reviewed round.

### Taylor cross-check

For both A and B derivatives $d$ and each sign use C's lossless
384-bit primals to compute

$$
r_k^\pm=\Vert Y(\pm h_k)-Y(0)\mp h_k d\Vert_2 .
$$

Test `post5.last`, `logits.last` and `margin.last` separately, under
their own §5 groups. Use absolute value for the margin. For each of A
and B take the matching A–C or B–C tangent norm limit $T_n$ (absolute
slope limit $T_a$ for the margin). Require both precision gates on each
endpoint and signed increment first. Set $n_k$ to $h_k$ times that tangent
limit plus twice the **256 to 384** change of the one-sided increment
in the same norm. Retain all steps and both signs. For each pair starting
at $k=0,\ldots,4$ evaluate

$$
r_{k+1}^\pm\le n_{k+1}+(r_k^\pm+n_k)/16^{3/2}.
$$

A quadratic term decreases by 256, a linear error by 16. Require the
inequality at $k=2,3,4$ on every output and both signs. A resolved
violation falsifies this finite-scale check even if a coarser pair looks
good. The larger steps $k=0,1$ are diagnostic for departures from the
local regime and may supply rate evidence. Show all five pairs.

Count rate evidence only where both residuals exceed their respective
$n$ and the inequality holds. For each path and nonzero direction
require at least one such pair on POST or logits, with one exception.
If **all** three outputs on **both** signs lie within noise at steps
2 through 5, permit pointwise qualification without a rate claim,
provided all direct comparisons hold and the nonlinear and wrong-slope
fixtures discriminate under the table. Mark this case floor-limited.
Never infer exact affinity from it. Otherwise missing rate evidence
blocks the check. Require known affine controls within noise and verify
the polynomial's analytic rate separately. The
[Taylor test](DYN-001A-SOURCES.md#differentiation-and-verification)
uses one-sided increments, independently of the central quotient.

## 6. Decisions on the sealed panel

After checking all separate pair limits, use their maximum for the
corresponding resolution radius only. For a scalar $z$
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
an incomplete run. Publish verified contradictions even with missing work
**within the same eligible scope**. Apply §8 prerequisites first.

### D1 · Can a specified direction be measured?

Require all six P contexts, both unit directions each, the §3 zero controls
in A, B and C, all specified sites, three pairwise comparisons, all probe pulls,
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

For D2 and D4d use the *same* raw perturbation in a diagnostic norm
$\Vert W x\Vert_2$ with diagonal $W$ equal to 2 on even channels and
1 on odd channels at **every** boundary. Normalise by the seed's own
weighted norm. For D4o recompute singular values of $W M W^{-1}$
for all prefixes. A changed answer challenges metric robustness.
These diagnostics never change the primary Euclidean decision. Numerical
claims about them would require their own calibration groups.

### D3 · What does the complete conditional spectrum resolve?

**Before allocating S**, the numerical lead must justify and freeze
calibration coverage on retired examples, including early and late
columns, both families, narrow gaps and unresolved tails. Two contexts
are a costing unit, insufficient by themselves to establish coverage.
For additional pairs append a predeclared replicate number to the S
calibration split identifier in §3. The resource owner must demonstrate
bounded start-up, RSS, storage and independent recheck at that size
including repeats and failure reserves. Absent either review, defer S.
Keep the full 22-site D1 requirement on every column. A POST-only
study would need a narrower, separately reviewed claim.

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
losses, $b$ and solver diagnostics separately. Use absolute losses to
zero for $b$ and residual norms. For each sorted singular
value enlarge the across-path range by radius equal to the largest of
the spectral absolute allowances and $T_{M,F}+2T_b$, where $T_{M,F}$
is the matrix discrepancy allowance and $T_b$ the absolute allowance
on $b$. Use the maximum applicable allowances here after grading each
pair and solver separately. Never expand a pass limit using this radius. It limits what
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
  maximum at $1/e$, then exponentiate the summed extremes. Intersect
  with $[1,64]$ for a nonzero map. An empty intersection requires an
  arithmetic recheck. Withhold a point interpretation if the resulting
  range exceeds the sealed useful width.
  Report the uncertain tail mass. Never delete small singular values.
- For subspaces merge adjacent overlapping singular ranges transitively.
  Use only clusters separated on both available sides. Compare equal-index
  left and right projectors in Frobenius norm across paths, including
  higher-precision solves. Form them from the nearest orthogonal polar
  factors of the full computed bases and recheck at increased precision.
  Also require the sensitivity test below.
  Give no individual direction inside a multi-index cluster.
  Condition, entropy and subspace comparisons need their own usable
  calibration examples and limits. If absent, keep the arrays and mark
  the derived claim unavailable. A missing required matrix or failed
  residual check defeats spectrum qualification.
- Check coordinate-rescaling and equal-spectrum transpose controls.
  A correct spectrum can coexist with a wrong orientation. Alignment
  between successive **local** maps and their commutators remains a
  separate extension.

**Gap sensitivity.** For a proper cluster of size $r$ take the smallest
raw boundary gap $g$ over the compared spectra. Let $\rho$ be the common
maximum radius used above, covering matrix and both solver allowances.
In addition to disjoint cluster ranges require $g>\rho$ and

$$
\frac{2\sqrt r\,\rho}{g-\rho}\le J_r .
$$

The numerical reviewer must justify a useful projector tolerance
$0<J_r<1$ before calibration. Require actual left and right projector
losses within both their table limits and this tolerance. Otherwise
withhold orientation, including a claimed isolated vector ($r=1$).
The whole space gives no directional information.

This conservative [Wedin-type test](DYN-001A-SOURCES.md#finite-operators)
concerns the matrices reconstructed with orthogonal factors. For a
change $E$ of operator norm at most $\rho$, project the new singular
equations for each inside index onto each old outside pair. The two
overlaps solve a symmetric two-by-two system with diagonal $\sigma'_i$
and off-diagonal $-\sigma_j$. Its least singular value is at least
$g-\rho$ by Weyl. The two projected right sides from $E v'_i$ and
$E^T u'_i$ have combined squared norm at most $2\rho^2$ per inside
index, summed over outside indices. A projector's squared Frobenius
change is twice its squared outside overlap. This gives the bound
above. It cannot control errors common to all input matrices.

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

Use six fresh F contexts for a targeted follow-up at the previously
screened block 0 head 3. No unseen-head or all-head inference.
Qualify the parameter derivatives at both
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

**Simultaneous query, key and value fixture.** A constant query cannot
expose a dropped query derivative. Use eight channels per head and pad
the following two active entries with six zeros. Let $q=(1,1)$,
$k_0=(1,0)$, $k_1=(0,1)$, $v_0=0$, $v_1=(4,2)$. Push
$\dot q=(2,0)$, $\dot k_1=(0,3)$, $\dot v_1=(1,-1)$ with the prefix
fixed. At the tie the score difference varies by $1/\sqrt8$, so

$$
\dot u=(1/2,-1/2)+(1,1/2)/\sqrt8 .
$$

Delete each term and the prefix separately. All four wrong answers
must be distinguished. Equal values hide both score paths. Equal keys
hide the query path. Check those blind controls too.

**Decision fixtures.** Require the [review counterexamples](DYN-001A.md#review-dispositions)
in both comparator and verifier tests with synthetic budgets only.
Include a coarse precision failure despite an acceptable final change,
a cancelled penultimate change, a zero-error computed group, and a
utility-compliant fault exceeding the numerical ceiling. Require a
within-B duality fault to fail even when below the cross-path allowance.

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

Require one explicit `--scope` and no combined exit. Require `--gate`
for `qualification` only and forbid it elsewhere. Invalid arguments
return 2. Record scope, gate, prerequisite decisions,
coverage, reasons and exit in separate records.

| Scope | Within-scope decision | Required qualification |
|---|---|---|
| `inventory` | File and record coverage only | None |
| `engineering` | Development contract and fixture outcomes | None |
| `qualification` | Selected instrument gate only | See gate order below |
| `D2`, `D4d` | Each named scientific prediction separately | `P.gains` |
| `D3`, `D4o` | Each named scientific prediction separately | `S.spectra` |
| `D5` | Smallest-dose prediction | `F.effects` |

Gate order is `P.D1` first, then `P.gains`, `S.D1` or `F.D1`.
`S.spectra` requires `S.D1` and `F.effects` requires `F.D1`. Require
all ancestors. Reconstruct them from the bound evidence. D4 requires
qualified measurements regardless of the truth of D2 or D3.

After integrity (4) and operational (2) checks, a failed, missing or
incomplete prerequisite **withholds** the dependent verdict and returns
3. Within an eligible scope use 1 for a measured contradiction, 3 for
remaining incompleteness or an unresolved required decision, otherwise
0, in that order. Thus incomplete or failed D1 plus an adverse D2 or
D5 observation gives 3 in that hypothesis scope. A qualified instrument
can return 0 for qualification and 1 for a disconfirmed hypothesis.
Never convert a scientific negative into an engineering fault.
In particular a nonfinite measurement violates the instrument gate
that requires finiteness. It cannot itself refute a dependent hypothesis.

| Exit | Meaning for the declared verifier scope |
|---|---|
| 0 | All required checks in that scope succeeded. A successful inventory is inventory only. |
| 1 | A valid measured contradiction in an eligible engineering, qualification or hypothesis scope, even with other rows incomplete in that scope. |
| 2 | Operational or internal failure, e.g. bad CLI, missing requested root, execution exception, unexpected verifier or output serialisation error. |
| 3 | Blocked or incomplete with no measured contradiction, including interrupted work, unqualified reference, absent necessary coverage or an unresolved required decision. |
| 4 | Integrity fault, e.g. malformed evidence, missing bytes from a declared completed branch, hash, domain, schema, decision or receipt contradiction. |

Distinguish a missing scheduled receipt (3) from a falsely claimed,
inconsistent or damaged completed set (4). Preserve cause-specific status
for every gate. If evidence integrity cannot be established, exit 4.
If the checker itself cannot complete reliably, exit 2. On trustworthy
results in an eligible scope precedence is 1, then 3, then 0. Keep native status codes in their
own namespace. A captured nonfinite output or forbidden arithmetic flag
under a valid profile violates the finite-output requirement (1).
An unsupported environment before measurement blocks it. Do not map
arbitrary exceptions to a scientific failure. Never swallow an interrupt.
Recheck a stopped run in inventory mode first. Report engineering,
qualification and each hypothesis under named scopes so that a negative
scientific result cannot be misreported as a failed program.

### Freeze checklist

Before calibration, sign off the panel policy, approved scopes and gate
graph, calibration identities, exclusion list, custody rehearsal, hidden
seed commitment, precision, step and solver budgets, floors, both ceilings,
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
