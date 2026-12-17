# NOETOME-DYN-001A · Discrete computational dynamics

**DESIGN READY** for a bounded development instrument, subject to targeted
independent [re-audit](#review-dispositions) and separate authorisation.
No derivative has been qualified. No confirmation has been run.
The [protocol](DYN-001-PROTOCOL-DRAFT.md) is a **draft**.

[Implementation handoff](DYN-001B-HANDOFF.md) · [Annotated sources](DYN-001A-SOURCES.md) · [Design record](../results/dyn-001a/design.json)

## Recommendation

Start with one question. If we add a specified infinitesimal vector to
the **last row entering block 0**, can three materially different calculations
agree on its effect at every observed boundary, down to a fixed logit margin?

This is a 64-input problem with a real prefix. Each attention head can still
move probability between the current key and earlier keys. Causality makes
this a closed experiment through all five blocks. It also gives a sharp
control. Remove the prefix and the derivative of a one-key softmax is
identically zero, even if the input activation came from a long story.

Use the existing native FP64 forward trace as immutable input to a **separate
C forward-mode evaluator**. Check it against a full-sequence PyTorch graph
and against step- and precision-refined MPFR evaluations of the *primal*
equations. The first deliverable is an auditable directional measurement,
including cases where the instrument cannot resolve a sign. For a single
margin gradient with respect to 64 inputs, one reverse AD sweep would
suffice. The reason to pay for this
design is to localise disagreement, test the native trajectory and expose
the limits of observation.

Qualify that capability before interpreting gains. Construct 64 columns and use a
direct SVD only for a small, named map. Test for intermediate growth of the
**same** direction separately from contraction of **all** directions. Defer
precision-profile comparisons, higher derivatives, numerical corrections and
larger state spaces. A five-block input-output computation gives no evidence
of a continuous flow, attractor or bifurcation.

## 1. What is inherited

Base [`e20dc046a32a685aa4cf40254e2ca9e3f67815d7`](https://github.com/noctem-o/noetome/commit/e20dc046a32a685aa4cf40254e2ca9e3f67815d7)
descends from integrated Phase I `06a92be3c220bfe614cb490b71c733d2b350ad38`.
The intervening changes concern documentation, citation, figures and their
tooling. The computational sources and compact results are unchanged.
This review checked the pinned records, source and synthetic verifier fixtures.
It did not re-execute C1 or reconstruct its private archive.

| Historical question | Recorded disposition and boundary |
|---|---|
| [Founding portable strict acceptance](ACCEPTANCE.md) | **FAIL**. Matching upstream binary32 and staying within the v1 FP64 limits were simultaneous requirements. Strict reproduced R1 on 162/162 C1 bases yet breached v1 3,009 times across C1. Phase64 also failed v1 and remains diagnostic. |
| [Native FP64 versus R2](../results/001d/audit.json) | **PASS** within frozen C1 scope, 267 trajectories, 2,883,531,800 valid entries. R2 loads named PyTorch tensors but computes in NumPy. It is not an AD path. |
| [Both FP64 paths versus MPFR and precision convergence](001D.md) | **PASS** within scope, 118 trajectories at 200 and 256 bits. Observed agreement under [C1](001C-PROTOCOL.md) gives no bound on a difference quotient or Jacobian. |
| [Complete binary32 sign recovery](001E.md) | **FAIL** for both strict and Phase64, 53/82 FP64-resolved signals out of 84 treatments. The 001D figure of 53/70 predates the repair of requested versus realised dose reporting. |
| [Joint and coarse signs](../results/001f/integration.json) | **PASS** within scope, 53/53 jointly resolved and 48/48 coarse. Retain the 29 binary32 abstentions. |
| [Replay and distributional comparisons](RESEARCH-STATUS.md) | **PASS** only on their original tasks. Checked V suffix replay supplies no general continuation or derivative cache. |
| Founding archive and fresh [directly encoded native trial](NATIVE.md) | Both **BLOCKED**. The isolated historical guest dot product is separate from the ordinary native C forward engine. |
| General continuation and continuous dynamics | **UNTESTED**. The [roadmap](../ROADMAP.md) now places *discrete* dynamics first. |

[001F](001F.md) supersedes the earlier verifier wording. The final R3-01 fix
was author-verified. The earlier independent review covered its predecessor.
Of 5,874 C1 branch-site combinations, 3,129 lack reconstructable intermediate
arrays. Of 3,633 repeat digests, 2,086 reconcile only to records on logits-only
branches. See [assurance levels](REPRODUCIBILITY.md) and
[the verifier](../metrology/recheck.py). A digest cannot restore an array.

| Readiness condition | Consequence here |
|---|---|
| Discriminating exits | Preserve 0 scoped success, 1 measured failure, 2 operational/internal error, 3 blocked/incomplete, 4 integrity fault. Retest mixed states, archive decoding and serialisation. Native ABI return values have different meanings. |
| Complete sites | Retain every valid coordinate of every claimed primal, tangent and reference endpoint. Initial qualification takes all 22 sites. A peak, hash or selected row cannot carry a wider claim. |
| Reconciled processes | Recompute archive digests independently and reconcile every scheduled process, case and path before setting `coverage.repeat_corroboration.per_process_receipts_reconciled`. Separate reconstruction from fresh reproduction. |
| Derivative-specific decisions | Separate comparisons for primals, array tangents, projections, slopes, gains, matrices, spectra, subspaces and finite predictions. No [C1 limit](../metrology/plan.py) or pilot diagnostic becomes a derivative gate. |

## 2. What the engine computes

[Layout](../noetome/model.py) · [model lock](../reference/weights.lock.json) ·
[constants](../src/core.h) · [weight view and schedule](../src/core.c) ·
[build](../Makefile) · [events](TRACE.md)

The seven signed little-endian header words are `64,172,5,8,4,512,512`.
The 264,128 binary32 payload words contain 260,032 learned values and two
unused 512 × 4 trigonometric tables. With column vectors and output rows
first, the tied embedding/classifier is 512 × 64. Each block has two
64-vectors of RMS gains, Q and O of shape 64 × 64, K and V of shape 32 × 64,
W1 and W3 of shape 172 × 64, and W2 of shape 64 × 172. There is a final
64-vector of gains. Thus `512×64 + 5×(128 + 12288 + 33024) + 64 = 260032`.
There are no biases, dropout, generated tokens or learned positional
additions in this pass. Supply 1–512 explicit IDs in 0–511. BOS is optional
at the engine boundary.

The following order matters even where two formulas agree over the reals.
Indices are zero based. The numbers refer to [stored sites](../noetome/trace.py).

1. `nt_run` allocates a fresh zeroed K/V store. For each **position** in
   order, copy the embedding (0) and generate four cosine/sine pairs once.
   Then traverse blocks 0 through 4 for that position.
2. In `block`, edit PRE if scheduled and save (1). Apply attention RMS (2).
   Project Q, K, V in that order (3, 4, 5). K and V go into the current
   cache row. Edit V before saving it. Rotate Q then K in adjacent pairs
   in place (6, 7). The cache now holds rotated K and unrotated V.
3. In `attention`, for each query head in order use integer group `h/2`.
   Compute scaled dots over keys 0 through the current position (8).
   `nt_softmax` keeps the first maximum by strict greater-than, overwrites
   the row with shifted exponentials while summing in ascending order, then
   divides (9). For each channel accumulate over keys in ascending order.
   Apply any MIX write before saving this head (10). Events 8–10 interleave
   **per head**. No future score is evaluated.
4. Project the concatenated mixes with O (11), add the input (12), copy
   the same boundary again (13), apply the second RMS (14), then W1
   and W3 (15, 16). Form `s = 1/(1+exp(-a))` and `(a*s)*b` (17).
   Apply W2 (18) and add the attention residual (19). The next PRE has
   its own write opportunity.
5. After block 4 apply the final RMS (20) and the tied output matrix
   (21) before advancing position. All logits are returned. A readout
   selects from them. A margin is a derived statistic.

Normal builds sum scalar dots from zero in ascending index order with
separate products and adds. RMS forms the reciprocal square root and
evaluates `gain*(factor*x)`. The build disables reassociation and contraction.
Strict uses binary32 with `powf`, `cosf`, `sinf`, `sqrtf` and `expf`.
[Phase64](../experiments/phase64.patch) computes phases in double and
casts the pairs before binary32 rotation. Native FP64 widens the checkpoint
exactly and uses binary64 throughout. Test faults and the reversed-dot
experiment are separate builds. The [suffix experiment](../src/suffix.c)
is restricted to V edits and float. It is unnecessary for this design.

## 3. State, trajectory and cut

### Two clocks

At depth $l$, let $X_l=(x_{l,0},\ldots,x_{l,T-1})$ stack the 64-vectors
in position-major, then channel order. $X_0$ starts at embedding lookup.
For the unedited network $X_{l+1}=F_l(X_l)$ on $\mathbb R^{64T}$, ending
at **POST**, before final RMS. $F_l$ includes both residual additions.
Fix the checkpoint, IDs, length, positions, mask, head assignment and
observation/readout rules. A trajectory means this particular collection
of mutually consistent activations through the graph. Tangents are velocities
of continuous activation paths at a named cut along that trajectory. Token
IDs, ranking, block index and position have no derivatives here.

The depth map is closed because all K/V rows needed by that layer can be
recomputed from $X_l$. This layer-major view is a topological reordering
of the real dependency graph. It does not prescribe the order of scalar
operations. In the native token-major view the state **between tokens** is
the position counter and all completed rotated K and V rows at all depths,
with the next token supplied externally. Within a token add the live residual,
block index, current writes and any live scratch operands at the chosen
cut. For a perturbed prefix, the cache and its tangents must follow the
perturbation. Holding a changed cache fixed defines another experiment.

Write $E_t$ for insertion into row $t$ and $P_t=E_t^T$ for extraction.
For a real trajectory,

$$
J_l=DF_l(X_l),\qquad
\Phi_{b:a}=J_{b-1}\cdots J_a,\qquad
\Phi_{a:a}=I .
$$

Every $J_l$ is block lower triangular in position. Row $t$ uses its own
residual and rows $s\le t$ only. The property survives composition.
A projected response $P_u\Phi_{b:a}E_t$ is zero for $u<t$. For $u>t$ it
sums paths through intermediate rows. Inserting $E_uP_u$ at every layer
generally deletes paths. For example, two scalar-row matrices
`[[1,0],[3,1]]` then `[[2,0],[5,2]]` have cross-response `5+2×3=11`.

### Why 64 coordinates suffice here

Let $f=T-1$. Vary only $x_{a,f}$, making the preceding computation and
every earlier row constant. By induction all earlier rows remain unchanged
at every later depth, even for finite edits. For block $l$ define $C_l$
as just its earlier rotated keys and values, for that trajectory. The
conditional block $B_l(x\mid C_l,f)$ recomputes the current Q, **K and V**
and attends to the full prefix including itself. Then

$$
A_l=P_f J_l E_f,\qquad
P_f\Phi_{b:a}E_f=A_{b-1}\cdots A_a=:M_{b:a}.
$$

Indeed $J_l E_f=E_f A_l$. The current K/V must never enter $C_l$.
The 64-dimensional slice is invariant for tangents supported on the
final row. Its singular values describe one diagonal block. Even at an
earlier position the diagonal response back to *that same position*
has this product form by triangularity, but the outgoing tangent generally
also populates later positions. The whole perturbation then needs the
suffix or full state. A variable prefix, a variable donor and free-standing
cache coordinates each require a new domain.

A MIX or V intervention starts **inside** a block. It needs an insertion
operator and the other live paths. For example, a MIX-only change with
the skip input fixed first passes through the corresponding eight columns
of O, then the feed-forward residual map. It cannot be represented by
putting the mix into a 64-channel PRE map. A MIX write cannot change its
own layer's K/V or later rows at that layer. A V write at $s$ supplies the
value seen by two heads at every $t\ge s$ without changing their scores
there. A PRE change can affect that row's skip, query, key and value and
later queries' use of that key and value. Higher layers propagate the
resulting residuals. Structural paths permit, but do not ensure, a
nonzero signal after multiplication and cancellation.

For D1 the cut is `residual.pre[final,0,:]` with an additive path
$x(\alpha)=x+\alpha v$. The length-64 seed $v$ is a unit vector in
checkpoint coordinates. One unit of $\alpha$ is one residual unit.
Embedding tangent is zero, PRE tangent is $v$, and the direction enters
**both** branches. The unedited PRE value is read once, with no imported
continuation. Every evaluator constructs its own trajectory from the
same exact model inputs. Supplying native intermediate arrays to the
independent references would remove one intended test.

### Which derivative

| Object | Meaning and proposed use |
|---|---|
| $F$ over the reals | Exact binary32 weights as real constants, $\epsilon=1/100000$, exact trigonometry, smooth sigmoid and positive softmax denominator on a fixed nonempty causal set. The target is $D F$ and its compositions, including the chosen injection. |
| $F^{(p)}$ | MPFR approximant, precision $p$ per operation. C refines both $p$ and the step. It estimates the smooth derivative without differentiating the evaluation code. |
| $\mathcal L(\hat\tau)$ | Compose specified real local linear rules with coefficients read or reconstructed on a rounded tape $\hat\tau$. A evaluates this surrogate with additional FP64 arithmetic. B uses AD rules on its own rounded graph. A rounded output used as a coefficient need not equal the exact function of its rounded inputs. No single exact real trajectory is asserted for the tape. |
| Rounded secant | Run the actual profile twice. Record requested and realised operands, writes and outputs. Even symmetric requested doses may yield asymmetric or identical state displacements. A secant describes these runs. |
| Machine map | A function on discrete representations and status outcomes. There is no canonical classical derivative on that domain. Extending by input rounding can produce flat cells and jumps. AD through smooth primitives chooses a different abstraction. |

In particular the discrepancy A minus C includes trajectory error, the
choice of local coefficients, tangent roundoff and reference error.
Re-evaluating an individual rule on the same recorded inputs with an
independent formula can narrow the cause. Keep the independent
end-to-end comparison. See [AD pitfalls and verification](DYN-001A-SOURCES.md#differentiation-and-verification).

## 4. Primitive rules

Dots above variables denote differentiation with respect to the chosen
scalar path parameter, written $\dot x$. Every output keeps its
[site axes](TRACE.md) and its own numerical units per unit of that parameter.
Use finite real inputs, fixed learned coefficients and a fixed set of valid
indices. The rules follow by differentiating the pinned equations. The
[forward/reverse calculus](DYN-001A-SOURCES.md#differentiation-and-verification)
applies at this level of abstraction.

### Linear, residual and normalisation paths

- Lookup $x=E[\mathrm{id}]$ has zero input tangent before injection.
  For any projection $y=Wx$, $\dot y=W\dot x$. Reverse accumulation
  sends $\bar y$ to $W^T\bar y$. The same Q, K, V, O and feed-forward
  orientations apply throughout. For $y=x+d(x)$ retain
  $\dot y=\dot x+\dot d$. In reverse, **sum** all contributions at fan-out.
- For each attention, feed-forward and final RMS let $d=64$,
  $r^2=x^Tx/d+\epsilon$, $f_r=1/r$, $y=\gamma\odot x f_r$.
  Differentiating the squared radius gives $\dot r=x^T\dot x/(dr)$ and

$$
\dot y=\gamma\odot f_r\left(\dot x-x f_r^2 \frac{x^T\dot x}{d}\right).
$$

  At zero the action is $\gamma\odot\dot x/\sqrt{\epsilon}$.
  Before learned scaling, radial gain is $\epsilon/r^3$ and any orthogonal
  gain is $1/r$. Thus the radial response can be small and very vulnerable
  to cancellation. Dropping epsilon creates a spurious null direction.
  Nonuniform or zero gains change these conclusions about singular values
  of the scaled map. RMS here subtracts no mean.

### Attention

Use the same fixed rotation on the primal and tangent of Q and K, never V.
Pair $j=0,\ldots,3$ has angle $\theta=t/10^j$ over the reals, since
$10000^{2j/8}=10^j$. With $c=\cos\theta$, $s=\sin\theta$ the pair becomes
$(ac-bs,as+bc)$ and its tangent $(\dot a c-\dot b s,\dot a s+\dot b c)$.
The native phase primitive instead evaluates the reciprocal power and
position product in its profile. Record those coefficients for A.

For head $h$ put $g=\lfloor h/2\rfloor$. For query $t$ let $q$ denote
its rotated query and $k_i,v_i$ the group's rotated keys and raw values
for $0\le i\le t$. With $n=t+1$,

$$
z_i=q^Tk_i/\sqrt8,\qquad
\dot z_i=(\dot q^Tk_i+q^T\dot k_i)/\sqrt8 .
$$

Only $\dot k_t,\dot v_t$ can be nonzero for the D1 final query. **All**
scores can vary through $\dot q$. Reuse one group tangent at both heads.
The VJP adds the two heads' contributions and those of every consuming
query to each shared row. Discarding one consumer is an incorrect adjoint.

For $m=\max z_i$ let $a_i=\exp(z_i-m)$, $p_i=a_i/\sum_j a_j$. For any
differentiable shift, differentiating numerator and denominator cancels
$\dot m$ because $\sum_i p_i=1$. In fact the shifted function equals
the unshifted smooth one for **every** finite shift. That identity proves
differentiability at tied maxima without differentiating a tie breaker.
Accordingly use

$$
\dot p_i=p_i\left(\dot z_i-\sum_j p_j\dot z_j\right),\qquad
u_h=\sum_i p_i v_i,\qquad
\dot u_h=\sum_i (\dot p_i v_i+p_i\dot v_i).
$$

The softmax Jacobian is symmetric. A common score shift has zero action,
a one-key row has $\dot p=0$, and valid $\dot p$ sums to zero in exact
arithmetic. Padding is absent from the domain. Use the shifted primal
and actual recorded $p$ in A, with no hidden renormalisation. Rounded
mass may deviate from one. The same shift test can then leak a small
signal. Compare it and the tangent row sum explicitly. Never propagate
a derivative through a padded negative infinity or use a masked zero
as a valid extremum. Check ties, near ties and rows whose small
probabilities disappear. Shifting prevents exponential overflow for
finite representable differences, but the subtraction itself can overflow,
and underflow can erase a component. See [Blanchard et al.](https://doi.org/10.1093/imanum/draa038).

A useful independent form for the probability term is
$\sum_i p_i (v_i-u_h)\dot z_i$. Constant values make this term vanish.
Conversely a zero value tangent does **not** mean a zero mixed tangent.
Consider scores $(0,z)$ and values $(0,4+z)$ at $z=0$. The mix is 2.
Its derivative is $4/4+1/2=3/2$. Freezing the current value yields 1,
as does dropping the prefix, with different primals. Replacing 4 by 2
makes the correct slope and the no-prefix slope coincide. Keep both tests.

### Gate, readout and writes

Set $b=x+W_O \mathrm{concat}(u_h)$, $u=N_{\rm ff}(b)$,
$a=W_1u$, $c=W_3u$, $s=\sigma(a)$ and $g=a\odot s$. Since
$\sigma'(a)=s\odot(1-s)$,

$$
\dot g=(s+a\odot s\odot(1-s))\odot\dot a,\qquad
x'=b+W_2(g\odot c),\qquad
\dot x'=\dot b+W_2(\dot g\odot c+g\odot\dot c).
$$

Final logits are $y=E N_{\rm final}(x_5)$, with the same projection
and RMS rules. For preassigned distinct logit IDs $(i,j)$ the scalar
$m=y_i-y_j$ has $\dot m=\dot y_i-\dot y_j$ in logit units per dose.
The equivalent contraction by the difference of classifier rows is
a useful cross-check. A change of winning ID is a separate finite event.

A write acts on the selected owner only. Store both sides. For incoming
value $z$, incoming tangent $w$ and variable operand $b$,

| Operation | After write | After tangent | Domain and trap |
|---|---|---|---|
| zero | $0$ | $0$ | Overwrites the incoming direction. Native zero writes positive zero. |
| scale | $bz$ | $bw+\dot b z$ | Scalar $b$. At $b=0$ varying the factor can still give a derivative. Zero sign bits can differ. |
| add | $z+b$ | $w+\dot b$ | Same-width vector. A fixed offset transmits $w$. A tiny addition may round away. |
| replace | $b$ | $\dot b$ | Fixed authenticated donor gives zero. A variable donor needs its own graph and joint input definition. |

Unselected coordinates pass through. These are local rules, not permission
to stack edits. Scale by $1-\alpha$ at a fixed pre-write mix gives
$\dot b=-1$ and source $-z$ even at full removal. Use the **before** vector.
Zero and replacement are discrete choices unless a continuous path through
them is separately defined.

### Cost and discriminating checks

One direction, per row or head as indicated. Work is additional to reading
the primal. B is independent AD and C is high-precision differencing.
These are proposed checks. Exact fixtures test the formulas independently
of both software paths.

| Rule | Work | Main risk | Fixture and reference |
|---|---|---|---|
| Lookup and $r\times d$ linear map, including W2 and classifier | $O(d)$ copy, $O(rd)$ | Wrong tie, orientation, dot cancellation or overflow | Exact asymmetric rectangular dyadic map, basis and transpose probes, named-weight B and reverse-order C |
| Both skips | $O(d)$ each | Lost identity, absorption, wrong skip source | Zero branch and negative identity branch, B chain composition |
| All RMS sites | $O(d)$ | Lost radial correction, wrong gain or epsilon, overflowing squares | Zero, radial, orthogonal and nonuniform gain, exact formula and C |
| Rotation | $O(8)$ per head/group | Sign, pair order, rounded angles | $t=0$, basis pairs and opposite rotation, multiprecision trig and norm check |
| Scores | $O(8n)$ per head | Missing self key, wrong scaling, cancellation | Perturb Q and K separately in a two-key dot, C |
| Softmax | $O(n)$ per head | Ties, saturation, masked entries | Uniform gives $(\dot z-\mathrm{mean}(\dot z))/n$, constant shifts, length one, C and B |
| Grouping and value mix | $O(8n)$ per head, shared storage | Wrong owner, stale V, omitted probability term | Distinct group labels, one shared value impulse yields $p_i\dot v_i$ in each paired head, plus the two-key tests above, full-sequence B |
| SiLU and product | $O(172)$ | Saturation, overflow in exp, missing factor, swapped gates | $a=0$ gives $\dot g=\dot a/2$, $c=0$ isolates the other path, B and C |
| Fixed margin | $O(1)$ after logits | Cancellation or switching the pair | Equal rows and near-equal rows with known contrast, C before export |
| Each write | $O(8)$ or $O(64)$, plus fresh donor if needed | Editing twice, aliased donor, rounded dose | Incoming and operand directions separately, unit scale, scale at zero, zero addition, immutable donor, B and C |

Require nearest-even and gradual underflow, record entry/exit status and
restore the caller separately for each native pass. The [actual guards](../src/core.c#L52-L81)
reject new overflow, invalid and divide-by-zero even if a later result looks
finite. Preserve underflow and inexact flags. Count subnormals and zeros
at exposed sites and compare lost components with higher precision. Sticky
flags cannot locate a fault. Saturation can make $1-s$ round to zero.
A stable alternative gate in B must be identified, never silently substituted
in the native profile. Exceptional or incomplete runs cannot supply an
ordinary smooth comparison.

**Observation budget.** A minimal propagation plot needs the seed, the
five POST vectors and a fixed readout. It cannot distinguish a bad softmax
from a compensating value error. Qualify all 22 [sites](TRACE.md), including
both copies of the skip. Reconstruct and retain in a companion record only
the additional coefficients needed to replay A's linear rules — phase pairs
for rotation, reciprocal RMS factors for the radial term and sigmoid values
for the gate. Recompute them with pinned operations, check the corresponding
saved rotations, RMS outputs and products bitwise. Label them *reconstructed*.
For writes add tangent before/after to identify any killed direction. A
softmax maximum derivative, exp tape and expanded K/V copies add no
independent quantity to this contract.

## 5. Quantities that can support a claim

### Directions, scales and observables

For one fixed interval $[a,b]$ let $u_a=v$ and $u_{l+1}=A_l u_l$.
Use the Euclidean inner product on the **same** ordered residual channels
at every boundary. A sequence Euclidean norm is the Frobenius norm of
the matrix of rows. Store signed arrays before reducing.

| Quantity | Map, coordinates and units | Interpretation |
|---|---|---|
| Site JVP | Inject 64 residual coordinates or one scale parameter into the specified graph. Extract all valid coordinates of the named tensor. | Per residual unit or per unit of removal. Probabilities are dimensionless. A score is in scaled dot-product units. A scalar projection needs a fixed covector. |
| Local directional gain | $g_l=\Vert u_{l+1}\Vert_2/\Vert u_l\Vert_2$ | Dimensionless gain of the **arriving** direction. A newly seeded unit vector at $l$ asks a different question. |
| Cumulative gain | $G_{b:a}(v)=\Vert M_{b:a}v\Vert_2/\Vert v\Vert_2$ | Product of local gains only when all denominators resolve. Compute directly even if ratios are unavailable. |
| Relative gain | $G_{b:a}(v)\Vert x_{a,f}\Vert_2/\Vert x_{b,f}\Vert_2$ | Relative output change per relative input change for this residual pair. Zero state makes a relative interpretation invalid. |
| Observable | $w^T u_b$ for a fixed covector, or $\dot m$ after the readout | Signed change in observable units per input unit. Large residual gain can lie in the kernel of the margin. |
| Worst and least gain | Extremise $G$ on the unit sphere of the specified 64-to-64 map | $\sigma_1$ and $\sigma_{64}$. Separate these from gain on a sampled list. A scale-to-margin response is a scalar slope. |

A zero seed is a control with undefined gain. A resolved input with a
vanishing output may give only an upper limit. If the lower end of the
denominator's resolution range touches zero, withhold the ratio, log gain
and normalised direction. Never add a small constant to make it finite.
Carry such cases in the denominator ledger. Cancellation, including in
$\dot m$, calls for an absolute test, independent of relative agreement.

Euclidean length treats a unit coordinate impulse equally on each channel
and makes exact dyadic directions convenient. RMS divides by $\sqrt d$,
so cancels in equal-width ratios. Neither is a physiological or semantic
scale. For positive definite endpoint metrics $H_a,H_b$ use the singular
values of $H_b^{1/2} M H_a^{-1/2}$. Changing coordinates by $S_l$ changes
the matrix to $S_b M S_a^{-1}$. Transforming the metric contragrediently
preserves the question. Keeping the Euclidean metric under a nonorthogonal
rescaling changes it. For example scaling just the middle coordinate
system by ten can manufacture a tenfold intermediate gain for an identity
chain. Freeze one primary metric. Report a separately specified channel
rescaling as a sensitivity test, never select the most dramatic metric.
A sequence maximum of token RMS values also answers a different question
([attention geometry](DYN-001A-SOURCES.md#transformer-comparisons)).

### Finite-horizon conditioning

Build $M_{b:a}$ **by columns** with seed $e_j$ in one trajectory.
Independently form rows with VJPs, run an off-basis signed direction and
compare direct chain propagation with a product of local matrices at the
same cuts. Preserve order, both skips and full context. A product of mean
Jacobians can mix incompatible paths. FP64 execution is itself rounded,
so column superposition is a measurement to check.

Use a direct thin SVD $M=U\Sigma V^T$, decreasing singular values.
Keep all 64, the matrix, factors, left/right triplet residuals, reconstruction
and orthogonality errors. Cross-check a second solver and the independent
matrix. Forming $M^TM$ squares the 2-condition number when invertible.
Avoid it for the small end. [LAPACK and Stewart](DYN-001A-SOURCES.md#finite-operators)
explain the distinction between matrix error and solver error.

- For an actual perturbation $E$, $|\sigma_i(M+E)-\sigma_i(M)|\le\Vert E\Vert_2$.
  Even a machine-accurate SVD cannot rescue a singular value inside the
  input discrepancy. An observed cross-path difference is a resolution
  diagnostic, **not** a certified bound on unknown $E$.
- Report the smallest value separated from zero under the frozen rule
  with its index, the number unresolved, and the full numerical spectrum.
  Only divide by the last value for $\kappa_2=\sigma_1/\sigma_{64}$ if
  resolved. A provably singular square map has infinite inverse condition
  by convention. An unresolved tail has **unknown** condition. A restricted
  ratio on resolved directions must say which subspace it retains.
- For a nonzero map use [Roy–Vetterli effective rank](DYN-001A-SOURCES.md#finite-operators)
  $\exp(-\sum_i p_i\log p_i)$ with $p_i=\sigma_i/\sum_j\sigma_j$ and
  $0\log0=0$. A zero map has no such distribution. Retain uncertain
  tail mass in a sensitivity calculation and intersect the result with
  the mathematical range $[1,64]$ for this map. Never label a truncated
  entropy the full effective rank.
- Right vectors span input directions and left vectors their outputs.
  For simple separated top values compare the outgoing left vector of
  one map and the incoming right vector of the next by absolute inner
  product in their **shared** coordinates. For adjacent factors the
  intervening matrix is $V_{l+1}^T U_l$. For separated clusters compare
  projectors and principal cosines from the cross-basis SVD. For a
  degenerate cluster, signs and individual basis vectors have no stable
  meaning. Require both external separation and the [projector sensitivity
  test](DYN-001-PROTOCOL-DRAFT.md#d3--what-does-the-complete-conditional-spectrum-resolve).
  Disjoint value ranges alone do not ensure stable orientation.
  Analyse insensitive subspaces by the same rule. Such local claims
  require separate local qualification.

For a future $64T$-coordinate map, preserve the mask, live tangent caches
and reverse fan-in. A power iteration using alternating JVP/VJP, or
Golub–Kahan bidiagonalisation with reorthogonalisation, can seek leading
triplets. Precommit starts, iteration budget, precision, residual tests
on both sides and a small dense audit. Small residuals alone cannot
ensure the dominant direction was found. A [randomised range](https://doi.org/10.1137/090771806)
with fixed seed, oversampling, independent holdout actions and power count
measures a projection. Its top gain is at most the full one in exact
orthonormal compression. Neither approach here resolves the bottom,
full rank or inverse condition. The initial design needs neither.

### Growth over distinct blocks

A directional transient means $\max_{1\le k<5}G_{k:0}(v)>1$ and
$G_{5:0}(v)<1$ for **one fixed seed**. A stronger, distinct observation
requires $\max_{1\le k<5}\sigma_1(M_{k:0})>1$ and
$\sigma_1(M_{5:0})<1$. The latter final condition applies to every
input direction. The maximisers need not coincide across prefixes.
Keep the identity of the witness. Require resolved inequalities.

For a square operator $A$ with a fixed domain-codomain identification and
one inner product, normality is $A^\ast A=AA^\ast$. In Euclidean coordinates
report $\Vert A^TA-AA^T\Vert_F/\Vert A\Vert_F^2$ for a nonzero matrix.
Test the unscaled commutator separately. If matrix uncertainty is modelled
as $\Vert E\Vert_F\le e$, expanding both products gives a commutator
uncertainty of at most $4\Vert A\Vert_F e+2e^2$ plus evaluation error.
Separation beyond a qualified allowance supports a numerical departure
from normality. An unresolved commutator does not prove normality.
A locally non-normal factor need not cause the observed growth.

Three counterexamples delimit the inference.

1. `2I, I, I, I, I/4` gives gain 2 then 1/2. All factors and the
   product are normal. Varying expansion and contraction suffice.
2. `[[1/2,2],[0,1/2]]` has eigenvalues 1/2, yet sends the second
   coordinate to length $\sqrt{17}/2$. Its fifth power sends it to
   length $\sqrt{401}/32<1$. Its transpose has the **same** spectrum
   and singular values and sends the same seed to length 1/2 in one step.
3. `diag(2,1/4)` followed by `diag(1/4,2)` gives `I/2`, despite two
   local top gains of 2. Alignment matters. Products of local maxima
   are upper bounds.

Use eigenvalues for a specified square operator and singular values for
finite gain. A large power of one fixed operator is a different experiment
from five distinct block maps. No stability classification of repeated
depth, chaos or Lyapunov exponent follows
([finite operators](DYN-001A-SOURCES.md#finite-operators)).

## 6. A local prediction is a testable approximation

In [pilot 3](CURVATURE.md), block 0, head 3, position 20, set the MIX
factor to $1-\alpha$ and keep margin 346 minus 385. The historical
[one-row calculation](../experiments/curvature.py) gives slope
$-0.11312484$ at zero. The [measured response](../results/measurements.json)
changes sign between 0.52 and 0.53 and reaches $+0.08268494$ at removal
in the NumPy FP64 path. [001D](001D.md) also checked the reversal and
a central slope in MPFR. The existing analytic tangent is a useful
diagnostic, with neither independent AD qualification nor a prospective
derivative comparator. These observations cannot be used as unseen cases.

Let $m(\alpha)$ be the real margin and $s=m'(0)$. For a twice differentiable
path, separate the signed effect, prediction and remainder.

$$
\Delta(\alpha)=m(\alpha)-m(0),\qquad
R(\alpha)=\Delta(\alpha)-\alpha s
=\int_0^\alpha(\alpha-t)m''(t) dt .
$$

A resolved $R$ measures accumulated nonlinearity. It does not locate a
single cause or give the point curvature. A negative slope and a positive
endpoint effect imply a positive derivative somewhere on a smooth path by
the mean value theorem. They do not predict the number of roots. Compare
independently qualified slopes at 0 and 1/2, plus fresh finite effects.
If the slopes agree there, variation elsewhere remains possible.

There is a useful rival explanation. With final residual $z$, difference
of output rows times final gains $c$, and RMS radius $r$, the margin is
$c^Tz/r(z)$. If $z=x+\alpha v$ and $m(0)>0$, convexity of $r$ gives

$$
r(z)\Delta(\alpha)\le\alpha r(x)m'(0).
$$

This follows by subtracting $m(0)r(z)$ from $c^Tz$ and using the supporting
plane at $x$. For the pilot signs a purely affine upstream path plus the
actual final RMS cannot explain the positive change. This argument depends
on the baseline sign and the fixed pair. The [historical diagnostic](CURVATURE.md)
gave about −0.12159 for that affine alternative at full removal.

Estimate no Hessian in the first instrument. A second difference divides
exposed subtraction errors by $h^2$. The [corrected step data](001E.md)
show why a plausible first derivative need not resolve a second. If D5
shows a reproducible nonlinear regime, a later protocol could qualify
second directional derivatives with their own reference and resolution
budget. Studying interaction of two **distinct** interventions would need
a joint path and a factorial contrast
$m(a,b)-m(a,0)-m(0,b)+m(0,0)$. One write cannot establish that interaction.

## 7. Reference architecture and qualification

### Where to put the derivative

| Choice | Scientific use and cost | Decision |
|---|---|---|
| Reverse AD alone | Smallest route to a scalar gradient. A hidden detach or wrong mask can be self-consistent. It gives no native tape audit. | Use if the aim narrows to exploratory rankings. |
| Dual numbers or hand-written tangent interleaved with C | Easy to see rule and primal together, less tape I/O. Changes code generation, scratch lifetimes and floating-point flags in a qualified path. | Avoid in the initial instrument. |
| Generated derivatives of the C code | Reduces manual rules but adds a toolchain and choices about library calls, overwrites, branch derivatives and the differentiated abstraction. | Little advantage for this short fixed graph. |
| Standalone forward C over a checked native trace | Additional pass and coefficient checks. One explicit rule per primitive. Can exercise fixtures and failure injection without touching inference. | **A**, the candidate. |
| Independent tensor program and derivative-free MPFR stencils | Higher development and runtime cost, but different ordering, representations and failure modes. | **B and C**, both necessary for qualification. |

**A.** Invoke the unchanged [FP64 engine](../noetome/engine.py) plain and
with full observation. Require bit-identical logits. Check the returned
order digest against an independent enumeration of event headers. The
companion receives authenticated read-only arrays, not raw event bytes.
Run the tangent in token order
with its own zero-initialised K/V tangent store and floating-point status.
Read the primal at matching cuts. A disabled derivative entails no new
code path, allocation or flag handling in inference. Require identical
primal identity before and after the companion pass. Earlier tangent rows
may contain either sign of zero. Preserve their bits for repeats.

**B.** Independently load the named checkpoint, check its tie, shapes and
exact learned scalars against the binary image. Write a pure, layer-major,
CPU binary64 PyTorch graph. Use paired real rotations expressed as matrices,
an explicit group-to-head expansion, causal slices ending at the current
key, library softmax on each slice and out-of-place activation insertion. Differentiate
the output tuple with [forward and reverse transforms](DYN-001A-SOURCES.md#differentiation-and-verification).
Do not import A's trace for computation or reuse [R2](../reference/fp64.py)
or the pilot tangent. Treat unsupported transforms or unexpected casts as
preflight failures. Seed the whole sequence at the same cut with all
other rows zero and compare to the conditional computation.

**C.** Keep [the existing MPFR program](../metrology/oracle.c) as a
primal reference for a separately built derivative-free variant. Preserve
its independent offset table, descending reductions, exact binary32 lift,
rational epsilon and direct position division. Its [current interface](../metrology/oracle.py)
accepts binary64 treatments and exports a high part, low part and precision
gap, with extra decimal output only for the selected pair. Those exports
cannot reconstruct arbitrary high-precision differences. Introduce a private
exact dyadic input and lossless finite endpoint format, variable precision
and a checked before/after record. Form both perturbed trajectories afresh.
Compute the difference *before any narrowing*. Check the new path against
old exports where definitions overlap. Precision convergence of an incorrect
primal is possible, so retain independent known-answer and B checks.

A separate MPFR tangent would share more analytic risks. Reserve it for
specific unresolved regimes, such as a nearly radial RMS response or a
cancelled scalar contrast, after independent derivation. For a certified
sign one would need a defensible enclosure of truncation and arithmetic
errors, e.g. [validated numerics](DYN-001A-SOURCES.md#arithmetic).
Agreement and convergence here are empirical.

### What can disagree

| Check | Main discriminant | Blind spot |
|---|---|---|
| A versus B, all primals and tangent sites | Wrong index, routing, chain rule, native coefficient | Both can encode the same wrong graph |
| A versus C and B versus C | Differentiate versus perturb a smooth primal, refine precision and step independently | Shared checkpoint, cut or treatment error |
| $w^T(Jv)$ versus $(J^Tw)^Tv$ for A/B pushes and B pullback | Orientation, missing fan-in, reverse detach | A wrong matrix and its own transpose satisfy the identity |
| Direct off-basis push versus explicit columns and ordered local product | Storage, composition and trajectory drift | Consistent transposition can preserve singular values |
| One-sided Taylor residuals versus independent endpoints | Wrong first-order term eventually leaves linear error | Flat direction, cancellation or inadequate step range |
| Known-answer fixtures and deliberately damaged rules | Specific omitted terms, including errors common to B forward and reverse | No finite set covers all paths |

Compare earliest divergence in physical event order and retain the largest
absolute error and largest **excess over allowance** separately, following
the lesson of [001E](001E.md). The [draft protocol](DYN-001-PROTOCOL-DRAFT.md)
separates step adequacy from each precision gap and from calibration
discrepancies. A coarser reference may veto, never widen, a comparison.
Freeze independent implementation-accuracy and scientific-utility ceilings
before calibration. Grade each layer and path pair separately, including
internal B duality versus cross-path duality. If the measured
resolution cannot support the intended distinction, narrow the claim or
redesign in a new round. Do not inflate the allowance on a sensitive case.

## 8. Proposed sequence of experiments

The [draft](DYN-001-PROTOCOL-DRAFT.md) gives the common case generator,
control suite, evidence, calibration and decision rules. Each row below
inherits those requirements. A newly proposed interpretation after data
release is exploratory. The unit is a context, with dependent directions,
sites and depths. No population inference is proposed.

| Experiment | Falsifiable question and primary observation | What an adverse answer means |
|---|---|---|
| D1 · Correctness | Do all required FP64 JVPs at the specified PRE cut agree with B and converged C throughout the 22 sites and in the fixed margin? | One verified excess defeats this qualification. Unresolved references cannot vindicate either implementation. Passing would qualify only the named measurements. |
| D2 · Propagation | On at least one context, do the two specified directions straddle unit gain at the same POST depth? | Absence on a resolved panel bounds this observation to the chosen seeds. It cannot exclude a different expanding or contracting direction. |
| D3 · Conditioning | Can the full final-row product spectrum be reproduced, and does at least one resolved spectrum straddle unity? | Reproducibility and straddling are different questions. A lost tail prevents an inverse-condition claim even when the leading gain is precise. |
| D4 · Transients | Does one fixed D2 direction grow and then end below its starting norm? Separately, does any D3 prefix expand while the final operator contracts all directions? | Disconfirmation applies to the relevant panel and norm. Neither answer attributes growth to local non-normality. |
| D5 · Local prediction | Does the baseline slope predict the smallest removal effect with the right sign and less absolute error than predicting no change on every scheduled case? Where does this criterion first break on the grid? | An early loss can refute practical predictiveness despite correct derivatives. Success at every sampled dose would still leave global linearity unproven. |

Predeclare D2 and the directional part of D4 **with** D1 to reuse retained
arrays only after its gate. A second allocation for D3 needs all basis
directions qualified on its own inputs and all five prefix matrices.
D4's operator question can share that allocation if sealed in advance.
D5 needs a separate qualification of a MIX scale parameter, including a
nonzero anchor. F deliberately revisits block 0 head 3 on fresh contexts
and independently assigned margins. The [screen](../experiments/curvature.py#L84-L104)
covered every layer–head pair. Prior inputs, rankings and measured curves
are excluded from the new panels. F tests a selected site's predictions,
with no claim of discovery on an unseen head.

**Defer D6 to NOETOME-NUMERICS-002.** It would compare profile-specific
linear rules at their own trajectories, re-anchored local actions, requested
versus realised finite doses and independent sign coverage. The strict,
Phase64 and FP64 arithmetic choices change several of those objects at
once. A collapsed dose is already a useful control. It does not justify
adding binary32 kernels to the first study.

## 9. Feasibility on the available workstation

Local inventory showed Arch Linux x86-64, a Ryzen 7 5800X3D (8 cores,
16 logical CPUs), 32,760,128 KiB visible RAM, GCC 16.2.1, Python 3.14.10,
NumPy 2.5.5, PyTorch 2.15.0 and MPFR 4.2.2. PCI and the kernel identify
a GeForce RTX 4090. The management utility could not communicate with the
driver. Board edition and usable VRAM were not independently reconfirmed.
Use one pinned CPU worker and no GPU. Recheck all build and runtime
identities at qualification.

**Work.** Put $N=T(T+1)/2$. Counting a product and accumulation as
one pair for sizing, a forward sweep has approximately
$259328T+640N$ pairs. The linear part is five times 45,312 matrix
entries plus the tied classifier per token. Attention has five blocks,
eight heads and two width-eight reductions per causal pair.
An unoptimised full JVP has about $259328T+1280N$ pairs since score and
mix are bilinear. Both counts omit RMS, rotation, nonlinear functions,
headers and I/O. A last-row-only optimisation could reduce the tangent
work to $O(259328+1280T)$ after collecting the primal, losing the direct
earlier-row control. Keep the full pass initially. Dense B can evaluate
$T^2$ pairs in place of $N$. A forward push or reverse pull costs a
constant number of graph passes and reverse mode retains intermediates.

**Space.** The [event schedule](../noetome/trace.py) gives 203 headers per
token for a full native tape. The 22 sites have
$V(T)=7220T+40T(T+1)$ valid scalars and $D(T)=7220T+80T^2$ dense slots.
One FP64 tape costs $8V+4060T$ bytes, a dense copy $8D$. At length 16
a dense copy is 1,088,000 bytes. At 512 it is 197,345,280 bytes.
Each cache costs $2\cdot5\cdot32T\cdot8$ bytes. At 512 this is 1.25 MiB.
Weights occupy about 2 MiB in FP64. Stream one direction, precision and
pair at a time. Even 20 dense arrays at length 16 need only 22 MB, but
runtime libraries, AD storage, MPFR objects, workspace and verification
copies need a measured peak-RSS preflight. Budget several GiB for these.

A 64-square FP64 matrix is 32 KiB. Five prefix matrices come from the
same 64 seeded sweeps. Direct SVD costs $O(64^3)$ per matrix. For a full
512-token residual map the dimension is 32,768. One dense matrix alone is
8 GiB, with 32,768 directions to form it and $O(32768^3)$ decomposition
work. Two full factors add another 16 GiB before scratch or traces.
Saving all dense tangent traces for that many columns would take about
6.5 TB. Triangular position structure does not justify computing it here.

**Time and archive estimates, not benchmarks.** [Historical measurements](PERFORMANCE.md)
show about 2.6 ms for a strict 21-token C call and 4.1 ms for a warm
NumPy R2 evaluation. The [C1 audit](001D.md) took 5,204 s overall,
including 118 dual-precision trajectories. Dividing by twice the minimum
token count implied by 1,109,883,700 valid entries and at most 27,740
per token gives about 0.065 s per token per precision if *all* that
time were charged to MPFR. It is a scale check, not a rate for a new build.

For planning short runs, allow 1–10 ms per warm native or tangent sweep,
10–100 ms per warm B push or pull and 0.05–0.20 s per C token per
precision. These assumptions allow for an unfused graph, short tasks
and wider precision. They exclude loading, serialisation and recheck.
D1's 12 primary pushes cost about 12–120 ms in A plus primal calls,
0.12–1.2 s in B plus pulls. For one D3 case, 64 directions cost roughly
0.064–0.64 s in A and 0.64–6.4 s in B. Five sets of 64 B reverse rows
add 3.2–32 s before local composition checks. MPFR dominates.

| One split, one execution | Core endpoints per context per precision | Total C runs / token evaluations | Estimated C time | Packed site payload |
|---|---:|---:|---:|---:|
| D1, six contexts, two directions | 1 + 2 × 18 | 672 / 6,240 | 5–21 min | 2.04 GB |
| D2, D4 directional and operator reductions | Reuse sealed inputs | 0 additional | Array analysis | Derived records only |
| D3, two length-8 contexts, 64 columns and one off-basis | 1 + 65 × 18 | 7,032 / 56,256 | 47–188 min | 18.05 GB |
| D5, six contexts, two anchors and seven finite doses including both anchors | 7 + 2 × 18 | 780 / 7,248 | 6–24 min | 2.37 GB |

Each direction uses nine paired steps at each of 160, 256 and 384 bits.
Count even overlapping endpoints separately. Storage uses one sign byte,
eight exponent bytes and $p/8$ significand bytes per valid scalar, hence
127 bytes summed over the three precisions. Multiply by $V(T)$ and the
second column and sum over contexts. Totals add two active zero-direction
calls at each precision on the first context of each split (six extra
runs and $254V(T_{\rm first})$ bytes). Exclude headers and write records.
D1 has 56 tokens per split, 3.66 MB
per set of dense FP64 traces. D3's two cases together need about 64 MB
per set of 64 FP64 tangents. Reserve extra space for reverse probes,
controls, finite comparisons, metadata and interrupted writes. Recompute
quotas after a bounded development benchmark.

For example, retaining a further 128 bytes per valid derived C quotient
(including indexing overhead, as a planning average) would add
$433440 \times 2 \times 27 \times 128$ bytes, about 3.00 GB in D1 or D5,
and about 27.24 GB in D3. Twenty complete FP64 trace sets in D1
(two paths with baseline, two seeds and zero control, plus twelve native
secants per context) add 73 MB. Allow roughly 6 GB per P execution,
6 GB per F execution and 50 GB per S execution before workspace and
failure reserves under these assumptions. These figures are storage
scenarios, not quotas or bounds on variable-width dyadic encodings.

A calibration split and confirmation split of equal size with one full
repeat each multiply the base costs by four. D1 then needs about 8.18 GB
for C site payloads (roughly 24 GB for the broader storage scenario) and
21–83 min of C computation. An independent reproduction of one split
adds one row's cost (twice if also repeating), plus build, I/O and checks.
Reading 2.04 GB once at an assumed 100 MB/s costs about 20 s before
decoding and recomputation. A verifier should stream rather than keep all
endpoints resident. No model timing or qualification was run for this design.

The two-context S example would mean 28,128 C evaluations and roughly
200 GB over four executions. Additional calibration pairs raise this
estimate. The [existing evaluator](../metrology/oracle.c#L60-L83)
initialises 260,032 weight scalars and two 512-by-64 buffers per evaluator.
Even after sizing buffers to the actual length, short runs can spend much
of their time in setup. Benchmark start-up, RSS, archive and independent
recheck costs before approving S. Keep all sites. Even retaining only
five last-row POSTs and logits per basis endpoint, with the full anchor
and off-basis pair grid, needs at least
$2\cdot127(19\cdot60640+1152\cdot832)$ bytes per split, about 0.54 GB,
before controls. That saving would surrender intermediate verification.

## 10. A future link to arithmetic defects

Fix a **closed** depth state, including all sequence rows when their errors
can vary. Let $x_{l+1}=F_l(x_l)$ be the real trajectory and
$\hat x_{l+1}=\widehat F_l(\hat x_l)$ the native result embedded exactly in
real coordinates. Here the sign convention is native minus real.
A propagated high-precision shadow approximates $x_l$ independently.
A local shadow computes $F_l(\hat x_l)$ from the actual native operands.
This conditioning differs from rounding accurately computed upstream
operands back to native precision ([Herbgrind](DYN-001A-SOURCES.md#arithmetic)).

Define $\delta_l=\hat x_l-x_l$ and $e_l=\hat x_{l+1}-F_l(\hat x_l)$.
Adding and subtracting the local shadow gives

$$
\delta_{l+1}=J_l\delta_l+e_l+r_l,\qquad
r_l=F_l(x_l+\delta_l)-F_l(x_l)-J_l\delta_l .
$$

Here $J_l=DF_l(x_l)$. A Lipschitz derivative with constant $K_l$ on the
segment gives $\Vert r_l\Vert\le K_l\Vert\delta_l\Vert^2/2$ by integration.
The analogous expansion at $\hat x_l$ has a different remainder.
Substituting the recorded-tape surrogate adds a linearisation discrepancy.
Finite shadow precision adds measurement error. Neither disappears by
naming the remainder curvature.

Through depth $b$, compare the observed difference to
$\Phi_{b:0}\delta_0+\sum_{l<b}\Phi_{b:l+1}e_l$. For a fixed signed readout,
compare individual projected terms, their sum and the sum of magnitudes.
Cancellation can hide large contributions, reinforcement can expose small
ones. Include the readout's own defect. If the context cache drifts, a
last-row-only prediction drops an entire source term.

Start with non-overlapping block defects. Refining one block to operations
requires the actual ordered inputs, precision, phase constants, local
outputs and every live outgoing edge, including skips and cache writes.
Propagate each defect from its own output cut. Never add child defects
again to the enclosing block defect. Current site snapshots cannot identify
individual multiply/add defects.

A later correction trial could replace one native output by the correctly
rounded local shadow, refresh all descendants, and measure its downstream
contrast with a matched no-op and full recomputation. Record the **actual**
change, possibly zero. Injecting unrounded data would change the arithmetic
contract. Compare the observed contrast to the propagated change with the
correct sign. Later rounding defects generally change with their inputs.
Test paired corrections for nonadditivity before making a causal allocation.
This estimates a specific intervention, with no unique attribution assumed.
Retaining cut identity, operands, cache provenance, signed directions and
replayable arrays now is enough. No shadow or correction mechanism is needed
for D1.

## 11. Adversarial assessment

| Objection | Decisive challenge | What remains |
|---|---|---|
| The state is open | Compare the conditional push to a full-sequence insertion. Delete self K/V dependence, then the prefix, in controlled variants. | Resolved algebraically only for the stated cut. Other interventions need a new closure argument. |
| A smooth slope describes the wrong object | Keep exact requested steps, realised writes, rounded secants and smooth references distinct. Test a vanishing binary32 dose. | A real derivative fundamentally cannot predict every bit transition. |
| Everyone differentiates the same mistake | Demand hand-solvable asymmetric fixtures and independent ID, mask, owner and shape decoding. Introduce a common wrong grouping in both AD modes. | Shared specifications, hardware and human assumptions survive agreement. Independent review is necessary. |
| Euclidean growth reflects arbitrary coordinates | Repeat a declared rescaling, track the same seed through fixed cuts, and compare the signed readout. | If only the norm moves, withdraw observable or metric-independent language. Coordinate dependence is fundamental. |
| A spectrum hides the tail | Require basis coverage, matrix residuals, numerical resolution and cluster gaps. Challenge with a known rank loss and a tiny nonzero singular value. | Whether the tail resolves on actual inputs needs measurement. Absence of resolution is no evidence of exact rank loss. |
| Transients identify a mechanism | Test diagonal growth, shears, boundary rescaling and direction changes separately. Check the commutator only on qualified square maps. | Growth alone cannot identify non-normality or its causal role. |
| Instability is numerical | Cross the precision and dose grids. Look for failure of representability, reference drift or growth only in rounded differences. | Withhold the dynamical interpretation if it disappears or lies within the resolution range. |
| The pilot or small model generalises | Reserve fresh inputs, include losses and nulls, never condition on a known reversal. | Results remain finite-panel facts about stories260K. Replication across lengths, distributions and checkpoints would be new studies. |
| The design duplicates ordinary AD | Preflight B and C first. If only a scalar exploratory sensitivity is required, stop there. Retain A for claims about native intermediate propagation. | The additional measurement cost is justified only by that narrower scientific objective. |

Before applying any of these interpretations, require that a deliberately
wrong derivative is detectable **with the same proposed tolerance**.
Otherwise a very consistent result can still be scientifically uninformative.

### Review dispositions

The independent design review of `d4eee7a5f7e467c6121ce1703ea7a75014f40b74`
identified four prerequisites for development. The original design left
too much to the calibration sample and the verifier implementer. These
are the author's revisions and bounded checks. They do not constitute
independent closure or a replication on another system. References below
are to the [draft](DYN-001-PROTOCOL-DRAFT.md) and [handoff](DYN-001B-HANDOFF.md).

| Finding | Disposition | Reason, change and remaining test |
|---|---|---|
| DYN-R-01 | Modified | Pooled drift can both veto convergence and excuse divergence. Draft §§4–5 separate the precision pairs and fix a step budget before seeing discrepancies. Retest the two step branches and accidental zeros below. |
| DYN-R-02 | Accepted | Usefulness alone let a degraded candidate set its own limit. Draft §5 requires a separately justified numerical ceiling and small faults under the same table. Numerical reviewer and experiment owner must substantiate both ceilings before calibration. |
| DYN-R-03 | Accepted | Draft §§4–5 and handoff wire contract specify exact frames, bounded exponents, unit-shift loss and the three Taylor groups. A scalar MPFR 4.2.2 probe returned the minimum exponent for signed zeros and a negative integer for $-7/2$. Require independent golden-byte and malformed-frame tests in development. |
| DYN-R-04 | Accepted | Draft §8 and handoff entry checks give one exit per scope. Static truth cases distinguish a blocked prerequisite from a negative result. The verifier implementer must exercise failed and missing D1 with adverse D2/D5 data, plus a qualified negative result. |
| DYN-R-05 | Accepted | The pilot code confirms prior selection. Report §8 and draft §§2–3, 6 retain a targeted F follow-up. The custodian must verify fresh inputs and outcome-independent pair assignment before F. |
| DYN-R-06 | Accepted | A larger cross-path discrepancy can hide an internal transpose error. Draft §5 splits pairs and depths. Test an error between the two limits, without assuming any universal dilution factor. |
| DYN-R-07 | Modified | Draft §§3–5, 7 exercise active zero writes, a live query, coarse Taylor diagnostics, floor-limited responses and a cancelled step. The stated attention result needs width eight, with two active entries. Recalculation separated all four omissions. Require actual mutant detection. |
| DYN-R-08 | Accepted | A user account alone cannot prove secrecy. Draft §2 assigns a witnessed custody rehearsal and privilege review before calibration. No isolation is claimed here. |
| DYN-R-09 | Modified | Report §§5, 9 and draft §6 add a gap test, rank bounds and a multi-channel metric diagnostic. Keep complete columns. Defer S size approval to the numerical and resource leads after coverage and cold-start tests. |
| DYN-R-10 | Modified | Report §7 and handoff implementation order follow the actual `info["order"]` interface, signed zeros, causal slices and FP64 flags. Require a wrong-order rejection, padding and repeat tests, and bitwise coefficient checks on the future build. |

**Reproducible decision examples.** These artificial scalars exercise
inequalities only. They supply no network thresholds. For a unit-scale
toy loss take $F_0=2^{-50}$, $S=2^{-54}$, $H_{23}=2^{-180}$,
$H_{12}=2^{-96}$ for tangents and $2^{-140}$ for primals, with exact
reductions. Use a toy numerical cap $2^{-36}$ and utility cap $10^{-3}$.

- Set $d_7=10^{-18}$, $d_8=5\cdot10^{-17}$, coarse drift $10^{-17}$
  and fine drift zero. The old pooled allowance $2^{-54}$ and shape
  rule admitted 50-fold growth. Both the new coarse and shape checks
  independently reject it.
- For $g(t)=t+2^{64}(t^5-(h_6^2+h_7^2)t^3)$, exact dyadic subtraction
  gives $d_7=0$, $d_8\approx2.11\cdot10^{-22}$ and finest derivative
  error below $10^{-24}$. The longer check admits this cancellation.
  Separately, a primal precision change rising from $10^{-47}$ to
  $3\cdot10^{-47}$ or $d_7$ rising from $10^{-20}$ to $3\cdot10^{-20}$
  with $d_8=d_7/256$ exceeds the old rounded doubling rule but meets
  these independent budgets, with other drifts zero.
- For $M=1.5\cdot10^{-5}$ the proposed $T=2^{-15}$ would satisfy
  utility while missing the roughly $10^{-5}$ radial gain lost by
  dropping epsilon at unit RMS. The numerical cap vetoes
  it. For $M=0$ a computed loss still allows one ulp at unity under
  the toy floor. A structural identity permits no such discrepancy.
- A symmetric positive two-by-two block with gap $2.1\rho$ and a
  symmetric off-diagonal change $0.7\rho$ rotates its leading vector by
  $\tfrac12\arctan(1.4/2.1)\approx16.85^\circ$ despite separated values.
  The new gap test withholds orientation. Independent entropy extremes
  for identity singular values with radius 0.05 gave an upper estimate
  of 88.77. Intersecting with the true dimension caps it at 64.

## 12. Decision for independent review

1. **Formulation.** Use a causal sequence map and its last-position
   conditional diagonal block along a fixed trajectory. Differentiate
   continuous activations in checkpoint coordinates.
2. **Architecture.** Pair a read-only native FP64 tangent pass with a
   separately written sequence AD graph and lossless, step-refined MPFR
   primal differences. Keep evidence verification independent of all three.
3. **Smallest target.** One additive PRE seed, fixed prefix, five POSTs,
   fixed margin, complete supporting arrays, one replayable development
   case and adversarial fixtures. Exclude spectra from that build.
4. **Open scientific question.** Over what resolved range of perturbations
   does this local response predict an actual downstream change, and does
   the useful range depend on direction even within one context?
5. **Strongest failure mode.** The paths may agree on an unintended cut
   or share a causal omission. No precision increase repairs that. Even
   correct paths may fail to resolve the small margin or tail of interest.
6. **DYN-001B.** Proceed to bounded development only after targeted
   independent re-audit and separate authorisation. No missing mathematical prerequisite
   prevents that work. Qualification still requires an implementation,
   measured discrimination and cost, reviewed ceilings, sealed inputs and
   comparators, and an independent verifier. The feasibility of obtaining
   all of those at useful resolution is open.
7. **Review first.** Recheck DYN-R-01 through DYN-R-04 on the revised
   formulas, wire examples and mixed-state decisions, then the native
   interface corrections in DYN-R-10. Challenge the PRE injection and live self paths,
   rounded-coefficient semantics, independent reference ownership, convergence
   and abstention rules, fault sensitivity, confirmation custody, archive
   completeness and cost. Review spectral and finite-effect extensions again
   before allocating them. Continuous models, accelerators, proof systems,
   Foundry, Atlas and Laboratory remain outside this proposal.
