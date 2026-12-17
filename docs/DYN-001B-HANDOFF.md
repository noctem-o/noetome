# DYN-001B · Proposed implementation handoff

**Specification only.** No implementation or run has been authorised by
this document. Read the [design](DYN-001A.md), especially §§2–5, and
the [unfrozen protocol](DYN-001-PROTOCOL-DRAFT.md). Reconcile any changes
since `e20dc046a32a685aa4cf40254e2ca9e3f67815d7` before starting.

## Deliver one development measurement

Given a fresh explicit ID list, a literal 64-vector and an ordered pair of
logit IDs, return the full FP64 primal and tangent at the 22 existing
boundaries, independent sequence AD checks, lossless MPFR endpoints and
a recheckable discrepancy report. The only parameter is a continuous
addition at last-position block-0 PRE, evaluated at zero. Direction is
in the learned residual coordinates. The preceding embedding is fixed.
Every current self key and value is live. Earlier cache rows are read
at their true positions. No imported continuation or second write.

Suggested first development case, permanently excluded from later panels,
uses IDs `[1, 17, 91, 17]`, final row 3, margin `7 − 19` and direction
$e_5$. Add the zero control and the deterministic vector
$v_j=(-1)^j/8$ for $j=0,\ldots,63$. These are inputs, with no predicted
network outputs. Develop against hand-solvable functions first. Stop at
an engineering demonstration and evidence review. Do not generate any
prospective case in this assignment.

## Proposed files and dependency boundaries

All paths in this table are **new** suggestions. A small isolated directory
avoids touching the sealed build.

| Path | Responsibility | Forbidden dependency |
|---|---|---|
| `dynamics/Makefile` | Opt-in build of two standalone CPU programs, private build receipts, fixed flags | Changes to the default build or linkage into inference |
| `dynamics/run.py` | Closed development request, fresh native plain/full run, dispatch processes, store receipts and index | Threshold selection, deciding which observations to suppress |
| `dynamics/tangent.c` | A, validated FP64 trace input, coefficient reproduction and ordered JVP output | Replacing, including or patching `src/core.c` |
| `dynamics/ad.py` | B, named-weight graph, forward pushes, reverse pulls and full-sequence control | A's primal arrays, native offset table, R2 or pilot computation, custom JVPs |
| `dynamics/mpfr.c` | C, isolated derivative-free build derived from the MPFR primal with explicit source provenance and reviewable delta | Any tangent formula, candidate arrays or binary64 treatment staging |
| `dynamics/compare.py` | First-pass comparisons, refinement tables and Taylor residuals, no qualification verdict | Computing references or rewriting evidence |
| `dynamics/recheck.py` | Read-only independent parser, evidence validation, recomputation and scoped exits | Producer, evaluator, first comparator or shared shape/metric code |
| `dynamics/test_*.py` | Analytic, integration, arithmetic, mutation and archive fixtures | Confirmation data or historical ceilings |

Treat the request and mathematical axes as a shared specification. Write
B, C's adapter and the verifier against that specification independently.
Review their derivations and sample outputs before exposing A's
discrepancies. Use separately frozen code identities. If one author
writes multiple paths, disclose the dependence and obtain a fresh review
of common assumptions. A common author or host is not independent
laboratory reproduction.

## Implementation order

1. **Protect the baseline.** Inventory the tree, hashes of
   [locked files](../reference/weights.lock.json), build flags and loaded
   libraries. Use the existing [engineering checks](REPRODUCIBILITY.md#2-engineering-regression-tests)
   under the future assignment's authority, separating core and metrology
   results. Verify the corrected exits and repeat negative controls.
   Verify host rounding, masked exceptions, gradual underflow and CPU
   affinity. Hold the native profile fixed across plain and full calls.
2. **Freeze the development contract.** Define the schema, axes, packed
   byte order, exact fixture answers, stable digest and expected event
   enumeration before the producer. Test recheck on a hand-written
   minimal archive including a masked tail and a duplicate boundary.
   Add a synthetic measured fail, a stopped case and malformed records.
3. **Prove reference feasibility.** Run B on CPU with explicit float64
   tensors, using independent `weights_only` loading, audited parameter
   names, no compilation, custom derivatives, in-place writes or
   detachments. Differentiate a tensor-valued perturbation added after
   lookup, expose all intermediates as outputs, and pull back the POST
   and margin probes. Check the full-tensor directional derivative with
   a seed zero off the final row against an independently indexed
   conditional insertion. With scores indexed by (position, head, key)
   apply `torch.softmax(scores[t, :, :t+1], dim=-1)` to each valid slice.
   Pad only the observation copy. Never introduce a masked infinity into
   the differentiated graph. Test the transforms on every operator.
4. **Build C without altering [the old oracle](../metrology/oracle.c).**
   Retain layer-major evaluation, separate offset checks, descending
   reductions, independent group ownership and rational constants.
   Document the small changes for a selectable precision, fresh
   runs, exact signed dyadic dose and output stream. At 200 and 256 bits
   on a short compatible development input reproduce the legacy exports,
   including the low part and outward precision gap, via a separate
   test adapter. Check the new codec on signed zero, very small values
   and cancellation where the high FP64 parts coincide. Perturb at
   working precision, keep every endpoint and rederive central results
   from exact stored dyadics. Exercise the active add-zero request at
   both signs independently of the unedited anchor. Size residual and
   history buffers to the validated `plan.n` and attention scratch
   to `8*plan.n` per row, with matching release counts. Measure startup,
   weight initialisation, evaluation and serialisation separately.
   No analytic rule belongs in this path.
5. **Add A as an offline companion.** Use
   [`Engine(profile="fp64")`](../noetome/engine.py) and `run(ids, "full")`
   unchanged. The result is `arrays, info`. The engine already checks
   the headers while unpacking. Independently enumerate the full event
   sequence and require `info["order"]` equal to the SHA-256 hex digest
   of its concatenated little-endian `<5i` headers. Check `event_bytes`
   against $4060T+8(7220T+40T(T+1))$. Store both in the branch record.
   No raw tape is returned. Validate every [site](TRACE.md) and promoted
   weight identity. Bind the read-only array descriptors to
   the source manifest. Use an isolated FP environment and scratch
   arrays. Reject an unknown profile, shape, event, unsupported cut
   or aliased output before computation. Compile with the FP64 arithmetic
   constraints of the [native build](../Makefile). Mirror `STRICT`
   and the double-precision builtin exclusions. Pin `-O2 -fno-fast-math`,
   `-fno-associative-math -ffp-contract=off -fexcess-precision=standard`,
   `-frounding-math -fno-builtin-powf -fno-builtin-sinf`,
   `-fno-builtin-cosf -fno-builtin-expf -fno-builtin-pow -fno-builtin-sin`
   and `-fno-builtin-cos -fno-builtin-exp`. Record the full expanded
   flags, compiler and libm identity. Still require the bit checks.
6. **Cross-check and stop.** On the development case compare every
   anchor, site, margin, VJP contraction and grid endpoint as applicable.
   Keep the full step table even on a disagreement. Run planned faults
   and one fresh repeat, independently reconstruct the report, measure
   time, RSS and bytes, and recheck the protected diff. Report engineering
   observations with raw discrepancies. No calibrated limits exist yet.

### A's numerical contract

Use the [primitive rules](DYN-001A.md#4-primitive-rules) with every
coefficient taken from the **matching** native primal stage. Fix the
following proposed order before testing. Each operation rounds in binary64.
No differentiating a rounded value by injecting a slope into its bits.

- Follow position, layer, site and head order from [`trace.py`](../noetome/trace.py).
  Compute every row, including zeros. Initialise embedding tangent to zero,
  inject the exact vector once into PRE and take the skip from **that**
  tangent. Carry POST to the next PRE. No later reseeding.
- Accumulate each dot from zero in ascending channel order. Reproduce
  the primal reciprocal radius `f` with the same epsilon and ordered
  square sum. Set `q = (dot(x,dx)/64)*(f*f)`, then
  `dy[i] = gain[i]*(f*(dx[i]-x[i]*q))`. Preserve the two copies of
  the attention skip. Use this rule in all three RMS contexts.
- Recreate native phase pairs in the companion or read a verified
  separately generated [phase table](../noetome/engine.py). Reproduce
  primal rotations, RMS outputs and gating products bit for bit or
  reject the tape. Do not recover coefficients by dividing through a
  zero activation. Apply the same rotations to tangent pairs using two
  unmodified input components. Store the current rotated K tangent
  and V tangent before the head loop. Group is integer `h/2`.
- For each valid key sum the two separately completed derivative dots
  before dividing by `sqrt(8)`. On the recorded probability row use
  `c = dot(p,dscore)`, then `dp[i] = p[i]*(dscore[i]-c)`. Keep the
  actual mass. For each mixed channel accumulate
  `dp[i]*value[i,j] + p[i]*dvalue[i,j]` as one parenthesised term
  per key in ascending order. Never read a future key.
- Compute O and the skip, second RMS, W1 and W3. For each primal gate
  input `a` and other factor `c` reconstruct `s = 1/(1+exp(-a))`.
  Use `dg = (s+(a*s)*(1-s))*da`, then `dg*c+(a*s)*dc`. Apply W2
  and the second skip, final RMS and tied output. Subtract the ordered
  logit tangents for the slope. Record status before restoring the caller.

These are explicit approximations to the smooth rules. A new evaluation
order is a new candidate. Replaying a locally equivalent expression gives
a useful diagnostic only if identified as such.

## Evidence contract

Use a fresh private directory. Version a separate `noetome.dyn.v1` family.
Do not make these records pass as `noetome.run.v2`. No new fields in the
native event ABI. Keep the following logical records, with a closed schema
and bounded sizes.

| Record | Required fields or payload |
|---|---|
| `manifest.json` | Development role, schema, base/source/tree, locked file hashes, binaries and commands, libraries, host/profile/fenv, exact literal inputs, axis definitions, selection, ordered expected branches, probes, directions, anchor, rational dose grid and parent identities |
| `index.json` | Manifest hash, ordered expected set, state, scope, reason, attempt, immutable record hashes, interruption and closure status |
| Branch `record.json` and tensor files | Case, path, process, precision, step and direction IDs, exact coordinates, dtype, endian, layout, shape, axes, original valid intervals, causal key domain, before/after writes, stage, byte length, digest, provenance and ordered event digest |
| `receipts/` | Manifest and build hashes, unique execution ID, PID, launch identity and order, process role, branch keys and numerical digests, exit and FP status, wall time, peak RSS, affinity and thread observations |
| `analysis/` and separate `verification/` | Raw signed contrasts, all group counts, first and worst coordinates, grid changes, residuals, eligibility, missing and unresolved entries, fault and recheck outcomes. Predictions separated from measurements. |

Use original [site names, axes and shapes](TRACE.md). Store dense little-endian
C-order `<f8` per FP64 tensor and ordered `<i4` input IDs. Include zero
rows and all logits. Earlier-row tangents must equal zero numerically.
Multiplication can produce negative zero. Preserve measured sign bits
and require identical signs across same-path repeats. Preserve
`(position,layer,head,key)` versus
`(position,layer,group,channel)`. For each layer and head only keys
`[0,t+1)` are measured for query `t`. Dense tails must be positive zero.
Only a declared compact layout may omit structural padding. Count
`7220T + 40T(T+1)` valid entries per complete site tuple, including both
identical skip boundaries. Record reconstructed phases as `[T,4,2]`,
reciprocal radii as `[T,5,2]` plus `[T]` final and gate sigmoids as
`[T,5,172]`. Keep separate namespaces for observed, reconstructed,
predicted and comparison data.

### C wire contract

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

Kind 2 is reserved for later F. Reject it in the development runner.
Independently regenerate PRE displacements from the literal direction
and signed dyadic step. Require exact integer import and scaling and
an exact PRE addition (zero MPFR ternary returns). A future scale
product may round. Check it against the correctly rounded product.
Keep the requested and represented operands, actual displacement and
complete before/after arrays distinct. Preserve all [MPFR](DYN-001A-SOURCES.md#arithmetic)
endpoints and the derived arrays used by decisions. Exact differences
can be wider than $p$ bits. Use a separately bounded lossless format
and rederive them independently from source frames.

For a golden example at $p=160$, a PRE request header has hex
`44594931 a000 01 40000000`. The test scalar $-7/2$ has sign 1,
$e=-158$ and $M=224\cdot 2^{152}$. Encode either zero with its sign
and 28 zero bytes. Round-trip all precisions and reject a malformed
sign, zero, top bit, exponent (including minimum int64), length or count
before reconstructing any large integer.

### Identity and retention

Hash file bytes with SHA-256. Also bind each stable numerical digest to
an ordered list of tensor names, roles, descriptors, coordinates and raw
payload digests. Use a fixed length-prefixed UTF-8 encoding for stable
fields, a fixed integer encoding and literal scalar bytes. Freeze exact
test vectors before development comparisons. Exclude timestamps, paths,
PIDs and timing from numerical equivalence, retain them in process records.
Never reuse or overwrite branch directories. Reject duplicate keys,
unexpected files in a completed inventory, path escapes, nonfinite JSON,
invalid scalar types or incomplete writes. Evidence hashes identify
contents, not proof of execution.

## Entry checks and stop line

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

Implement only inventory, engineering and isolated synthetic decisions
in DYN-001B. Reserve all real qualification and hypothesis modes.
A valid request for a reserved decision without its required seal is
blocked (3). Missing or conflicting scope arguments are a usage error
(2). Exercise the [protocol's decision fixtures](DYN-001-PROTOCOL-DRAFT.md#7-mandatory-challenge-set)
without model thresholds. Require separate layer and path-pair losses,
including the B-internal and cross-path dualities, unit score shifts
and `post5.last`, `logits.last`, `margin.last`. The comparator and
verifier must independently compute both precision gaps and the step
test. Neither chooses a floor or fits either ceiling during development.

Proposed entry points are a separate build, an explicit development-only
runner and an offline verifier. Test their help, bad arguments, empty or
interrupted archive, successful scoped inventory, known numerical failure
plus unfinished work, and full round-trip. Test rehashed malformed data,
changed owner, omitted tangent, signed-zero tail, wrong declared order,
one-ulp threshold excess, summary-only repeat, duplicate process,
unexpected internal exception and interruption. Use the
[draft exits](DYN-001-PROTOCOL-DRAFT.md#8-evidence-stopping-and-independent-recheck).
A synthetic limit belongs solely to its fixture.

Protect `src/`, `noetome/`, the main Makefile, R1/R2, original MPFR,
profiles, Phase I code, fixtures, result files, historical protocols,
native trial and architecture metadata. Do not install global packages.
No dense production Jacobian, VJP in the native engine, F-scale extension,
binary32 derivative, shadow arithmetic, replay acceleration, general
framework or hosted scientific workflow.

Stop on any changed primal byte or protected file, unreviewed math,
unsupported AD primitive, absent independent reference, unresolved dose
encoding, corrupt archive, ineffective fault test, inability to audit or
insufficient resource estimate. Preserve the failure. Even if all checks
succeed, return the bounded development report and request independent
review **before calibration**. Later work must separately approve the
[freeze checklist](DYN-001-PROTOCOL-DRAFT.md#freeze-checklist).
