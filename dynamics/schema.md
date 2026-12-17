# Development v1 · interface freeze

Only [case.json](case.json) is executable. All its inputs are retired permanently.
This is a development data contract under the [handoff](../docs/DYN-001B-HANDOFF.md).
It gives no qualification limits or prospective selection rules. The POST covector
is an explicit unit vector with signs ++-- repeating. The margin is logit 7 minus
19. No tokenisation, random generation or continuation.

## Calls

Two executions numbered 0 and 1, each ordered N, A, B, then C in increasing
precision (160, 256, 384). Each C anchor is followed by e5 then alternating
in increasing step index, minus then plus, then active zero minus and plus at
index 8. A call has key, path, p (precision bits), direction, k and sign.
The last three are null, null, 0 for anchors and whole FP64 bundles. C keys
are C followed by precision and, for edits, `-{direction}-{k}{m|p}`. All
other keys equal the path. A branch ID is the execution number, hyphen and
key. There are 120 calls per execution. Only one outstanding call is allowed.
Each call gets a fresh child with binary stdin, binary stdout and one
`DYN ` line of canonical JSON on stderr. Additional runtime warnings are
retained. No scratch memory or caches shared across calls.

FP64 tensors use little-endian binary64 in the exact axis order in case.json,
last index fastest. A tuple concatenates all 22 in site order, 30,160 dense
slots. Keep 29,680 valid slots including both skip copies. Masked key tails
must be positive zero. Each N and A order is the hash of 812 consecutive
native event headers, each five signed 32-bit little-endian integers in
physical order. Native event bytes total 253,680. B and C have null order
and zero native event bytes. Never transpose dimensions to facilitate a match.

- N reads the four little-endian signed int32 IDs. It emits `primal` tuple
  followed by `plain` logits [4,512] from a separate unobserved call.
- B reads the IDs followed by three direction vectors and the probe in
  order. Its response is a primal tuple, three `push` tuples, then three
  `conditional` tuples (alternative injection), then `pull` [6,4,64] for
  layers 0 through 4 POST and the margin. Use the full input pullback.
- A consumes `DYA1f64\0` (8 bytes), the 32 raw order hash bytes, 32 raw N
  payload hash bytes, B-format input and N payload. Supply the validated
  SHA-256 of this entire packet independently as its sole argument. Validate
  profile, locked checkpoint, literal directions, order, length, hashes and
  shapes before use. This authenticates relative to the trusted launch and N
  record, never against a dishonest launcher. A emits three `push` tuples,
  `phase` [4,4,2] cosine then sine, `radius_inverse` [4,5,2] attention then
  FF, `final_inverse` [4] and `sigmoid` [4,5,172].
- Both A and B finish with `shift` [4,5,8,4] for local unit shifts,
  `before` and `after` [3,64] PRE tangent writes and `slope` [3]. Store
  primal and each direction in its own field namespace.
- Each C request uses exactly one DYI1 frame. Response is DYO1 kind 3
  followed only on edit by kinds 4 and 5. Use the [closed wire contract](../docs/DYN-001B-HANDOFF.md#c-wire-contract)
  including the signed exponent bounds, positive requested zeros, exact PRE
  and the full site-ID-major causal domain. Kind 2 is rejected. Precision
  200 is available only for legacy checks. C reads the fixed IDs directly.
  No analytic derivatives enter this program.

## Archive

No unlisted bytes in completed archives. Reject symlinks, hard links, duplicate
keys, nonfinite JSON or numeric type substitutions. Use ASCII JSON with sorted
keys, compact separators, no trailing newline, finite numbers only. Every hash
is SHA-256 lowercase hex unless specified. Closed records use these fields.

- `manifest.json` contains schema `noetome.dyn.v1`, role `development`, case,
  ordered plan, parent, source (commit, tree and file hashes), build (build
  records with actual argv, input hashes, compiler and binary identities,
  locked weights, promoted weights, libraries and Python), environment
  (host, CPU, affinity and versions).
- `index.json` contains schema, 128-bit random hex attempt, manifest byte
  hash, state, reason, rows and analysis. Each row has id, state, record
  and receipt hashes (null until completion). Publish by atomic replacement,
  in order from planned to running to complete. An error or interrupt stops
  new launches, retains the partial files, and leaves a prefix of completed
  rows. Open or complete has null reason. Interrupted has reason error,
  interrupt or analysis. Never reopen or overwrite a run.
- `branches/{id}/` holds `request.bin`, `payload.bin`, `stderr` and
  `record.json`. Record has id, manifest hash, spec, order, event_bytes,
  request and payload hashes, ordered fields and stable digest.
  Each field has name (slash-separated role, optional direction and site),
  axes, shape, dtype (`<f8` or `DYO1.p.kind`), byte offset, byte size and
  sha256. C endpoint field shape [29680] uses valid scalar ordering.
- Stable digest input is the concatenation of length-prefixed byte strings.
  Prefix each with its unsigned little-endian 32-bit length. Strings in
  order are raw schema ASCII, canonical case JSON, canonical spec JSON,
  canonical order JSON, raw request digest, then each canonical field JSON.
  Timing, paths, PIDs and volatile FP flags never enter numerical equality.
  See [golden.json](golden.json) for byte examples and digest pins.
- `receipts/{id}.json` has id, zero-based ordinal, attempt, manifest and
  canonical build hashes, unique 128-bit launch hex, pid, start_ns, end_ns
  (UTC epoch), elapsed_ns (monotonic), rss_kib (wait4), status, stderr hash,
  code, stable and command. A completed child must report the same pid,
  cpu, threads (one computation thread), entry and exit [round, MXCSR,
  exceptions] and integer detail. N records observed byte count and both
  plain FP triples, both full FP triples, then plain and full core ns.
  A records 44 reciprocal factors, 16 phase pairs and
  3440 gate values. B records 3 alternative pushes, 6 pulls and intra/inter
  thread counts, then total OS tasks and how many have CUDA runtime names.
  This distinguishes the CPU thread setting from any helper created during
  reverse mode by a CUDA-linked build. C records precision, kind, active writes, MPFR flags and
  UTC epoch ns just before weight loading, then three monotonic durations
  in ns for initialisation, evaluation and export. Subtract launch UTC ns
  from that first timestamp for startup through request parsing.
  Store any failed call's partial bytes and actual exit separately. The
  runner and offline analysis are bookkeeping processes outside the scored
  call census. A PID or hash alone cannot prove independent execution.
- `analysis/` contains the closed report and derived payloads. The index
  binds each by name, size and hash. Compute raw signed errors for A–B, A–C
  and B–C, layer/site and last-row groups, both dualities, shift, invariants,
  precision, step and one-sided Taylor tables. Keep exact central and
  difference arrays in valid order. Recheck independently from the original
  samples. No tolerance grading. Verification outputs live outside the input
  tree. Pin the final index hash separately.

The test-only role `fixture` has source null, build {}, CPU 2 and the hand-written
two-row archive in [test_contract.py](test_contract.py), including the duplicate
boundary and a structural padding slot. It has no analysis files. It cannot
satisfy the development inventory. Engineering control equality is exact here.

Require the [scoped exits](../docs/DYN-001B-HANDOFF.md#entry-checks-and-stop-line).
An absent requested root is operational (2). An empty or interrupted directory
is incomplete (3). A pinned index mismatch or damaged completed claim is an
integrity error (4). A demonstrated engineering contradiction remains 1 even
with unfinished work. Inventory success covers structure only. Missing
prerequisites block dependent scientific scopes. Only fixtures can exercise
positive gate states. Never pass a qualification seal or interpret an
engineering exit as scientific approval.

## Interpreting development receipts on Linux x86-64 glibc

These checks apply to saved v1 records. In each outer and inner triple,
`fegetround` reports x87 rounding (0, 0x400, 0x800 or 0xc00). The low
16 bits of MXCSR encode the separate SSE state. The combined
`fetestexcept(FE_ALL_EXCEPT)` mask is 0x3d. Every corresponding set
MXCSR bit must occur in the combined report. Extra x87 flags are possible.
An impossible mask, mode or subset relation is a receipt fault (4).
A consistent measurement with non-nearest rounding, control bits other
than `MXCSR & 0xffc0 == 0x1f80`, invalid, division by zero or overflow
violates engineering policy (1). Require cleared combined flags at entry,
including both N inner entries. Inexact and underflow at exit are recorded
and permitted. These records do not separately attest the x87 trap mask.

The protected native [environment self-test](../src/core.c) records the
entry state before operating on half the minimum normal. Using that
subnormal operand can set MXCSR.DE (0x02). This bit lies outside 0x3d
and survives `feclearexcept(FE_ALL_EXCEPT)`. Both historical N calls per
execution report inner exit 0x1fa2 (default controls, inexact and DE)
with combined 0x20. DE alone neither fails the check nor identifies the
origin of any later denormal operands.

B reports one intra-op and one inter-op thread. The recorded OS task
and CUDA-named helper pair must be [1,0] or [2,1]. Other counts contradict
this single-computation-thread profile (4). A name is limited telemetry,
not proof of idleness. C records MPFR flags from the six-bit domain
0x3f. Undefined bits invalidate the receipt (4). A defined flag other
than inexact (0x08) is an engineering violation (1). Inventory checks
receipt integrity without grading measured policy violations.

## Controls on each completed branch

Check every observed POST against the next PRE in the same position,
for layers 0 through 3, with **byte equality** including zero signs.
This covers N and B primals, all A and B pushes, B conditional tuples
and every C anchor and endpoint at its own precision. Compare embedding
to layer-0 PRE the same way, except at position 3 for a tangent or
edited C endpoint. There the insertion is live. Check the FP64 before
and after copies against the embedding tangent and observed push PRE,
respectively. Check C before and after frames against the anchor and
endpoint PRE, and check the exact signed dose separately.

Arithmetic controls use numerical equality. Require zero before, the
literal direction after and at push PRE, slope from the final two
ordered logit tangents and agreement of all B conditional and full push
sites for each direction. Both zero signs are numerical zero. Preserve
all signs in the source, typed copies and repeat digests.

A discontinuity or failed FP64 control in consistent, correctly encoded
observations is a measured engineering contradiction (1), even for a
completed prefix. A malformed record, inconsistent duplicated field,
incorrect frame association or false derived claim invalidates evidence
(4). The complete report still has to reconstruct independently. A later
integrity error takes precedence over earlier measured contradictions.

## Unpublished files

Inspect a stationary private snapshot. Check ancestors before descending.
Reject links, multiple names for one file, nonregular payloads, unexpected
names and extra nesting, even on interruption. A missing root is operational.
Before the initial index, only the empty branch and receipt directories,
manifest and temporary index may exist. An unpinned empty root remains
incomplete. An unfinished call may retain partial files only under its
assigned names. A temporary `.next` must be a single-link regular file
of at most 1 MiB. The runner starts analysis only after every call.
Allow partial analysis files only at the eventual flat names and at most
128 MiB apiece. Do not parse them as published results or count them as
coverage. Closed archives require the entire inventory without `.next`.
This offline reader does not defend against concurrent directory replacement.

## Host-dependent coverage

For engineering scope with a completed A call, inspect executable
mappings of the **verifier** in `/proc/self/maps` (maximum 2 MiB).
Require one identifiable `libm.so.6` image and a regular, nondeleted
backing file up to 64 MiB with matching device and inode. Compare its
SHA-256 with the recorded library. Never select a host path from archive
contents. The JSON `libm` object records both digests, status
(`match`, `mismatch` or `unavailable`) and the checked and blocked
phase and sigmoid fields. Only a match enables bitwise pow/cos/sin and
exp replay. Matching bytes alone do not attest dispatch, CPU features,
interposition, Python implementation or the full execution environment.

On mismatch or unavailable identity, continue the ordered reciprocal
radius checks (including square root), all structural checks, repeats,
and both complete arithmetic reconstructions when present. A blocked
field prevents engineering success. Report `numerical: false` for
incomplete engineering coverage and count reconstructed executions
separately. A verified contradiction still takes precedence (1 before 3),
and integrity faults override both (4). Inventory never needs host replay.

## Versioned build provenance

The v1 case, worker packets and stable numerical digest inputs are unchanged.
The source file inventory must match the archived Git tree. Trees predating
`dynamics/provenance.py` require the original closed build record and report
`runtime_inventory: linked-only`. Never insert later hashes into those
records. Trees containing that module require an additional `build.runtime`
object. Its schema is `noetome.dyn.maps.v1`. The two other keys are
`extensions` (module name to basename) and `images` (selected executable
image basename to lowercase SHA-256). Include every image in
`build.libraries`, the union with the existing linked census. Require
agreement on overlaps. An unknown version, absent required image, colliding
basename or changed binding invalidates this provenance. Both manifest and
per-process build references bind it. Use the updated reader for new records.

The [probe](provenance.py) runs in a separate Python process with the
runner's CPU settings and 60 s timeout. Import NumPy and PyTorch, initialise
CPU autograd with a two-element sum, then inspect current executable
mappings. Bind math, torch._C, NumPy core multiarray/umath and NumPy linalg
extensions by mapped device and inode. This profile requires dynamic
LAPACK, libtorch_cpu and libm.so.6. Select mapped BLAS, LAPACK, math,
CPU Torch, parallel and Fortran runtimes by the explicit patterns in the
probe and verifier. Include the Torch global loader and CUDA driver,
runtime and solver when mapped to distinguish helper dependencies on
this CUDA-linked installation. Their presence does not establish GPU
execution. Exclude unrelated codecs, I/O and other incidental mappings.

Cap maps input at 2 MiB, selected images at 32, each file at 512 MiB and
their total at 1 GiB. Emit names and digests only, sorted without addresses
or host paths. Require stable backing file metadata across hashing. The
runner compares manifests before and after the planned calls. A missing
required backend or ambiguous mapping prevents recording on that profile.
The reader checks recorded structure and agreement. To verify the actual
installed bytes repeat the separate probe and compare its object to
`build.runtime`. Neither import snapshots nor linked dependencies prove
which functions executed, expose every later load or track in-memory edits.

## Signed zeros at the active C control

The [draft, §3](../docs/DYN-001-PROTOCOL-DRAFT.md) requires numerical
equality to the anchor at every site under a real add-zero operation.
An edited endpoint and an unedited anchor have different call identities.
Report any opposite signs of exact zeros between them under
`active_zero_sign_changes`, keyed by endpoint, with count and first
zero-based valid ordinal. The change alone does not violate numerical
equality. The stronger byte checks still apply to the unaffected prefix
(including the whole embedding), direct copies, before/after associations
and same-path repeats. Never discard the original signs or accept negative
zero in a structural padding slot.
