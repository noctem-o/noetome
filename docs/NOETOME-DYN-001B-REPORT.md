# NOETOME-DYN-001B-REPORT.md

**ENGINEERING READY FOR INDEPENDENT AUDIT**

A fresh capture and a fresh repeat produced 240 process receipts. The
read-only verifier reconstructed both executions from the saved bytes,
reconciled all 120 pairs and found no engineering control violations.
All 19 archive challenges produced their specified exit **and** reason.
The largest observed absolute difference between the three paths on
a tangent component was about $6.34\times10^{-15}$. It occurred in
an attention score. There is no acceptance limit for that difference.

This is a development demonstration on **one retired input**. The
[protocol](DYN-001-PROTOCOL-DRAFT.md) remains **DRAFT**. The design
re-audit cleared bounded development only. No prospective cases, D1–D5
experiments, S or F studies, calibration, confirmation, threshold fit or
scientific qualification were performed. Phase I dispositions stand.

## Reproduce the evidence

| Identity | Value |
|---|---|
| Reviewed parent and stacked base `noetome-dyn-001a` | `ca55d582c22a6c603b72562875298a06e61cd396` |
| Main at start, without the reviewed design | `e20dc046a32a685aa4cf40254e2ca9e3f67815d7` |
| Measured source on `noetome-dyn-001b` | `00a499bf469f788398775b793999622ccd099ab8` |
| Source tree | `b71ef51eb0d69bc388f532f55f950f2f794e8adf` |
| Attempt | `12566a38d1c5be25a9736eda0d23369b` |
| SHA-256 of `index.json` | `d7186133bcfd0de309a26e40e98ea6ba9362b1431be6dbd11383a571504aaee7` |
| SHA-256 of `manifest.json` | `9cd2b7fa63e356a8df0ca01ca99cf6c6ed7c5fa7b3738cd3ed8843323482862c` |
| SHA-256 of either execution's analysis JSON | `db2c71e3b5fc9fed045513da326dac4f7cd0d6c8799e422599d19a244078a8db` |

The report follows the measured commit. Use that commit for rebuilding.
The code and the two private, content-addressed artifacts have distinct
identities. The assignment custodian holds the following objects under
`objects/<sha256>.tar.zst` in the DYN-001B evidence store. They are
read-only local copies, with no public hosting or storage guarantee.
Request both digests for an independent transfer.

| Object | SHA-256 |
|---|---|
| Measurement, 240,649,149 compressed bytes | `d837c750828acf3e27a7b113bf6669f5d9d4921135631765a2007f8d6cd59b4b` |
| Verification records, fault outcomes, timing and file list | `cfe17f4f2178ae9dd2f892a65c702f0298370899cf5e0e3eaf53e51a9f04c5e8` |
| `g-files.sha256` inside the verification object | `56f74f1ce14b8ed5300c1e01986d5ad6ce6bc93eaecbe0255ec95beb75f01238` |

Check the two compressed byte hashes before unpacking into **separate**
new directories. The measurement root contains `index.json` directly.
The following uses absolute paths in `DYN_ARCHIVE` and `DYN_VERIFICATION`.
Run from a checkout with the measured Git objects. No weights, NumPy,
PyTorch, compiled workers or network are required for this check.

```sh
DYN_PIN=d7186133bcfd0de309a26e40e98ea6ba9362b1431be6dbd11383a571504aaee7
(cd "$DYN_ARCHIVE" && sha256sum -c "$DYN_VERIFICATION/g-files.sha256")
scripts/cpu python -S -m dynamics.recheck "$DYN_ARCHIVE" --expect "$DYN_PIN" --scope inventory
scripts/cpu python -S -m dynamics.recheck "$DYN_ARCHIVE" --expect "$DYN_PIN" --scope engineering
```

All 2,353 extracted files matched. The engineering result on the
extracted copy matched the original decision byte for byte. See the
[build and execution instructions](../dynamics/README.md) for the
separate rebuild, fresh capture, tests and fault commands. Keep the
original and every attempted reproduction separate. The content hashes
bind bytes. They cannot establish who ran a process or prove an absence
of fabrication.

## What the three paths measured

Fixed IDs `[1,17,91,17]`, zero-based position 3, block 0, a single
addition to `residual.pre` **after** lookup, at zero dose. The ordered
readout is logit 7 minus 19 at that position. The 64 learned-coordinate
seeds are $e_5$, $(-1)^j/8$ for $j=0,\ldots,63$ and the zero vector.
All literal inputs and the repeating `++--` POST probe divided by eight
are [registered](../dynamics/case.json) and permanently excluded from
future panels. The same fixed probe is used at each depth.

The derivative target is the [smooth activation computation](DYN-001A.md#4-primitive-rules)
with earlier positions fixed, both residual skips live and the current
K and V recomputed. It is conditional on the input and its prefix.
No derivative of token IDs, derivative of a machine rounding function,
complete sequence Jacobian or worst-direction gain is inferred.

1. **N and A.** N used the unchanged `Engine(profile="fp64")`. Plain
   and full logits were identical byte for byte. Independent enumeration
   matched 812 headers and 253,680 event bytes. The engine returns the
   order digest and the arrays. There is no raw header tape. A consumed
   the bound packet offline, checked the promoted image, locally replayed
   the primal sites and propagated the specified ordered binary64 rules.
   It approximates smooth actions using the recorded native trajectory.
   Phase pairs, inverse radii and sigmoid values are reconstructed
   coefficients. The packet hash is meaningful relative to the bound
   N evidence and trusted launch.
2. **B.** A separately written eager CPU float64 PyTorch graph loaded
   named weights from the locked `.pt` file. A separate test matched
   all 260,032 promoted learned words to the binary image and verified
   the tied output. It used valid causal slices, generic forward AD and
   six reverse probes. The full-sequence seed and independently indexed
   final-row insertion produced numerically equal pushes at all sites.
   Earlier push rows were zero. All 1,152 earlier-row components of the
   six full pullbacks were nonzero in each execution. They contract with
   zero seed components. Treating the earlier pullback as zero would
   erase evidence of the larger input domain.
3. **C.** An isolated derivative-free adaptation of the historical MPFR
   primal used layer-major evaluation, descending reductions and exact
   dyadic additions. Each call started afresh. At 160, 256 and 384 bits,
   each precision has one unedited anchor, 36 signed nonzero endpoints
   and two active zero additions. The nonzero grid is $h_k=2^{-8-4k}$,
   $k=0,\ldots,8$. Both zero writes at step 8 reproduced the entire
   unedited site frame at their precision. The comparison below uses
   the exact difference of the two stored 384-bit endpoints divided by
   $2h_8$. This central estimate has finite-step and precision errors.
   The 200-bit option was used only for historical export parity.

Each execution contains 601 fields. Each complete site tuple retains
29,680 valid scalars at 22 boundaries, including both copies of the
attention residual, all four positions and all logits. FP64 storage
has 30,160 slots. The 480 structural tail slots are positive zeros,
excluded from all losses. C omits only these tails. Each A and B bundle
records three writes, C records 114. The [schema](../dynamics/schema.md)
and [analysis key](../dynamics/analysis.md) define the exact bytes,
coordinate order, grouping and estimator signs.

## Observed discrepancies

Both executions yielded identical numerical records. Values below are
rounded for display. The first named path minus the second gives the sign.
`primal` compares anchors and `alt` denotes the alternating direction.
Counts are numerically unequal scalars out of 29,680 in one execution.
Coordinates of the largest absolute error are all `attention.scores`,
ordered by position, layer, head and valid key. The mixed maximum uses
$|a-c|/(1+|c|)$ and may occur elsewhere. The norm is for the flattened
tuple. These whole-tuple summaries do not replace the layer cells.

| Pair | Quantity | Unequal | Peak coordinate | Signed peak | Max mixed | 2-norm | Signed margin difference |
|---|---|---:|---|---:|---:|---:|---:|
| A−B | primal | 26,226 | 2,1,3,1 | 5.062617e-14 | 3.352011e-14 | 3.419785e-13 | 3.552714e-15 |
| A−C | primal | 29,128 | 3,3,6,2 | 5.689431e-14 | 2.607422e-14 | 3.479512e-13 | 1.109933e-14 |
| B−C | primal | 29,128 | 2,3,4,2 | −4.729324e-14 | 3.000128e-14 | 2.916262e-13 | 7.546612e-15 |
| A−B | $e_5$ | 6,952 | 3,1,6,3 | 4.385381e-15 | 4.065614e-15 | 2.862150e-14 | −4.440892e-16 |
| A−C | $e_5$ | 7,412 | 3,2,0,2 | 6.344625e-15 | 6.318116e-15 | 2.516379e-14 | −2.261758e-16 |
| B−C | $e_5$ | 7,412 | 3,1,3,2 | −4.369576e-15 | 3.172671e-15 | 2.097127e-14 | 2.179134e-16 |
| A−B | alt | 6,967 | 3,1,3,3 | 3.774758e-15 | 2.450170e-15 | 2.886460e-14 | −1.110223e-16 |
| A−C | alt | 7,412 | 3,1,3,3 | 4.907726e-15 | 3.191023e-15 | 2.562752e-14 | −8.378418e-17 |
| B−C | alt | 7,412 | 3,2,2,3 | −4.044814e-15 | 3.281083e-15 | 3.036202e-14 | 2.723812e-17 |

For each pair the first numerical difference was at channel 0 of
block-0 attention RMS, position 0 for the primal and 3 for the two
nonzero pushes. All three zero comparisons and all three B insertion
comparisons were zero. The displayed primary comparisons lost no
nonzero reference entry to a candidate zero. No binary64 subnormals
were counted in the observed site tuples. Sticky flags alone cannot
locate losses inside operations.

| Ordered margin | A | B | C |
|---|---:|---:|---:|
| Anchor | −0.00114818629484148 | −0.0011481862948450328 | −0.0011481862948525795 |
| $e_5$ slope | −0.00022162523474955620 | −0.00022162523474911211 | −0.00022162523474933003 |
| Alternating slope | 0.00014611335543823767 | 0.00014611335543834869 | 0.00014611335543832145 |
| Zero slope | 0 | 0 | 0 |

The following are maximum absolute residuals. The duality columns compare
each push to the same B pull, with POST and margin kept distinct.

| Path | POST duality | Margin duality | Probability mass | Tangent mass | Measured unit shift | Algebraic shift from stored probabilities |
|---|---:|---:|---:|---:|---:|---:|
| A | 7.168745e-16 | 2.260562e-16 | 2.359224e-16 | 1.804112e-16 | 2.220383e-16 | 2.055263e-16 |
| B | 7.058156e-16 | 2.180331e-16 | 2.498002e-16 | 2.857957e-16 | 0 | 2.176160e-16 |

The unit-shift result warrants review. A retained 105 nonzero outputs
out of 400 valid shift entries. B returned all zeros. The exact
$p_i(1-\sum_j p_j)$ diagnostic on the **stored** probabilities was
nonzero on both paths. The derivative of a common shift in the real
softmax is zero. A uses a rounded ordered dot with the recorded mass,
while B uses its library rule. These observations alone cannot attribute
the difference to a specific instruction or establish relative accuracy.

## Precision and finite-step observations

The two precision gaps use matched inputs and steps. Each entry below
is the largest absolute change over valid components and the margin for
the indicated family, rounded for display.

| Precision change | Anchor | Endpoint | One-sided increment | Central quotient |
|---|---:|---:|---:|---:|
| 160 to 256 bits | 3.213702e-46 | 5.466951e-46 | 6.491853e-46 | 2.514946e-34 |
| 256 to 384 bits | 5.490220e-75 | 8.525264e-75 | 8.183617e-75 | 5.741177e-63 |

At 384 bits the maximum absolute central change from step 7 to 8 was
6.242226e-23 for the basis direction and 5.923001e-23 for the alternating
direction. The corresponding margin changes were 1.316442e-27 and
2.892703e-27. Both shape inequalities held on all 29,681 entries per
direction, including structural zeros and the extra margin. The step
cap and both precision caps remain unset. These observations cannot
establish reference eligibility.

For example, the positive basis step at index 8 gave A-based one-sided
Taylor residuals of 1.282676e-24 for the last POST norm, 3.149106e-24
for the last logit-vector norm and 2.621909e-28 for the absolute margin.
The corresponding B-based residuals were 1.282560e-24, 3.150190e-24
and 1.417059e-28. Each execution retains 72 signed prediction and
residual pairs, 255 discrepancy vectors with 102 groups each, and 36
duality comparisons. No rate, sign resolution or error budget follows
from this grid.

## Build, execution and validation

The local session record identified OpenAI `gpt-6.3-astra`, persistent
reasoning, default tier and `codex-cli 0.177.4`. Neither a separately
selected Extra High setting nor the provider backend could be verified
independently. The numerical work ran locally on CPU 2 of an AMD Ryzen
7 5800X3D, x86-64 Arch Linux 7.3.8-arch1-1 with glibc 2.44. The profile
used nearest-even, masked exceptions, gradual underflow, no FTZ/DAZ
and one computation thread. The numerical dispatch used Python 3.14.10,
NumPy 2.5.5, PyTorch 2.15.0+cu132 on CPU, GMP 6.3.0, MPFR 4.2.2 and
GCC 16.2.1 20260810. The [build](../dynamics/Makefile) is opt-in.
The manifest records the expanded commands, 42 source file identities,
all four locked data files, the promoted image and 43 linked libraries.

| Component | SHA-256 |
|---|---|
| GCC driver | `8aac907d6fbf40394b424b5fa4a2ad1aa291dac7d3a0315c5b415c1f5ace1287` |
| libm | `c4ffbff821afaa0fdf871390db8b4e7dfed32a3f35b4fb5f66855009476971e8` |
| Native FP64 | `6f96ad1f461d272af294acadf41259648d61350f7d009df330d0f37a2520c9d7` |
| Offline tangent | `2771d46b7f814a2c97ecf37957cc7e6785615e43316ec6553e3e4efdc8c6eced` |
| MPFR primal | `50acef4a5817c597d1bd71e64d633f44e29451cc4b50809f5fcbe91151070c26` |

A clean source rebuild matched all three binaries and their build records.
The runner took 80.759 s with a peak of 2,190,400 KiB. Inventory took
15.329 s and engineering reconstruction 61.474 s, both with exit 0.
The archive contains 604,228,581 bytes including 300,707,750 bytes of
worker payloads and 301,644,752 bytes of analysis. Median elapsed time
per child was 84.05 ms for N, 8.44 ms for A, 2,081.21 ms for B and
99.63 ms for C. These include startup. Child high-water RSS from
`wait4` can include inherited launcher memory. It does not isolate
the memory used by a kernel.

| C bits | Calls | Median startup ms | Initialization ms | Evaluation ms | Export ms |
|---|---:|---:|---:|---:|---:|
| 160 | 78 | 1.173 | 17.421 | 47.979 | 2.562 |
| 256 | 78 | 1.177 | 17.374 | 72.368 | 3.215 |
| 384 | 78 | 1.192 | 18.960 | 87.979 | 4.371 |

### Checks and retained failures

- The protected core suite completed 29 tests. The metrology suite
  initially reported two missing SentencePiece setup errors. With
  SentencePiece 0.2.3 in an assignment-only cache, all 37 completed.
  Five existing sanitizer targets completed. The seven checked Phase I
  binaries matched their recorded identities. No protected files changed.
- All 65 development tests completed successfully. These include a
  hand-written archive, adversarial primitives and an exact polynomial
  round-trip. One AD fixture initially aliased expanded storage. Explicit
  independent storage fixed it. A synthetic test expected denominator 1
  for a pull of 3. The correct mixed denominator is 4. Only that assertion
  changed. Legacy parity covered all 29,680 triples including low parts
  and outward gaps at 200 and 256 bits.
- Initial B diagnostics found an invalid FP flag even on tensor creation
  with deterministic memory poisoning. Disabling only that fill while
  retaining deterministic dispatch produced byte-identical B output and
  only the inexact flag. A scalar CPU pull also reproduced a CUDA-named
  helper task. Both B receipts report two OS tasks, one CUDA-named, and
  one intra-op and one inter-op thread. The Python 3.14 Torch JIT warning
  remains in stderr. No GPU evaluation or compilation was requested.
- A timing-only change added a C startup boundary before integration.
  All four saved precision anchors remained byte-identical. All 234
  integrated C calls recorded only the MPFR inexact flag. All 240 worker
  exits were zero. There were 240 distinct PIDs and launch identities.
- On separate copies the [challenge plan](../dynamics/challenge.py)
  produced 15 integrity errors (4), three measured contradictions (1)
  and one honest interruption (3). The measured cases were an earlier-row
  perturbation, an altered phase and a repeat-only zero sign change.
  Rehashed signed differences and a false summary were both rejected.
  All original file hashes still matched after the challenges.
  Local validation is separate from the repository's informational
  hosted architecture workflow.

## Handoff for independent review by Neon or Claude

One investigator wrote all three paths and both comparison implementations
in separate stages. The reference interfaces preceded cross-path
comparisons. The reader imports neither numerical evaluators nor producer
or comparator code. Shared authorship, host, weights and mathematical
assumptions still permit correlated errors. Reconstruction of saved bytes
is distinct from independent laboratory reproduction or acceptance.

1. Check the two content pins and source ancestry first. Reconcile calls,
   full payloads and native event order before consulting summaries.
2. Independently derive the final-row cut, live grouped self K/V, two
   skips, tie behavior and margin orientation. Check the unit-shift
   difference against the exact library build. Inspect both insertion
   paths and the six full pullbacks.
3. Rebuild selected central differences directly from the signed wire.
   Challenge cancellation, realized dose, mixed denominators, precision
   separation and the two step branches. Cross-check the raw error at
   score coordinate `[3,2,0,2]` for the basis direction.
4. Distinguish reproduced worker outputs, receipt reconciliation and
   regenerated arithmetic. Review the memory-fill choice and the limits
   of same-host FP checks before relying on portability.

No independent acceptance is claimed. Independent review, a separate
budget justification, custody controls and explicit authorization remain
prerequisites for any later qualification. This assignment stops at the
engineering evidence gate.
