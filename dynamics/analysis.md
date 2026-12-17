# Exact development analysis · v1

The development runner produces two complete analyses, indexed by execution.
See the [worker schema](schema.md) for the unmodified source frames. Keep the
whole directory even if a control fails. This specification supplies **no**
numerical acceptance tolerances.

## Addressing and arithmetic

The index maps each analysis filename to `[size, sha256]`. JSON is canonical
as in the worker schema. `coordinates.json` is the address book in valid site
order, then one signed margin. Each row is `[site, indices, physical]`.
Indices are zero-based in original axis order. Physical counts scalars
in event order starting at zero. For global ties use physical order on
the 29,680 sites' entries. Use the margin separately at ordinal 29680.

In JSON, exact dyadic zero is `"0"`. Otherwise use signed lowercase odd hex
integer, `@`, signed decimal power of two, no leading zeros or plus. For
instance `"-7@-1"` is minus three and a half. Keep original signed zeros in
the source frames. Arithmetic differences have one zero.

Each `{execution}-{key}.bin` is a vector of these same numbers. Encode zero
as the two bytes 00 00. Otherwise write the signed byte count (little-endian
two's-complement i16, negative for negative value), exponent (i32 little-endian),
then the minimal unsigned little-endian odd magnitude. At most 17,000 bytes
per magnitude and exponent in [-140000,140000]. A count cannot be inferred
from a missing file. Each whole vector has 29,681 entries. The only shorter
vectors are the 577-entry Taylor vectors, in POST, logits, margin order.
Use wider integers than either endpoint. Compute sums and squared norms
exactly, compare ratios by cross products. The signed margin in A and B
uses binary64 subtraction and the C margin uses exact subtraction before
forming any quotients. No intermediate binary64 C exports.

## What is stored

`{execution}.json` contains the following maps. Names of C calls are
[worker keys](schema.md). A central key is `D{bits}-{direction}-{k}`.
The anchor for each precision is the unedited call at that precision.

- `margins` stores the exact ordered contrast of every anchor, endpoint and
  push, plus C central slopes. `counts` gives length, numerical zeros and
  binary64 subnormals (null for C) per measured or central tuple excluding
  the appended contrast. `writes` counts independently observed edits.
- `loss` indexes signed difference vectors by key. Pair keys are
  `AB-`, `AC-`, `BC-` plus `primal` or a direction. C uses 384 bits,
  step 8 for pushes. `conditional-` compares B's full seed against its
  independently indexed insertion. `inc-{call}` stores a signed endpoint
  minus anchor, and `D...` stores the exact signed central quotient. For
  these two families the vector itself is the quantity, with no loss row.
  `gap-{key}` is lower minus next higher precision for each C anchor,
  signed endpoint, increment and central. `step-{central}` is previous
  minus current central at fixed precision, k=1..8. Zero has only step 8.
- Each loss cell is
  `[count, unequal, first, worstAbs, signedAtAbs, worstMixed, signedAtMixed,
  mixedDenominator, sumSquared, lost]`. The three indices address the global
  coordinate array. A null first means no difference. Lost counts candidate
  zeros with a nonzero comparator. Absolute and mixed maxima are over all
  valid entries with denominators 1 and `1+abs(comparator)` respectively.
  Norm is the square root of the exact sum of squares. Use the separate
  global and layer cells, `post5.last`, `logits.last` and `margin.last`.
  `all` is a descriptive aggregate excluding the margin, never a pooled
  acceptance gate. No threshold excess exists without a sealed limit.
- `mass` is ordered by query, layer, head. Per valid row retain signed sum
  minus target (one for primal, zero for a push), sum of magnitudes, and
  for A/B anchor rows also the maximum absolute measured unit-shift
  response and maximum absolute algebraic response `p_i*(1-sum(p))`.
  `dual` separates A and B pushes vs the B pull. In depth order, then
  margin, store push contraction, pull contraction, signed difference and
  `1+abs(pull)` for each. Pulls always have four input rows.
- `rates` records each successive step-change ratio as the pair of keys
  whose elementwise absolute values are its numerator and denominator.
  Retain counts of zero denominators (undefined), increases in magnitude
  and sign reversals. `noise-{direction}` holds the coordinatewise largest
  absolute 256 to 384 central gap at steps 6..8. `shape-{direction}` is a
  bit mask per scalar. Bit 0 marks `16*d8 <= d7+128*N` and bit 1 marks
  `256*d8 <= d6+2048*N`. `shape` counts masks 0..3. These flags alone
  cannot select a branch. Both still need `d8<=S` and the longer branch
  also needs `256*max(d7,d8)<=S`. No S is available.
- `pred-{path}-{direction}-{k}{m|p}` is the signed linear prediction
  from A or B. `res-` with the same suffix is C384 signed increment minus
  prediction. `taylor` gives `[r²,4*gap²]` in the three readout groups
  for each suffix, with gap the norm of the **increment** change from
  256 to 384 bits. `pairs` references the five successive pairs starting
  at k=0..4 per sign, direction and path. To obtain the noise term add
  `h*T` to the square root of the second field. T is unsealed. No claim
  of a rate, a floor-limited response or derivative eligibility.
- `violations` lists measured structural contradictions and `unresolved`
  lists decisions withheld by design. Complete independent recheck
  additionally requires the entire inventory, FP controls, every receipt
  and the repeat comparisons. Cross-path numerical differences are data.
  Neither a small difference nor a large one sets a development threshold.

The verifier rederives the addressed records and the exact bytes of every
vector from the original payloads. It does not import the first comparator.
Digest equality is relative to the separately pinned root. There is no
attestation of the machine or the honesty of the person recording it.
