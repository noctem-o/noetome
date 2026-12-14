# A rival explanation for the sign reversal

This is a post hoc mathematical diagnostic. The doses and endpoints are already
known. It adds no release criterion. The concern that a local approximation can
miss a finite effect is also studied in [AtP*](https://arxiv.org/abs/2403.00745).
Here the manipulation is scaling one last-row head, with one fixed margin.
The specific argument below follows from this checkpoint's readout equation.

## Could the last RMSNorm alone explain the change of sign?

Write z for the final residual before normalization, d = 64, ε = 10⁻⁵,
r(z) = √(z·z/d + ε). Let c be the elementwise product of the learned final RMS
gain with the difference of the two fixed output rows. Then m(z) = c·z / r(z).
Let x = z(0), v = z′(0), r₀ = r(x), m₀ = m(x). Define

    g = c − m₀ x/(d r₀)
    δ = z(α) − x
    B = r(x+δ) − r₀ − x·δ/(d r₀).

B ≥ 0 because r is the Euclidean length of the affine vector (z/√d, √ε).
The supporting plane at x therefore lies below its graph. Subtraction gives
the following exact identity, with m′ the derivative along the removal path.

    r(z(α)) [m(z(α)) − m₀] = α r₀ m′(0) + g·(δ − αv) − m₀ B.

For an affine residual path δ = αv, the middle term vanishes. For a positive
baseline margin and negative initial slope the right side must be negative at
every positive dose. The final normalizer cannot on its own turn that effect
positive. This is a one-sided statement. Reversing the signs or changing the
comparison pair mid-experiment invalidates this particular inference.

## Measurement plan

Evaluate the 101 doses on pilot-3 and the full removal of every one of the
320 pilot heads. Compute the tangent using the chain rule through the last row,
including the current key and value in attention. Earlier rows are fixed by
causality. Compare each block's tangent to centred full runs at ±10⁻⁵. Check
the readout against the stored logit difference, the identity above, and the
effect under the affine alternative with the **actual** final normalization.
Use 10⁻⁷ as a numerical check on derivatives and 10⁻¹¹ on the algebraic
identities in FP64. These are diagnostic checks only.

At each boundary of the selected path also propagate the exact finite residual
change through the baseline Jacobians of the remaining blocks. Normalize the
result exactly. This asks which prefixes, followed by a linearized suffix,
retain the reversal. Prefixes are nested alternatives, with the original
ordering fixed. A change between two such approximations cannot by itself
establish a unique cause or a naturally used circuit. Real effects must come
from fresh full recomputation. Keep predictions and measurements separate.

## Observations

The analytic derivative was −0.113124840590. It agrees with the founding centred
difference to the digits that matter for this comparison. With only the final
normalizer allowed to bend the affine residual path, full removal predicts
**−0.12159115**. The measured effect was **+0.08268494**.

The three terms below are divided by the same measured r(z(α)). The tangent
term therefore differs from the original extrapolation αm′(0).

| Removal | Tangent term | Upstream remainder | Norm term | Measured change |
|---:|---:|---:|---:|---:|
| 52% | −0.06019571 | +0.06104887 | −0.00169995 | −0.00084679 |
| 53% | −0.06138579 | +0.06336533 | −0.00177443 | +0.00020511 |
| 100% | −0.11902464 | +0.20994561 | −0.00823603 | +0.08268494 |

At 52%, using an exact prefix ending at block 3 and linearizing the final block
gives +0.012379. Evaluating that last block exactly changes the prediction to
−0.000847. At 100%, even an exact prefix ending at block 0, followed by linearized
blocks and the exact readout, predicts +0.023140. A model that gets the endpoint
sign right can still miss the transition. These hybrid predictions are computed
outside the measurement engine. They are conditional on this choice of boundaries.

Across the 320 known pilot cases, 166 slopes were negative. Five of these had
positive full effects. No affine alternative produced a positive effect for
these 166. Eight positive slopes produced negative full effects. Maximum tangent
and slope check errors were 3.72 × 10⁻¹⁰ and 1.15 × 10⁻⁹. The decomposition
closed within 2.15 × 10⁻¹⁴. These are checks on the FP64 calculation. They
do not assert differentiability of a rounded FP32 program.

Run `scripts/cpu python experiments/curvature.py evidence/new-curvature`.
The original summary, dose table
and other heads were reproduced byte for
byte in evidence/closeout/curvature.
