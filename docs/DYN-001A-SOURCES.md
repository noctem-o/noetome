# DYN-001A · Reading guide

[Design](DYN-001A.md) · [Draft protocol](DYN-001-PROTOCOL-DRAFT.md) · [Handoff](DYN-001B-HANDOFF.md)

The [pinned C implementation](../src/core.c), [weight layout](../noetome/model.py)
and [trace contract](TRACE.md) determine the computation studied here.
These external sources inform methods and objections. None evaluates this
checkpoint under the proposed protocol. The particular cuts, guards, panels,
calibration algorithm and stopping rules are design proposals.

## Differentiation and verification

- Griewank and Walther, [*Evaluating Derivatives*, 2nd ed., ch. 3](https://doi.org/10.1137/1.9780898717761.ch3)
  (2008). Forward accumulation pushes a chosen vector through a composition.
  Reverse accumulation pulls a chosen output covector back. This makes mode
  choice depend on the question and the number of seeds.
- Hückelheim et al., [*A taxonomy of automatic differentiation pitfalls*](https://doi.org/10.1002/widm.1555)
  (2024), especially §3. Separates the intended function, the abstraction AD
  sees and the branch actually executed. Motivates distinct definitions for
  a smooth derivative, a linearisation on a recorded trace and a rounded dose.
- Farrell, Ham, Funke and Rognes, [*Automated derivation of the adjoint of high-level transient finite element programs*](https://doi.org/10.1137/120873558)
  (2013), and the [tlm_adjoint Taylor tests](https://tlm-adjoint.github.io/examples/2_verification.html).
  Discrete dependence and testing a first-order prediction by its remaining
  second-order error transfer to a finite neural composition. The PDE,
  time integration and checkpointing machinery are unnecessary here.
- PyTorch 2.15, [torch.func.jvp](https://docs.pytorch.org/docs/2.15/generated/torch.func.jvp.html)
  and [torch.func.vjp](https://docs.pytorch.org/docs/2.15/generated/torch.func.vjp.html).
  Contracts for the independent implementation. Forward operator coverage
  must be demonstrated on the selected build. These APIs give no error bound.

## Arithmetic

- Higham, [*The Accuracy of Floating Point Summation*](https://doi.org/10.1137/0914050)
  (1993) and [*Accuracy and Stability of Numerical Algorithms*, 2nd ed.](https://doi.org/10.1137/1.9780898718027)
  (2002). Reduction order, conditioning and rounding are separate issues.
  A small dot product can hide large cancelling terms.
- Blanchard, D. J. Higham and N. J. Higham,
  [*Accurately computing the log-sum-exp and softmax functions*](https://doi.org/10.1093/imanum/draa038)
  (2021 issue). Analysis of shifted evaluation and its floating-point variants.
  The cancellation of a common shift in our tangent is an algebraic argument
  below the level of the whole attention block. Primal accuracy alone cannot
  establish tangent accuracy.
- Driscoll and Braun, [*Fundamentals of Numerical Computation*, §5.5](https://tobydriscoll.net/fnc-julia/localapprox/fd-converge.html).
  Smaller steps reduce truncation until subtraction error dominates. Vary
  working precision independently and keep the unfavourable end of the grid.
- [GNU MPFR 4.2.2 manual](https://www.mpfr.org/mpfr-4.2.2/mpfr.html),
  especially exponent range, flags, `mpfr_get_z_2exp` and `mpfr_signbit`.
  Integer extraction is signed. Zero needs an explicit sign check. The
  [wire limits and canonical zero](DYN-001B-HANDOFF.md#c-wire-contract)
  are Noetome design choices, separate from MPFR's arithmetic range.
  Johansson, [*Arb*](https://arxiv.org/abs/1611.02831), describes interval
  arithmetic with radii. It illustrates the additional work required for
  validated enclosures beyond agreement across precisions.
- Sanchez-Stern et al., [*Finding Root Causes of Floating Point Error*](https://doi.org/10.1145/3192366.3192411)
  (2018), [author copy](https://cseweb.ucsd.edu/~lerner/papers/herbgrind-pldi2018.pdf),
  especially Fig. 4. Herbgrind distinguishes a running real shadow from
  local error on rounded accurate inputs. Our proposed local defect conditions
  on the actual native inputs, which may already contain upstream errors.

## Finite operators

- Golub and Kahan, [*Calculating the Singular Values and Pseudo-Inverse of a Matrix*](https://doi.org/10.1137/0702016)
  (1965), and the LAPACK Users' Guide on [SVD errors](https://netlib.org/lapack/lug/node96.html)
  and [separation](https://netlib.org/lapack/lug/node97.html). Prefer a direct
  decomposition for a small dense matrix. Account separately for perturbations
  in the matrix supplied to the solver.
- Stewart, [*Perturbation Theory for the Singular Value Decomposition*](https://users.math.msu.edu/users/iwenmark/Teaching/MTH995/Papers/SVD_Stewart.pdf),
  Theorems 1 and 4. Weyl's absolute displacement bound and Wedin's
  separated-subspace result explain why an accurate largest singular value
  does not guarantee a usable smallest one or a unique leading direction.
  The [draft's projector test](DYN-001-PROTOCOL-DRAFT.md#d3--what-does-the-complete-conditional-spectrum-resolve)
  derives a conservative criterion for the computed inputs. Its empirical
  radius and prospective usefulness threshold are design choices.
- Roy and Vetterli, [*The Effective Rank*](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf)
  (2007), eq. 1 and Definition 1. Entropy of normalised singular values, distinct from a
  rank count obtained by thresholding and from entropy of squared values.
- Halko, Martinsson and Tropp, [*Finding Structure with Randomness*](https://doi.org/10.1137/090771806)
  (2011). Range finding and small projected decompositions are options for
  a larger map. A successful leading approximation says little about the tail.
- Trefethen and Embree, [*Spectra and Pseudospectra*](https://press.princeton.edu/books/hardcover/9780691119465/spectra-and-pseudospectra)
  (2005). Eigenvalues can miss large finite gains of non-normal matrices.
  Farrell and Ioannou, [*Generalized Stability Theory, Part II*](https://brian-f-farrell.fas.harvard.edu/publications/generalized-stability-theory-part-ii-non-autonomous-operators)
  (1996), motivates working with a propagator when the operator changes.
  Here normality refers to one endomorphism in a specified metric. The
  five-factor counterexamples in the [design](DYN-001A.md) need no
  asymptotic interpretation.

## Transformer comparisons

- Kim, Papamakarios and Mnih, [*The Lipschitz Constant of Self-Attention*](https://proceedings.mlr.press/v139/kim21i.html)
  (2021), address an unbounded domain. Castin, Ablin and Peyré,
  [*How Smooth Is Attention?*](https://proceedings.mlr.press/v235/castin24a.html)
  (2024), analyse length, masking and normalisation on restricted domains.
  Neither a global result for an attention variant nor an upper bound for a
  class of inputs gives the gain of a specified direction at one residual.
- Emadi, [*Exact Attention Sensitivity and the Geometry of Transformer Stability*](https://arxiv.org/abs/2602.18849v2)
  (2026 preprint). The author studies softmax in an infinity-to-one norm and
  attention in tokenwise geometry. This motivates declaring the metric before
  interpreting a gain. It does not supply a Euclidean threshold here.
- Fernando and Guitchounts, [*Dynamics of the Transformer Residual Stream*](https://arxiv.org/abs/2605.14258v1)
  (2026 preprint), [Appendix A.2](https://arxiv.org/pdf/2605.14258v1#page=12).
  The authors report spectral structure in other models. They evaluate an
  isolated block on one token and also analyse sample means. Our inference
  is that this intervention removes the probability-redistribution term for
  that evaluation. Keep the real prefix and form products **within** each
  trajectory before summarising. Their findings supply no prior verdict here.
- Kramár et al., [*AtP\**](https://arxiv.org/abs/2403.00745) (2024).
  The authors report missed effects with gradient approximations to activation
  patching. This motivates direct finite controls. It does not identify the
  cause of [the historical reversal](CURVATURE.md).
