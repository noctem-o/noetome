# Roadmap

This page describes where Noetome's research may go next and what each step
would have to establish first. It is a statement of direction, not a schedule:
there are no dates. A later phase is pursued only if the earlier ones justify
it, and any phase may end in a negative result, which would also be recorded.

Current results are in [Research status](docs/RESEARCH-STATUS.md).

## Phase I · Computational anatomy

*Status: integrated experimental baseline ([`06a92be`](https://github.com/noctem-o/noetome/commit/06a92be3c220bfe614cb490b71c733d2b350ad38)).*

The anatomy of one frozen network, viewed one forward pass at a time. Each
trajectory can be observed at 22 sites and edited by a single write; checked
replay may reuse it, and it can be compared with upstream C, an independent
binary64 path and 200-bit MPFR arithmetic under frozen limits. The founding
portable reference failed its protocol, and that failure stands. The later
prospective confirmation established binary64 agreement within its scope.

The phase leaves some questions open. Binary32 intervention signs remain
unresolved in 29 of 82 cases. The founding archive and a fresh native trial
are blocked. Every result concerns one small model on one workstation.

## Phase II · Discrete computational dynamics (DYN-001)

*Status: the bounded development instrument is implemented, integrated
([`0f8178f`](https://github.com/noctem-o/noetome/commit/0f8178f96abaebd553fbc7c8a5c332700743efa6))
and independently accepted for engineering use. The scientific study has not
begun: the protocol is an unfrozen draft, and neither calibration nor
confirmation is authorised.*

Phase I measures what a finite intervention does. Phase II asks how a small
perturbation propagates through the depth of the network, read as a
discrete map from layer to layer. The proposed study covers:

- **Tangents.** Jacobian–vector products at a fixed trajectory, giving the
  directional derivative of each site with respect to a perturbation of an
  earlier one.
- **Amplification and contraction.** How the norm of a perturbation changes
  from block to block, and in which directions.
- **Finite-horizon conditioning.** Singular values of the products of
  layer Jacobians over the five blocks, as a measure of sensitivity that does not
  depend on the size of a finite-difference step.
- **Non-normal transients.** Growth that occurs at intermediate depth even
  when the end-to-end map contracts, which a study of eigenvalues alone would miss.

The pilot reversal motivates this phase. There the local slope and the finite
effect disagree in sign. Binary32 finite differences degrade at steps of
2⁻¹⁰ and 2⁻²⁰ and give exactly zero at 2⁻³⁰, where 1 ± h rounds to 1. A tangent
measured directly, and checked against high-precision differences, is intended
to separate genuine sensitivity from the limits of the arithmetic.

### What exists

[DYN-001A](docs/DYN-001A.md) is the design. [DYN-001B](dynamics/README.md) is
an opt-in instrument that compares a C tangent pass, PyTorch automatic
differentiation and MPFR finite differences on **one permanently retired
development input**, for two directions and a zero control. Its archives can be
rechecked without running a model. An independent audit accepted it for
engineering use after three blocking verifier defects were repaired
([review history](docs/RESEARCH-STATUS.md#review-history)).

### What does not

None of the proposed experiments (D1–D5) has been run. There is no measured
amplification, conditioning spectrum or transient, and no test of local
prediction. No accuracy limit has been set for any tangent. The development
input is excluded from every future panel, so its values cannot be used to set
one. Engineering acceptance is necessary for this study. It is not evidence for
any of its hypotheses.

### Prerequisites

**From the 001E-R3 audit.** They are recorded in
[001F](docs/001F.md#5-preserved-scientific-dispositions--dyn-001-readiness-conditions).
The development instrument now implements the first three, and each future run
must still satisfy them. The fourth is open.

1. Retain complete intermediate arrays wherever an intermediate site carries a
   scientific claim, rather than logits alone.
2. Require reconciled per-process receipts before claiming that a repeat
   corroborates a result.
3. Rely on the corrected verifier exit semantics: 0 pass, 1 measured fail, 2
   operational error, 3 blocked or incomplete, 4 integrity error.
4. Freeze separate, prospective comparators for tangents and other derivative
   quantities. They must not inherit the forward-trace limits, which were
   calibrated for a different quantity.

**From the DYN-001B audits.** Before calibration limits are frozen, the study
must also account for what the audits left open:

- **Correlated cancellation.** The two FP64 tangent paths can agree far more
  closely with each other than with the truth. Their agreement cannot set or
  justify an accuracy limit. The diagnostic exposes this and does not resolve it.
- **Softmax shift control.** A unit shift can hide rounding error. Probes that
  are not powers of two exist as a separate diagnostic and are not yet part of
  the draft protocol.
- **Host dependence.** Bitwise replay of some coefficients depends on the
  system mathematics library. A second physical host has not been tested.
- **Runtime provenance.** The current probe records a bounded, synthetic
  initialisation snapshot. It does not attest what each worker process loaded.

**From the draft protocol.** Its
[freeze checklist](docs/DYN-001-PROTOCOL-DRAFT.md#freeze-checklist) requires
justified budgets, floors and ceilings, sealed and separate calibration and
confirmation inputs, a custody rehearsal, and independent authorisation. The
instrument must then qualify on D1 before any dependent result can be read.
A failure at that stage would be recorded like any other.

The [001D audit](docs/001D.md#phase-g--implications-for-future-continuous-computational-dynamics-dyn-001)
lists the failure mechanisms such a study must keep apart: rounding and cancellation,
discretisation error, perturbations too small to represent, numerical
amplification by ill-conditioned maps, genuine instability, and contraction
that erases information.

## Phase III · Experimental computational substrates

*Status: conditional on Phase II's scientific outcome. Engineering acceptance of
DYN-001B does not meet that condition.*

The introduction's “alternative computational substrates” names a direction,
not a plan. Which computations would count as a substrate, and which would be
worth measuring, are open questions. They would be taken up only if Phase II
gives a concrete reason, for example a dynamical property that one realisation
of a computation shows and another does not. There is a precedent for testing
a substrate carefully. The founding directly encoded native trial was isolated
and arithmetically exact, but it showed no distinct benefit and was retired
([native trial](docs/NATIVE.md)). Any new substrate would need its own protocol
and its own failure criteria.

## Phase IV · Continuous computational dynamics

*Status: exploratory. Nothing in this phase is functional.*

A transformer with residual connections is often compared with the
discretisation of a continuous flow. That comparison is a modelling choice and
not a property of the network. A finite stack of five blocks does not uniquely
determine a continuous-time system: many vector fields, integrators and
interpolations of depth reproduce the same discrete map, and they can differ
in stability, conditioning and long-horizon behaviour. Any continuous study
would have to state which continuous system it constructs and why, and keep the
following apart:

- error of the arithmetic, controlled by precision;
- error of the time discretisation, controlled by step size, varied
  separately from precision;
- properties of the chosen continuous model that the discrete network does not
  share.

The current disposition of continuous computational dynamics is **UNTESTED**.

## Phase V · A Dynamics Laboratory

*Status: long-term aspiration.*

An interactive environment in which observations, interventions, tangents and
trajectories can be set up, measured and compared under the same evidence
discipline as Phases I and II: frozen comparators, retained arrays and
independent verification. It would be built only on measurements that earlier
phases had qualified.

## Separate track · AEL

[AEL](docs/AEL-001.md) is an optional, experimental way of recording
architectural boundaries and scientific claims in machine-checked form. It
checks structure and never establishes numerical or scientific correctness.
It runs as an informational CI check, and reconciling its pre-existing
diagnostics is a separate workstream ([PR #3](https://github.com/noctem-o/noetome/pull/3)).
It is independent of the phases above.
