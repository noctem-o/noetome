"""Noetome scientific knowledge extension for AEL.

Extends five core AEL kinds to distinguish:
  1. Intended instrument contract (NumericalEnvelope, ReferenceOracle)
  2. Implemented verification guards (NegativeControl)
  3. Demonstrated outcomes vs failed/blocked/untested gates (AcceptanceDecision)
  4. Epistemic status, non-claims, remaining uncertainty, and falsifiers (ScientificClaim)

All measured numerical truth remains governed by external tests, frozen protocols,
and independent auditors — never by a green `ael check`.
"""
import ael

schema AcceptanceDecision[slug: str](ael.Decision):
    """Records a formal scientific/engineering gate disposition without conflating
    passing software checks or Git merge status with scientific acceptance."""
    id = slug
    subtype: str = "acceptance_decision"
    # Author-reported disposition (e.g., NOETOME-001A).
    disposition: "pass" | "fail" | "blocked" | "untested"
    # Independent audit disposition (e.g., NOETOME-001B), distinct from author verdict.
    independent_audit: "pass" | "fail" | "blocked" | "untested" = "untested"
    # Exact hardware/toolchain/thread/arithmetic profile scope to which the disposition applies.
    profile_scope: str
    # External test suite, artifact, or independent audit report serving as authority.
    evidence_authority: str
    # Explicit statement of what remains uncertain or unestablished.
    remaining_uncertainty: str
    # Concrete measurement or condition that would overturn this disposition.
    falsification_criterion: str

    check:
        len(profile_scope) > 0, "AcceptanceDecision must declare profile_scope"
        len(evidence_authority) > 0, "AcceptanceDecision must name its external evidence_authority"
        len(remaining_uncertainty) > 0, "AcceptanceDecision must state remaining_uncertainty"
        len(falsification_criterion) > 0, "AcceptanceDecision must state a falsification_criterion"

schema NumericalEnvelope[slug: str](ael.Invariant):
    """Frozen mathematical/numerical acceptance envelope linking a formula and protocol
    version to a quantitative Bound checked by `ael diff --fail-on-breaking`."""
    id = slug
    subtype: str = "numerical_envelope"
    protocol_version: str
    # Mathematical expression (AEL core Bound expresses constants only, not affine |y| terms).
    formula: str
    comparison_direction: str
    frozen_before_inference: bool
    retrospective_relaxation_forbidden: bool = True
    # Counterexample witnesses demonstrating failure on the recorded profile, if any.
    known_witnesses?: [str]

    check:
        len(protocol_version) > 0, "NumericalEnvelope must name its protocol_version"
        len(formula) > 0, "NumericalEnvelope must state its exact formula"
        len(comparison_direction) > 0, "NumericalEnvelope must specify comparison_direction"
        frozen_before_inference == True, "NumericalEnvelope must be frozen before inference"
        retrospective_relaxation_forbidden == True, "Retrospective relaxation of a frozen envelope is forbidden"
        bounds and len(bounds) > 0, "NumericalEnvelope must bind at least one quantitative ael.Bound for diff protection"

schema NegativeControl[slug: str](ael.Invariant):
    """Deliberate fault injection or expected no-effect control.

    Forces `category = \"safety\"` so AEL's `lint/unverified-invariant` mechanically
    requires a live, lockfile-hashed `verified_by` verifier binding.
    """
    id = slug
    subtype: str = "negative_control"
    category = "safety"
    control_class: "deliberate_fault" | "no_effect_control" | "stale_state_control"
    injected_fault: str
    first_affected_site: str
    expected_outcome: str

    check:
        len(injected_fault) > 0, "NegativeControl must specify injected_fault"
        len(first_affected_site) > 0, "NegativeControl must name first_affected_site"
        len(expected_outcome) > 0, "NegativeControl must state expected_outcome"

schema ScientificClaim[slug: str](ael.Assumption):
    """Typed scientific claim or hypothesis separating epistemic layer, authority,
    explicit non-claims, and falsifier."""
    id = slug
    subtype: str = "scientific_claim"
    epistemic_layer: "intended_design" | "observed_implementation" | "demonstrated_finding" | "open_hypothesis" | "refuted_explanation"
    evidence_authority: str
    falsification_criterion: str
    # Explicit scope limits so results are never promoted beyond supporting evidence.
    non_claims: [str]

    check:
        len(evidence_authority) > 0, "ScientificClaim must name its evidence_authority"
        len(falsification_criterion) > 0, "ScientificClaim must declare a falsification_criterion"
        len(non_claims) > 0, "ScientificClaim must declare at least one explicit non-claim"
        status == "challenged" if epistemic_layer == "refuted_explanation", "A refuted_explanation must not have status = \"active\"; mark status = \"challenged\""

schema ReferenceOracle[slug: str](ael.Component):
    """Independent reference implementation or witness oracle whose separation from the
    candidate instrument must be preserved and whose correlated risks must be disclosed."""
    id = slug
    subtype: str = "reference_oracle"
    oracle_role: "upstream_pinned_impl" | "independent_math_evaluator" | "independent_witness_harness"
    pinned_source: str
    shared_assumptions: [str]
    mitigations: [str]

    check:
        len(pinned_source) > 0, "ReferenceOracle must identify its pinned_source"
        len(shared_assumptions) > 0, "ReferenceOracle must disclose shared_assumptions (correlated risks)"
        len(mitigations) > 0, "ReferenceOracle must document mitigations for correlated risks"
        forbids and len(forbids) > 0, "ReferenceOracle must declare at least one forbidden dependency to protect separation"
