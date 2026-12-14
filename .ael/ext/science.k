"""Noetome scientific knowledge extension for AEL (remediated, NOETOME-AEL-REMEDIATION-001).

Extends core AEL kinds to preserve the six-layer epistemic separation:
  1. Declared scientific intent & frozen protocol specifications (NumericalEnvelope, ReferenceOracle)
  2. Structurally checked architectural contracts (core AEL + check: blocks)
  3. Resolved and content-bound evidence receipts (evidence_receipts -> docs/evidence/receipts.json)
  4. Executed external verification & numerical contract tests (NegativeControl, external_contract_verifier)
  5. Independent scientific corroboration (author disposition vs independent_audit)
  6. Human acceptance, historical immutability, and prospective supersession (AcceptanceDecision, RefutedExplanation)

CRITICAL LIMITATION: AEL 0.2.0 never executes tests, never evaluates executable Python/C formulas,
and cannot certify factual truth from a matching digest or passing `ael check`.
"""
import ael

schema AcceptanceDecision[slug: str](ael.Decision):
    """Records a formal scientific/engineering gate disposition separating author claims,
    independent audit verdicts, historical falsification, and prospective supersession."""
    id = slug
    subtype: str = "acceptance_decision"
    # Author-reported disposition (e.g., NOETOME-001A).
    disposition: "pass" | "fail" | "blocked" | "untested"
    # Independent audit disposition (e.g., NOETOME-001B / NOETOME-AEL-AUDIT-001).
    independent_audit: "pass" | "fail" | "blocked" | "untested" = "untested"
    # Optional third status where fresh execution is separately blocked/untested (e.g. native guest VM).
    fresh_execution_status?: "pass" | "fail" | "blocked" | "untested"
    # Exact hardware/toolchain/thread/arithmetic profile scope to which the disposition applies.
    profile_scope: str
    # Stable receipt IDs resolved by tools/ael/verify_receipts.py against docs/evidence/receipts.json.
    evidence_receipts: [str]
    # Human-readable summary of external evidence authority (not a substitute for inspecting receipts).
    evidence_authority: str
    # Explicit statement of what remains uncertain or unestablished.
    remaining_uncertainty: str
    # What evidence on the same audited profile would falsify or overturn the recorded historical disposition.
    historical_falsification: str
    # What separately preregistered future work could supersede this gate for future releases without erasing history.
    prospective_supersession: str

    check:
        len(profile_scope) > 0, "AcceptanceDecision must declare profile_scope"
        len(evidence_receipts) > 0, "AcceptanceDecision must link at least one stable receipt ID in docs/evidence/receipts.json"
        len(evidence_authority) > 0, "AcceptanceDecision must name its external evidence_authority"
        len(remaining_uncertainty) > 0, "AcceptanceDecision must state remaining_uncertainty"
        len(historical_falsification) > 0, "AcceptanceDecision must state historical_falsification"
        len(prospective_supersession) > 0, "AcceptanceDecision must state prospective_supersession"

schema NumericalEnvelope[slug: str](ael.Invariant):
    """Inventory and partial structural binding for a frozen protocol numerical envelope.

    AEL 0.2.0 `diff --fail-on-breaking` compares ONLY the constant numeric `bounds` declared
    here. It does NOT check prose `formula`, comparator semantics, or executable code in
    `noetome/compare.py` or `experiments/stale.py`. End-to-end envelope fidelity is enforced
    externally by `tests/test_numerical_contracts.py` and Noetome's scientific suites.
    """
    id = slug
    subtype: str = "numerical_envelope"
    protocol_version: str
    # Stable receipt ID in docs/evidence/receipts.json identifying the protocol document and SHA-256.
    protocol_receipt_id: str
    # Distinguishes publicly verifiable commit history from private author-attested freeze chronology.
    protocol_chronology_status: "verified_in_public_git" | "attested_unverified_in_public_git"
    # Exact mathematical expression from the protocol specification.
    formula: str
    # Constant additive floor coefficient (if present in formula).
    abs_coefficient?: float
    # Relative multiplicative coefficient on |reference| (if present in formula).
    rel_coefficient?: float
    comparator: "<=" | "<" | ">=" | ">" | "=="
    observable_unit: str
    comparison_direction: str
    applicable_scope: str
    aggregation_semantics: str
    retrospective_relaxation_policy: str
    # Mandatory retrieval-time disclosure of what AEL does and does NOT check.
    ael_assurance_limit: str
    # Independent executable contract test verifying formula, coefficients, comparator, and scope.
    external_contract_verifier: str
    # Counterexample witnesses demonstrating failure on the recorded profile, if any.
    known_witnesses?: [str]

    check:
        len(protocol_version) > 0, "NumericalEnvelope must name its protocol_version"
        len(protocol_receipt_id) > 0, "NumericalEnvelope must reference a protocol_receipt_id"
        len(formula) > 0, "NumericalEnvelope must state its exact formula"
        len(observable_unit) > 0, "NumericalEnvelope must specify observable_unit"
        len(comparison_direction) > 0, "NumericalEnvelope must specify comparison_direction"
        len(applicable_scope) > 0, "NumericalEnvelope must specify applicable_scope"
        len(aggregation_semantics) > 0, "NumericalEnvelope must specify aggregation_semantics"
        len(retrospective_relaxation_policy) > 0, "NumericalEnvelope must state retrospective_relaxation_policy"
        len(ael_assurance_limit) > 0, "NumericalEnvelope must disclose ael_assurance_limit at retrieval time"
        len(external_contract_verifier) > 0, "NumericalEnvelope must name its independent external_contract_verifier"
        bounds and len(bounds) > 0, "NumericalEnvelope must bind at least one quantitative ael.Bound for diff protection"

schema NegativeControl[slug: str](ael.Invariant):
    """Deliberate fault injection or expected no-effect control.

    Forces `category = \"safety\"` so AEL's `lint/unverified-invariant` requires a lockfile-hashed
    `verified_by` binding. A matching verifier hash NEVER proves that the test ran or that every
    prose clause is asserted; inspect `docs/evidence/control_matrix.json` and execution receipts.
    """
    id = slug
    subtype: str = "negative_control"
    category = "safety"
    control_class: "deliberate_fault" | "no_effect_control" | "stale_state_control"
    injected_fault: str
    first_affected_site: str
    expected_outcome: str
    # Explicit scoping note distinguishing what bound tests execute vs external audit evidence.
    verifier_scope_note: str
    evidence_receipts: [str]

    check:
        len(injected_fault) > 0, "NegativeControl must specify injected_fault"
        len(first_affected_site) > 0, "NegativeControl must name first_affected_site"
        len(expected_outcome) > 0, "NegativeControl must state expected_outcome"
        len(verifier_scope_note) > 0, "NegativeControl must state verifier_scope_note"
        len(evidence_receipts) > 0, "NegativeControl must link evidence_receipts"

schema ScientificClaim[slug: str](ael.Assumption):
    """Active scientific claim, implementation observation, or open hypothesis.

    Permanent refuted explanations are modeled separately as `ext.RefutedExplanation`
    (subclassing `ael.Decision`) rather than `ael.Assumption(status=\"challenged\")`,
    because AEL treats challenged assumptions as temporary engineering migrations.
    """
    id = slug
    subtype: str = "scientific_claim"
    epistemic_layer: "intended_design" | "observed_implementation" | "demonstrated_finding" | "open_hypothesis"
    evidence_receipts: [str]
    evidence_authority: str
    falsification_criterion: str
    # Explicit scope limits so results are never promoted beyond supporting evidence.
    non_claims: [str]

    check:
        len(evidence_receipts) > 0, "ScientificClaim must link evidence_receipts"
        len(evidence_authority) > 0, "ScientificClaim must name its evidence_authority"
        len(falsification_criterion) > 0, "ScientificClaim must declare a falsification_criterion"
        len(non_claims) > 0, "ScientificClaim must declare at least one explicit non-claim"

schema RefutedExplanation[slug: str](ael.Decision):
    """Permanent negative scientific record of a rival explanation or premise contradicted
    by evidence. Subclasses `ael.Decision` so it remains retrievable via `refuted_explanation`
    without triggering AEL's temporary-migration `lint/challenged-assumption` warning."""
    id = slug
    subtype: str = "refuted_explanation"
    epistemic_layer: str = "refuted_explanation"
    refuted_hypothesis: str
    refuting_mechanism: str
    scope_conditions: str
    evidence_receipts: [str]
    evidence_authority: str
    non_claims: [str]

    check:
        epistemic_layer == "refuted_explanation", "RefutedExplanation must keep epistemic_layer = \"refuted_explanation\""
        len(refuted_hypothesis) > 0, "RefutedExplanation must state refuted_hypothesis"
        len(refuting_mechanism) > 0, "RefutedExplanation must state refuting_mechanism"
        len(scope_conditions) > 0, "RefutedExplanation must state scope_conditions"
        len(evidence_receipts) > 0, "RefutedExplanation must link evidence_receipts"
        len(evidence_authority) > 0, "RefutedExplanation must name evidence_authority"
        len(non_claims) > 0, "RefutedExplanation must state non_claims"

schema ReferenceOracle[slug: str](ael.Component):
    """Independent reference implementation or witness oracle whose separation from the
    candidate instrument must be preserved and whose correlated risks must be disclosed.

    NOTE: Static AEL `forbids` check C `#include` and Python `import` statements only;
    they cannot inspect dynamic `ctypes.CDLL` loads, generated build inputs, or subprocesses.
    """
    id = slug
    subtype: str = "reference_oracle"
    oracle_role: "upstream_pinned_impl" | "independent_math_evaluator" | "independent_witness_harness"
    pinned_source: str
    shared_assumptions: [str]
    mitigations: [str]
    static_check_limitation: str

    check:
        len(pinned_source) > 0, "ReferenceOracle must identify its pinned_source"
        len(shared_assumptions) > 0, "ReferenceOracle must disclose shared_assumptions (correlated risks)"
        len(mitigations) > 0, "ReferenceOracle must document mitigations for correlated risks"
        len(static_check_limitation) > 0, "ReferenceOracle must state static_check_limitation"
        forbids and len(forbids) > 0, "ReferenceOracle must declare at least one forbidden dependency to protect separation"
