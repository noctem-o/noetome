"""Noetome system specification: scientific protocol v1 contracts, invariants,
negative controls, epistemic claims, refuted explanations, interfaces, decisions,
tradeoffs, and flows (remediated in NOETOME-AEL-REMEDIATION-001).

Baseline scientific commit: d32e71eb7c89fc22ecd64aa914171a57b49fa29d (PR #1 merge).
Prior AEL merge commit: c627cfb4ab4a458e67d3d1e4f56df48edbc59a9c (PR #2 merge).
Evidence receipts index: docs/evidence/receipts.json (verified by tools/ael/verify_receipts.py).
"""
import ael
import ael.impl
import ael.ref
import ext

# ==============================================================================
# Requirements (capabilities delivered today; failed/blocked/untested gates are
# modeled as ext.AcceptanceDecision so AEL never marks an unsatisfied gate passed)
# ==============================================================================

ael.Requirement("upstream_bit_fidelity") {
    title = "Upstream R1 bit fidelity"
    statement = "The candidate strict C11 binary32 kernel (R3) reproduces the pinned upstream llama2.c (R1) bit-for-bit across all 22 observation cuts, signed zeros, event ordering, and unobserved logit controls on the declared host profile."
}

ael.Requirement("authenticated_fixed_checkpoint") {
    title = "Authenticated fixed checkpoint"
    statement = "Every execution authenticates the pinned stories260K.bin legacy checkpoint (header, extent, finiteness, SHA-256) as immutable read-only memory before invoking native C code."
}

ael.Requirement("single_write_interventions") {
    title = "Single-write causal interventions"
    statement = "The host supports at most one explicit, validated write (zero, scale, add, or immutable donor replacement) at residual.pre, attention.mix.before_O, or attention.v per fresh fixed-token trajectory."
}

ael.Requirement("audited_readout_suffix_replay") {
    title = "Audited readout-only V suffix replay"
    statement = "Opt-in suffix replay accelerates grouped-V edits in readout-only mode while comparing every branch against fresh full recomputation and failing closed on any bit mismatch."
}

ael.Requirement("independent_conflict_witness") {
    title = "Independent conflict witness reproduction"
    statement = "The six documented v1 R1-vs-R2 conflicts can be reproduced directly from pinned R1 executables and independent FP64 R2 without loading R3 or its trace decoder."
}

# ==============================================================================
# Hard Constraints
# ==============================================================================

ael.Constraint("single_thread_strict_fp32_profile") {
    category = "platform"
    title = "Single-thread strict binary32 profile"
    statement = "Strict C inference executes on one pinned logical CPU with no OpenMP, no FMA contraction, no reassociation, no fast-math, no excess precision, rounding to nearest-even, gradual underflow, runtime libm powf/cosf/sinf for RoPE phases, and runtime libm expf for softmax/SiLU."
    scope = [ref.component("strict_c_core"), ref.component("upstream_r1"), ref.component("suffix_replay")]
}

ael.Constraint("no_continuation_or_mutable_cache_cli") {
    category = "policy"
    title = "No continuation or mutable cache import in CLI"
    statement = "The measurement CLI rejects continuation=true and exposes no persisted or mutable KV-cache import; reuse lives strictly in the isolated replay experiment."
    scope = [ref.component("r3_host"), ref.component("suffix_replay")]
}

ael.Constraint("no_host_execution_of_native_trial") {
    category = "security"
    title = "No host execution of encoded native trial"
    statement = "Directly encoded x86-64 machine code in native/ is built mode 0444 on the host and may only execute inside a disposable offline unprivileged KVM/QEMU guest; no inference or validation path depends on native/."
    scope = [ref.component("native_substrate"), ref.component("strict_c_core"), ref.component("r3_host"), ref.component("validation_suite")]
}

ael.Constraint("frozen_v1_no_retrospective_relaxation") {
    category = "policy"
    title = "No retrospective relaxation of protocol v1"
    statement = "Protocol v1 numerical envelopes (docs/PROTOCOL.md, public SHA-256 4f42dccb...; private pre-inference freeze commit d1a8aa2 author-attested only) and the six recorded witness counterexamples must be preserved unchanged; follow-up explanations may never relax a completed run's bounds."
    scope = [ref.component("r3_host"), ref.component("validation_suite"), ref.component("witness_oracle")]
}

# ==============================================================================
# Quantitative Measures (separated per observable and coefficient so AEL diff
# tracks each constant independently without conflating distinct rules)
# ==============================================================================

ael.Measure("logit_abs_floor") {
    title = "Protocol v1 logit absolute error floor"
    statement = "Constant additive floor term a in the protocol v1 logit allowance |x - y| <= a + b * |y| (site 21, y = R2)."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    unit = "abs_logit_error"
}

ael.Measure("rms_residual_abs_floor") {
    title = "Protocol v1 RMS/residual absolute error floor"
    statement = "Constant additive floor term a in the protocol v1 RMS output and residual-stream allowance |x - y| <= a + b * |y| (RESIDUAL sites {1,2,12,13,14,19,20}, y = R2)."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    unit = "abs_activation_error"
}

ael.Measure("v1_relative_slope_coeff") {
    title = "Protocol v1 affine relative error slope coefficient"
    statement = "Dimensionless multiplicative coefficient b multiplying |R2| in both protocol v1 affine envelopes (logits and RMS/residual)."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    unit = "dimensionless_rel_coeff"
}

ael.Measure("probability_row_sum_limit") {
    title = "Protocol v1 attention probability row-sum deviation ceiling"
    statement = "Maximum allowed FP64 deviation |sum_k p_{t,l,h,k} - 1| across all attention probability rows on every sequence length 1..512."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    unit = "abs_row_sum_error"
}

ael.Measure("pilot_probability_max_error") {
    title = "Protocol v1 pilot-only attention probability distance limit"
    statement = "Maximum pointwise absolute difference |p_R3 - p_R2| mandatory on the 8 development pilots (provisional diagnostic alarm on longer inputs)."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    unit = "abs_prob_error"
}

ael.Measure("fp64_suffix_full_logit_error") {
    aliases = ["fp64_suffix_replay_error"]
    title = "FP64 suffix-versus-full replay logit error limit"
    statement = "Maximum absolute logit error allowed between FP64 suffix replay (suffix64) and full FP64 recomputation across all 480 grouped-V pilot branches."
    scope = [ref.component("suffix_replay")]
    unit = "abs_logit_error"
}

ael.Measure("fp64_last_row_logit_error") {
    title = "FP64 isolated final-layer last-row direct identity logit error limit"
    statement = "Maximum absolute logit error allowed between direct last-row final-layer update (last_only) and full FP64 recomputation across the 96 L=4 pilot cases."
    scope = [ref.component("suffix_replay")]
    unit = "abs_logit_error"
}

# ==============================================================================
# Core Invariants
# ==============================================================================

ael.Invariant("observation_neutrality") {
    category = "safety"
    title = "Observation does not alter inference"
    statement = "Capturing full or selective traces in R1 or R3 produces bit-identical logits to unobserved execution on the declared strict FP32 profile. Dual-mode R1 plain-vs-traced equality is verified by tests/test_inference.py, scripts/witnesses.py, and tests/test_numerical_contracts.py."
    scope = [ref.component("strict_c_core"), ref.component("r3_host"), ref.component("upstream_r1")]
}

ael.Invariant("r1_r3_bit_identity") {
    category = "safety"
    title = "R1 and R3 bit identity"
    statement = "On the strict binary32 profile, R3 agrees bit-for-bit (including signed zero and event order) with pinned upstream R1 across all 22 cuts and control logits."
    scope = [ref.component("strict_c_core"), ref.component("upstream_r1")]
    when = [ael.ConfigGate { config = ref.component("r3_host").config("profile"), any_of = ["strict"] }]
}

ael.Invariant("intervention_boundary_exactness") {
    category = "safety"
    title = "Interventions occur once at declared boundary"
    statement = "At most one validated write executes at the exact target (site, layer, position, owner), recording edit.before and edit.after vectors and verifying edit.applied == 1."
    scope = [ref.component("strict_c_core"), ref.component("r3_host")]
}

ael.Invariant("immutable_baseline_and_donor") {
    category = "safety"
    title = "Baseline weights and donor bytes remain immutable"
    statement = "Checkpoint weights are read-only bytes passed as const float*; donor vectors are resolved from an independent unedited run into owned immutable bytes before dispatch and re-checked post-write."
    scope = [ref.component("model_provenance"), ref.component("r3_host"), ref.component("strict_c_core")]
}

ael.Invariant("causal_prefix_invariance") {
    category = "safety"
    title = "Pre-intervention and pre-perturbation causal invariance"
    statement = "Future tokens and interventions at position p cannot alter any observable at causal positions t < p, and excluded future attention tails [t+1, T) remain structural +0.0."
    scope = [ref.component("strict_c_core"), ref.component("r3_host"), ref.component("trace_codec"), ref.component("fp64_r2")]
}

ael.Invariant("replay_matches_full_recomputation") {
    category = "safety"
    title = "Readout-only suffix replay equals full recomputation"
    statement = "Every audited strict V-suffix replay matches fresh full R3 logits bit-for-bit, preserves prefix logits [0, p), validates parent digest before/after execution, and fails closed on mismatch."
    scope = [ref.component("suffix_replay")]
}

ael.Invariant("trace_shape_provenance_integrity") {
    category = "safety"
    title = "Trace event order, shapes, and manifest provenance stay valid"
    statement = "Every binary tape header is checked against the deterministic Selection schedule before unpacking; manifests publish atomically last with numerical_sha256 covering tensors while rejecting tampered bytes."
    scope = [ref.component("trace_codec"), ref.component("r3_host"), ref.component("validation_suite")]
}

ael.Invariant("reference_oracle_separation") {
    category = "consistency"
    title = "Independent reference paths retain required separation"
    statement = "R2 (named .pt FP64) imports zero R1/R3/noetome modules; witness_oracle reproduces the 6 v1 failures without loading R3 or noetome.trace; R1 shares only the audited trace decoder (mitigated by separate plain build/r1 controls). Note: AEL checks static imports/includes only, not dynamic ctypes or subprocess calls."
    scope = [ref.component("fp64_r2"), ref.component("upstream_r1"), ref.component("witness_oracle"), ref.component("strict_c_core")]
}

ael.Invariant("fp_environment_and_overflow_guard") {
    category = "safety"
    title = "Floating-point environment and hidden overflow rejection"
    statement = "Before execution C rejects wrong rounding mode, FTZ/DAZ, or unmasked SSE exceptions; after execution it aborts on newly raised FE_INVALID, FE_DIVBYZERO, or FE_OVERFLOW and restores the caller fenv."
    scope = [ref.component("strict_c_core"), ref.component("suffix_replay")]
}

# ==============================================================================
# Scientific Numerical Envelopes (6 separated entities; explicit AEL limits)
# ==============================================================================

ext.NumericalEnvelope("v1_logit_envelope_enforcement") {
    category = "safety"
    title = "Frozen v1 logit acceptance envelope (inventory + constant bounds)"
    statement = "Protocol v1 logit rule |x - y| <= 5e-5 + 2e-5 * |y| (site 21, y = R2) implemented in noetome/compare.py and scripts/witnesses.py. NOTE: R1 and strict R3 FAIL this envelope on boundary-511-0 [483, 310]; this entity documents the frozen rule and binds its constant coefficients, NOT pass status."
    scope = [ref.component("r3_host")]
    protocol_version = "v1 (docs/PROTOCOL.md @ 19371cba, SHA-256 4f42dccb...; private pre-inference freeze d1a8aa2 author-attested)"
    protocol_receipt_id = "rcpt-protocol-v1"
    protocol_chronology_status = "attested_unverified_in_public_git"
    formula = "|x - y| <= 5.0e-5 + 2.0e-5 * |y| where y = R2_fp64"
    abs_coefficient = 0.00005
    rel_coefficient = 0.00002
    comparator = "<="
    observable_unit = "abs_logit_error (logits, site 21, shape T x 512)"
    comparison_direction = "candidate_fp32 vs reference_fp64 (y = R2)"
    applicable_scope = "All sequences (pilots, boundary, confirmation, replication, phase-control), site 21 (logits), strict FP32 profile"
    aggregation_semantics = "Pointwise check over all T x 512 entries; any single entry exceeding its allowance triggers mandatory failure"
    retrospective_relaxation_policy = "Forbidden under Protocol v1; raw failures and witnesses must be retained unchanged"
    ael_assurance_limit = "AEL diff --fail-on-breaking checks ONLY the two constant Bound limits (0.00005 and 0.00002) in this spec. AEL does NOT verify prose formula strings, comparator operators, or executable code in noetome/compare.py::allowances or scripts/witnesses.py; run tests/test_numerical_contracts.py."
    external_contract_verifier = "tests/test_numerical_contracts.py::NumericalContracts::test_v1_logit_and_rms_affine_envelopes"
    known_witnesses = ["boundary-511-0 logits [483, 310] (R1=R3=0.018989563, R2=0.018938843, excess +3.4090367861e-7)"]
    bounds = [
        ael.Bound {
            measure = ref.measure("logit_abs_floor")
            op = "<="
            limit = 0.00005
            workload = "all logits sites (site index 21), protocol v1"
        }
        ael.Bound {
            measure = ref.measure("v1_relative_slope_coeff")
            op = "<="
            limit = 0.00002
            workload = "site 21 (logits), relative slope b multiplying |R2|, protocol v1"
        }
    ]
}

ext.NumericalEnvelope("v1_rms_residual_envelope_enforcement") {
    category = "safety"
    title = "Frozen v1 RMS and residual acceptance envelope (inventory + constant bounds)"
    statement = "Protocol v1 RMS/residual rule |x - y| <= 2e-5 + 2e-5 * |y| (y = R2) on mandatory RESIDUAL sites {1,2,12,13,14,19,20}. NOTE: R1 and strict R3 FAIL this envelope on replication-511-1 and four phase-control strings."
    scope = [ref.component("r3_host")]
    protocol_version = "v1 (docs/PROTOCOL.md @ 19371cba, SHA-256 4f42dccb...; private pre-inference freeze d1a8aa2 author-attested)"
    protocol_receipt_id = "rcpt-protocol-v1"
    protocol_chronology_status = "attested_unverified_in_public_git"
    formula = "|x - y| <= 2.0e-5 + 2.0e-5 * |y| where y = R2_fp64"
    abs_coefficient = 0.00002
    rel_coefficient = 0.00002
    comparator = "<="
    observable_unit = "abs_activation_error (RESIDUAL sites {1,2,12,13,14,19,20})"
    comparison_direction = "candidate_fp32 vs reference_fp64 (y = R2)"
    applicable_scope = "All sequences, mandatory RESIDUAL sites {residual.pre, attention.rms.output, residual.attention, ffn.rms.input, ffn.rms.output, residual.post, final.rms}; non-residual non-logit sites outside this rule trigger triage alarms"
    aggregation_semantics = "Pointwise check over all valid entries at each RESIDUAL site; any breach fails the mandatory gate"
    retrospective_relaxation_policy = "Forbidden under Protocol v1; raw failures and witnesses must be retained unchanged"
    ael_assurance_limit = "AEL diff --fail-on-breaking checks ONLY the two constant Bound limits (0.00002 and 0.00002) in this spec. AEL does NOT verify RESIDUAL site membership or executable code in noetome/compare.py; run tests/test_numerical_contracts.py."
    external_contract_verifier = "tests/test_numerical_contracts.py::NumericalContracts::test_v1_logit_and_rms_affine_envelopes"
    known_witnesses = [
        "replication-511-1 final.rms [405, 5] (excess +8.7264510161e-6)"
        "phase-control-10 final.rms [305, 5] (excess +3.5920629509e-6)"
        "phase-control-12 final.rms [504, 5] (excess +1.0752732737e-6)"
        "phase-control-13 attention.rms.output [421, 4, 35] (excess +2.4155480251e-6)"
        "phase-control-15 final.rms [507, 5] (excess +1.0296503910e-6)"
    ]
    bounds = [
        ael.Bound {
            measure = ref.measure("rms_residual_abs_floor")
            op = "<="
            limit = 0.00002
            workload = "RESIDUAL sites {1,2,12,13,14,19,20}, protocol v1"
        }
        ael.Bound {
            measure = ref.measure("v1_relative_slope_coeff")
            op = "<="
            limit = 0.00002
            workload = "RESIDUAL sites {1,2,12,13,14,19,20}, relative slope b multiplying |R2|, protocol v1"
        }
    ]
}

ext.NumericalEnvelope("v1_probability_row_sum_envelope") {
    category = "safety"
    title = "Frozen v1 attention probability row-sum and domain invariant (all sequences)"
    statement = "Every attention probability row (site 9) on EVERY sequence (pilots and long sequences alike) must be finite, nonnegative, strictly +0 on excluded future keys [t+1, T), and sum to 1 within 1e-5 when summed in FP64."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    protocol_version = "v1 (docs/PROTOCOL.md @ 19371cba, SHA-256 4f42dccb...)"
    protocol_receipt_id = "rcpt-protocol-v1"
    protocol_chronology_status = "attested_unverified_in_public_git"
    formula = "max_row |sum_{k=0..t} p[t,l,h,k] - 1.0| <= 1.0e-5 (FP64 sum), p >= 0, finite, tail[t+1:] == +0.0"
    abs_coefficient = 0.00001
    comparator = "<="
    observable_unit = "abs_row_sum_error (attention.probabilities, site 9)"
    comparison_direction = "FP64 row sum of candidate and reference probabilities vs 1.0"
    applicable_scope = "Mandatory on ALL sequences (lengths 1..512, pilots, boundary, confirmation, replication)"
    aggregation_semantics = "Maximum absolute row-sum deviation in float64 across all (t, l, h) rows"
    retrospective_relaxation_policy = "Forbidden under Protocol v1"
    ael_assurance_limit = "AEL diff checks ONLY the constant 1e-5 Bound limit in this spec; non-negativity, finiteness, causal-tail zero check, and FP64 summation dtype in noetome/compare.py are verified externally by tests/test_numerical_contracts.py."
    external_contract_verifier = "tests/test_numerical_contracts.py::NumericalContracts::test_v1_probability_row_sum_and_pilot_distance_separated"
    bounds = [
        ael.Bound {
            measure = ref.measure("probability_row_sum_limit")
            op = "<="
            limit = 0.00001
            workload = "all sequences (lengths 1..512), mandatory row-sum invariant"
        }
    ]
}

ext.NumericalEnvelope("v1_pilot_probability_distance_envelope") {
    category = "safety"
    aliases = ["v1_probability_envelope"]
    title = "Frozen v1 pilot-only attention probability distance envelope"
    statement = "Pointwise absolute difference |p_R3 - p_R2| <= 1e-5 is a mandatory pass/fail gate ONLY on the 8 development pilots (pilot=True); on longer inputs (pilot=False) excesses above 1e-5 are retained as provisional diagnostic alarms (796 entries recorded in 001A)."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    protocol_version = "v1 (docs/PROTOCOL.md @ 19371cba, SHA-256 4f42dccb...)"
    protocol_receipt_id = "rcpt-protocol-v1"
    protocol_chronology_status = "attested_unverified_in_public_git"
    formula = "|p_R3 - p_R2| <= 1.0e-5 (mandatory when pilot=True; diagnostic alarm when pilot=False)"
    abs_coefficient = 0.00001
    comparator = "<="
    observable_unit = "abs_prob_error (attention.probabilities, site 9, causal entries k <= t)"
    comparison_direction = "candidate_fp32 vs reference_fp64 (y = R2)"
    applicable_scope = "Mandatory ONLY on the 8 development pilots (pilot=True); diagnostic alarm on boundary/confirmation/replication (pilot=False)"
    aggregation_semantics = "Pointwise check over valid causal entries k <= t; tiny positives (<1e-7) also inspected via log-difference and underflow counts"
    retrospective_relaxation_policy = "Forbidden under Protocol v1"
    ael_assurance_limit = "AEL diff checks ONLY the constant 1e-5 Bound limit in this spec; the pilot=True mandatory vs pilot=False alarm branch in noetome/compare.py::evaluate is verified externally by tests/test_numerical_contracts.py."
    external_contract_verifier = "tests/test_numerical_contracts.py::NumericalContracts::test_v1_probability_row_sum_and_pilot_distance_separated"
    bounds = [
        ael.Bound {
            measure = ref.measure("pilot_probability_max_error")
            op = "<="
            limit = 0.00001
            workload = "8 development pilots (mandatory); diagnostic alarm on longer inputs"
        }
    ]
}

ext.NumericalEnvelope("fp64_suffix_full_identity_envelope") {
    category = "safety"
    aliases = ["fp64_suffix_diagnostic_envelope"]
    title = "FP64 suffix-versus-full replay diagnostic envelope"
    statement = "FP64 suffix replay (experiments/replay.py::suffix64) must match full FP64 recomputation across all T x 512 logits within 1e-9 absolute error (observed max 4.2633e-14 across 480 branches; experiments/stale.py also checks direct mix identity predict_mix <= 1e-9, observed 4.4409e-16)."
    scope = [ref.component("suffix_replay")]
    protocol_version = "v1 (docs/PROTOCOL.md @ 19371cba, SHA-256 4f42dccb...)"
    protocol_receipt_id = "rcpt-protocol-v1"
    protocol_chronology_status = "attested_unverified_in_public_git"
    formula = "max |logits_suffix64 - logits_full_fp64| <= 1.0e-9"
    abs_coefficient = 0.000000001
    comparator = "<="
    observable_unit = "abs_logit_error (all T x 512 logits, FP64)"
    comparison_direction = "suffix64_fp64 vs counterfactual_full_fp64"
    applicable_scope = "All 480 grouped-V pilot branches (8 pilots x 5 layers x 4 groups x 3 positions)"
    aggregation_semantics = "Maximum absolute difference over full T x 512 FP64 logits per branch (strict prefix [0, p) bit-equal)"
    retrospective_relaxation_policy = "Forbidden under Protocol v1"
    ael_assurance_limit = "AEL diff checks ONLY the constant 1e-9 Bound limit in this spec; executable checks in experiments/stale.py::main are verified externally by tests/test_numerical_contracts.py and experiments/stale.py execution."
    external_contract_verifier = "tests/test_numerical_contracts.py::NumericalContracts::test_fp64_replay_and_stale_thresholds"
    bounds = [
        ael.Bound {
            measure = ref.measure("fp64_suffix_full_logit_error")
            op = "<="
            limit = 0.000000001
            workload = "480 grouped-V pilot branches (8 pilots x 5 layers x 4 groups x 3 positions)"
        }
    ]
}

ext.NumericalEnvelope("fp64_last_row_value_identity_envelope") {
    category = "safety"
    title = "FP64 isolated final-layer last-row direct identity envelope"
    statement = "Direct final-layer last-row value update (experiments/replay.py::last_only, L=4 only) must match full FP64 last-row logits within 1e-9 absolute error (observed max 1.1546e-14 across 96 final-layer cases)."
    scope = [ref.component("suffix_replay")]
    protocol_version = "v1 (docs/PROTOCOL.md @ 19371cba, SHA-256 4f42dccb...)"
    protocol_receipt_id = "rcpt-protocol-v1"
    protocol_chronology_status = "attested_unverified_in_public_git"
    formula = "max |logits_last_only_fp64 - logits_full_fp64[-1]| <= 1.0e-9"
    abs_coefficient = 0.000000001
    comparator = "<="
    observable_unit = "abs_logit_error (final row 512 logits, L=4, FP64)"
    comparison_direction = "last_only_fp64 vs counterfactual_full_fp64[-1]"
    applicable_scope = "96 isolated final-layer (layer=4) grouped-V pilot branches (8 pilots x 4 groups x 3 positions)"
    aggregation_semantics = "Maximum absolute difference over the 512 last-row FP64 logits"
    retrospective_relaxation_policy = "Forbidden under Protocol v1"
    ael_assurance_limit = "AEL diff checks ONLY the constant 1e-9 Bound limit in this spec; executable checks in experiments/stale.py::main are verified externally by tests/test_numerical_contracts.py and experiments/stale.py execution."
    external_contract_verifier = "tests/test_numerical_contracts.py::NumericalContracts::test_fp64_replay_and_stale_thresholds"
    bounds = [
        ael.Bound {
            measure = ref.measure("fp64_last_row_logit_error")
            op = "<="
            limit = 0.000000001
            workload = "96 final-layer (L=4) pilot cases (last_only vs full FP64[-1])"
        }
    ]
}

# ==============================================================================
# Deliberate Fault & Negative Controls (category="safety" enforced by schema)
# ==============================================================================

ext.NegativeControl("fault_detection_suite") {
    title = "Deliberate structural faults caught at first affected site"
    statement = "Compiled NT_TEST faults 1..4 (wrong GQA mapping, 1-position RoPE shift, omitted attention skip, swapped W1/W3 gate) in scripts/interventions.py and mutable donor aliasing in tests/test_contract.py are caught at their first affected observable or before C dispatch."
    scope = [ref.component("strict_c_core"), ref.component("r3_host"), ref.component("validation_suite")]
    control_class = "deliberate_fault"
    injected_fault = "NT_TEST fault codes 1..4 (GQA, RoPE, skip, W1/W3 swap) plus mutable bytearray donor alias with matching bytes"
    first_affected_site = "attention.scores | attention.q.rotated | residual.attention | ffn.w1 | snapshot_before_dispatch"
    expected_outcome = "Detected at the exact first downstream cut or rejected before C dispatch"
    verifier_scope_note = "tests/test_contract.py::Contracts::test_reject_alias_before_dispatch tests donor alias only; scripts/interventions.py tests NT_TEST faults 1..4 plus donor alias (5 faults total); stale higher-layer KV is the separate 6th fault in experiments/stale.py. AEL hashes files/symbols only and does not run them."
    evidence_receipts = ["rcpt-001a-measurements", "rcpt-001b-audit", "rcpt-ael-audit-001"]
}

ext.NegativeControl("stale_higher_kv_control") {
    title = "Stale higher-layer KV invalid control and final-layer negative control"
    statement = "Reusing stale higher-layer K/V after a lower-layer V edit causes first divergence at attention.v of (edited_pos, edited_layer + 1) (checked by first_stale) and downstream FP64 logit error > 1e-9 in 384/384 lower-layer cases (checked by main), while 96/96 final-layer L=4 cases remain exact negative controls (0 divergence)."
    scope = [ref.component("suffix_replay")]
    control_class = "stale_state_control"
    injected_fault = "Inject original unedited higher-layer V and rotated K while keeping fresh queries for layers > edited_layer"
    first_affected_site = "attention.v at (edited_pos, edited_layer + 1); downstream logit error > 1e-9"
    expected_outcome = "384/384 lower-layer edits first diverge at next-layer attention.v and exceed 1e-9 on logits; 96/96 L=4 edits stay exact 0"
    verifier_scope_note = "experiments/stale.py::first_stale locates the first site/index divergence; experiments/stale.py::main asserts both fault_at_write and (stale_max > 1e-9) == (level < 4) across 480 branches. AEL hashes code only and does not run experiments/stale.py."
    evidence_receipts = ["rcpt-001a-measurements", "rcpt-001b-audit", "rcpt-ael-audit-001"]
}

ext.NegativeControl("no_effect_controls") {
    title = "Expected no-effect intervention controls"
    statement = "Unit scaling (factor=1.0), additive zero vector (add-zero), pre-edit causal rows, and final-block edits outside the readout cone leave targeted baseline outputs bit-identical."
    scope = [ref.component("r3_host"), ref.component("strict_c_core")]
    control_class = "no_effect_control"
    injected_fault = "Scale by 1.0, add all-zero vector, or zero final-block attention.mix.before_O outside causal readout cone"
    first_affected_site = "none (bit-identical baseline outputs within declared causal scope)"
    expected_outcome = "Zero bit difference against unedited strict trajectory"
    verifier_scope_note = "Split across three explicit tests: test_branch_isolation_and_noop covers factor=1.0 and pre-edit prefix invariance; test_outside_cone covers final-block outside-cone zeroing; tests/test_numerical_contracts.py::test_add_zero_no_effect_controls covers add-zero at all 3 editable sites (corroborating prior 001B auditor evidence). AEL hashes tests only; execution requires make test."
    evidence_receipts = ["rcpt-001a-measurements", "rcpt-001b-audit", "rcpt-ael-audit-001"]
}

# ==============================================================================
# Active Epistemic Claims & Observations (ext.ScientificClaim)
# ==============================================================================

ext.ScientificClaim("host_libm_transcendentals_stable") {
    title = "Host glibc libm transcendentals match recorded profile"
    statement = "The host glibc 2.44 libm implementations of powf, cosf, and sinf (used in runtime RoPE phases, plus expf in softmax/SiLU) produce the bit-exact phase_sha256 (950af8db...) recorded on the Arch Ryzen 7 5800X3D workstation."
    if_broken = "R1 and R3 remain bit-identical to each other on the new host, but phase_sha256 and exact witness bit patterns drift across libm versions."
    status = "active"
    epistemic_layer = "observed_implementation"
    evidence_receipts = ["rcpt-001a-toolchain", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "results/toolchain.txt (glibc 2.44, GCC 16.2.1, Clang 23.1.7); docs/DECISIONS.md §3; NOETOME-001B & NOETOME-AEL-AUDIT-001 phase digest 950af8db..."
    falsification_criterion = "Observed phase_sha256 mismatch or witness bit divergence after a glibc/libm upgrade or host migration."
    non_claims = [
        "Does not guarantee bit-identical powf/cosf/sinf/expf across untested glibc versions, musl, macOS, or Windows libm."
        "expf is used in softmax and SiLU, not in runtime RoPE phase generation (which uses powf, cosf, sinf)."
    ]
}

ext.ScientificClaim("pilot3_sign_reversal_finding") {
    title = "Pilot-3 head-removal margin reversal (local vs finite)"
    statement = "On pilot-3 at t=20, scaling layer-0 head-3 pre-O mix by (1-alpha) yields negative local slope (-0.113124840590 analytic FP64; -0.07629395 strict FP32 at +-1e-4), negative Delta(0.52) (-0.00084679 FP64), positive Delta(0.53) (+0.00020511 FP64), and positive full-removal Delta(1) (+0.08268494 FP64)."
    if_broken = "First-order linear local attribution would not be contradicted by this fixed-ID counterexample."
    status = "active"
    epistemic_layer = "demonstrated_finding"
    evidence_receipts = ["rcpt-001a-measurements", "rcpt-001a-curvature", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "results/curve.csv, results/steps.csv, docs/REPORT.md §A/C; corroborated independently by NOETOME-001B (PyTorch FP64 autograd, max |autograd-chainrule|=3.33e-15) and NOETOME-AEL-AUDIT-001"
    falsification_criterion = "Failure to reproduce negative local slope, negative Delta(0.52), positive Delta(0.53), or positive Delta(1) on fresh strict FP32 and FP64 trajectories."
    non_claims = [
        "Measures engineered influence on one fixed token ID sequence and one fixed margin (346-385), not natural activation reachability."
        "Does not establish a faithful semantic circuit, training quality, or held-out language generalization."
    ]
}

ext.ScientificClaim("final_rmsnorm_convexity_theorem") {
    aliases = ["final_rmsnorm_alone_cannot_reverse_sign"]
    title = "One-sided final RMSNorm convexity identity excludes affine-residual reversal"
    statement = "Because r(z)=sqrt(z.z/64 + 1e-5) is convex (B >= 0), for m0 > 0 and m'(0) < 0 an affine residual path (delta = alpha*v) followed by exact final RMSNorm satisfies r(z(alpha))[m(z(alpha))-m0] = alpha*r0*m'(0) - m0*B < 0 for every alpha > 0, predicting -0.12159115 at alpha=1 vs measured +0.08268494."
    if_broken = "Violation of the exact algebraic identity closure or an affine residual path producing positive Delta(1) under m0 > 0 and m'(0) < 0."
    status = "active"
    epistemic_layer = "demonstrated_finding"
    evidence_receipts = ["rcpt-001a-curvature", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "docs/CURVATURE.md & experiments/curvature.py (project closure <= 2.1481e-14, reported 2.15e-14, reproduced by NOETOME-AEL-AUDIT-001); separately NOETOME-001B independent PyTorch FP64 autograd check reported closure <= 9.05e-15 and max |autograd - chainrule| = 3.33e-15 across 320 heads"
    falsification_criterion = "Violation of the exact identity r(z(alpha))[m(z(alpha))-m0] = alpha*r0*m'(0) + g.(delta-alpha*v) - m0*B under m0 > 0 and m'(0) < 0."
    non_claims = [
        "One-sided mathematical statement in FP64 requiring m0 > 0 and m'(0) < 0; reversing signs invalidates this exclusion (indeed 2/8 positive-to-negative pilot flips are flipped by final RMSNorm alone per 001B)."
        "Does not assert differentiability of a rounded FP32 program."
        "Prefix-vs-linearized-suffix splits do not uniquely localize a single causal block or natural circuit."
    ]
}

ext.ScientificClaim("fp32_rope_phase_is_major_not_sole_error_source") {
    title = "FP32 RoPE phase rounding is a major, but not sole, contributor to FP64 discrepancy"
    statement = "Pre-rounding RoPE frequencies/angles/trig in FP64 (phase64) lowered RMS logit error on 16/16 prospective 512-token strings (median 3.48914e-6 -> 2.82915e-6, reproduced by NOETOME-AEL-AUDIT-001), yet feeding strict phases into FP64 still left 1 norm breach, and NOETOME-001B reported 1 phase64 v1 breach on a fresh 512-token string."
    if_broken = "Fresh preregistered 512-token splits showing phase64 fails to reduce RMS error below strict FP32, or showing zero non-phase breaches."
    status = "active"
    epistemic_layer = "demonstrated_finding"
    evidence_receipts = ["rcpt-001a-measurements", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "docs/PHASE-CONTROL.md, docs/REPORT.md, NOETOME-AEL-AUDIT-001 rerun (16/16 lower RMS, 1 matched-phase norm breach), and prior NOETOME-001B 48-string challenge (253 strict breaches; 1 phase64 breach on fresh-s-pilotvoc-1)"
    falsification_criterion = "Fresh preregistered 512-token splits showing phase64 fails to lower RMS error below strict FP32."
    non_claims = [
        "Does not authorize promoting phase64 as strict R3 (breaks R1 upstream bit identity by changing 1,650/4,096 phase entries)."
        "Evidence for a contributor on tested splits, not complete cause attribution or proof that high learned RMS gain alone explains amplification generally."
    ]
}

# ==============================================================================
# Permanent Refuted Explanations (ext.RefutedExplanation -> retrievable via
# subtype / epistemic_layer == "refuted_explanation" without fake migration debt)
# ==============================================================================

ext.RefutedExplanation("refuted_affine_residual_plus_final_rmsnorm") {
    title = "Refuted explanation: final RMSNorm alone drives pilot-3 sign reversal"
    statement = "The rival hypothesis that an affine residual path followed by exact final RMSNorm explains the positive full-removal margin change (+0.08268494) on pilot-3 t=20 L0H3 is mathematically and numerically refuted."
    rationale = "Convexity of r(z) guarantees B >= 0, forcing the affine-path + exact-final-RMSNorm prediction strictly negative (-0.12159115 at alpha=1, and 0/166 negative-slope pilot heads turning positive)."
    governs = [ref.component("scientific_experiments")]
    refuted_hypothesis = "An affine residual path (delta = alpha * v) bent only by the nonlinear final RMSNorm turns negative local slope m'(0) < 0 into positive Delta(1) > 0 when baseline m0 > 0."
    refuting_mechanism = "Exact FP64 identity r(z(alpha))[m(z(alpha))-m0] = alpha*r0*m'(0) + g.(delta-alpha*v) - m0*B with B >= 0; project closure <= 2.1481e-14 (001A & AEL-AUDIT-001) and 001B independent PyTorch autograd closure <= 9.05e-15."
    scope_conditions = "One-sided exclusion valid only in FP64 when baseline m0 > 0, initial slope m'(0) < 0, and fixed margin pair."
    evidence_receipts = ["rcpt-001a-curvature", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "docs/CURVATURE.md, experiments/curvature.py, NOETOME-001B audit, NOETOME-AEL-AUDIT-001 rerun"
    non_claims = [
        "Does not refute final-RMSNorm sign flips when baseline/slope signs reverse (001B found 2/8 positive-to-negative flips caused by final RMSNorm alone)."
        "Does not uniquely localize the upstream nonlinear cause to a single transformer block."
    ]
}

ext.RefutedExplanation("refuted_short_pilot_v1_bounds_generalize_to_512") {
    title = "Refuted explanation: short-pilot v1 envelopes hold with R1 fidelity up to T=512"
    statement = "The founding premise that strict upstream R1 bit-fidelity and the short-prompt-motivated Protocol v1 FP64 envelopes can hold simultaneously across all context lengths up to T=512 is refuted on the audited workstation profile."
    rationale = "Six independently reproduced R1-vs-R2 witnesses (2 primary + 4 phase-control, corroborated against 80-bit long double and 001B 200-bit MPFR) and 253 fresh 001B 512-token strict breaches contradict simultaneous satisfaction."
    governs = [ref.component("strict_c_core"), ref.component("upstream_r1"), ref.component("fp64_r2")]
    refuted_hypothesis = "An R3 engine constrained to match pinned upstream llama2.c bit-for-bit also satisfies |R3-R2| <= 5e-5 + 2e-5|R2| (logits) and 2e-5 + 2e-5|R2| (RMS/residual) for all sequences up to length 512."
    refuting_mechanism = "Direct R3-free reproduction of 6 R1-vs-R2 breaches in scripts/witnesses.py (boundary-511-0 logit excess +3.409e-7; 5 RMS excesses +1.03e-6 to +8.73e-6), confirmed in 001A, 001B (vs 200-bit MPFR), and NOETOME-AEL-AUDIT-001."
    scope_conditions = "Established for stories260K on Arch x86-64 glibc 2.44 strict binary32 profile (GCC 16.2.1 & Clang 23.1.7)."
    evidence_receipts = ["rcpt-001a-witnesses", "rcpt-001a-measurements", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "results/witnesses.json, scripts/witnesses.py, NOETOME-001B audit, NOETOME-AEL-AUDIT-001 reproduction"
    non_claims = [
        "Does not imply R3 has an implementation bug relative to upstream R1 (R1 == R3 matched bit-for-bit across all 97+64 audited trajectories)."
        "Does not authorize retrospective relaxation of Protocol v1 limits."
    ]
}

# ==============================================================================
# Interfaces (R4 wire/binary/ABI/format boundaries)
# ==============================================================================

ael.Interface("legacy_checkpoint_format") {
    mechanism = "format"
    compatibility = "fixed exact binary layout for stories260K.bin (1,056,540 bytes, 7 signed int32 header + 260,032 learned + 4,096 unused legacy floats)"
    title = "Legacy llama2.c binary checkpoint format"
    statement = "Signed little-endian header (64, 172, 5, 8, 4, +512, 512) with positive vocab selecting tied output weights, authenticated by SHA-256 b0a507e7... before any C access."
    preserves = [ref.invariant("immutable_baseline_and_donor")]
}

ael.Interface("core_c_abi") {
    mechanism = "api"
    compatibility = "private ctypes ABI between noetome/engine.py and build/libnoetome.so (src/core.h); raw pointer calls outside Python validation are unsupported"
    title = "Strict C11 core ABI (nt_run / nt_phase)"
    statement = "C11 shared-library boundary exporting nt_run, nt_phase, nt_dot, nt_norm, and nt_softmax with explicit buffer extents, Edit/Tape/FPState structs, and non-zero error codes 1..7."
    preserves = [
        ref.invariant("observation_neutrality")
        ref.invariant("intervention_boundary_exactness")
        ref.invariant("fp_environment_and_overflow_guard")
    ]
}

ael.Interface("trace_event_stream") {
    mechanism = "stream"
    compatibility = "private packed binary stream: <5i header (position, layer, site, unit, count) + count FP32 payloads in fixed execution order"
    delivery = "deterministic execution order (sites 0..21), bounded pre-allocated buffer, zero structural tail padding added only upon Python unpacking"
    title = "Binary trace event stream"
    statement = "Snapshot stream emitted by both R1 (-DCAPTURE) and R3 before scratch reuse, verified header-by-header against Selection.events(n)."
    preserves = [
        ref.invariant("trace_shape_provenance_integrity")
        ref.invariant("causal_prefix_invariance")
    ]
}

ael.Interface("run_manifest_v1") {
    mechanism = "format"
    compatibility = "noetome.run.v1 closed JSON request/output contract written to a fresh directory with manifest.json renamed atomically last"
    title = "Measurement manifest format (noetome.run.v1)"
    statement = "Records authenticated checkpoint, literal token IDs, request, backend/binary/phase digests, donor parents, tensor layouts/hashes, numerical_sha256, and host metadata."
    preserves = [ref.invariant("trace_shape_provenance_integrity")]
}

# ==============================================================================
# Core Architectural Decisions (grounded strictly in docs/DECISIONS.md §§1-8)
# ==============================================================================

ael.Decision("c11_kernel_narrow_python_host") {
    title = "C11 numerical kernel with narrow Python host (DECISIONS §2)"
    statement = "Implement ordered binary32 loops and libm calls in C11 (src/core.c) behind a private ctypes boundary, with Python handling schema validation, shapes, hashes, and experiment orchestration."
    rationale = "C expresses the exact ascending binary32 loops and libm calls of upstream llama2.c and allows direct instruction-listing comparison under the same compiler; NumPy never evaluates strict inference operations."
    motivated_by = [ref.requirement("upstream_bit_fidelity"), ref.constraint("single_thread_strict_fp32_profile")]
    governs = [ref.component("strict_c_core"), ref.component("r3_host"), ref.interface("core_c_abi")]
    rejected_alternatives = {
        rust_kernel = "Would still require a pinned math/FP contract and reviewed boundary to R1 with no measured benefit for one fixed model layout."
        numpy_inference = "Vectorized/BLAS reductions do not guarantee ascending scalar binary32 ordering or bit-exact upstream libm parity."
    }
}

ael.Decision("preserve_upstream_scalar_sequence") {
    title = "Preserve upstream scalar order and runtime RoPE (DECISIONS §3)"
    statement = "Accumulate in ascending scalar order in binary32 with contraction/reassociation/fast-math/excess-precision/math-builtins disabled, evaluate runtime powf/cosf/sinf RoPE phases once per position, skip legacy tables, and abort on newly raised invalid/divzero/overflow FP exceptions."
    rationale = "Required for bit equality with pinned upstream llama2.c run.c while preventing hidden intermediate overflow (such as +1e25 channel addition overflowing RMS sum of squares into finite downstream logits)."
    motivated_by = [ref.requirement("upstream_bit_fidelity"), ref.invariant("fp_environment_and_overflow_guard")]
    governs = [ref.component("strict_c_core")]
    assumes = [ref.assumption("host_libm_transcendentals_stable")]
    rejected_alternatives = {
        legacy_rope_tables = "Pinned upstream run.c skips the 4,096 stored legacy cos/sin floats and computes runtime powf/cosf/sinf."
        phase64_as_strict = "Computing RoPE phases in FP64 before rounding to FP32 changed 1,650/4,096 entries and breaks upstream R1 bit identity by construction."
        allow_fma_or_openmp = "Fused multiply-add and parallel reduction order change binary32 rounding and break upstream parity."
    }
}

ael.Decision("keep_references_separate") {
    title = "Keep R1, R2, R3, and witness oracle separate (DECISIONS §4)"
    statement = "Build pinned upstream C in plain and trace-only executables (R1), evaluate named weights from stories260K.pt in CPU weights-only FP64 (R2), and reproduce the six conflict witnesses without loading R3 or noetome.trace."
    rationale = "Minimizes shared bugs across paths; remaining correlated risks (shared compiler/libm/trace decoder between C paths, shared host/site names) are explicitly mitigated via non-observing logits, Clang cross-check, and scripts/witnesses.py."
    motivated_by = [ref.invariant("reference_oracle_separation"), ref.requirement("independent_conflict_witness")]
    governs = [ref.component("upstream_r1"), ref.component("fp64_r2"), ref.component("witness_oracle"), ref.component("strict_c_core")]
    rejected_alternatives = {
        dtype_cast_single_impl = "Changing dtype on one shared evaluator shares its equations and layout bugs."
        shared_trace_decoder_in_witness = "Witness reproduction must verify conflict without relying on candidate trace unpacking."
    }
}

ael.Decision("one_write_no_cli_continuation") {
    title = "One explicit write per fresh trajectory; isolate reuse (DECISIONS §6)"
    statement = "Limit CLI requests to at most one explicit edit on a fresh trajectory with immutable donor snapshots, rejecting continuation=true and keeping readout-only V-suffix replay in a separate experiment and shared library."
    rationale = "Avoids stitching mutable attention tapes across branches and ensures every suffix optimization is audited bit-for-bit against fresh full recomputation before publication."
    motivated_by = [
        ref.requirement("single_write_interventions")
        ref.requirement("audited_readout_suffix_replay")
        ref.constraint("no_continuation_or_mutable_cache_cli")
    ]
    governs = [ref.component("r3_host"), ref.component("suffix_replay")]
    rejected_alternatives = {
        mutable_cache_continuation = "Persisted mutable KV sessions risk stale higher-layer KV (384/384 failure rate on lower-layer V edits) and corrupt provenance."
        in_place_donor_alias = "Allowing mutable donor buffers risks silent aliasing/mutation between snapshot and C dispatch."
    }
}

ael.Decision("retire_direct_encoding_prerequisite") {
    title = "Retire direct machine-code encoding as prerequisite (DECISIONS §8)"
    statement = "Keep native/ completely isolated from inference and validation, retiring direct x86-64 machine-code encoding as a prerequisite for Noetome."
    rationale = "In the isolated KVM/QEMU guest trial (4,096 checked calls x 2 boots, 001A attested local archive, statically verified in 001B), direct encoding matched ordinary assembly byte-for-byte (1,094/1,129 bytes) with no unique capability or credible speedup over assembly/C (~28-29 ns/call)."
    motivated_by = [ref.constraint("no_host_execution_of_native_trial")]
    governs = [ref.component("native_substrate")]
    rejected_alternatives = {
        host_jit_or_direct_encoder_in_core = "Adds a custom encoder, security/isolation risk, and maintenance burden for an instruction stream already expressible in standard assembly/C."
    }
}

# ==============================================================================
# Formal Acceptance Decisions (complete gate index: 5 dispositions with receipts)
# ==============================================================================

ext.AcceptanceDecision("portable_strict_release_001a") {
    title = "Portable strict reference release gate (Protocol v1): FAIL"
    statement = "No portable strict reference release is authorized under Protocol v1 on the audited workstation profile. Both R1 and strict R3 fail the frozen v1 FP64 envelopes on 511/512-token strings while being required to match R1 bit-for-bit."
    rationale = "Original section 22 and Protocol v1 require R3 == R1 bit-exact AND |R3 - R2| within v1 envelopes. Six direct R1-vs-R2 witnesses (2 primary + 4 phase-control, independently reproduced in NOETOME-001B vs 200-bit MPFR and in NOETOME-AEL-AUDIT-001) plus 253 fresh 001B strict breaches establish mutual inconsistency on stories260K."
    motivated_by = [
        ref.tradeoff("upstream_fidelity_vs_fp64_envelope")
        ref.constraint("frozen_v1_no_retrospective_relaxation")
    ]
    governs = [ref.component("strict_c_core"), ref.component("r3_host"), ref.component("upstream_r1"), ref.component("fp64_r2")]
    rejected_alternatives = {
        retrospective_tolerance_widening = "Changing v1 tolerances after observing failures destroys the preregistered test (DECISIONS §7)."
        promote_phase64_without_new_protocol = "Breaks R1 upstream bit identity (1,650/4,096 phases) and still breached v1 once in NOETOME-001B fresh 48-string testing."
    }
    disposition = "fail"
    independent_audit = "fail"
    profile_scope = "Arch Linux 7.3.8 x86-64, Ryzen 7 5800X3D, GCC 16.2.1 & Clang 23.1.7 strict binary32, glibc/libm 2.44, single thread CPU 2, stories260K (non-portable profile; not a universal hardware claim)"
    evidence_receipts = ["rcpt-protocol-v1", "rcpt-001a-witnesses", "rcpt-001a-measurements", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "results/witnesses.json, scripts/witnesses.py, docs/REPORT.md; independently reproduced in NOETOME-001B (vs 200-bit MPFR + 253 fresh strict breaches) and NOETOME-AEL-AUDIT-001 (full 25-step portable suite exit 1)"
    remaining_uncertainty = "Exact behavior on untested glibc/musl/non-Linux libm implementations; pre-inference timing of private freeze commit d1a8aa2 is author-attested only (absent from public Git history)."
    historical_falsification = "This historical FAIL would be overturned only if verified plain upstream R1 and independent high-precision R2/MPFR on the identical recorded profile failed to reproduce all six witness excesses."
    prospective_supersession = "A future release requires a separately preregistered prospective protocol (e.g., Protocol v2 splitting implementation-fidelity and mathematical-accuracy profiles) tested on untouched confirmation splits while preserving v1 FAIL and the 6 witnesses."
}

ext.AcceptanceDecision("bounded_research_interventions_gate") {
    title = "Bounded full-recomputation interventions & audited V replay: PASS"
    statement = "The merged instrument is authorized for bounded, explicitly non-portable fixed-ID research on stories260K where upstream R1 fidelity, 48/48 intervention contracts, and 480/480 audited readout-only V-suffix replays are independently reproduced."
    rationale = "NOETOME-001B and NOETOME-AEL-AUDIT-001 independently reproduced R1 == R3 bit identity across all 97 primary trajectories, 48/48 interventions + 5 isolated fault controls (+ 001B's 24 auditor negative + 4 no-effect controls), 480/480 bit-exact readout-only V replays, pilot-3 sign reversal, and final-RMSNorm convexity closure."
    motivated_by = [
        ref.requirement("upstream_bit_fidelity")
        ref.requirement("single_write_interventions")
        ref.requirement("audited_readout_suffix_replay")
    ]
    governs = [ref.component("strict_c_core"), ref.component("r3_host"), ref.component("suffix_replay"), ref.component("scientific_experiments")]
    disposition = "pass"
    independent_audit = "pass"
    profile_scope = "Bounded stories260K fixed-ID research on verified Arch x86-64 GCC 16.2.1 / glibc 2.44 strict profile; non-portable label required"
    evidence_receipts = ["rcpt-001a-measurements", "rcpt-001b-audit", "rcpt-ael-audit-001"]
    evidence_authority = "docs/ACCEPTANCE.md, tests/test_{arithmetic,contract,inference,numerical_contracts}.py, NOETOME-001B independent audit, NOETOME-AEL-AUDIT-001 full reproduction"
    remaining_uncertainty = "Hardcoded host.threads=1 metadata field in noetome/experiment.py:243; untested cross-host libm portability; natural activation reachability and held-out language generalization remain untested."
    historical_falsification = "Any R1-vs-R3 bit mismatch on strict profile, undetected fault control, suffix-vs-full logit mismatch, or causal prefix leak."
    prospective_supersession = "Extending scope beyond fixed-ID stories260K research (new models, multi-write edits, or continuation) requires separate preregistered verification."
}

ext.AcceptanceDecision("native_direct_encoding_subtrial") {
    title = "Isolated native direct-encoding subtrial: Historical PASS / Static PASS / Fresh BLOCKED"
    statement = "The optional guest-only length-64 FP32 dot subtrial (native/) passed historical 001A guest execution (attested local archive) and 001B independent static/disassembly review, while fresh guest VM execution remains BLOCKED/out-of-scope and direct encoding is retired as a prerequisite."
    rationale = "Preserves the three distinct evidential scopes identified in NOETOME-001B and NOETOME-AEL-AUDIT-001: historical author guest logs (2 boots, 4,096 calls), independent static review of encode.py/dot.S/disassembly/W^X, and prohibited host / unrun fresh guest execution."
    motivated_by = [ref.constraint("no_host_execution_of_native_trial")]
    governs = [ref.component("native_substrate")]
    disposition = "pass"
    independent_audit = "pass"
    fresh_execution_status = "blocked"
    profile_scope = "Disposable offline unprivileged KVM/QEMU guest (Arch kernel, 1 vCPU, 384 MiB, UID/GID 65534); never executed on host"
    evidence_receipts = ["rcpt-001a-native-guest", "rcpt-001b-native-static", "rcpt-native-fresh-blocked"]
    evidence_authority = "docs/NATIVE.md & private 001A archive evidence/native-02 (attested_local_only); NOETOME-001B static review G29 PASS / fresh execution G30 BLOCKED; NOETOME-AEL-AUDIT-001 kept native guest execution out of scope"
    remaining_uncertainty = "No fresh independent KVM/QEMU guest boot has been commissioned in 001B or AEL-AUDIT-001; archived guest logs are local-only outside public Git."
    historical_falsification = "Static byte mismatch between encode.py and native/dot.S, W+X ELF segment, or ABI/register corruption in static review or a commissioned offline guest boot."
    prospective_supersession = "A separately commissioned offline KVM/QEMU audit boot could resolve fresh_execution_status; direct encoding remains retired as a prerequisite regardless."
}

ext.AcceptanceDecision("original_founding_archive_validation") {
    title = "Founding computational study archive validation: BLOCKED"
    statement = "Verification of the original founding computational study scripts, raw archive, QR rotations, and hf.json remains BLOCKED because those artifacts were not present in any checked location."
    rationale = "Founding documents are hash-verified via docs/founding.sha256, and pilot ID arrays were reconstructed from embedded JSON, but original pilot scripts and rotation matrices cannot be audited."
    governs = [ref.component("validation_suite"), ref.component("scientific_experiments")]
    disposition = "blocked"
    independent_audit = "blocked"
    profile_scope = "Historical founding study (Noetome.md §§20-23, EPYC dual-Python pilot)"
    evidence_receipts = ["rcpt-founding-archive", "rcpt-001b-audit"]
    evidence_authority = "docs/founding.sha256, docs/ACCEPTANCE.md, docs/001B.md, NOETOME-001B audit"
    remaining_uncertainty = "Whether the unrecovered founding Python implementation used different RoPE/reduction ordering explaining why short-prompt maxima (3.10e-6 / 9.36e-6) were not numerically reproduced."
    historical_falsification = "Not applicable while artifacts are absent; remains BLOCKED until original archive is located."
    prospective_supersession = "Recovery and hash-verified archival inspection of the original EPYC founding scripts and raw rotation artifacts."
}

ext.AcceptanceDecision("general_continuation_and_natural_mechanisms") {
    title = "General continuation, L3 residency, and natural mechanisms: UNTESTED"
    statement = "Continuation across cached sessions, guaranteed L3 residency or end-to-end speedup, and claims of natural semantic circuits or held-out language generalization are explicitly UNTESTED and excluded from release claims."
    rationale = "Protocol v1 and ACCEPTANCE.md explicitly forbid promoting engineered fixed-ID results or readout-only suffix checks into untested continuation, performance, or generalization claims."
    governs = [ref.component("r3_host"), ref.component("suffix_replay"), ref.component("scientific_experiments")]
    disposition = "untested"
    independent_audit = "untested"
    profile_scope = "Out-of-scope capabilities beyond 001A/001B/AEL-AUDIT-001 measured envelope"
    evidence_receipts = ["rcpt-untested-scope", "rcpt-protocol-v1"]
    evidence_authority = "docs/PROTOCOL.md, docs/ACCEPTANCE.md, docs/PERFORMANCE.md"
    remaining_uncertainty = "No evidence exists for unchecked cache continuation, dedicated hardware L3 residency counters, or out-of-distribution language behavior."
    historical_falsification = "Not applicable; these capabilities have no positive claim to falsify."
    prospective_supersession = "A separately preregistered study with dedicated hardware counter verification, held-out templates, and audited continuation semantics."
}

# ==============================================================================
# Structural Tradeoff
# ==============================================================================

ael.Tradeoff("upstream_fidelity_vs_fp64_envelope") {
    title = "Upstream R1 bit fidelity vs FP64 mathematical closeness"
    statement = "Matching pinned upstream llama2.c FP32 arithmetic (including runtime FP32 powf/cosf/sinf RoPE phases) necessarily conflicts with the frozen Protocol v1 FP64 distance envelopes at context lengths up to 512."
    rationale = "Upstream R1 itself lies outside the R2 FP64 interval on 6 independently reproduced witnesses and 253 fresh 001B 512-token entries; improving phase precision (phase64) lowers RMS error on 16/16 prospective strings but breaks upstream R1 bit identity by construction."
    via = [ref.component("strict_c_core"), ref.component("upstream_r1"), ref.component("fp64_r2")]
    assumes = [ref.assumption("host_libm_transcendentals_stable")]
    sides = [
        ael.TradeoffSide {
            item = ref.requirement("upstream_bit_fidelity")
            direction = "improves"
            explanation = "Strict FP32 powf/cosf/sinf and ascending binary32 loops maintain 100% bit equality with pinned upstream llama2.c run.c."
        }
        ael.TradeoffSide {
            item = ref.invariant("v1_logit_envelope_enforcement")
            direction = "degrades"
            explanation = "Accumulated FP32 phase and propagation rounding exceeds the frozen v1 logit (5e-5 + 2e-5|y|) and RMS (2e-5 + 2e-5|y|) limits on 511/512-token strings."
            measures = [ref.measure("logit_abs_floor"), ref.measure("rms_residual_abs_floor"), ref.measure("v1_relative_slope_coeff")]
        }
    ]
}

# ==============================================================================
# End-to-End Flows
# ==============================================================================

ael.Flow("strict_intervention_pipeline") {
    mode = "pipeline"
    title = "Strict single-write intervention pipeline"
    statement = "Authenticates checkpoint and closed JSON request, resolves optional immutable donor from an unedited run, executes strict C11 nt_run with fenv guards, unpacks verified event stream, and publishes manifest.json atomically last."
    trigger = ref.component("r3_host").operation("run_experiment")
    steps = [
        ael.Step(ref.component("model_provenance").operation("load_checkpoint")) {
            action = "Authenticate stories260K.bin header, extent, finiteness, and SHA-256 into read-only bytes"
        }
        ael.Step(ref.component("r3_host").operation("validate_and_prepare_edit")) {
            action = "Validate closed request schema, reject continuation=true, resolve immutable donor bytes if op=replace"
        }
        ael.Step(ref.component("strict_c_core").operation("nt_run")) {
            action = "Verify caller fenv, run ordered binary32 forward pass applying at most one Edit and emitting pre-reuse Tape events, reject invalid/divzero/overflow, restore fenv"
        }
        ael.Step(ref.component("trace_codec").operation("unpack_trace")) {
            action = "Validate every 20-byte event header against Selection.events(n) and populate rectangular arrays with structural +0 tails"
        }
        ael.Step(ref.component("r3_host").operation("run_experiment")) {
            action = "Verify post-edit bytes/donor immutability, compute numerical_sha256, write tensors, atomically rename manifest.json last"
        }
    ]
    satisfies = [
        ref.requirement("authenticated_fixed_checkpoint")
        ref.requirement("single_write_interventions")
    ]
    preserves = [
        ref.invariant("observation_neutrality")
        ref.invariant("intervention_boundary_exactness")
        ref.invariant("immutable_baseline_and_donor")
        ref.invariant("trace_shape_provenance_integrity")
    ]
}

ael.Flow("witness_conflict_reproduction") {
    mode = "pipeline"
    title = "R3-free witness conflict reproduction"
    statement = "Authenticates pinned checkpoint and witnesses.json, invokes plain and trace-only R1 subprocesses plus independent FP64/long-double R2 without loading R3 or noetome.trace, and confirms all 6 protocol v1 breaches."
    trigger = ref.component("witness_oracle").operation("reproduce_witnesses")
    steps = [
        ael.Step(ref.component("witness_oracle").operation("reproduce_witnesses")) {
            action = "Authenticate binary SHA-256, run plain build/r1 and build/r1-trace directly, confirm identical logits, parse single raw SNAP event without noetome.trace"
        }
        ael.Step(ref.component("fp64_r2").operation("evaluate_fp64")) {
            action = "Evaluate named .pt tensors in vectorized FP64 and 80-bit long double control and compute excess over frozen v1 bounds"
        }
    ]
    satisfies = [ref.requirement("independent_conflict_witness")]
    preserves = [ref.invariant("reference_oracle_separation"), ref.invariant("observation_neutrality")]
}

ael.Flow("audited_suffix_replay_pipeline") {
    mode = "pipeline"
    title = "Audited readout-only V suffix replay"
    statement = "Captures immutable parent snapshot digest, runs both fresh full R3 and nt_suffix C replay for a grouped-V edit, checks pre/post parent digest and bit-exact full logit equality, and fails closed on mismatch."
    trigger = ref.component("suffix_replay").operation("audited_v_replay")
    steps = [
        ael.Step(ref.component("r3_host").operation("dispatch_strict_run")) {
            action = "Execute fresh full R3 trajectory for the exact prepared V edit"
        }
        ael.Step(ref.component("suffix_replay").operation("nt_suffix")) {
            action = "Copy prefix logits [0, p) and pre-edit KV rows [0, p), recompute suffix positions [p, T) for layers [edited_layer, 5)"
        }
        ael.Step(ref.component("suffix_replay").operation("audited_v_replay")) {
            action = "Verify immutable parent digest, prefix invariance, and bit-exact match against full R3 logits before returning"
        }
    ]
    satisfies = [ref.requirement("audited_readout_suffix_replay")]
    preserves = [ref.invariant("replay_matches_full_recomputation"), ref.invariant("causal_prefix_invariance")]
}

# ==============================================================================
# System-level Interface & Verifier Bindings (scoped to actual assertions)
# ==============================================================================

impl.Bind(ref.interface("legacy_checkpoint_format")) {
    code = [
        impl.symbol("HEADER", file="noetome/model.py")
        impl.symbol("NBYTES", file="noetome/model.py")
        impl.symbol("CHECKPOINT", file="noetome/model.py")
        impl.symbol("REVISION", file="noetome/model.py")
        impl.file("reference/weights.lock.json")
    ]
    verified_by = [
        impl.symbol("Contracts::test_checked_file", file="tests/test_contract.py")
        impl.file("scripts/audit.py")
    ]
}

impl.Bind(ref.interface("core_c_abi")) {
    code = [
        impl.symbol("nt_run", file="src/core.h")
        impl.symbol("nt_phase", file="src/core.h")
        impl.symbol("Edit", file="src/core.h")
        impl.symbol("Tape", file="src/core.h")
        impl.symbol("FPState", file="src/core.h")
        impl.symbol("Site", file="src/core.h")
        impl.symbol("Op", file="src/core.h")
    ]
    verified_by = [
        impl.symbol("main", file="tests/safety.c")
        impl.symbol("main", file="tests/attention.c")
    ]
}

impl.Bind(ref.interface("trace_event_stream")) {
    code = [
        impl.symbol("SITES", file="noetome/trace.py")
        impl.symbol("WIDTH", file="noetome/trace.py")
        impl.symbol("RECORD", file="noetome/trace.py")
        impl.symbol("Selection", file="noetome/trace.py")
        impl.symbol("unpack", file="noetome/trace.py")
    ]
    verified_by = [
        impl.symbol("Contracts::test_event_faults", file="tests/test_contract.py")
        impl.symbol("Contracts::test_selective", file="tests/test_contract.py")
    ]
}

impl.Bind(ref.interface("run_manifest_v1")) {
    code = [
        impl.symbol("validate", file="noetome/experiment.py")
        impl.symbol("describe", file="noetome/experiment.py")
        impl.symbol("run_to", file="noetome/experiment.py")
    ]
    verified_by = [
        impl.symbol("Contracts::test_manifest_and_fresh_directory", file="tests/test_contract.py")
        impl.symbol("Contracts::test_manifest_rejections", file="tests/test_contract.py")
        impl.symbol("Inference::test_roundtrip_donor_and_detect_damage", file="tests/test_inference.py")
    ]
}

# Verifier bindings for safety invariants, numerical envelopes, measures, and negative controls
impl.Bind(ref.invariant("observation_neutrality")) {
    verified_by = [
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
        impl.symbol("upstream", file="scripts/witnesses.py")
        impl.symbol("NumericalContracts::test_r1_plain_vs_traced_equality", file="tests/test_numerical_contracts.py")
    ]
}

impl.Bind(ref.invariant("r1_r3_bit_identity")) {
    verified_by = [
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.invariant("intervention_boundary_exactness")) {
    verified_by = [
        impl.symbol("Contracts::test_edit_rejections", file="tests/test_contract.py")
        impl.symbol("Contracts::test_branch_isolation_and_noop", file="tests/test_contract.py")
    ]
}

impl.Bind(ref.invariant("immutable_baseline_and_donor")) {
    verified_by = [
        impl.symbol("Contracts::test_donor_and_alias", file="tests/test_contract.py")
        impl.symbol("Contracts::test_reject_alias_before_dispatch", file="tests/test_contract.py")
        impl.symbol("Contracts::test_checked_file", file="tests/test_contract.py")
    ]
}

impl.Bind(ref.invariant("causal_prefix_invariance")) {
    verified_by = [
        impl.symbol("Inference::test_negative_causal_tail", file="tests/test_inference.py")
        impl.symbol("Contracts::test_outside_cone", file="tests/test_contract.py")
        impl.symbol("main", file="tests/attention.c")
    ]
}

impl.Bind(ref.invariant("replay_matches_full_recomputation")) {
    verified_by = [
        impl.symbol("main", file="tests/suffix_safety.c")
        impl.symbol("isolation", file="experiments/stale.py")
    ]
}

impl.Bind(ref.invariant("trace_shape_provenance_integrity")) {
    verified_by = [
        impl.symbol("Contracts::test_event_faults", file="tests/test_contract.py")
        impl.symbol("Contracts::test_manifest_and_fresh_directory", file="tests/test_contract.py")
        impl.symbol("Inference::test_roundtrip_donor_and_detect_damage", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.invariant("fp_environment_and_overflow_guard")) {
    verified_by = [
        impl.symbol("main", file="tests/safety.c")
        impl.symbol("Contracts::test_hidden_arithmetic_overflow", file="tests/test_contract.py")
        impl.symbol("Arithmetic::test_nearest_even_subnormal_and_cancellation", file="tests/test_arithmetic.py")
    ]
}

impl.Bind(ref.invariant("v1_logit_envelope_enforcement")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_logit_and_rms_affine_envelopes", file="tests/test_numerical_contracts.py")
        impl.symbol("NumericalContracts::test_spec_and_witness_envelope_consistency", file="tests/test_numerical_contracts.py")
        impl.symbol("Arithmetic::test_all_competitors", file="tests/test_arithmetic.py")
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
        impl.symbol("main", file="scripts/witnesses.py")
    ]
}

impl.Bind(ref.invariant("v1_rms_residual_envelope_enforcement")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_logit_and_rms_affine_envelopes", file="tests/test_numerical_contracts.py")
        impl.symbol("NumericalContracts::test_spec_and_witness_envelope_consistency", file="tests/test_numerical_contracts.py")
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
        impl.symbol("main", file="scripts/witnesses.py")
    ]
}

impl.Bind(ref.invariant("v1_probability_row_sum_envelope")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_probability_row_sum_and_pilot_distance_separated", file="tests/test_numerical_contracts.py")
        impl.symbol("Arithmetic::test_softmax", file="tests/test_arithmetic.py")
    ]
}

impl.Bind(ref.invariant("v1_pilot_probability_distance_envelope")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_probability_row_sum_and_pilot_distance_separated", file="tests/test_numerical_contracts.py")
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.invariant("fp64_suffix_full_identity_envelope")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_fp64_replay_and_stale_thresholds", file="tests/test_numerical_contracts.py")
        impl.symbol("main", file="experiments/stale.py")
    ]
}

impl.Bind(ref.invariant("fp64_last_row_value_identity_envelope")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_fp64_replay_and_stale_thresholds", file="tests/test_numerical_contracts.py")
        impl.symbol("main", file="experiments/stale.py")
    ]
}

impl.Bind(ref.invariant("fault_detection_suite")) {
    verified_by = [
        impl.symbol("Contracts::test_reject_alias_before_dispatch", file="tests/test_contract.py")
        impl.file("scripts/interventions.py")
    ]
}

impl.Bind(ref.invariant("stale_higher_kv_control")) {
    verified_by = [
        impl.symbol("first_stale", file="experiments/stale.py")
        impl.symbol("main", file="experiments/stale.py")
    ]
}

impl.Bind(ref.invariant("no_effect_controls")) {
    verified_by = [
        impl.symbol("Contracts::test_branch_isolation_and_noop", file="tests/test_contract.py")
        impl.symbol("Contracts::test_outside_cone", file="tests/test_contract.py")
        impl.symbol("NumericalContracts::test_add_zero_no_effect_controls", file="tests/test_numerical_contracts.py")
    ]
}

impl.Bind(ref.measure("logit_abs_floor")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_logit_and_rms_affine_envelopes", file="tests/test_numerical_contracts.py")
        impl.symbol("main", file="scripts/witnesses.py")
    ]
}

impl.Bind(ref.measure("rms_residual_abs_floor")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_logit_and_rms_affine_envelopes", file="tests/test_numerical_contracts.py")
        impl.symbol("main", file="scripts/witnesses.py")
    ]
}

impl.Bind(ref.measure("v1_relative_slope_coeff")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_logit_and_rms_affine_envelopes", file="tests/test_numerical_contracts.py")
        impl.symbol("NumericalContracts::test_spec_and_witness_envelope_consistency", file="tests/test_numerical_contracts.py")
    ]
}

impl.Bind(ref.measure("probability_row_sum_limit")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_probability_row_sum_and_pilot_distance_separated", file="tests/test_numerical_contracts.py")
    ]
}

impl.Bind(ref.measure("pilot_probability_max_error")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_v1_probability_row_sum_and_pilot_distance_separated", file="tests/test_numerical_contracts.py")
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.measure("fp64_suffix_full_logit_error")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_fp64_replay_and_stale_thresholds", file="tests/test_numerical_contracts.py")
        impl.symbol("main", file="experiments/stale.py")
    ]
}

impl.Bind(ref.measure("fp64_last_row_logit_error")) {
    verified_by = [
        impl.symbol("NumericalContracts::test_fp64_replay_and_stale_thresholds", file="tests/test_numerical_contracts.py")
        impl.symbol("main", file="experiments/stale.py")
    ]
}
