"""Strict C11 binary32 scalar inference kernel (R3 core)."""
import ael
import ael.impl
import ael.ref

ael.Component("strict_c_core") {
    runtime = "c11_shared_library"
    title = "Strict C11 scalar core (R3)"
    statement = "Independently written C11 binary32 sequential transformer kernel (src/core.c, src/core.h) executing stories260K with ascending scalar sums, runtime libm RoPE phases, single-write interventions, pre-reuse tape snapshots, and fenv/overflow guards."
    implements = [ref.interface("core_c_abi"), ref.interface("trace_event_stream")]
    forbids = [
        ael.Forbid(ref.component("upstream_r1")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Candidate R3 kernel must never include or link upstream llama2.c source."
        }
        ael.Forbid(ref.component("fp64_r2")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Candidate R3 kernel must remain independent of the FP64 mathematical evaluator."
        }
        ael.Forbid(ref.component("suffix_replay")) {
            per = [ref.decision("one_write_no_cli_continuation")]
            reason = "Normal inference core must never link or depend on experimental suffix reuse."
        }
        ael.Forbid(ref.component("native_substrate")) {
            per = [ref.decision("retire_direct_encoding_prerequisite")]
            reason = "Core inference must remain completely isolated from guest-only native machine-code experiments."
        }
        ael.Forbid(ref.component("r3_host")) {
            reason = "Pure C leaf library must not depend upward on Python host orchestration."
        }
    ]
    satisfies = [
        ref.requirement("upstream_bit_fidelity")
        ref.requirement("single_write_interventions")
    ]
    preserves = [
        ref.invariant("observation_neutrality")
        ref.invariant("r1_r3_bit_identity")
        ref.invariant("intervention_boundary_exactness")
        ref.invariant("immutable_baseline_and_donor")
        ref.invariant("causal_prefix_invariance")
        ref.invariant("fp_environment_and_overflow_guard")
        ref.invariant("v1_probability_row_sum_envelope")
        ref.invariant("v1_pilot_probability_distance_envelope")
        ref.invariant("fault_detection_suite")
        ref.invariant("no_effect_controls")
    ]
}

ael.State(ref.component("strict_c_core"), "fenv_guard") {
    form = "model"
    persistence = "kernel"
    access = "owner_only"
    concurrency = "single_owner"
    phases = ["caller", "checked", "restored"]
    transitions = [
        ael.Transition {
            from = "caller"
            to = "checked"
            via = [ref.component("strict_c_core").operation("nt_run")]
            condition = "FE_TONEAREST, FTZ/DAZ clear, SSE exceptions masked"
        }
        ael.Transition {
            from = "checked"
            to = "restored"
            via = [ref.component("strict_c_core").operation("nt_run")]
            condition = "exit exceptions captured before restoring caller fenv"
        }
    ]
    title = "Caller floating-point environment"
    statement = "Per-call SSE MXCSR and x87/C11 fenv state verified at entry, checked for newly raised invalid/divzero/overflow at exit, and restored before returning."
    preserves = [ref.invariant("fp_environment_and_overflow_guard")]
}

ael.Operation(ref.component("strict_c_core"), "nt_run") {
    interface = ref.interface("core_c_abi")
    title = "Strict forward pass (nt_run)"
    statement = "Runs sequential scalar binary32 inference over 1..512 token IDs on immutable weights, applying at most one validated Edit, writing bounded pre-reuse Tape records, and checking FP environment/exceptions."
    reads = [ref.component("strict_c_core").state("fenv_guard")]
    writes = [ref.component("strict_c_core").state("fenv_guard")]
    effects = { forbids = ["io", "blocking"] }
    pre = [
        "weights points to NT_WORDS=264128 finite aligned floats authenticated by Model."
        "n is in 1..512 and every token ID is in 0..511."
        "Caller rounding mode is FE_TONEAREST with FTZ/DAZ off and SSE exceptions masked."
    ]
    post = [
        "logits receives exact n x 512 finite binary32 values bit-identical to upstream R1 on strict profile."
        "Caller fenv is restored even on error return; env[0]/env[1] capture entry and pre-restoration exit state."
    ]
    errors = {
        Code1 = "Invalid buffers, token IDs, extents, or edit specification."
        Code2 = "Unsupported floating-point environment (rounding, FTZ/DAZ, or unmasked SSE exceptions)."
        Code3 = "KV-cache allocation failure."
        Code4 = "Trace tape capacity exceeded."
        Code5 = "Edit was not applied exactly once."
        Code6 = "Non-finite output detected."
        Code7 = "Newly raised FE_INVALID, FE_DIVBYZERO, or FE_OVERFLOW during trajectory."
    }
    satisfies = [ref.requirement("upstream_bit_fidelity"), ref.requirement("single_write_interventions")]
    preserves = [
        ref.invariant("observation_neutrality")
        ref.invariant("r1_r3_bit_identity")
        ref.invariant("intervention_boundary_exactness")
        ref.invariant("causal_prefix_invariance")
        ref.invariant("fp_environment_and_overflow_guard")
        ref.invariant("fault_detection_suite")
    ]
}

ael.Operation(ref.component("strict_c_core"), "nt_phase") {
    interface = ref.interface("core_c_abi")
    title = "Runtime RoPE phase table (nt_phase)"
    statement = "Computes 4 adjacent-pair binary32 (cosf, sinf) rotation entries for position pos using runtime powf(10000.0f, ...) matching upstream llama2.c, ignoring stored legacy tables."
    effects = { forbids = ["io", "blocking", "allocates"] }
    pre = ["pos is in 0..511 and out points to 8 floats."]
    post = ["out contains 4 (cosf, sinf) pairs identical to upstream run.c at position pos."]
    preserves = [ref.invariant("r1_r3_bit_identity")]
}

impl.Bind(ref.component("strict_c_core")) {
    owns = [impl.glob("src/core.c"), impl.glob("src/core.h")]
    code = [
        impl.symbol("nt_dot", file="src/core.c")
        impl.symbol("nt_norm", file="src/core.c")
        impl.symbol("nt_softmax", file="src/core.c")
        impl.symbol("block", file="src/core.c")
        impl.symbol("attention", file="src/core.c")
        impl.symbol("edit_at", file="src/core.c")
        impl.symbol("start_fp", file="src/core.c")
        impl.symbol("stop_fp", file="src/core.c")
    ]
    verified_by = [
        impl.symbol("main", file="tests/safety.c")
        impl.symbol("main", file="tests/attention.c")
        impl.symbol("Arithmetic::test_exact_dot_gamma", file="tests/test_arithmetic.py")
        impl.symbol("Arithmetic::test_zero_norm", file="tests/test_arithmetic.py")
        impl.symbol("Arithmetic::test_repeated_keys_and_gqa", file="tests/test_arithmetic.py")
    ]
}

impl.Bind(ref.component("strict_c_core").operation("nt_run")) {
    code = [impl.symbol("nt_run", file="src/core.c")]
    verified_by = [
        impl.symbol("main", file="tests/safety.c")
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.component("strict_c_core").operation("nt_phase")) {
    code = [impl.symbol("nt_phase", file="src/core.c")]
    verified_by = [impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")]
}
