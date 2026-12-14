"""Isolated opt-in readout-only grouped-V suffix replay subsystem."""
import ael
import ael.impl
import ael.ref

ael.Component("suffix_replay") {
    runtime = "c11_shared_library_and_python_experiment"
    title = "Audited readout-only V suffix replay"
    statement = "Isolated C11 suffix kernel (src/suffix.c -> build/suffix.so) and Python Session harness (experiments/replay.py, stale.py, replay_cost.py) reusing pre-edit K/V and prefix logits for grouped-V interventions while auditing every branch bit-for-bit against fresh full R3 recomputation."
    uses = [
        ael.Use(ref.component("strict_c_core")) {
            purpose = "Includes private block implementation from src/core.c in its own separate build/suffix.so translation unit."
        }
        ael.Use(ref.component("model_provenance")) {
            purpose = "Checks CHECKPOINT SHA-256 and token domain on every audited branch."
        }
        ael.Use(ref.component("trace_codec")) {
            purpose = "Hashes baseline full trace into parent session digest via numerical_digest."
        }
        ael.Use(ref.component("r3_host")) {
            purpose = "Runs fresh full R3 reference trajectory on every branch and reuses prepare/check_edit."
        }
        ael.Use(ref.component("fp64_r2")) {
            purpose = "Evaluates FP64 suffix64, direct mix/last-row identities, and stale higher-KV controls."
        }
        ael.Use(ref.component("validation_suite")) {
            purpose = "Loads pilot fixtures and writes JSON summaries via scripts.verify."
        }
    ]
    forbids = [
        ael.Forbid(ref.component("upstream_r1")) { reason = "Suffix replay compares against fresh strict R3 and FP64, not R1." }
        ael.Forbid(ref.component("native_substrate")) { reason = "Suffix replay stays isolated from native/." }
        ael.Forbid(ref.component("witness_oracle")) { reason = "Suffix replay must not depend on witness oracle." }
    ]
    satisfies = [ref.requirement("audited_readout_suffix_replay")]
    preserves = [
        ref.invariant("replay_matches_full_recomputation")
        ref.invariant("fp_environment_and_overflow_guard")
        ref.invariant("fp64_suffix_full_identity_envelope")
        ref.invariant("fp64_last_row_value_identity_envelope")
        ref.invariant("stale_higher_kv_control")
    ]
}

ael.State(ref.component("suffix_replay"), "parent_snapshot_cache") {
    form = "cache"
    persistence = "memory"
    access = "owner_only"
    concurrency = "immutable"
    derived_from = ref.component("model_provenance").state("checkpoint_image")
    consistency = "snapshot"
    invalidation = "Immutable per-Session bytes bound by SHA-256 digest covering checkpoint, ids, profile, libnoetome.so hash, suffix.so hash, event order, baseline numerical_digest, and raw snapshot bytes; never imported across processes; recomputed from scratch on any mismatch or SIGINT interruption."
    phases = ["captured", "auditing", "verified"]
    transitions = [
        ael.Transition {
            from = "captured"
            to = "auditing"
            via = [ref.component("suffix_replay").operation("audited_v_replay")]
            condition = "Session.digest() == _identity and site == attention.v"
        }
        ael.Transition {
            from = "auditing"
            to = "verified"
            via = [ref.component("suffix_replay").operation("audited_v_replay")]
            condition = "post-digest matches, prefix [0,p) unchanged, and nt_suffix logits equal fresh full R3 bits"
        }
    ]
    title = "Immutable parent baseline snapshot"
    statement = "In-memory immutable bytes packing baseline residual.pre, attention.k.rotated, attention.v, and logits for one fixed token sequence."
    preserves = [ref.invariant("replay_matches_full_recomputation")]
}

ael.Operation(ref.component("suffix_replay"), "nt_suffix") {
    title = "Suffix C11 kernel (src/suffix.c::nt_suffix)"
    statement = "Copies baseline prefix logits [0, p) and strictly earlier KV rows [0, p), applies grouped-V edit at (pos=p, layer=first), and recomputes all suffix positions [p, n) across layers [first, L) using identical core.c block arithmetic."
    effects = { forbids = ["io", "blocking"] }
    pre = [
        "edit->site == VALUE (attention.v) and base_words matches exact packed snapshot size for length n."
        "Caller fenv passes start_fp()."
    ]
    post = ["out contains complete n x 512 logits bit-identical to fresh full nt_run on the same edit."]
    errors = {
        Code1 = "Invalid buffers, length, snapshot size, or non-V edit."
        Code2 = "Unsupported floating-point environment."
        Code3 = "Cache allocation failure."
        Code5 = "Edit not applied exactly once."
        Code6 = "Non-finite output."
        Code7 = "Hidden FP invalid, divzero, or overflow."
    }
    preserves = [
        ref.invariant("replay_matches_full_recomputation")
        ref.invariant("fp_environment_and_overflow_guard")
    ]
}

ael.Operation(ref.component("suffix_replay"), "audited_v_replay") {
    title = "Audited branch replay (Session.audited)"
    statement = "Re-authenticates parent snapshot digest and checkpoint hash, runs fresh full R3 AND nt_suffix, verifies post-execution digest, prefix invariance, and bit-exact full logit equality, failing closed on any discrepancy."
    calls = [
        ref.component("r3_host").operation("dispatch_strict_run")
        ref.component("r3_host").operation("validate_and_prepare_edit")
        ref.component("suffix_replay").operation("nt_suffix")
    ]
    reads = [ref.component("suffix_replay").state("parent_snapshot_cache")]
    pre = ["spec.site == 'attention.v', ids match Session.ids, profile == 'strict', and parent digest is intact."]
    post = ["Returns hashes with continuation=False only after bit-identical match with fresh full R3 logits."]
    errors = {
        ValueError = "Corrupted provenance, non-V site, unaligned snapshot, or mutated baseline/edit."
        ArithmeticError = "Suffix logits differ from fresh full R3 or prefix logits [0, p) changed."
    }
    satisfies = [ref.requirement("audited_readout_suffix_replay")]
    preserves = [ref.invariant("replay_matches_full_recomputation"), ref.invariant("causal_prefix_invariance")]
}

impl.Bind(ref.component("suffix_replay")) {
    owns = [
        impl.glob("src/suffix.c")
        impl.glob("experiments/replay.py")
        impl.glob("experiments/stale.py")
        impl.glob("experiments/replay_cost.py")
    ]
    code = [
        impl.symbol("Session", file="experiments/replay.py")
        impl.symbol("Session::digest", file="experiments/replay.py")
        impl.symbol("suffix64", file="experiments/replay.py")
        impl.symbol("predict_mix", file="experiments/replay.py")
        impl.symbol("last_only", file="experiments/replay.py")
        impl.symbol("counterfactual", file="experiments/replay.py")
        impl.symbol("first_stale", file="experiments/stale.py")
    ]
    verified_by = [
        impl.symbol("main", file="tests/suffix_safety.c")
        impl.symbol("isolation", file="experiments/stale.py")
        impl.symbol("main", file="experiments/stale.py")
    ]
}

impl.Bind(ref.component("suffix_replay").operation("nt_suffix")) {
    code = [impl.symbol("nt_suffix", file="src/suffix.c")]
    verified_by = [impl.symbol("main", file="tests/suffix_safety.c")]
}

impl.Bind(ref.component("suffix_replay").operation("audited_v_replay")) {
    code = [impl.symbol("Session::audited", file="experiments/replay.py")]
    verified_by = [
        impl.symbol("isolation", file="experiments/stale.py")
        impl.symbol("main", file="experiments/stale.py")
    ]
}
