"""Validation suite orchestration and supplementary scientific experiment harnesses."""
import ael
import ael.impl
import ael.ref

ael.Component("validation_suite") {
    runtime = "python_and_c_cli_harness"
    title = "Validation, audit, and acceptance harness"
    statement = "Fetches and hash-verifies pinned Hub artifacts (fetch.py), audits binary-vs-.pt tensor layout (audit.py), probes host FP/CPU environment (environment.py, probe.c), verifies CLI manifests (check_run.py), and orchestrates the 97-sequence + 48-edit suite preserving failed gates (suite.py, verify.py, interventions.py, repeat*.py, diagnose.py, benchmark.py, bench.c)."
    uses = [
        ael.Use(ref.component("strict_c_core")) {
            via = [ref.interface("core_c_abi")]
            purpose = "scripts/bench.c links against src/core.h and build/libnoetome.so to measure raw kernel timing."
        }
        ael.Use(ref.component("model_provenance")) { purpose = "Verifies checkpoint headers, hashes, and strict JSON." }
        ael.Use(ref.component("trace_codec")) { purpose = "Computes numerical digests and site lists across splits." }
        ael.Use(ref.component("r3_host")) { purpose = "Runs Engine, run_to, and frozen v1 comparisons." }
        ael.Use(ref.component("upstream_r1")) { purpose = "Cross-checks R3 against pinned upstream R1." }
        ael.Use(ref.component("fp64_r2")) { purpose = "Cross-checks R3 and binary layout against named .pt FP64 R2." }
    ]
    forbids = [
        ael.Forbid(ref.component("native_substrate")) {
            per = [ref.decision("retire_direct_encoding_prerequisite")]
            reason = "Portable validation suite never invokes or depends on the isolated native guest trial."
        }
        ael.Forbid(ref.component("scientific_experiments")) {
            reason = "Core validation suite scripts must not import exploratory experiment variants such as phase64."
        }
    ]
    preserves = [
        ref.invariant("trace_shape_provenance_integrity")
        ref.invariant("fault_detection_suite")
    ]
}

ael.Component("scientific_experiments") {
    runtime = "python_experiment_scripts"
    title = "Scientific studies (A/C reversal, curvature, phase control, coordinates, reductions)"
    statement = "Houses the 101-dose pilot-3 sign-reversal study (curve.py), exact chain-rule final-RMSNorm curvature analysis (curvature.py), prospective phase64 control (phase_control.py, profiles.py, phase64.patch), norm error decomposition (norm_diagnosis.py), QR rotation invariance (coordinates.py), and exact rational reduction prefixes (reductions.py)."
    uses = [
        ael.Use(ref.component("model_provenance")) { purpose = "Hashes binaries and models in experiment outputs." }
        ael.Use(ref.component("trace_codec")) { purpose = "Iterates sites and hashes experiment traces." }
        ael.Use(ref.component("r3_host")) { purpose = "Runs strict/reverse R3 trajectories and v1 comparison helpers." }
        ael.Use(ref.component("upstream_r1")) { purpose = "Confirms R1 == strict R3 in prospective phase-control runs." }
        ael.Use(ref.component("fp64_r2")) { purpose = "Evaluates mathematical FP64 baselines and tangent derivatives." }
        ael.Use(ref.component("validation_suite")) { purpose = "Reuses PILOTS, SPLITS, and save/summary helpers from scripts.verify and scripts.suite." }
    ]
    forbids = [
        ael.Forbid(ref.component("native_substrate")) {
            per = [ref.decision("retire_direct_encoding_prerequisite")]
            reason = "Portable scientific experiments never import or depend on native/."
        }
        ael.Forbid(ref.component("suffix_replay")) {
            reason = "General scientific studies stay decoupled from opt-in suffix replay."
        }
    ]
}

impl.Bind(ref.component("validation_suite")) {
    owns = [
        impl.glob("scripts/audit.py")
        impl.glob("scripts/bench.c")
        impl.glob("scripts/benchmark.py")
        impl.glob("scripts/check_run.py")
        impl.glob("scripts/crosscheck.py")
        impl.glob("scripts/diagnose.py")
        impl.glob("scripts/environment.py")
        impl.glob("scripts/fetch.py")
        impl.glob("scripts/figure.py")
        impl.glob("scripts/interventions.py")
        impl.glob("scripts/probe.c")
        impl.glob("scripts/repeat.py")
        impl.glob("scripts/repeat_edits.py")
        impl.glob("scripts/suite.py")
        impl.glob("scripts/verify.py")
    ]
    code = [
        impl.symbol("SPLITS", file="scripts/suite.py")
        impl.symbol("main", file="scripts/suite.py")
        impl.symbol("verify", file="scripts/check_run.py")
        impl.symbol("rows", file="scripts/audit.py")
        impl.symbol("retrieve", file="scripts/fetch.py")
    ]
    verified_by = [
        impl.symbol("Inference::test_roundtrip_donor_and_detect_damage", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.component("scientific_experiments")) {
    owns = [
        impl.glob("experiments/coordinates.py")
        impl.glob("experiments/curvature.py")
        impl.glob("experiments/curve.py")
        impl.glob("experiments/norm_diagnosis.py")
        impl.glob("experiments/phase_control.py")
        impl.glob("experiments/profiles.py")
        impl.glob("experiments/reductions.py")
    ]
    code = [
        impl.symbol("response", file="experiments/curve.py")
        impl.symbol("tangent", file="experiments/curvature.py")
        impl.symbol("outcome", file="experiments/phase_control.py")
        impl.file("experiments/phase64.patch")
    ]
}
