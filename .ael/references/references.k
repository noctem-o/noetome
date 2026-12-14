"""Independent reference oracles: pinned upstream R1, named-tensor FP64 R2, and R3-free witness oracle."""
import ael
import ael.impl
import ael.ref
import ext

# ==============================================================================
# R1: Pinned Upstream llama2.c (ext.ReferenceOracle)
# ==============================================================================

ext.ReferenceOracle("upstream_r1") {
    runtime = "c_subprocess_and_python_launcher"
    title = "Pinned upstream llama2.c reference (R1)"
    statement = "Compiles pinned karpathy/llama2.c run.c (commit 350e04fe) in plain (build/r1) and trace-only (build/r1-trace via reference/trace.patch) executables driven by reference/driver.c and launched with pre-authentication by reference/r1.py."
    oracle_role = "upstream_pinned_impl"
    pinned_source = "https://github.com/karpathy/llama2.c @ 350e04fe35433e6d2941dce5a1f53308f87058eb (verified by reference/upstream.sha256)"
    shared_assumptions = [
        "Shares host compiler, glibc libm, and CPU profile with R3."
        "reference/r1.py imports noetome.trace.unpack for full 22-site decoding (DECISIONS §4)."
    ]
    mitigations = [
        "Plain unobserved build/r1 writes raw logits directly to stdout without trace.patch or noetome.trace."
        "scripts/witnesses.py parses raw SNAP records directly without importing noetome.trace."
        "Clang cross-check reproduced all 97 GCC trajectories."
    ]
    consumes = [ref.interface("trace_event_stream")]
    uses = [
        ael.Use(ref.component("trace_codec")) {
            via = [ref.interface("trace_event_stream")]
            purpose = "Decodes 22-site trace stream in reference/r1.py (documented correlated risk in DECISIONS §4, mitigated by unobserved logits and scripts/witnesses.py)."
        }
    ]
    forbids = [
        ael.Forbid(ref.component("strict_c_core")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Upstream R1 must never include or link candidate R3 C code."
        }
        ael.Forbid(ref.component("r3_host")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Upstream R1 launcher must not import R3 Engine, experiment, or comparator."
        }
        ael.Forbid(ref.component("fp64_r2")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Upstream R1 must stay independent of PyTorch FP64 R2."
        }
        ael.Forbid(ref.component("suffix_replay")) {
            reason = "Upstream R1 never depends on experimental suffix replay."
        }
        ael.Forbid(ref.component("native_substrate")) {
            reason = "Upstream R1 never depends on native guest experiments."
        }
    ]
    satisfies = [ref.requirement("upstream_bit_fidelity")]
    preserves = [
        ref.invariant("observation_neutrality")
        ref.invariant("r1_r3_bit_identity")
        ref.invariant("reference_oracle_separation")
    ]
}

ael.Operation(ref.component("upstream_r1"), "run_upstream") {
    title = "Execute authenticated upstream R1 (reference/r1.py::run)"
    statement = "Verifies token domain and SHA-256 of stories260K.bin before copying into a temporary directory, executes build/r1 or build/r1-trace subprocess, and checks snapshot logits match stdout."
    calls = [ref.component("trace_codec").operation("unpack_trace")]
    effects = ["io"]
    pre = ["ids has length 1..512 with integers in 0..511; stories260K.bin matches pinned SHA-256."]
    post = ["Returns upstream logits (and 22 unpacked sites when trace=True) guaranteed to match plain stdout."]
    errors = {
        ValueError = "Invalid token domain, wrong checkpoint SHA-256, or traced-vs-stdout logit mismatch."
    }
    preserves = [ref.invariant("observation_neutrality"), ref.invariant("reference_oracle_separation")]
}

# ==============================================================================
# R2: Independently Mapped CPU Weights-Only FP64 Evaluator (ext.ReferenceOracle)
# ==============================================================================

ext.ReferenceOracle("fp64_r2") {
    runtime = "python_numpy_torch_cpu"
    title = "Named-tensor CPU FP64 reference (R2)"
    statement = "Authenticates stories260K.pt by SHA-256, loads named tensors via torch.load(..., map_location='cpu', weights_only=True), promotes to FP64, and evaluates sequence-major complex-RoPE masked attention with zero imports from R1, R3, or noetome."
    oracle_role = "independent_math_evaluator"
    pinned_source = "stories260K.pt @ revision 0bd21da7698eaf29a0d7de3992de8a46ef624add (SHA-256 eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1)"
    shared_assumptions = [
        "Shares canonical site names, token fixtures, and host workstation with R1/R3."
        "Uses NumPy/OpenBLAS float64 linear algebra (single-threaded)."
    ]
    mitigations = [
        "Loads separately distributed named .pt archive independently of legacy stories260K.bin offsets."
        "80-bit long double extended-precision control in scripts/witnesses.py corroborates all 6 conflicts."
        "NOETOME-001B independently re-implemented FP64 + mpmath high-precision checks."
    ]
    forbids = [
        ael.Forbid(ref.component("strict_c_core")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Mathematical evaluator R2 must have zero dependency on candidate R3 C code."
        }
        ael.Forbid(ref.component("model_provenance")) {
            per = [ref.decision("keep_references_separate")]
            reason = "R2 authenticates .pt independently and must not share legacy binary loader code."
        }
        ael.Forbid(ref.component("trace_codec")) {
            per = [ref.decision("keep_references_separate")]
            reason = "R2 produces dense sequence-major arrays directly without R1/R3 trace codecs."
        }
        ael.Forbid(ref.component("r3_host")) {
            per = [ref.decision("keep_references_separate")]
            reason = "R2 must remain completely independent of R3 host, engine, and comparator."
        }
        ael.Forbid(ref.component("upstream_r1")) {
            per = [ref.decision("keep_references_separate")]
            reason = "R2 must remain completely independent of upstream R1."
        }
        ael.Forbid(ref.component("suffix_replay")) {
            reason = "R2 must not depend on experimental suffix replay."
        }
        ael.Forbid(ref.component("validation_suite")) {
            reason = "Pure reference module must not depend on outer scripts."
        }
        ael.Forbid(ref.component("scientific_experiments")) {
            reason = "Pure reference module must not depend on experiments."
        }
        ael.Forbid(ref.component("native_substrate")) {
            reason = "R2 must remain completely isolated from native/."
        }
    ]
    preserves = [
        ref.invariant("reference_oracle_separation")
        ref.invariant("causal_prefix_invariance")
    ]
}

ael.Operation(ref.component("fp64_r2"), "evaluate_fp64") {
    title = "Evaluate sequence-major FP64 model (reference/fp64.py::evaluate)"
    statement = "Evaluates all 22 cuts in vectorized FP64 (or optional wide longdouble with phase_override) using complex RoPE rotation, explicit GQA einsum broadcasting, and causal masking."
    effects = { forbids = ["io", "blocking"] }
    pre = ["state was loaded by fp64.weights() from SHA-256 verified stories260K.pt; ids is 1..512 ints in 0..511."]
    post = ["Returns dict of all 22 dense arrays with structural +0 on excluded score tails."]
    preserves = [ref.invariant("reference_oracle_separation"), ref.invariant("causal_prefix_invariance")]
}

# ==============================================================================
# R3-free Witness Oracle (ext.ReferenceOracle)
# ==============================================================================

ext.ReferenceOracle("witness_oracle") {
    runtime = "python_standalone_script"
    title = "R3-free witness conflict oracle (scripts/witnesses.py)"
    statement = "Reproduces all six protocol v1 R1-vs-R2 conflicts directly from build/r1, build/r1-trace, and reference/fp64 (plus 80-bit long double) with its own minimal raw event scanner, without ever loading libnoetome.so or importing noetome."
    oracle_role = "independent_witness_harness"
    pinned_source = "tests/fixtures/witnesses.json + results/witnesses.json (commit d32e71eb)"
    shared_assumptions = [
        "Reads raw SNAP binary events emitted by reference/trace.patch for the 5 RMS witnesses."
        "Uses reference/fp64.py equations (corroborated with 80-bit long double)."
    ]
    mitigations = [
        "Reads the logit witness (boundary-511-0) directly from plain unmodified build/r1 stdout."
        "Checks build/r1-trace stdout equals plain build/r1 stdout before reading any event."
        "Imports zero modules from noetome/ or src/."
    ]
    uses = [
        ael.Use(ref.component("fp64_r2")) {
            purpose = "Evaluates FP64 and 80-bit longdouble reference values for the six witness inputs."
        }
        ael.Use(ref.component("upstream_r1")) {
            purpose = "Invokes compiled build/r1 and build/r1-trace binaries via subprocess."
        }
    ]
    forbids = [
        ael.Forbid(ref.component("strict_c_core")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Witness reproduction must run before building or loading R3."
        }
        ael.Forbid(ref.component("r3_host")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Witness script must not import any noetome host module."
        }
        ael.Forbid(ref.component("trace_codec")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Witness script uses its own minimal raw SNAP reader rather than noetome.trace.unpack."
        }
        ael.Forbid(ref.component("model_provenance")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Witness script authenticates stories260K.bin directly."
        }
        ael.Forbid(ref.component("suffix_replay")) {
            reason = "Witness oracle has no dependency on replay."
        }
        ael.Forbid(ref.component("native_substrate")) {
            reason = "Witness oracle has no dependency on native/."
        }
    ]
    satisfies = [ref.requirement("independent_conflict_witness")]
    preserves = [ref.invariant("reference_oracle_separation"), ref.invariant("observation_neutrality")]
}

ael.Operation(ref.component("witness_oracle"), "reproduce_witnesses") {
    title = "Reproduce 6 protocol v1 witnesses (scripts/witnesses.py::main)"
    statement = "Authenticates stories260K.bin, runs build/r1 and build/r1-trace plus FP64 and long-double R2 across all 6 fixtures in tests/fixtures/witnesses.json, and verifies both threshold excess and recorded bit agreement."
    calls = [ref.component("fp64_r2").operation("evaluate_fp64")]
    effects = ["io"]
    post = ["Exits 0 iff all 6 witnesses breach frozen v1 limits in both FP64 and long double and match recorded values."]
    satisfies = [ref.requirement("independent_conflict_witness")]
    preserves = [ref.invariant("reference_oracle_separation"), ref.invariant("observation_neutrality")]
}

# ==============================================================================
# Implementation Bindings
# ==============================================================================

impl.Bind(ref.component("upstream_r1")) {
    owns = [
        impl.glob("reference/r1.py")
        impl.glob("reference/driver.c")
        impl.glob("reference/upstream/**")
    ]
    code = [
        impl.symbol("BIN", file="reference/r1.py")
        impl.symbol("main", file="reference/driver.c")
        impl.file("reference/trace.patch")
        impl.file("reference/upstream.sha256")
    ]
    verified_by = [
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
        impl.symbol("upstream", file="scripts/witnesses.py")
    ]
}

impl.Bind(ref.component("upstream_r1").operation("run_upstream")) {
    code = [impl.symbol("run", file="reference/r1.py")]
    verified_by = [impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")]
}

impl.Bind(ref.component("fp64_r2")) {
    owns = [impl.glob("reference/fp64.py")]
    code = [
        impl.symbol("PT", file="reference/fp64.py")
        impl.symbol("weights", file="reference/fp64.py")
        impl.symbol("norm", file="reference/fp64.py")
        impl.symbol("rotate", file="reference/fp64.py")
        impl.symbol("finish", file="reference/fp64.py")
        impl.symbol("readout", file="reference/fp64.py")
    ]
    verified_by = [
        impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")
        impl.symbol("Inference::test_negative_causal_tail", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.component("fp64_r2").operation("evaluate_fp64")) {
    code = [impl.symbol("evaluate", file="reference/fp64.py")]
    verified_by = [impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")]
}

impl.Bind(ref.component("witness_oracle")) {
    owns = [impl.glob("scripts/witnesses.py")]
    code = [
        impl.symbol("upstream", file="scripts/witnesses.py")
        impl.file("tests/fixtures/witnesses.json")
    ]
    verified_by = [impl.symbol("main", file="scripts/witnesses.py")]
}

impl.Bind(ref.component("witness_oracle").operation("reproduce_witnesses")) {
    code = [impl.symbol("main", file="scripts/witnesses.py")]
    verified_by = [impl.symbol("main", file="scripts/witnesses.py")]
}
