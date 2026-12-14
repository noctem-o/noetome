"""Python host layer: checkpoint provenance, trace codec, and R3 intervention/comparison host."""
import ael
import ael.impl
import ael.ref

# ==============================================================================
# Model Provenance (leaf Python authenticator)
# ==============================================================================

ael.Component("model_provenance") {
    runtime = "python_library"
    title = "Checkpoint provenance and input validation"
    statement = "Authenticates the fixed stories260K.bin binary (endianness, exact 1,056,540-byte extent, signed header, finiteness of all floats including unused legacy tables, SHA-256) into immutable read-only memory and validates strict JSON/token IDs."
    implements = [ref.interface("legacy_checkpoint_format")]
    forbids = [
        ael.Forbid(ref.component("strict_c_core")) { reason = "Pure checkpoint loader must not call C inference." }
        ael.Forbid(ref.component("r3_host")) { reason = "Leaf provenance module must not depend upward on host orchestration." }
        ael.Forbid(ref.component("upstream_r1")) { reason = "Model provenance stays independent of upstream R1." }
        ael.Forbid(ref.component("fp64_r2")) { reason = "Legacy binary loader stays independent of PyTorch .pt FP64 R2." }
        ael.Forbid(ref.component("suffix_replay")) { reason = "Leaf provenance module must not depend on experimental replay." }
        ael.Forbid(ref.component("native_substrate")) { reason = "Leaf provenance module must not depend on native guest experiments." }
    ]
    satisfies = [ref.requirement("authenticated_fixed_checkpoint")]
    preserves = [ref.invariant("immutable_baseline_and_donor")]
}

ael.State(ref.component("model_provenance"), "checkpoint_image") {
    form = "model"
    persistence = "memory"
    access = "shared_read"
    concurrency = "immutable"
    title = "Authenticated stories260K.bin image"
    statement = "Read-only bytes object holding the SHA-256 authenticated stories260K.bin payload viewed as aligned non-writeable float32 arrays."
    preserves = [ref.invariant("immutable_baseline_and_donor")]
}

ael.Operation(ref.component("model_provenance"), "load_checkpoint") {
    interface = ref.interface("legacy_checkpoint_format")
    title = "Load and authenticate checkpoint (Model.__init__)"
    statement = "Checks little-endian host, exact NBYTES=1056540 length, 7-int signed header, aligned finite float32 payload, and exact SHA-256 before exposing read-only tensor views."
    writes = [ref.component("model_provenance").state("checkpoint_image")]
    effects = ["io"]
    pre = ["path points to a local file matching pinned stories260K.bin."]
    post = ["Model._image holds immutable verified bytes and Model.flat exposes aligned read-only floats."]
    errors = {
        RuntimeError = "Non-little-endian host."
        ValueError = "Wrong length, signed header, alignment, non-finite float, wrong SHA-256, or terminal offset mismatch."
    }
    satisfies = [ref.requirement("authenticated_fixed_checkpoint")]
    preserves = [ref.invariant("immutable_baseline_and_donor")]
}

# ==============================================================================
# Trace Codec (event scheduling, binary tape unpacking, numerical hashing)
# ==============================================================================

ael.Component("trace_codec") {
    runtime = "python_library"
    title = "Trace event schedule and binary unpacker"
    statement = "Defines the 22 canonical observation sites, exact per-site widths/axes, bounded buffer capacity calculation, strict header-checked tape unpacking with structural +0 causal tails, and deterministic numerical_sha256."
    implements = [ref.interface("trace_event_stream")]
    uses = [
        ael.Use(ref.component("model_provenance")) {
            purpose = "Validates strict non-boolean integer filter indices via integer()."
        }
    ]
    forbids = [
        ael.Forbid(ref.component("strict_c_core")) { reason = "Codec stays pure Python without loading C binaries." }
        ael.Forbid(ref.component("r3_host")) { reason = "Codec is a lower-level layer than host dispatch/comparison." }
        ael.Forbid(ref.component("upstream_r1")) { reason = "Codec never invokes upstream R1." }
        ael.Forbid(ref.component("fp64_r2")) { reason = "Codec stays independent of PyTorch R2." }
        ael.Forbid(ref.component("suffix_replay")) { reason = "Codec must not depend on experimental suffix replay." }
        ael.Forbid(ref.component("native_substrate")) { reason = "Codec must not depend on native guest experiments." }
    ]
    preserves = [
        ref.invariant("trace_shape_provenance_integrity")
        ref.invariant("causal_prefix_invariance")
    ]
}

ael.Operation(ref.component("trace_codec"), "unpack_trace") {
    interface = ref.interface("trace_event_stream")
    title = "Validate and unpack binary tape (unpack)"
    statement = "Iterates Selection.events(n), verifies each 20-byte <5i header matches expected (pos, layer, site, unit, count), rejects surplus bytes or non-finite values, and fills dense rectangular arrays with +0 structural causal tails."
    effects = { forbids = ["io", "blocking"] }
    pre = ["raw is the exact byte slice emitted by R1 (-DCAPTURE) or R3 for selection and sequence length n."]
    post = ["Returns dense float32 arrays per selected site and SHA-256 digest of the ordered event headers."]
    errors = {
        ValueError = "Unexpected event header, truncated payload, or surplus trailing bytes."
        ArithmeticError = "Any non-finite float32 observed in unpacked arrays."
    }
    preserves = [
        ref.invariant("trace_shape_provenance_integrity")
        ref.invariant("causal_prefix_invariance")
    ]
}

# ==============================================================================
# R3 Python Host (ctypes ABI, interventions, manifest writer, v1 comparator)
# ==============================================================================

ael.Component("r3_host") {
    runtime = "python_cli_and_library"
    title = "R3 Python host, interventions, and v1 comparator"
    statement = "Owns the private ctypes ABI to libnoetome.so (Engine), closed noetome.run.v1 request validation, immutable donor resolution, atomic manifest publishing, and the frozen protocol v1 comparator (compare.py)."
    implements = [ref.interface("run_manifest_v1")]
    consumes = [
        ref.interface("legacy_checkpoint_format")
        ref.interface("core_c_abi")
        ref.interface("trace_event_stream")
    ]
    uses = [
        ael.Use(ref.component("strict_c_core")) {
            via = [ref.interface("core_c_abi")]
            purpose = "Invokes compiled libnoetome.so/reverse.so/test.so via ctypes.CDLL (dynamic runtime boundary not visible to static AST import graphs)."
        }
        ael.Use(ref.component("model_provenance")) {
            via = [ref.interface("legacy_checkpoint_format")]
            parts = [ref.component("model_provenance").state("checkpoint_image")]
            purpose = "Authenticates stories260K.bin and validates strict JSON/token IDs."
        }
        ael.Use(ref.component("trace_codec")) {
            via = [ref.interface("trace_event_stream")]
            purpose = "Computes trace capacity, unpacks binary event streams, and computes numerical_sha256."
        }
    ]
    forbids = [
        ael.Forbid(ref.component("upstream_r1")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Candidate R3 host must not import or execute upstream R1."
        }
        ael.Forbid(ref.component("fp64_r2")) {
            per = [ref.decision("keep_references_separate")]
            reason = "Candidate R3 host must not import PyTorch FP64 evaluator R2."
        }
        ael.Forbid(ref.component("suffix_replay")) {
            per = [ref.decision("one_write_no_cli_continuation")]
            reason = "CLI and normal host must never import experimental suffix replay or mutable cache sessions."
        }
        ael.Forbid(ref.component("scientific_experiments")) {
            reason = "Core instrument host must not depend on exploratory experiment scripts (such as phase64 or curvature)."
        }
        ael.Forbid(ref.component("validation_suite")) {
            reason = "Core library must not depend on outer orchestration scripts."
        }
        ael.Forbid(ref.component("native_substrate")) {
            per = [ref.decision("retire_direct_encoding_prerequisite")]
            reason = "Core instrument must remain completely isolated from native/."
        }
    ]
    satisfies = [
        ref.requirement("upstream_bit_fidelity")
        ref.requirement("authenticated_fixed_checkpoint")
        ref.requirement("single_write_interventions")
    ]
    preserves = [
        ref.invariant("observation_neutrality")
        ref.invariant("intervention_boundary_exactness")
        ref.invariant("immutable_baseline_and_donor")
        ref.invariant("causal_prefix_invariance")
        ref.invariant("trace_shape_provenance_integrity")
        ref.invariant("v1_logit_envelope_enforcement")
        ref.invariant("v1_rms_residual_envelope_enforcement")
        ref.invariant("v1_probability_row_sum_envelope")
        ref.invariant("v1_pilot_probability_distance_envelope")
        ref.invariant("fault_detection_suite")
        ref.invariant("no_effect_controls")
    ]
}

ael.Config(ref.component("r3_host"), "profile") {
    set_at = "boot"
    values = ["strict", "reverse", "test"]
    default = "strict"
    title = "R3 C shared library profile"
    statement = "Selects build/libnoetome.so (strict upstream-matching), build/reverse.so (reversed dot order experiment), or build/test.so (deliberate fault injection build)."
}

ael.Operation(ref.component("r3_host"), "dispatch_strict_run") {
    title = "Dispatch ctypes inference (Engine.run)"
    statement = "Allocates bounded tape and logits buffers, calls strict_c_core::nt_run, unpacks trace events, verifies snapshot logits equal returned logits, and freezes output arrays read-only."
    calls = [
        ref.component("strict_c_core").operation("nt_run")
        ref.component("trace_codec").operation("unpack_trace")
    ]
    reads = [ref.component("model_provenance").state("checkpoint_image")]
    post = [
        "All returned NumPy arrays have writeable=False."
        "If logits were traced, snapshot bytes equal returned logits bytes."
    ]
    errors = {
        ValueError = "Maps C status codes 1..7 or snapshot-vs-returned logit disagreement to ValueError."
    }
    satisfies = [ref.requirement("upstream_bit_fidelity")]
    preserves = [ref.invariant("observation_neutrality"), ref.invariant("immutable_baseline_and_donor")]
}

ael.Operation(ref.component("r3_host"), "validate_and_prepare_edit") {
    title = "Validate request and resolve donor (validate/prepare/donor_value)"
    statement = "Enforces closed noetome.run.v1 schema, rejects continuation=true, checks edit position <= readout position, and for replace resolves donor bytes from an independent unedited run while rejecting mutable aliases."
    calls = [ref.component("r3_host").operation("dispatch_strict_run")]
    pre = ["plan is a decoded JSON object with no duplicate keys or non-finite numbers."]
    post = ["Returns validated ctypes Edit struct and immutable donor bytes (if op=replace) matching SHA-256."]
    errors = {
        ValueError = "Unknown plan key, continuation!=false, edit past readout, future donor, wrong operand shape/finiteness, or donor alias/identity mismatch."
    }
    satisfies = [ref.requirement("single_write_interventions")]
    preserves = [ref.invariant("intervention_boundary_exactness"), ref.invariant("immutable_baseline_and_donor")]
}

ael.Operation(ref.component("r3_host"), "run_experiment") {
    interface = ref.interface("run_manifest_v1")
    title = "Execute measurement and publish manifest (run_to)"
    statement = "Creates a fresh output directory, validates/dispatches optional single edit, checks post-write before/after vectors and donor immutability, writes tensor binaries, and atomically renames manifest.json last."
    calls = [
        ref.component("model_provenance").operation("load_checkpoint")
        ref.component("r3_host").operation("validate_and_prepare_edit")
        ref.component("r3_host").operation("dispatch_strict_run")
    ]
    effects = ["io"]
    pre = ["output directory must not already exist."]
    post = ["manifest.json is atomically renamed last and records numerical_sha256, binary/phase digests, and tensor metadata."]
    errors = {
        FileExistsError = "Refuses to overwrite an existing output directory."
        ValueError = "Invalid plan, edit not applied once, donor mutation, or C execution error."
    }
    satisfies = [ref.requirement("single_write_interventions")]
    preserves = [
        ref.invariant("intervention_boundary_exactness")
        ref.invariant("immutable_baseline_and_donor")
        ref.invariant("trace_shape_provenance_integrity")
    ]
}

ael.Operation(ref.component("r3_host"), "evaluate_v1_comparison") {
    title = "Evaluate frozen protocol v1 comparison (compare.evaluate)"
    statement = "Computes per-site error statistics, ULP distances, causal-tail validation, probability sum/underflow diagnostics, all-competitor winner resolution, and mandatory vs provisional breaches against frozen v1 allowances."
    effects = { forbids = ["io", "blocking"] }
    pre = ["Candidate and reference dicts contain all 22 finite sites with matching shapes."]
    post = ["Returns complete failures, alarms, winner decisions, and earliest timeline first_breach without suppressing failures."]
    preserves = [
        ref.invariant("v1_logit_envelope_enforcement")
        ref.invariant("v1_rms_residual_envelope_enforcement")
        ref.invariant("v1_probability_row_sum_envelope")
        ref.invariant("v1_pilot_probability_distance_envelope")
        ref.invariant("causal_prefix_invariance")
    ]
}

# ==============================================================================
# Implementation Bindings
# ==============================================================================

impl.Bind(ref.component("model_provenance")) {
    owns = [impl.glob("noetome/model.py")]
    code = [
        impl.symbol("Model", file="noetome/model.py")
        impl.symbol("layout", file="noetome/model.py")
        impl.symbol("tokens", file="noetome/model.py")
        impl.symbol("decode", file="noetome/model.py")
        impl.symbol("integer", file="noetome/model.py")
    ]
    verified_by = [
        impl.symbol("Contracts::test_checked_file", file="tests/test_contract.py")
        impl.symbol("Contracts::test_json", file="tests/test_contract.py")
    ]
}

impl.Bind(ref.component("model_provenance").operation("load_checkpoint")) {
    code = [impl.symbol("Model::__init__", file="noetome/model.py")]
    verified_by = [impl.symbol("Contracts::test_checked_file", file="tests/test_contract.py")]
}

impl.Bind(ref.component("trace_codec")) {
    owns = [impl.glob("noetome/trace.py")]
    code = [
        impl.symbol("SITES", file="noetome/trace.py")
        impl.symbol("WIDTH", file="noetome/trace.py")
        impl.symbol("RECORD", file="noetome/trace.py")
        impl.symbol("Selection", file="noetome/trace.py")
        impl.symbol("select", file="noetome/trace.py")
        impl.symbol("numerical_digest", file="noetome/trace.py")
    ]
    verified_by = [
        impl.symbol("Contracts::test_event_faults", file="tests/test_contract.py")
        impl.symbol("Contracts::test_selective", file="tests/test_contract.py")
    ]
}

impl.Bind(ref.component("trace_codec").operation("unpack_trace")) {
    code = [impl.symbol("unpack", file="noetome/trace.py")]
    verified_by = [impl.symbol("Contracts::test_event_faults", file="tests/test_contract.py")]
}

impl.Bind(ref.component("r3_host")) {
    owns = [
        impl.glob("noetome/__main__.py")
        impl.glob("noetome/engine.py")
        impl.glob("noetome/experiment.py")
        impl.glob("noetome/compare.py")
    ]
    code = [
        impl.symbol("Engine", file="noetome/engine.py")
        impl.symbol("main", file="noetome/__main__.py")
        impl.symbol("SITES_EDITABLE", file="noetome/experiment.py")
        impl.symbol("OPERANDS", file="noetome/experiment.py")
        impl.symbol("RESIDUAL", file="noetome/compare.py")
        impl.symbol("allowances", file="noetome/compare.py")
        impl.symbol("first_difference", file="noetome/compare.py")
        impl.symbol("decisions", file="noetome/compare.py")
    ]
    verified_by = [
        impl.symbol("Contracts::test_manifest_and_fresh_directory", file="tests/test_contract.py")
        impl.symbol("Contracts::test_donor_and_alias", file="tests/test_contract.py")
        impl.symbol("Arithmetic::test_all_competitors", file="tests/test_arithmetic.py")
    ]
}

impl.Bind(ref.component("r3_host").operation("dispatch_strict_run")) {
    code = [impl.symbol("Engine::run", file="noetome/engine.py")]
    verified_by = [impl.symbol("Inference::test_reference_chain", file="tests/test_inference.py")]
}

impl.Bind(ref.component("r3_host").operation("validate_and_prepare_edit")) {
    code = [
        impl.symbol("validate", file="noetome/experiment.py")
        impl.symbol("prepare", file="noetome/experiment.py")
        impl.symbol("donor_value", file="noetome/experiment.py")
        impl.symbol("check_edit", file="noetome/experiment.py")
    ]
    verified_by = [
        impl.symbol("Contracts::test_edit_rejections", file="tests/test_contract.py")
        impl.symbol("Contracts::test_donor_and_alias", file="tests/test_contract.py")
        impl.symbol("Contracts::test_reject_alias_before_dispatch", file="tests/test_contract.py")
    ]
}

impl.Bind(ref.component("r3_host").operation("run_experiment")) {
    code = [impl.symbol("run_to", file="noetome/experiment.py")]
    verified_by = [
        impl.symbol("Contracts::test_manifest_and_fresh_directory", file="tests/test_contract.py")
        impl.symbol("Inference::test_roundtrip_donor_and_detect_damage", file="tests/test_inference.py")
    ]
}

impl.Bind(ref.component("r3_host").operation("evaluate_v1_comparison")) {
    code = [
        impl.symbol("evaluate", file="noetome/compare.py")
        impl.symbol("allowances", file="noetome/compare.py")
        impl.symbol("statistics", file="noetome/compare.py")
        impl.symbol("decisions", file="noetome/compare.py")
    ]
    verified_by = [
        impl.symbol("Arithmetic::test_all_competitors", file="tests/test_arithmetic.py")
        impl.symbol("Inference::test_negative_causal_tail", file="tests/test_inference.py")
        impl.symbol("NumericalContracts::test_v1_logit_and_rms_affine_envelopes", file="tests/test_numerical_contracts.py")
        impl.symbol("NumericalContracts::test_v1_probability_row_sum_and_pilot_distance_separated", file="tests/test_numerical_contracts.py")
    ]
}
