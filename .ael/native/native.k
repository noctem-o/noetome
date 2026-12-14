"""Isolated optional guest-only direct-encoding native subtrial (retired as prerequisite)."""
import ael
import ael.impl
import ael.ref

ael.Component("native_substrate") {
    runtime = "disposable_kvm_qemu_guest_only"
    title = "Isolated native direct-encoding subtrial"
    statement = "Optional, retired-as-prerequisite guest-only length-64 FP32 dot subtrial comparing C, intrinsics, assembly (dot.S, abi.S, fixed.S), and directly encoded x86-64 bytes (encode.py) inside a disposable offline unprivileged KVM/QEMU guest (vm.py, init.c, trial.c). Never executed on the host."
    forbids = [
        ael.Forbid(ref.component("strict_c_core")) {
            per = [ref.decision("retire_direct_encoding_prerequisite")]
            reason = "Native guest trial must remain a completely disconnected island from core inference."
        }
        ael.Forbid(ref.component("model_provenance")) { reason = "Native trial does not load checkpoint weights." }
        ael.Forbid(ref.component("trace_codec")) { reason = "Native trial does not share transformer trace formats." }
        ael.Forbid(ref.component("r3_host")) { reason = "Native trial must never import R3 host." }
        ael.Forbid(ref.component("upstream_r1")) { reason = "Native trial must never depend on upstream R1." }
        ael.Forbid(ref.component("fp64_r2")) { reason = "Native trial uses its own exact dyadic rational oracle (vectors.py), not R2." }
        ael.Forbid(ref.component("suffix_replay")) { reason = "Native trial must stay isolated from replay." }
        ael.Forbid(ref.component("validation_suite")) { reason = "Native trial must stay isolated from portable validation." }
        ael.Forbid(ref.component("scientific_experiments")) { reason = "Native trial must stay isolated from transformer studies." }
    ]
}

impl.Bind(ref.component("native_substrate")) {
    owns = [
        impl.glob("native/*.c")
        impl.glob("native/*.py")
    ]
    code = [
        impl.symbol("dot64", file="native/encode.py")
        impl.symbol("boot", file="native/vm.py")
        impl.symbol("review", file="native/measure.py")
        impl.file("native/dot.S", purpose="x86-64 assembly leaf (non-AST file, whole-file anchor only)")
        impl.file("native/abi.S", purpose="SysV ABI callee-saved register probe assembly (non-AST file)")
        impl.file("native/fixed.S", purpose="Static assembly wrapper (non-AST file)")
        impl.file("native/Makefile", purpose="Builds build/vm/trial mode 0444 on host for guest-only execution")
    ]
}
