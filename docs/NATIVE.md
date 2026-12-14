# Optional trial | one length-64 FP32 dot

**PASS for isolation and arithmetic. No distinct benefit from direct encoding observed.**
This is a guest experiment only. No generated instructions were run on the host.
No inference implementation depends on these files.

## Isolation and review

On 13 Dec the host allowed KVM API 12. An ordinary static preflight ran twice first
(evidence/native-01), then twice again before the two trial boots (evidence/native-02).
All guests booted from scratch using the installed Arch kernel and a generated initramfs,
one vCPU, 384 MiB, no disk, NIC, graphical interface, monitor or shared filesystem.
QEMU ran under host UID 1000 with its sandbox enabled. Each guest reported its own boot
ID, one logical CPU, SSE2, AVX and FMA, only loopback, only guest rootfs and read-only proc.
The writable in-memory rootfs disappears at shutdown. Guest init sets 10 CPU seconds,
64 MiB process address space, zero file growth and core size, drops groups and changes
to UID/GID 65534 with no capabilities and no-new-privileges before the checks and exec.
Host watchdog 35 s, serial cap 128 KiB. Init checks fixture permissions every time.
The independent restore is another clean boot, without importing mutable state.

Only one arithmetic operation, with final-only and observed variants. The latter stores
prefix sums at 8, 16, …, 64. SysV rdi and rsi are read-only vectors, rdx is the output.
The assembler and encoder were written separately to a common instruction plan.
An ordinary linker places the fixed bytes in non-writable text. Before the trial,
reviewed the displacement transition at 128, register assignments, final stores,
return, stack alignment, register probes, segment flags and disassembly. The runner
also checks every decoded instruction and displacement in the linked direct and
assembly leaves. No dynamic code generation, writable executable pages or executable
data. build/vm/trial is mode 0444 on the host. Guest-only executable permissions are
set while building the disposable image.

## Results

Both streams matched the assembler byte for byte. Final-only used 1,094 bytes and
195 instructions. Eight-prefix observation used 1,129 bytes and 202 instructions.
The C pair used 63 and 108 bytes here, intrinsics 67 and 112. The direct path added
a specialized encoder and packaging step for an instruction stream already available
through ordinary assembly. No comparative developer hours or blinded human review were
measured. From first preflight to finished trial was about two minutes of active session
time, including the harness. No pre-execution byte mismatch was observed. One small
example does not measure a defect rate or cost of maintaining another architecture.

The independent exact dyadic oracle rounds each multiply and each addition to binary32
with ties to even. Five designed cases plus 251 seeded cases, two alignments against
guard pages, two output policies and four implementations yielded 4,096 checked calls
per boot. All expected bits matched on both boots. Input pages were read-only.
Canaries, all six callee-saved integer registers, stack pointer, MXCSR control bits,
termination and the absence of writable executable mappings were checked. MXCSR
status flags can change. All labels share the same comparator. Their mapping is
available to the operator, so this was not a blinded study.

| Guest, median ns/call | C final / prefixes | Intrinsics | Assembly | Direct |
|---|---:|---:|---:|---:|
| First | 29.04 / 36.52 | 30.22 / 37.01 | 27.95 / 29.42 | 28.79 / 28.63 |
| Fresh repeat | 29.08 / 36.90 | 30.58 / 36.57 | 28.95 / 28.14 | 28.41 / 28.96 |

Each variant had four warm-up and 31 shuffled timed rounds of 20,000 calls. Small
negative differences of medians and changing order between byte-identical paths
caution against interpreting these timings as a synthesis advantage. The assembler
can express the same probe. Retire direct encoding as a prerequisite. These are
VM leaf costs, with no estimate of end-to-end inference improvement.

## Evidence and reproduction

Read evidence/native-02/{first,restore,trial,repeat}.{json,log}, review.json, the
disassemblies, segments.txt and summary.json. Each boot records hashes of kernel,
initramfs, fixture, init and binary. The command in the log contains an ephemeral
initramfs path. Regenerate it with the runner in a fresh directory.

```sh
make -f native/Makefile preflight
scripts/cpu python native/vm.py evidence/new-probe
make -f native/Makefile trial-review
cat build/vm/{direct,assembly,conventional,abi}.dis build/vm/segments.txt
scripts/cpu python -m native.measure evidence/new-native
```

Review first. Never run the guest executable on the host. An unavailable kernel,
isolation failure, disassembly change or inadequate guest environment blocks this
trial independently of the reference instrument.
