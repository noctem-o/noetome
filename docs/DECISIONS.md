# Architectural decisions · 001A

## 1. Fix the instrument to a single immutable model

The scientific comparisons require a common arithmetic target. The legacy
bytes, named .pt weights, both tokenizer distributions and upstream source
are pinned separately. A short Python reader checks signed fields, total
extent, finiteness of the entire payload including the unused tables and
SHA-256 before issuing any call. The payload is backed by bytes, viewed as
read-only floats and passed as const to C. A new process authenticates again.
The positive vocabulary field controls classifier sharing. Header validation
precedes any shape-dependent access. There is no conversion or dynamic graph.

## 2. C11 numerical kernel with a narrow Python host

C can express the exact ordered binary32 loops and libm calls used by the
upstream target. It permits comparison of ordinary instruction listings and
instrumented builds with the same compiler. A Rust implementation would also
need a pinned math and floating-point contract and a reviewed boundary to R1.
For one fixed layout there was no measured benefit from introducing a second
native toolchain. Python handles the closed ID and request schemas, ctypes
lifetimes, shapes, hashes and measurements. NumPy never evaluates the strict
inference operations. The cost is a private ABI that must be checked. Tests
cover extents, unsupported owners, fenv, memory and trace capacity. Direct use
of the raw C functions on arbitrary pointers is outside the interface.

## 3. Preserve the upstream sequence

No OpenMP. Accumulate from zero in ascending scalar order. Round products and
sums in binary32. Disable contraction, reassociation, fast math, excess
precision and relevant builtins. Require binary32 evaluation, nearest even
and gradual underflow. Reject incorrect rounding state, FTZ, DAZ or unmasked
SSE exceptions. Record entry and pre-restoration exit. Save and restore the
caller's environment. A synthetic input showed that an overflowing sum of
squares could produce finite outputs downstream. Since 3ef215d new invalid,
divide-by-zero and overflow flags abort a run, while underflow and inexact
flags are allowed. The original 65-case outputs were unchanged.

For each position evaluate four FP32 powf-derived frequencies and sinf/cosf
pairs. They are invariant across heads and blocks at this position, so R3
computes them once. Use adjacent pairs, rotate Q and K with separate products
and additions, and divide scores by √8. Subtract the row maximum, exponentiate,
sum, divide, mix in ascending key order. Preserve the residual additions and
the rounded W1 times sigmoid, then W3 ordering. Skip the legacy tables as the
[pinned forward function](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c)
does. Exact libm behaviour on an untested build is an open question.

## 4. Keep references separate

R1 builds pinned C in two executables. The [diff](../reference/trace.patch)
only copies values. The [driver](../reference/driver.c) accepts authenticated
input through [the launcher](../reference/r1.py). R2 loads named tensors from
independently distributed bytes with weights-only CPU loading. It uses
complex rotations, dense masked vectorization and explicit grouping in
Einstein summation. R3 knows only the fixed legacy layout during inference.

The paths share the intended model and token fixtures. The two C paths
normally share a compiler, libm and trace decoder. R2 shares the intended
site names and runs on the same host. This leaves correlated risks. Mitigations
include nonobserving logits, a second compiler, event order checks, exact dot
prefixes and a [separate reader for the failure cases](../scripts/witnesses.py).
No test by the implementer constitutes independent review.

## 5. Capture at the point of use

C copies snapshots before scratch reuse into a bounded event stream. The reader
checks the scheduled coordinates and lengths rather than trusting offsets.
Packed causal rows become rectangular arrays with declared structural padding.
Selections shrink allocation before dispatch. The [run manifest](TRACE.md)
distinguishes measurements from predictions. It is published last, and the
numeric digest leaves timing and other volatile metadata out.

## 6. One write, one owner, one fresh trajectory

Each request has at most one explicit edit. PRE is a whole residual, MIX is one
query head, V belongs to a KV group. Donors are independently reevaluated,
identified by exact tokens, owner, row, shape, dtype and bytes. A copy precedes
the write. A mutable alias with matching bytes must fail at snapshot time.
No second write, continuation or mutable cache can be imported through the CLI.

Reuse lives in a separate experiment and binary. The parent digest covers
profile, binaries, model, IDs, event order and snapshot. Only pre-edit K/V and
outputs, and unchanged inputs to the edited layer, can be imported. Every
suffix must match its fresh full branch before publication. Fail closed on
mismatch. Interrupt recovery starts from the immutable parent or a fresh
session. With no continuation guarantee there is no need to stitch attention
tapes across branches.

## 7. Preserve the failed criterion

Original section 22 obliges R3 to match R1 for identical arithmetic **and** to satisfy
the absolute-plus-relative envelope against R2. [Protocol v1](PROTOCOL.md)
froze both before inference. Small-prompt maxima motivated the thresholds.
The six [direct witnesses](../results/witnesses.json) give R1 values outside
the respective FP64 intervals. An R3 constrained to equal any such value
must fail that interval. More precision in the phases breaks upstream identity.
Changing tolerances after observing the failures would also destroy the test.

**Decision for 001A** · FAIL, with no release. Keep both tests. For 001B,
audit the conflict first. A future protocol could separately certify fidelity
to a named implementation and accuracy against a mathematical evaluator.
Develop any length- or conditioning-aware bounds on a new split, freeze them
before untouched confirmation, and preserve the original witnesses as regression
cases. No such replacement criterion has been adopted here.

## 8. Retire direct encoding as a prerequisite

The [guest leaf](NATIVE.md) produced the same bytes as independently written
assembly in both observation modes. There was no unique capability or credible
performance gain to justify taking on another encoder for this instrument.
The native code path remains isolated from every inference and validation
command.
