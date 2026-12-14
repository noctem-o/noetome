# Workstation and measured costs

All host inference used the local CPU. These timings describe a build that
matches R1 and fails the separate distance gate. They cannot qualify it for
release. The [guest trial](NATIVE.md) is a different experiment.

## Environment

The suite’s `host.json` inventory contains command
output, library identities, binary hashes and the floating-point probe.
The original host inventory includes a malformed
redundant torch shell probe. Its in-process version measurement worked. The
corrected inventory includes RAM and
loaded BLAS details. No machine settings were changed.

| Property | Observed |
|---|---|
| OS | Arch Linux x86-64, kernel 7.3.8-arch1-1 |
| CPU | AMD Ryzen 7 5800X3D, 8 cores, 16 logical threads, 96 MiB L3 |
| Memory | Four 8 GiB DDR4 devices at 3200 MT/s per udev, 33,546,371,072 bytes visible to Linux |
| Storage | Two NVMe devices, project on nvme1n1p2 |
| GPU inventory | GeForce RTX 4090, 24,564 MiB, driver 620.85.02. Board number matches the [NVIDIA FE part number](https://marketplace.nvidia.com/en-in/consumer/graphics-cards/nvidia-geforce-rtx-4090-founder-edition/). No GPU work |
| CPU state | SSE2, AVX, AVX2, FMA available, XCR0 0x207, OS AVX enabled, default probe MXCSR 0x1f80 |
| Build | GCC 16.2.1, Clang 23.1.7 for cross-check, glibc and libm 2.44 |
| Python | 3.14.10, NumPy 2.5.5, BLAS and CBLAS packages 3.12.1 (library filenames 3.12.0), PyTorch 2.15.0+cu132 on CPU |
| Affinity | Main suite on logical CPU 2, SMT sibling 10, powersave governor. One process task in probe. Additional experiments used CPU 4 |
| Counters | perf_event_paranoid 2, per-thread userspace events accessible via perf_event_open, no perf CLI required |
| Virtualization | KVM API 12, QEMU 11.1.4, guest boot and restore verified separately |

Thread-count variables are set to one before import. PyTorch is used to read
CPU tensors. The installed distribution maps CUDA libraries, while CUDA device
visibility is empty. No CPU isolation, fixed clocks, exclusive cache ownership
or lack of background activity is assumed.

## Core and observation cost

Primary measurements are recorded in `performance/summary.json` in each suite.
Each cell is median milliseconds [25th, 75th percentile] of 11 timed calls
after two warm-ups. Each mode has a separate process. The C benchmark preallocates
weights, input, output and tape. The measured call includes allocation and release
of the KV store. The timer excludes stdout, clflush, the conversion to dense arrays
and file writes. Every returned logit tensor, including the warm-ups, was checked.

| Mode | Pilot 3, 21 tokens | Seeded boundary, 512 tokens |
|---|---:|---:|
| Strict, logits | 2.638 [2.561, 2.758] | 107.315 [106.724, 107.417] |
| After model-line flush | 2.783 [2.690, 3.022] | 105.180 [105.136, 105.212] |
| Last-row edit, layer 0 head 3 | 2.809 [2.759, 3.124] | 106.427 [105.539, 109.115] |
| Observe just that head | 2.799 [2.698, 3.009] | 105.573 [105.219, 108.000] |
| Full packed snapshots | 2.623 [2.608, 2.960] | 110.331 [108.728, 111.105] |

The paired input to the edit is the final position, factor 0. Core process peak
at 512 was 5,408 KiB plain and 63,800 KiB full. One selected vector costs 52
packed bytes with the header. The full tape cost 765,660 / 58,890,240 bytes.
A second run measured
2.533 / 103.460 ms plain and 2.565 / 105.262 ms with the full tape. Differences
of a few percent are sensitive to run order. Faster values for some flushed or
observed samples are no evidence that these operations accelerate inference.

| Median userspace count | Plain 21 | Plain 512 | Full 512 |
|---|---:|---:|---:|
| Cycles | 11,022,188 | 459,638,244 | 473,278,248 |
| Instructions | 25,138,023 | 1,270,379,182 | 1,283,681,337 |
| Generic cache references | 764,684 | 50,555,152 | 57,028,187 |
| Generic cache misses | 47,160 | 9,900,673 | 14,746,637 |

Individual events were enabled around the call, including minor timing overhead.
Medians require matched time-enabled and time-running. Raw values and error codes
are in `performance/pilot-3/core.json` and `performance/boundary-512-0/core.json`.
Flushing each 64-byte model line and fencing before timing probes one startup
condition. It leaves the rest of the machine warm, and subsequent tokens reuse
weights. Generic cache counters do not identify L3 occupancy. No cache-residency
or 3D V-Cache benefit follows.

## Whole command and controls

One fresh Python invocation per treatment. Wall time includes process startup,
hashes, inference, decoding, writing and process exit. Peak is Linux VmHWM at
manifest creation. Bytes count tensor payloads only. Filesystem caches were left
alone. Read the raw replicates before comparing small differences.

| Command mode | 21 wall ms | 512 wall ms | 512 peak KiB | 512 tensor bytes |
|---|---:|---:|---:|---:|
| Logits | 97.56 | 200.75 | 40,332 | 1,048,576 |
| Scale and observe one head | 98.65 | 205.04 | 40,312 | 1,048,672 |
| Full dense trace | 116.96 | 574.08 | 202,752 | 98,672,640 |

The full file includes structural attention padding. Dense trace publication
costs much more than taking snapshots. Select the needed rows before recording.

R1 medians across seven invocations were 2.863 / 114.216 ms plain and
3.307 / 155.393 ms observed. The internal timer includes streaming logits and
flushing outputs. R2 full FP64 evaluation after loading weights took 4.088 /
373.614 ms median over seven evaluations. These boundaries differ, so this is
a record of reference costs. The R1 driver uses getrusage, whose peak after exec
can inherit a parent high-water mark. Do not compare it with the core's VmHWM.

## What checked replay costs

Timing records cover 192 requests.
The saved parent contains 96,768 / 2,359,296 bytes. Creating it from a full
trace took 14.10 / 388.82 ms once, with peak process memory 39,484 / 208,052 KiB.
On CPU 4 during the CPU 2 repeat, shuffled 12 requests per input with seed
260032009. One warm-up round followed by seven timed rounds. Half are unit-scale
identity controls, half set group 3's V scale to zero. All were compared to full
recomputation. Medians in milliseconds below are for the latter at 512 tokens.

| Layer and position | Full C | Suffix C | Whole checked request |
|---|---:|---:|---:|
| 0, 1 | 107.22 | 129.22 | 241.00 |
| 0, 256 | 107.54 | 82.46 | 194.03 |
| 0, 511 | 108.76 | 0.68 | 113.45 |
| 4, 1 | 107.49 | 31.03 | 142.30 |
| 4, 256 | 108.39 | 18.73 | 131.33 |
| 4, 511 | 107.69 | 0.34 | 112.08 |

The two call durations are nested inside each checked request. Whole time also
includes identities, validation, preparation, output comparisons, hashing and
instrumentation. The parent setup above is additional. Late edits avoid most
kernel work. A checked request still pays for the full control. Early edits can
cost more even in the suffix kernel. No end-to-end speedup is established.
