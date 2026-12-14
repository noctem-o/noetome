# NOETOME-001A · acceptance matrix

These are local implementation tests on the Arch workstation, 13–14 December
2026. **No reference release.** Paths under `evidence/` identify local records excluded from Git.
See the [review guide](001B.md) to generate fresh records. The compact
[results](../results/measurements.json) and [failure values](../results/witnesses.json)
are also tracked in Git. PASS means observed within the stated scope. FAIL means
a requirement was contradicted. BLOCKED records a missing prerequisite. UNTESTED
means there is no measurement or independent decision.

| Decision | Status | Basis |
|---|---|---|
| Portable strict reference including interventions | **FAIL** | Two mandatory FP64 breaches (`evidence/final/comparison.json`) reproduced in the second run (`evidence/reproduction/comparison.json`) |
| Full-recomputation intervention suite | PASS | 48/48 (`evidence/reproduction/edits/summary.json`), all four operations at all three sites |
| Readout-only V replay, opt-in and checked | **PASS** | 480/480 (`evidence/reproduction/replay/summary.json`), separate full comparison on every branch |
| Isolated direct-encoding subtrial | **PASS** | Two trial boots (`evidence/native-02/summary.json`), correct arithmetic, no unique advantage demonstrated |
| Independent NOETOME-001B audit | UNTESTED | [Handoff](001B.md) prepared for another reviewer |

## Stages 0–3 · provenance, input and arithmetic

| Requirement | Status | Measured basis |
|---|---|---|
| Preserve three supplied documents | PASS | [Hashes](founding.sha256) checked against originals and copies |
| Validate original study archive | BLOCKED | No original scripts, manifest, CSV, rotations, or hf.json found in checked locations. [Reconstruction](001B.md) |
| Recover development fixtures | PASS | [Arrays](../tests/fixtures/pilots.json) match embedded JSON, 157 positions with explicit BOS |
| Upstream identity, source and license | PASS | [Three upstream hashes](../reference/upstream.sha256), Git blob comparisons (`evidence/closeout/source/compared-blobs.txt`), [trace patch](../reference/trace.patch) |
| Reconstructed Hub metadata and locked files | PASS | Fetch record (`evidence/reproduction/fetch.log`), both tokenizer formats, binary and .pt matched |
| Actual CPU, memory, OS, compiler, libm, affinity and FP inventory | PASS | Corrected probe (`evidence/reproduction/host.json`), one task on CPU 2 |
| GPU inventory | PASS | Reported board number (`evidence/closeout/gpu-inventory.txt`) 900-1G136-2530-000 matches [NVIDIA’s FE listing](https://marketplace.nvidia.com/en-in/consumer/graphics-cards/nvidia-geforce-rtx-4090-founder-edition/). No GPU execution |
| Signed little-endian header, extents, offsets and tying | PASS | Layout (`evidence/reproduction/layout.json`), 47 arrays byte-equal, 260,032 learned scalars |
| Immutable weights and malformed file rejection | PASS | Unit tests (`evidence/reproduction/unit.stderr`), sanitizers (`evidence/reproduction/sanitize.log`), truncation, surplus, header, NaN, infinity and wrong SHA |
| Exact JSON IDs and BOS, lengths 1–512 | PASS | [Negative tests](../tests/test_contract.py) and boundary arrays (`evidence/reproduction/boundary/inputs.json`) |
| Ordered FP32 and libm phases | PASS | Build (`evidence/reproduction/build.log`), instruction scans (`evidence/extra/profiles/builds.json`), runtime phase fixtures and entry/exit status |
| Independent implementations R1 and R2 | PASS | [Unmodified and observed upstream](../reference/driver.c), [named CPU weights-only FP64](../reference/fp64.py) |
| Cancellation, ties, zero norm, subnormals, skew, extremes and exact prefix sums | PASS | [Arithmetic tests](../tests/test_arithmetic.py), raw dot checks (`evidence/extra/reductions/summary.json`) |
| Repeated tokens and identical keys, first and last GQA pairs | PASS | [10 exact causal means](../tests/attention.c), observed sanitizer log (`evidence/reproduction/sanitize.log`) |
| Memory, undefined behaviour and floating-point state controls | PASS | ASan/UBSan, 104 ordinary/edited trajectories, 10 means, 6 suffix controls and negative cases. Log (`evidence/reproduction/sanitize.log`) |
| Reject hidden overflow | PASS | Initial masked failure (`evidence/dev-01/extreme.json`) retained, regression passed (`evidence/reproduction/unit.stderr`) |

## Stages 4–5 · traces, comparison and intervention

| Requirement | Status | Measured basis |
|---|---|---|
| All 22 sites, pre-reuse copies, intervals, masks and event order | PASS | Full index (`evidence/reproduction/baseline/manifest.json`), trace tests (`evidence/reproduction/unit.stderr`), [contract](TRACE.md) |
| Selective trace matches full, complete T × 512 logits | PASS | Selected head (`evidence/reproduction/removal/manifest.json`) and 512-token case (`evidence/reproduction/performance/boundary-512-0/edited/manifest.json`) |
| Fresh directories, provenance, tensor hashes, reject damage | PASS | Five CLI checks (`evidence/closeout/readme.log`), [deliberate tamper test](../tests/test_inference.py) |
| Instrumentation neutrality and R1/R3 bit identity | PASS | 97 pairs of observed and unobserved logit controls per C path, all recorded values equal. [Report](REPORT.md) |
| Causality | PASS | 85/85 applicable sequences retained all pre-change rows. Length 1 has no future. Aggregate (`evidence/reproduction/comparison.json`) |
| Ten fresh same-profile processes | PASS | 2,910 path checks (`evidence/reproduction/repeat/summary.json`), 480 edited repeats (`evidence/reproduction/repeat-edits/summary.json`) |
| Numeric envelopes on development pilots | PASS | 8/8 (`evidence/reproduction/pilots/summary.json`) |
| BOS, repeated, boundary and random IDs through 512 | FAIL | 24/25 within envelopes (`evidence/reproduction/boundary/summary.json`), logit [483,310] in boundary-511-0 |
| First unseen PCG64 split | PASS | 32/32 (`evidence/reproduction/confirmation/summary.json`) |
| Second unseen PCG64 split | FAIL | 31/32 (`evidence/reproduction/replication/summary.json`), final norm [405,5] in replication-511-1 |
| Probability rows, masks and pilot difference limit | PASS | Pilot maximum 4.422e−6 (`evidence/reproduction/pilots/summary.json`), worst sum error 3.730e−6 over 97 |
| Provisional alarms and tiny probabilities disclosed | PASS | 58 case replays (`evidence/reproduction/comparison.json`) matched R1 at all cuts, 796 nonpilot probability differences above 1e−5 retained |
| All-competitor winner rule and rank disclosure | PASS | [No winner changes](../results/measurements.json), 10 unresolved near-ties and 558,164 changed rank slots with NPZ indices |
| First differing operation or observable | PASS | Raw example (`evidence/reproduction/boundary/boundary-511-0.json`), localization (`evidence/reproduction/diagnose-boundary/boundary-511-0.json`). General network localization is to a cut, scalar prefix localization applies to isolated dots |
| Replacement, zero, add and scale | PASS | 48 branches (`evidence/reproduction/edits/summary.json`), max logit error 2.107e−5 and probability error 4.221e−6 |
| Shapes, owner, causal position, dtype, pre/post hashes and immutability | PASS | Branch (`evidence/reproduction/edits/branch-00.json`), donor example (`evidence/closeout/readme/group-replacement/manifest.json`), negative checks (`evidence/reproduction/unit.stderr`) |
| Unit scale, pre-edit rows and final-block edits outside the readout cone | PASS | [No-effect controls](../tests/test_contract.py), results (`evidence/reproduction/unit.stderr`) |

## Deliberate faults

| Fault | Status | First observed failure |
|---|---|---|
| Wrong GQA mapping | PASS | attention.scores (`evidence/reproduction/edits/faults.json`) [0,0,1,0], even though the singleton softmax remains one |
| One-position RoPE shift | PASS | attention.q.rotated (`evidence/reproduction/edits/faults.json`) [0,0,0,0] |
| Omitted attention skip | PASS | residual.attention (`evidence/reproduction/edits/faults.json`) [0,0,0] |
| Swapped gate projections | PASS | ffn.w1 (`evidence/reproduction/edits/faults.json`) [0,0,0] |
| Mutable donor alias with identical bytes | PASS | Snapshot before dispatch (`evidence/reproduction/edits/faults.json`) |
| Stale higher-layer KV | PASS | V write at the edited row of the next layer (`evidence/reproduction/replay/replay.csv`) in 384/384 applicable cases |

## Stage 6 and supplementary studies

| Requirement | Status | Measured basis |
|---|---|---|
| Full versus readout-only suffix | PASS | 480 complete strict logit tensors (`evidence/reproduction/replay/strict-branches.json`), FP64 maximum 4.264e−14 |
| Mix identity, isolated final row and stale negative controls | PASS | 96 final cases (`evidence/reproduction/replay/summary.json`), no stale effect, last-row error ≤1.155e−14 |
| Duplicate, reverse, interrupted recovery and baseline integrity | PASS | 8 SIGINT and restore checks (`evidence/reproduction/replay/isolation.json`), 480 reverse comparisons |
| General continuation or independent persisted cache | UNTESTED | Intentionally unavailable. The CLI rejects continuation |
| A and C, response reversal and arithmetic variants | PASS | [Three 101-dose series](../results/curve.csv), negative at 52%, positive at 53% and 100% |
| B, stale-state pattern | PASS | Branch measurements (`evidence/reproduction/replay/replay.csv`), 384 failures above 1e−9 and 96 negative controls |
| Supplementary phase prediction | PASS | 16/16 lower RMS (`evidence/extra/phase-control/summary.json`) with alternative phase, planned minimum 12 |
| Strict distances on new phase-control strings | FAIL | Four additional norm breaches in 16 cases (`evidence/extra/phase-control/summary.json`), outside primary total |
| Reconstructed rotation and reduction studies | PASS | Transport controls (`evidence/extra/coordinates/summary.json`) and prefix checks (`evidence/extra/reductions/summary.json`). Rotation ranks differ from original |
| Final-normalizer rival calculation | PASS | Derivative and closure checks (`evidence/extra/curvature/summary.json`). The affine explanation was contradicted |
| Host timing, volume, memory and counters | PASS | [Raw cost records](PERFORMANCE.md), 192 checked replay calls (`evidence/extra/replay-cost/summary.json`) |
| Guaranteed L3 residency or end-to-end speedup | UNTESTED | No dedicated residency measurement or unchecked deployment |
| Guest isolation and independent restore | PASS | Preflight (`evidence/native-02/isolation.json`), disassembly review (`evidence/native-02/review.json`), [guest report](NATIVE.md) |
| Native arithmetic, ABI, buffer bounds and termination | PASS | Two fresh trial boots (`evidence/native-02/summary.json`), 4,096 checked calls per boot |
| General natural mechanism or held-out language generalization | UNTESTED | The probes establish engineered effects only |
