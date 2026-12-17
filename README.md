![Noetome — An instrument for computational anatomy](docs/assets/noetome-layered-emblem-refined.svg)

<p align="center"><a href="#where-the-research-stands">Status</a> · <a href="#the-instrument">Instrument</a> · <a href="#discrete-dynamics">Dynamics</a> · <a href="#quick-start">Quick start</a> · <a href="#method">Method</a> · <a href="ROADMAP.md">Roadmap</a> · <a href="#documentation">Documentation</a></p>

Noetome is an experimental research system for investigating the internal structure and dynamics of neural computation.

Through direct observation, controlled intervention, deterministic replay and numerical metrology, Noetome aims to make neural computation a measurable and experimentally accessible phenomenon.

Its research extends from the anatomy of frozen neural networks towards perturbation propagation, dynamical systems and alternative computational substrates.

> [!NOTE]
> **Phase I · scientific baseline (NOETOME-001F).** The numerical metrology
> workstream was integrated into `main` at
> [`06a92be`](https://github.com/noctem-o/noetome/commit/06a92be3c220bfe614cb490b71c733d2b350ad38)
> on 14 December 2026. Several of its questions passed within frozen limits.
> Others failed, are blocked or remain untested, and those results stay on the record.
> The founding NOETOME-001A preview failed Protocol v1 and did not release a
> portable reference. That verdict still stands in the
> [original acceptance matrix](docs/ACCEPTANCE.md).
>
> **Phase II · engineering baseline (NOETOME-DYN-001B).** Phase II's bounded
> discrete-dynamics development instrument is implemented and independently
> accepted for engineering use. Prospective scientific calibration and
> qualification remain pending. The instrument was integrated at
> [`0f8178f`](https://github.com/noctem-o/noetome/commit/0f8178f96abaebd553fbc7c8a5c332700743efa6)
> on 17 December 2026.
>
> The maintained summary of both is [Research status](docs/RESEARCH-STATUS.md).

Noetome is a measuring instrument, not an inference engine or a visualisation
library. It runs one small, frozen language model on a CPU and records its
internal states exactly. It lets an experimenter change one value at a precisely
defined place, and it checks each measurement against independent
implementations of the same computation. The arithmetic itself is treated as
part of the experiment: the same model is run in several numerical profiles,
and the differences between them are measured rather than assumed away.

## Where the research stands

Each scientific question carries one of four dispositions. **PASS** means
observed within the stated scope. **FAIL** means a requirement was
contradicted. **BLOCKED** records a missing prerequisite. **UNTESTED** means
there is no measurement. A later PASS on a different protocol does not erase
an earlier FAIL: the two protocols asked different questions.

| Question | Disposition | Scope and principal evidence |
|---|---|---|
| Does strict FP32 reproduce the pinned upstream C implementation? | **PASS** | Bit-identical on 162/162 C1 inputs and 97 founding sequences |
| Does strict FP32 also stay within Protocol v1's limits against FP64? | **FAIL** | 3,009 v1 exceedances on C1; two in the founding suite |
| Do native FP64 and the independent R2 reference agree within frozen limits? | **PASS** | 267 C1 trajectories, 2,883,531,800 compared entries, 0 exceedances |
| Do both binary64 paths agree with a 200-bit MPFR evaluator? | **PASS** | 118 trajectories; MPFR200 and MPFR256 agree to ≤ 9.4 × 10⁻⁵⁷ |
| Does binary32 recover every resolved intervention sign? | **FAIL** | 53 of 82 FP64-resolved signals |
| Do binary32 signs agree when both arithmetic paths resolve them? | **PASS** | 53/53 jointly resolved; 48/48 coarse effects |
| Does checked replay reproduce fresh recomputation? | **PASS** | 480/480 strict branches bit-identical; stale state detected in 384/384 |
| Can the founding archive, or a fresh native trial, be verified? | **BLOCKED** | Archive unavailable; fresh native execution not authorised |
| General continuation; continuous computational dynamics | **UNTESTED** | Outside the current instrument |

These are all Phase I dispositions. Phase II has none yet. Its instrument has
passed an engineering audit, which is a finding about software and records,
not a scientific PASS ([discrete dynamics](#discrete-dynamics)).

The C1 rows come from a single prospective confirmation with frozen inputs,
limits and analysis ([protocol](docs/001C-PROTOCOL.md), [audit](docs/001D.md)).
[Research status](docs/RESEARCH-STATUS.md) gives every disposition, its exact
scope, the depth of its evidence and the commit that records it.

## The instrument

![Conceptual architecture: fixed inputs enter a native engine drawn as five layered planes, three independent references feed a comparison against frozen limits, and recorded traces pass through comparison and independent recheck to a disposition.](docs/assets/instrument-anatomy.svg)

The subject is [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K),
a pretrained transformer with 260,032 learned scalars, five blocks, eight query
heads sharing four key–value groups, a 64-channel residual stream and a
512-token vocabulary. Inputs up to the full 512-token context have been tested.
The small size is deliberate. Every valid entry at every one of 22 observation
sites can be stored, compared one by one and recomputed in 200-bit arithmetic,
all on a single CPU core. That depth of inspection would not be practical for a large
model, and it is what lets measured discrepancies be traced to specific operations.

| Component | Role |
|---|---|
| [Native engine](src/core.c) | Ordered C11 loops with one event boundary per site. Three arithmetic profiles: **strict FP32**, which matches upstream binary32 bit for bit (called R3 in the founding reports); **Phase64**, a diagnostic variant; and **native FP64** |
| [Observation](docs/TRACE.md) | 22 named sites per position, copied at the point of use, with valid intervals and SHA-256 identities |
| [Intervention](docs/TRACE.md#intervention) | One write per fresh trajectory: zero, scale, add or replace at a residual stream, a single head's mix or a grouped value vector |
| [Checked replay](docs/REPORT.md#b--counterfactual-replay) | Experimental readout-only suffix reuse, accepted only when it matches full recomputation |
| [R1](reference/driver.c) | Pinned upstream llama2.c, plain and traced, for bit identity with strict FP32 |
| [R2](reference/fp64.py) | Named PyTorch weights evaluated in NumPy binary64, a separately written path |
| [MPFR oracle](metrology/oracle.c) | A layer-major evaluator at 200 and 256 bits on scheduled trajectories |
| [Metrology](metrology/) | Frozen comparisons, ten-process repeats, an independent recheck and reports |
| [Discrete dynamics](dynamics/README.md) | Opt-in Phase II development instrument for directional derivatives, described [below](#discrete-dynamics) |

The diagram is a conceptual map of Phase I, not a dependency graph. The references share the
model, its intended equations and the host, so they reduce correlated
risk rather than eliminate it ([design decisions](docs/DECISIONS.md)).

## A prediction that changes sign

On the fourth story opening (pilot 3), we gradually remove the contribution of
head 3 in block 0 at the final token, position 20. We measure the change in
the margin between logits 346 and 385, keeping both IDs fixed throughout.

![The local slope predicts a decrease, but the measured effect crosses zero between 52% and 53% removal and ends positive](docs/assets/pilot-response.svg)

The slope at zero removal is negative. Extrapolated linearly, it predicts a
change of **−0.11312** at full removal. The measured change is **+0.08268**.
The response first falls, crosses zero between 52% and 53% removal, then rises.
Token 346 wins at every sampled dose, so an experiment that looked only at the
winning token would have missed the reversal entirely.

Strict FP32, FP32 with reversed dot-product order and native FP64 agree on the
signs at 52% and 53%. The 001D audit later reproduced the slope and the reversal
in R2 and in 200-bit MPFR arithmetic, which bracket the crossing at
α ≈ 0.528077 ([001D](docs/001D.md#phase-d--differential-intervention-metrology-d1--d2)).
Finite-difference slopes taken in single precision are sensitive to step size; the
[step study](results/steps.csv) shows how. A [separate analysis](docs/CURVATURE.md)
shows that the final normalisation alone cannot explain the reversal.

[101 measured doses per profile](results/curve.csv) · [Original 001A figure](results/response.svg) · [Step sensitivity](results/steps.csv)

## Discrete dynamics

The pilot shows why Phase II needs another kind of measurement. The local
slope and the full effect have opposite signs, so removing the whole
contribution does not reveal the local response, and the local response does
not predict the full effect. Phase II asks the local question directly: if the state is nudged
in a chosen direction at one site, what is the first-order change at every
later site? That quantity is a directional derivative, or tangent. It describes
how a perturbation propagates through the discrete layers of the network.

Finite differences alone cannot settle it. A large step mixes in curvature, and
a small one loses the signal to rounding. In the
[pilot step study](results/steps.csv), strict FP32 returns exactly zero at the
smallest step. A derivative computed by differentiation rules needs no step,
but its rules and arithmetic still have to be checked. DYN-001B therefore
compares several separately written paths:

| Path | What it computes |
|---|---|
| **N** · [native FP64](dynamics/native.py) | The unperturbed trajectory, from the unchanged Phase I engine |
| **A** · [C tangent](dynamics/tangent.c) | A forward derivative pass along N's recorded trajectory, recomputing N's operations and checking them byte for byte |
| **B** · [PyTorch CPU](dynamics/ad.py) | Automatic differentiation of a separate float64 graph built from the named weights |
| **C** · [MPFR](dynamics/mpfr.c) | No derivative rules: perturbed runs at 160, 256 and 384 bits, differenced over nine step sizes, so that step error and precision error can be examined separately |

Each run is stored as an evidence archive with a receipt for every process.
A [read-only verifier](dynamics/recheck.py) rebuilds the comparisons from the
saved bytes without running a model. The paths are different implementations,
but they share an author, a host, the weights and the intended mathematics.
They are not statistically independent samples, and their agreement does not
rule out a shared error.

**Agreement is not accuracy.** The development measurement contains a clear
example. For one entry of an attention head's derivative
(`attention.mix.before_O [3,1,3,3]`), A and B differ by only 7.0 × 10⁻²⁰, yet
both lie about 9.0 × 10⁻¹⁷ from the 384-bit reference. That is a relative error
near 1.6 × 10⁻⁹, and about 1,280 times the difference between A and B. The audit
attributes it to cancellation in a nearly saturated softmax, which affects both
FP64 paths alike. It is one observation on one input. It is neither a general error
bound nor evidence that FP64 fails elsewhere. The
[diagnostics](dynamics/README.md#retrospective-softmax-diagnostics) make it visible;
they do not remove it.

**What has been accepted.** The instrument has measured one retired development
input: four tokens, a perturbation entering block 0 at the last position, two
directions and a zero control. It has not been applied to the pilot above. An
independent model-led audit found three blocking defects in the verifier. The
same auditor's closure audit confirmed their repair and returned **READY** for
engineering acceptance. This means that the bounded instrument and its records behave as
specified on that input. It does not say how accurate a derivative must be, and
it qualifies no scientific result. That requires limits fixed in advance and
new, sealed inputs. The [protocol](docs/DYN-001-PROTOCOL-DRAFT.md) for that study
is still an unfrozen draft, and neither calibration nor confirmation is authorised.

## Quick start

On x86-64 Linux you need GCC, GNU Make, patch, curl, coreutils, `taskset`,
Python 3 and NumPy. The weight audit and the full test suite also use PyTorch
on CPU. The [tested versions](results/toolchain.txt) are recorded.

```sh
make fetch            # download the four locked files and check their hashes
scripts/cpu make all  # build the engine profiles and both R1 executables
```

`make fetch` reuses verified local copies and never overwrites a mismatch.
`scripts/cpu` pins the process to logical CPU 2 and one thread. Set
`NOETOME_CPU` to choose another core. Then reproduce the experiment above in
strict FP32:

```sh
mkdir -p evidence
run=$(mktemp -d evidence/quickstart.XXXXXXXX)
for request in baseline removal
do
  scripts/cpu python -m noetome \
    --tokens tests/fixtures/pilot-3.json \
    --request "experiments/$request.json" \
    --out "$run/$request"
  scripts/cpu python scripts/check_run.py "$run/$request"
done
python - "$run" <<'PY'
import json, sys
from pathlib import Path

def margin(name):
    meta = json.loads((Path(sys.argv[1]) / name / "manifest.json").read_text())
    a, b = meta["readout"]["values"]
    return a - b

base = margin("baseline")
print(f"Baseline margin   {base:+.8f}")
print(f"Removal effect    {margin('removal') - base:+.8f}")
PY
```

On the measured strict FP32 build this prints

```text
Baseline margin   +0.55490303
Removal effect    +0.08267975
```

Add `--profile fp64` to both runs to obtain +0.55490093 and +0.08268494.
Each run directory holds a `manifest.json` with the request, checkpoint, binary,
host and tensor identities, and `check_run.py` regenerates and compares it.
The removal request also saves the edited head's mix; the
[trace contract](docs/TRACE.md#on-disk) shows how to load any tensor.

To design your own measurement, supply 1–512 explicit token IDs in 0–511
(include BOS, ID 1, yourself) and an optional request.

| Intervention | Example | What changes |
|---|---|---|
| Scale | [Remove one head](experiments/removal.json) | A single head's mix before the output projection |
| Zero | [Clear a residual](experiments/zero.json) | The 64 channels entering a block |
| Add | [Perturb one channel](experiments/add.json) | A specified vector at a chosen head |
| Replace | [Borrow a grouped value](experiments/group-replacement.json) | A verified donor vector shared by two query heads |

### Optional: build the dynamics instrument

DYN-001B is a separate, opt-in build. It also needs PyTorch on CPU and the
MPFR, GMP and OpenSSL development headers. After `make fetch`:

```sh
scripts/cpu make build/fp64.so
scripts/cpu make -f metrology/Makefile build/oracle
scripts/cpu make -f dynamics/Makefile all build/dyn-wire-test build/dyn-tangent-test
scripts/cpu python -m unittest discover -s dynamics -t .
```

This runs the development tests on synthetic values and the retired input. It
records no measurement archive and yields no scientific result. The original
measurement archives are private. The [dynamics instructions](dynamics/README.md)
explain how to record and recheck your own.

[Reproducibility](docs/REPRODUCIBILITY.md) covers the Phase I regression tests,
the historical discrepancies, the full C1 procedure and read-only
verification of retained evidence.

## Method

**Two questions, kept apart.** Matching a named implementation and
approximating the mathematical function are different properties. The founding
[Protocol v1](docs/PROTOCOL.md) required strict FP32 to do both: equal upstream
C bit for bit and stay within fixed limits of an FP64 evaluation. The upstream
implementation itself falls outside those limits on longer inputs
([six witnesses](results/witnesses.json)), so no faithful FP32 engine could pass.
The verdict is FAIL and it was not relaxed. The later
[C1 protocol](docs/001C-PROTOCOL.md) answers the questions separately. Strict
FP32 is compared with R1 for identity, and the binary64 paths are compared
with one another and with MPFR for accuracy.

![Largest absolute logit difference from R2 on the 162 unedited C1 trajectories: strict FP32 2.469e-4, Phase64 7.047e-5, native FP64 1.246e-13, inside the frozen 5e-12 limit](docs/assets/numerical-resolution.svg)

**What the numbers mean.** On the C1 panel, the largest logit difference
between native FP64 and R2 was 1.2457 × 10⁻¹³. For strict FP32 it was
2.4689 × 10⁻⁴, about nine orders of magnitude larger. Both FP64 and R2 lie within
2.4 × 10⁻¹³ of the 200-bit evaluator on the logits of the 118 scheduled
trajectories, so their disagreement is at the scale of binary64 rounding.
These are observed maxima on one finite panel of correlated computations.
They are not error bounds, not independent samples and not a qualification of
other inputs, builds or models.

**Frozen before measured.** The C1 limits were fixed on a separate calibration
split, sealed with the exact inputs, binaries and analysis, and then applied to a
single confirmation run. There was no rerun, exclusion or threshold change after
the outcome was seen. Equality at a limit passes; one exceedance fails.

**Engineering readiness is not scientific acceptance.** Three separate local
suites pass at the current baseline: 29 core tests, 37 metrology tests and
95 dynamics tests. The closure audit also ran the dynamics suite itself. These
tests check the engineering contract, not scientific claims, and none of them
runs in hosted CI. The only hosted workflow is an informational
[AEL](docs/AEL-001.md) structural check, which performs no numerical
validation. It reported 37 diagnostics at the Phase I baseline and 53 on the
DYN-001B pull request, where the new files have no declared owner. Scientific
claims rest on their protocols and evidence. The independent reviews so far
were model-led, used the same workstation and evidence, and are not external
human peer review ([review history](docs/RESEARCH-STATUS.md#review-history)).

**Evidence has levels.** A recorded claim, an intact archive, a reconciled
repeat receipt, a direct recomputation from retained arrays and a fresh
reproduction establish successively more. A verifier exit code of 0 says
that a check passed in its declared scope, not that the strongest level was
reached ([evidence assurance](docs/REPRODUCIBILITY.md#5-read-only-verification-of-retained-evidence)).

## Research direction

| Phase | Subject | Status |
|---|---|---|
| I | Computational anatomy: observation, intervention, replay, numerical metrology | Integrated experimental baseline |
| II | Discrete computational dynamics: tangents, perturbation propagation, conditioning | Engineering instrument integrated and accepted (READY). Protocol not frozen; calibration and confirmation not authorised; scientific qualification not established |
| III | Experimental computational substrates | Conditional on Phase II's scientific outcome |
| IV | Continuous computational dynamics | Exploratory |
| V | A Dynamics Laboratory for interactive measurement | Long-term aspiration |

Each phase depends on what the previous one establishes, and none is assured to succeed.
The [roadmap](ROADMAP.md) states the questions, prerequisites and what would count as evidence.

## Documentation

| Read | For |
|---|---|
| [Research status](docs/RESEARCH-STATUS.md) | All current dispositions, scope, evidence and review history |
| [Reproducibility](docs/REPRODUCIBILITY.md) | Environments, tests, historical results, C1 procedure, verification |
| [Roadmap](ROADMAP.md) | Conditional research phases |
| [Trace contract](docs/TRACE.md) | Requests, the 22 sites, interventions and the on-disk format |
| [Design decisions](docs/DECISIONS.md) | Why C, why one model, how the references differ |
| [Protocol v1](docs/PROTOCOL.md) · [001A report](docs/REPORT.md) · [Original acceptance matrix](docs/ACCEPTANCE.md) | The founding experiment, preserved as recorded |
| [001B review](docs/001B-RECEIPT.md) · [C1 protocol](docs/001C-PROTOCOL.md) · [001D audit](docs/001D.md) | Independent review and the prospective confirmation |
| [001E](docs/001E.md) · [001E-R2](docs/001E-R2.md) · [001F](docs/001F.md) | Verifier remediation and integration records |
| [DYN-001A design](docs/DYN-001A.md) · [Draft protocol](docs/DYN-001-PROTOCOL-DRAFT.md) | What Phase II proposes to measure, and the unfrozen plan for doing so |
| [Dynamics instructions](dynamics/README.md) · [Archive schema](dynamics/schema.md) | Building, recording and rechecking with the current instrument |
| [DYN-001B report](docs/NOETOME-DYN-001B-REPORT.md) | The original development measurement, preserved as written before the audits |
| [Curvature](docs/CURVATURE.md) · [Phase control](docs/PHASE-CONTROL.md) · [Native trial](docs/NATIVE.md) · [Performance](docs/PERFORMANCE.md) | Supporting studies |

Weights, generated binaries, raw traces and audit workspaces stay outside Git.
The repository contains the fixtures, locks, compact results and scripts
needed to rerun the experiments. [What is public](docs/REPRODUCIBILITY.md#evidence-availability) is listed in detail.

## Citation and licence

To cite the software, use [`CITATION.cff`](CITATION.cff), which GitHub also
offers under “Cite this repository”. To cite a specific result, name the
experiment and the commit that records it, for example the C1 confirmation in
[`docs/001D.md` at `06a92be`](https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/001D.md).

Noetome is licensed under [Apache 2.0](LICENSE). The vendored upstream files
retain their [MIT licence](reference/upstream/LICENSE). The model weights are
fetched from their [pinned Hub revision](reference/weights.lock.json) and are not
redistributed here.
