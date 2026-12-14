![Noetome — An instrument for computational anatomy](docs/assets/noetome-layered-emblem.svg)

<p align="center">
  <a href="#reproduce-the-experiment">Quick start</a> ·
  <a href="docs/TRACE.md">Trace format</a> ·
  <a href="docs/REPORT.md">Research report</a> ·
  <a href="docs/ACCEPTANCE.md">Acceptance matrix</a>
</p>

Noetome is an experimental research system for investigating the internal structure and dynamics of neural computation.

Through direct observation, controlled intervention, deterministic replay and numerical metrology, Noetome aims to make neural computation a measurable and experimentally accessible phenomenon.

Its research extends from the anatomy of frozen neural networks towards perturbation propagation, dynamical systems and alternative computational substrates.

The first instrument targets [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K).
Its 260,032 learned scalars, five blocks and eight query heads are small enough
to inspect in full on a single CPU thread.

> [!IMPORTANT]
> **Research preview · NOETOME-001A**
> The strict engine matched upstream C bit for bit across 97 sequences.
> Two values exceeded the frozen FP64 limits. The portable reference remains
> **unreleased**. [Independent review](docs/001B-RECEIPT.md) confirmed the failure.

## A prediction that changes sign

On the fourth story opening, we gradually remove the contribution of head 3
in block 0 at the final token. We measure the change in the difference between
logits 346 and 385, keeping both IDs fixed.

![The local slope predicts a decrease, but the measured effect crosses zero between 52% and 53% removal](results/response.svg)

At full removal the local slope predicts **−0.11312**. The measured change is
**+0.08268**. Token 346 still wins at every sampled dose. Looking only at the
winning token would have missed the reversal entirely.

[Explore the 101 doses](results/curve.csv) · [Check the derivative](results/steps.csv) · [Test the final normalization explanation](docs/CURVATURE.md)

## Reproduce the experiment

From the repository root on x86-64 Linux, use GCC, GNU Make, patch, curl,
coreutils, taskset, Python and NumPy. The independent weight audit and test
suite also use PyTorch on CPU. See the [tested versions](results/toolchain.txt).

```sh
make fetch
scripts/cpu make all
mkdir -p evidence
run=$(mktemp -d evidence/head.XXXXXXXX)
for request in baseline removal
do
  scripts/cpu python -m noetome \
    --tokens tests/fixtures/pilot-3.json \
    --request "experiments/$request.json" \
    --out "$run/$request"
  scripts/cpu python scripts/check_run.py "$run/$request"
done
```

The launcher pins logical CPU 2. Set `NOETOME_CPU` to an available CPU if
needed. The fetch step verifies the [locked artifacts](reference/weights.lock.json)
and reuses verified local copies. Run the following in the same shell.

```sh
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

On the measured strict FP32 build, the result was

```text
Baseline margin   +0.55490303
Removal effect    +0.08267975
```

The figure uses FP64 for the continuous line. The circles show strict FP32.
The [step study](docs/REPORT.md) explains why small finite differences can
give very different slope estimates in single precision.

## Design your own measurement

Supply 1–512 explicit integer IDs in the range 0–511. Include BOS yourself
when needed. Every request starts a fresh trajectory and returns all 512 logits
at every position. Select any of [22 observation sites](docs/TRACE.md) or save
a full trace.

| Intervention | Example | What changes |
|---|---|---|
| Scale | [Remove one head](experiments/removal.json) | A single head mix before output projection |
| Zero | [Clear a residual](experiments/zero.json) | The 64 channels entering a block |
| Add | [Perturb one channel](experiments/add.json) | A specified vector at a chosen head |
| Replace | [Borrow a grouped value](experiments/group-replacement.json) | A verified donor vector shared by two query heads |

Each run records the exact request, checkpoint and binary identities, tensor
shapes, valid intervals and checksums. The [trace guide](docs/TRACE.md) shows
how to load a tensor and distinguish measured entries from causal padding.

## Challenge the results

Three paths test different properties of the same computation.

| Path | Implementation | Question |
|---|---|---|
| R1 | [Pinned llama2.c](reference/upstream/run.c) with [optional snapshots](reference/trace.patch) | Does observation change upstream output? |
| R2 | [Named archive weights and FP64](reference/fp64.py) | How far does rounded arithmetic move the result? |
| R3 | [Sequential FP32 C](src/core.c) | Can we reproduce upstream and intervene at a precise boundary? |

```sh
scripts/cpu python scripts/audit.py
scripts/cpu make test sanitize sanitize-suffix
scripts/cpu python scripts/witnesses.py
```

The last command checks [six recorded conflicts](results/witnesses.json) using
R1 and R2 alone. Two came from the primary suite and four from a separate
[phase experiment](docs/PHASE-CONTROL.md). A successful reproduction confirms
the discrepancy. The [full suite](docs/001B.md) still exits with status 1 on
this profile.

**Replay offers another test.** All 480 checked branches matched fresh
recomputation. Reusing stale higher-layer state changed the answer in all 384
applicable cases. The other 96 edited the final layer, where no higher cache
exists. [Read the replay study](docs/REPORT.md).

## Research notes

[Design decisions](docs/DECISIONS.md) · [Frozen protocol](docs/PROTOCOL.md) ·
[Measurements](results/measurements.json) · [CPU performance](docs/PERFORMANCE.md) ·
[Isolated native trial](docs/NATIVE.md)

Weights, generated binaries, large traces and offline audit packages stay
outside Git. The repository includes the fixtures, compact measurements and
scripts needed to repeat the experiments.

Noetome is licensed under [Apache 2.0](LICENSE). The vendored upstream files
retain their [MIT license](reference/upstream/LICENSE).
