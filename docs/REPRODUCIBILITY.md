# Reproducibility

Noetome's results can be checked at several depths, and each takes a different
amount of effort and establishes a different thing. This guide separates five:

| | Procedure | Establishes | Cost on the recorded workstation |
|---|---|---|---|
| 1 | [Demonstration](#1-demonstration) | The engine builds and reproduces a documented measurement | Minutes |
| 2 | [Engineering regression tests](#2-engineering-regression-tests) | The software meets its engineering contract | Under a minute after building |
| 3 | [Historical discrepancies](#3-historical-discrepancies) | The recorded Protocol v1 failures are real and come from upstream arithmetic | Seconds to about ten minutes |
| 4 | [Full numerical confirmation](#4-full-numerical-confirmation) | The C1 procedure, end to end | About 1.5 h plus a 19 min repeat, 21 GB of disk |
| 5 | [Read-only verification](#5-read-only-verification-of-retained-evidence) | What a retained archive does and does not support | Depends on the archive |

Commands are run from the repository root. Paths are relative to it. Anything
written under `evidence/`, `build/` or `data/` is ignored by Git.

## Environment

The [recorded toolchain](../results/toolchain.txt) is the environment the
results were produced in. Other versions may work but have not been qualified.

| Component | Recorded version | Needed for |
|---|---|---|
| Linux x86-64, glibc | 7.3.8, 2.44 | Everything. The MXCSR and rounding checks are x86 specific |
| GCC, GNU Make, patch | 16.2.1, 4.4.1, 2.8.1 | Building |
| Python, NumPy | 3.14.10, 2.5.5 | Everything |
| PyTorch (CPU) | 2.15.0 | Weight audit, R2, regression tests, C1 |
| curl, coreutils, util-linux (`taskset`) | 8.24.0, 9.12, 2.42.4 | Fetching, pinning |
| MPFR, GMP | 4.2.2, 6.3.0 (used during this documentation check) | `build/oracle` and the metrology tests |
| sentencepiece | 0.2.3 | C1 input generation and the metrology tests |

sentencepiece is not used at inference: Noetome always takes explicit token IDs.
The metrology code imports it to derive the C1 inputs from text. If it is not
installed system-wide, put it in a virtual environment or a separate target
directory and add that directory to `PYTHONPATH`:

```sh
python -m venv --system-site-packages .venv
.venv/bin/pip install sentencepiece==0.2.3
. .venv/bin/activate
```

**Pinning.** [`scripts/cpu`](../scripts/cpu) runs its command on one logical
CPU through `taskset` and sets the OpenMP, BLAS, MKL and PyTorch thread counts
to 1. The default CPU is 2. Choose another with `NOETOME_CPU=5 scripts/cpu …`.
The engine is single-threaded and deterministic regardless of pinning;
pinning makes timing comparable and keeps library threads from changing
summation order in the Python references.

**Locked inputs.** `make fetch` downloads four files, from the pinned
Hugging Face revision for the checkpoint and the pinned upstream commit for
the tokenizer, and checks each against
[`reference/weights.lock.json`](../reference/weights.lock.json). Verified local
copies are reused; a mismatch is reported and never overwritten. C1 also needs
the TinyStories validation text (SHA-256 `94e43181…cb38b4`), fetched by
`python -m metrology.fetch`. The upstream C sources are vendored and checked by
`sha256sum -c reference/upstream.sha256`.

## 1. Demonstration

The [README quick start](../README.md#quick-start) builds the engine and repeats
the pilot head-removal measurement in strict FP32 and native FP64:

| Quantity | Strict FP32 | Native FP64 |
|---|---:|---:|
| Baseline margin, logit 346 − logit 385 | +0.55490303 | +0.55490093 |
| Effect of removing head 3, block 0 | +0.08267975 | +0.08268494 |

`scripts/check_run.py` then regenerates each run's request and confirms the
stored tensor bytes. The 101-dose [curve](../results/curve.csv) and the
[step study](../results/steps.csv) behind the README figure come from
`scripts/cpu python experiments/curve.py evidence/curve`, described in the
[001A report](REPORT.md#a-and-c--local-versus-finite-effect).

## 2. Engineering regression tests

```sh
scripts/cpu make test
scripts/cpu make -f metrology/Makefile build/oracle
scripts/cpu make build/suffix.so
scripts/cpu python -m unittest metrology.test_remediation metrology.test_metrics \
  metrology.test_oracle metrology.test_lab
```

The first suite has 29 tests; the four metrology modules have 37 together (22,
4, 4 and 7). The metrology tests need `build/oracle` and `build/suffix.so` to
exist, because they record the hashes of every evaluator. Without them, six
fail with `FileNotFoundError`. Optional sanitiser builds are `make sanitize
sanitize-suffix`.

These tests check parsing, manifests, interventions, verifier exit semantics,
reporting and tamper detection. They are the engineering gate, and passing them
supports no numerical or scientific claim. No hosted CI runs them; the only
hosted workflow is the informational [AEL check](AEL-001.md).

To check that a rebuild reproduces the sealed binaries, compare
`sha256sum build/libnoetome.so build/fp64.so build/phase64.so build/r1
build/r1-trace build/oracle build/suffix.so` with the `identity.build` entries in
[`results/001c/seal.json`](../results/001c/seal.json). They are identical only
with the recorded compiler and flags.

## 3. Historical discrepancies

Three procedures reproduce the founding results, including the failures.

```sh
scripts/cpu python scripts/witnesses.py
```

recomputes the six Protocol v1 breaches recorded in
[`results/witnesses.json`](../results/witnesses.json) with R1 alone. That
shows they come from upstream binary32 arithmetic, not from Noetome. It
takes about 20 seconds. Exit 0 means every recorded value was reproduced; the
breaches themselves are still breaches.

```sh
scripts/cpu python experiments/stale.py evidence/stale
```

repeats the checked-replay control in about ten seconds. It compares 480
branches with fresh recomputation (all bit-identical in strict FP32), probes
stale state in the 384 eligible cases and checks 96 final-layer controls. The
[001A report](REPORT.md#b--counterfactual-replay) gives the expected counts.

```sh
scripts/cpu python scripts/suite.py evidence/suite
```

repeats the entire 001A portable suite. It takes about ten minutes and exits 1,
recording `portable: FAIL` together with the passing controls. That exit is
the expected outcome. The [001B guide](001B.md) describes the individual steps
and the challenge sets.

`metrology.history`, `metrology.pilot` and `metrology.cli` rerun the 001B
challenges, the pilot with MPFR and the CLI controls inside the metrology
framework. Each takes an output directory that must not yet exist.

## 4. Full numerical confirmation

The C1 confirmation was allocated **once**, at the sealed commit, under the
[frozen protocol](001C-PROTOCOL.md). Running the procedure again repeats the
method, but it is not a second prospective confirmation and cannot replace
the original. The steps below were inspected for this guide, not executed.

```sh
scripts/cpu python -m metrology.fetch
scripts/cpu make -B all build/suffix.so
scripts/cpu make -B -f metrology/Makefile build/oracle
scripts/cpu python -m metrology.run confirmation evidence/c1
scripts/cpu python -m metrology.repeat evidence/c1 evidence/c1-repeat
scripts/cpu python -m metrology.recheck evidence/c1 --repeat evidence/c1-repeat/summary.json > evidence/c1-recheck.json
scripts/cpu python -m metrology.report evidence/c1 evidence/c1-report evidence/c1-recheck.json
```

- `metrology.run` refuses to start unless the working tree matches the seal: the
  code anchor, the calibration record and the SHA-256 of every binary. On a
  different compiler, library or host it stops with `profile or artifact
  mismatch before generation`. That is deliberate.
- The protocol's `--replication` mode is intended for later reproductions on
  another build. At the current baseline it cannot start, because it compares
  against `results/001c/confirmation/summary.json` and that summary is not in Git.
- The run enforces a three-hour panel budget, 6 GiB peak memory and 10 GiB
  free disk at every branch boundary. The original took 5,204 s on one core,
  with a 2.57 GiB peak and an archive of about 21 GB.
- `metrology.repeat` launches ten fresh processes, each recomputing a sample of
  trajectories and writing a receipt. The original took 18 min 52 s.

## 5. Read-only verification of retained evidence

`metrology.recheck` verifies an archive without running the model. It
recomputes every comparison it can from the retained arrays. It also checks
the remaining records for consistency, and with `--repeat` it reconciles the
ten per-process receipts against the archive.

```sh
python -m metrology.recheck evidence/c1 --repeat evidence/c1-repeat/summary.json
python -m metrology.recheck evidence/c1 --census
```

| Exit | Meaning |
|---:|---|
| 0 | Every required check passed within the declared scope |
| 1 | A measured numerical FAIL |
| 2 | An operational or internal error: wrong arguments, missing files, an unexpected exception |
| 3 | BLOCKED or incomplete: an interrupted run, a missing branch, an omitted array that a claim depends on |
| 4 | Integrity error: a hash, digest, schema or receipt contradiction, or malformed evidence |

`--census` lists the state of every branch, including interrupted runs, and
does no numerical verification; its report says so (`inventory_only_non_numerical`).
The codes 0–4 follow the corrections in [001E-R2](001E-R2.md) and
[001F](001F.md).

### Why exit 0 is not the strongest assurance

Exit 0 means the verifier found nothing wrong *with what the archive
contains*. It does not mean every claim was established at the deepest level.

| Level | Meaning | Example in C1 |
|---|---|---|
| Recorded | The producer reported the value | Aggregates in a committed summary |
| Integrity-checked | Hashes, schemas and internal arithmetic agree | All 5,874 branch-site records |
| Receipt-reconciled | Independent per-process receipts agree with the records | 3,633 repeat digests across 10 processes |
| Reconstructed | Recomputed directly from retained arrays | 2,745 branch-site combinations |
| Reproduced | Obtained again by a fresh, independent execution | The repeat's recomputed trajectories, and earlier audits on the same workstation |

To save storage, the C1 archive keeps every site only for the 118 MPFR
trajectories. For the other 149 it keeps logits alone, so 3,129 branch-site
combinations can be checked for consistency but not reconstructed. Of the 3,633
receipt digests, 1,547 match records that were themselves rederived from arrays.
The other 2,086 belong to logits-only trajectories. For those, the evidence
establishes agreement between record and receipt, not reconstruction of the
omitted arrays. The verifier reports each tier separately in its output
(`assurance_level`), and the [research status](RESEARCH-STATUS.md#evidence-and-its-limits)
states which tier each disposition reached.

Nothing in this chain is a cryptographic proof that a computation was executed.
Hashes show that files are unchanged since they were hashed, and receipts show
that independent processes agreed with one another on the same workstation.

## Evidence availability

| In Git | Fetched and verified | Regenerated locally | Private, not published |
|---|---|---|---|
| Source, profiles, references, fixtures and locks | Checkpoint, tokenizer and weights from the pinned revisions | All binaries in `build/` | The founding study's original archive, which was never available |
| Frozen protocols, seal and calibration record | TinyStories validation text | Run directories and traces | 001A run directories and the native guest evidence |
| Reports, compact results and audit receipts | | C1 inputs, archive and repeat receipts | The C1 archive of about 21 GB, repeat receipts and recheck output |
| Figures and the scripts that produce them | | Figures in `docs/assets/` | Reviewers' private workspaces and challenge fixtures |

Private material stays on the research workstation. Statements in this
repository that depend on it are identified as such, and none of it is
implied to be publicly available.

## Figures

The data figures in `docs/assets/` are generated from committed results by a
standard-library script and checked against their sources:

```sh
python docs/figures/generate.py          # rewrite the figures
python docs/figures/generate.py --check  # exit 1 if any figure is stale
```

[`docs/figures/README.md`](figures/README.md) lists the source, revision and
transformations for each figure.
