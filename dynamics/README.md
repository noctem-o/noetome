# NOETOME-DYN-001B · development instrument

Use this opt-in directory with the [reviewed handoff](../docs/DYN-001B-HANDOFF.md).
It measures **one retired development input** with a basis direction, a
second signed direction and a zero control. The [protocol](../docs/DYN-001-PROTOCOL-DRAFT.md)
is a draft. There is no panel or scientific decision entry point.

## Recheck existing evidence first

From a Git checkout with the source commit and its parent available, set
`DYN_ARCHIVE` to the extracted directory containing `index.json` and
`DYN_PIN` to the separately published SHA-256 of that file. Use the
recorded host profile for bitwise coefficient checks. This command needs
only Git and Python's standard library. It never loads model weights or
a worker. Save verification output **outside** the archive.

```sh
scripts/cpu python -S -m dynamics.recheck "$DYN_ARCHIVE" --expect "$DYN_PIN" --scope inventory
scripts/cpu python -S -m dynamics.recheck "$DYN_ARCHIVE" --expect "$DYN_PIN" --scope engineering
```

Inventory checks the planned calls, source and build records, byte and
shape contracts, receipt coverage and presence of the analysis. Engineering
also reconstructs exact arrays and summaries for **both** executions.
It checks arithmetic status, writes, causal zeros, additional A coefficients,
duplicate sites, same-path identity and structural contradictions. Report
the two exits independently. An archive cannot prove its own execution.
A replay of the saved arithmetic does not reconstruct the AD graph from
weights. The source check requires a full local Git object history, with
lazy fetching disabled. A pin from the directory under test is insufficient
for custody.

A single scope is required. Exit 0 means success only in that scope, 1 a
measured contradiction, 2 usage or operational error, 3 incomplete or
blocked, and 4 an integrity error. The [dependency rules](../docs/DYN-001B-HANDOFF.md#entry-checks-and-stop-line)
apply. Even a complete development archive cannot provide a qualification
seal. The CLI recognises reserved names solely to withhold those decisions.

## Reproduce the development measurement

Use a clean checkout at the **measured source revision** for an exact
rebuild. Run from the repository root on Linux x86-64 glibc, little-endian,
with GCC, Git, make, MPFR, GMP, OpenSSL development headers, Python,
NumPy and PyTorch with `torch.func` available. Use the report's versions
for direct comparison. Use writable private scratch outside Git. The
commands assume CPU 2 is available, nearest-even, masked exceptions,
gradual underflow and the repository CPU wrapper. No GPU computation.

```sh
umask 077
export PYTHONDONTWRITEBYTECODE=1
make fetch
sha256sum -c reference/upstream.sha256
scripts/cpu make build/fp64.so
scripts/cpu make -f metrology/Makefile build/oracle
scripts/cpu make -f dynamics/Makefile all build/dyn-wire-test build/dyn-tangent-test
scripts/cpu python -m unittest discover -s dynamics -t . -v
```

The test executables exercise only the wire and local arithmetic. The
legacy oracle is used for export parity. The tests use synthetic values
and the locked development case. For the existing regression suites see
[reproducibility](../docs/REPRODUCIBILITY.md). No global installs or
default build changes are needed.

Set `DYN_NEW` to a **nonexistent** directory in a private parent. Each
execution includes the protected native plain/full capture N, its offline
companion A, sequence AD B, and 117 distinct MPFR calls C. The runner
schedules both executions at the outset. It takes no case parameters.
Allow several GiB of scratch space, more for copies. A failed or
interrupted attempt must be retained. There is no resume or retry mode.

```sh
scripts/cpu python -m dynamics.run "$DYN_NEW"
```

This reports the index pin and recording status. Retain that pin outside
the directory and run both rechecks above against the new archive. Compare
numerical digests by branch key only after rechecking complete receipts.
PIDs, timestamps and compiler identities have separate evidence fields.
Changes of toolchain or library are portability observations.

The [fault plan](challenge.py) operates on separate private copies. Use a
new `DYN_FAULTS` directory. It records the expected detection reason and
exit before tampering. It checks both, so a crash cannot satisfy a fault
test. Keep this output separate from the original evidence.

```sh
scripts/cpu python -m dynamics.challenge "$DYN_ARCHIVE" "$DYN_FAULTS" --expect "$DYN_PIN"
```

## Inspect the measurements

- [case.json](case.json) fixes the input, readout, literal directions, probe
  and all axes. [schema.md](schema.md) specifies the calls and bytes,
  including [golden examples](golden.json). The requested values and
  native events are checked independently. Worker interfaces are internal.
- [native.py](native.py) uses the existing FP64 engine. [tangent.c](tangent.c)
  reads its authenticated full packet and recomputes primal operations
  locally before trusting their outputs. Its FP64 rules refer to the smooth
  model evaluated along the recorded trajectory. They do not differentiate
  the map between machine bit patterns.
- [ad.py](ad.py) operates on named tensors from the locked PyTorch checkpoint.
  It uses CPU eager float64, full and conditional JVPs and six VJPs. The
  library supplies the differentiation rules. No custom backward, autocast
  or fused attention. The deterministic memory poison fill is disabled.
  [mpfr.c](mpfr.c) extends only a separate copy of the historical primal
  arithmetic. Replaced the donor and intervention dispatcher with one exact
  PRE addition, resized scratch, kept descending reductions and added a
  selectable-precision signed-dyadic stream.
- [analysis.md](analysis.md) describes every derived field. For example
  `analysis/0.json` → `loss` → `AC-e5` → `margin.last` records the first
  execution's signed slope discrepancy. The square of a norm is retained
  exactly. Use `coordinates.json` to locate the reported ordinal. The index
  binds each signed discrepancy file as well. All numerical budgets and
  eligibility decisions remain open.

[run.py](run.py) and [compare.py](compare.py) write evidence.
[recheck.py](recheck.py) and [reconstruct.py](reconstruct.py) implement the
separate reader. These are distinct implementations with a common author,
case specification and host. Independent review is required before any
calibration.

## Runtime inventory only

For a separate CPU initialization snapshot from this revision, run

```sh
scripts/cpu python -m dynamics.provenance
```

This prints the [versioned build extension](schema.md#versioned-build-provenance)
without a model, archive destination or measurement. Compare parsed JSON to
the new manifest's `build.runtime`. Historical v1 records remain linked-only.
The engineering recheck also reports mapped libm coverage for bitwise phase
and sigmoid replay. An unavailable or different image blocks those checks,
while other checks continue.

## Retrospective softmax diagnostics

After checking a stationary private copy with its external pin, run

```sh
scripts/cpu python -m dynamics.diagnostics "$DYN_ARCHIVE" --expect "$DYN_PIN"
```

This separate tool checks the pinned inventory, then uses execution 0.
It reads the original scores and probabilities, replays the ordered A
formula in Python and calls local PyTorch forward AD on B's valid rows.
It reports raw FP64 hex values in valid probability order for constant
directions 1 and 3, nonzero counts, maximum absolute response divided by
the shift, and whether unit replay matched the stored entries. It also
shows signed discrepancies at the two audit-selected saturated-head
coordinates against the saved C384 step-8 central quotient. Subtract
the exact dyadics before display rounding. A zero denominator yields
JSON null. The ratios illustrate cancellation without establishing any
resolution floor. Save stdout separately. No measurement or gate consumes it.
