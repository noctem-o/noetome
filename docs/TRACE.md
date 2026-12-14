# Measurement contract · noetome.run.v2

## Input

`scripts/cpu python -m noetome --tokens IDS.json [--request PLAN.json] --out NEW`
defaults to strict. Use `--profile strict`, `--profile phase64` (diagnostic) or
`--profile fp64` (native binary64). `--model` accepts another path to the exact same
checkpoint. Supply a JSON array with 1–512 integer token IDs in 0–511. BOS is
ID 1 if present. No automatic insertion, padding, shifting, truncation or
tokenization. Booleans, decimal IDs, duplicate object keys and nonfinite numbers
are invalid. Indices start at zero. Labels such as `pilot-3` are descriptive,
the ID array determines the experiment.

The plan is a closed object. All top-level fields are optional.

| Field | Meaning and default |
|---|---|
| `fixture` | String label, absent by default |
| `seed` | Unsigned integer below 2⁶⁴, recorded only. No sampling |
| `readout` | Exactly `position` and `logit_ids`, a valid row and 1–512 distinct valid IDs in order. Defaults to all logits on the last row |
| `trace` | `"none"` by default, `"full"` or a selection below |
| `edit` | At most one write in the fresh trajectory |
| `continuation` | Must be false. No session is exported |

[Baseline](../experiments/baseline.json) and [removal](../experiments/removal.json)
are a matched pair on [the fourth array](../tests/fixtures/pilot-3.json).

```json
{
  "fixture": "pilot-3",
  "trace": {"sites": ["attention.mix.before_O"], "position": 20, "layer": 0, "head": 3},
  "edit": {"site": "attention.mix.before_O", "layer": 0, "position": 20,
           "head": 3, "operation": "scale", "factor": 0.0},
  "readout": {"position": 20, "logit_ids": [346, 385]},
  "continuation": false
}
```

## Sites and axes

Every leading position refers to the current query or write. T is the exact
input length. L ranges over five blocks, H over eight query heads, G over four
groups. The final axis is a channel unless marked key. Widths below are full.
Selections retain singleton axes. There are 22 stored sites.

| Event | Name | Shape | Boundary |
|---:|---|---|---|
| 0 | `embedding` | T × 64 | Lookup before any change |
| 1 | `residual.pre` | T × L × 64 | After any pre-block write, input to attention RMS |
| 2 | `attention.rms.output` | T × L × 64 | Normalized and scaled |
| 3 | `attention.q` | T × L × H × 8 | Query before rotation |
| 4 | `attention.k` | T × L × G × 8 | Key before rotation |
| 5 | `attention.v` | T × L × G × 8 | Value cache write including any edit |
| 6 | `attention.q.rotated` | T × L × H × 8 | Rotated query |
| 7 | `attention.k.rotated` | T × L × G × 8 | Rotated cache key |
| 8 | `attention.scores` | T × L × H × T | Dot / √8, causal keys |
| 9 | `attention.probabilities` | T × L × H × T | Softmax over causal keys |
| 10 | `attention.mix.before_O` | T × L × H × 8 | One mixed head, after any edit |
| 11 | `attention.output` | T × L × 64 | O projection before skip |
| 12 | `residual.attention` | T × L × 64 | After attention skip |
| 13 | `ffn.rms.input` | T × L × 64 | Immediate second RMS input |
| 14 | `ffn.rms.output` | T × L × 64 | Normalized and scaled |
| 15, 16 | `ffn.w1`, `ffn.w3` | T × L × 172 each | Both projections before activation |
| 17 | `ffn.product` | T × L × 172 | SiLU(W1) times W3 |
| 18 | `ffn.w2` | T × L × 64 | Down projection before skip |
| 19 | `residual.post` | T × L × 64 | After feed-forward skip |
| 20 | `final.rms` | T × 64 | Final normalized stream |
| 21 | `logits` | T × 512 | Tied output in token ID order |

The aliases `attention.rms.input` and `final.rms.input` point to `residual.pre`
and `residual.post` at L=4 respectively when available. They add no measured
bytes. Request their sources in the selector. `logits` is always saved in full.

A selection has a nonempty distinct list `sites` from 0–20 by **name** and
optional exact integer `position`, `layer`, `head` and `group`. Missing filters
mean all. Each filter applies only to sites possessing its axis. It must apply
to at least one requested site. Group g serves heads 2g and 2g+1. Selecting a
group does not filter an accompanying head axis. A score or probability row
at original position t has measured keys [0,t+1). The rest is structural
positive zero in the dense output. No future key was scored. Exclude these
tails from measurements even for a single selected position.

## Intervention

Specify exactly `site`, `layer`, `position`, `operation` and the required owner
and operand fields below. The target position may not exceed the readout position.

| Site | Owner | Width and effects |
|---|---|---|
| `residual.pre` | None | 64, before the first RMS of that block |
| `attention.mix.before_O` | `head` | 8, after mixing and before O |
| `attention.v` | `group` | 8, both consuming heads read the new cache value from this position onward |

| Operation | Operand |
|---|---|
| [zero](../experiments/zero.json) | No argument, writes positive zero |
| [scale](../experiments/removal.json) | `factor`, one finite scalar |
| [add](../experiments/add.json) | `vector`, exactly the target width |
| [replace](../experiments/group-replacement.json) | `donor`, the identity below |

Inputs to add and scale must be finite and within the profile range. They
are parsed through Python numbers and converted to binary64, then to binary32
for strict and Phase64. This is part of the treatment definition. Zeroing and
multiplying by zero can produce different zero sign bits. Operands that cause
internal FP overflow, division by zero or invalid arithmetic abort the run.

For replacement, donor tokens and position specify a new, unedited calculation
on the same checkpoint, profile, site, layer and owner. Donor position must be
valid in its own sequence and no later than the write. For strict, keep the
legacy identity. For either other profile include a `profile` field matching
the receiving profile. The `dtype` is `"<f4"` except for FP64 (`"<f8"`),
`shape` is `[8]` or `[64]` and `sha256` identifies the exact expected bytes. The
resolver checks that the snapshot owns immutable bytes and copies them into the
edit. The post-write comparison checks the operand and output again. To prepare
a new donor, run the following at the project root after building.

```sh
scripts/cpu python - <<'PY'
import json
from noetome.engine import Engine
from noetome.experiment import donor_value
target = dict(site="attention.v", layer=0, position=10, group=3)
identity, _ = donor_value(Engine(), target, [1], 0)
print(json.dumps(identity))
PY
```

## On disk

Use a fresh destination. A completed directory contains `manifest.json`, renamed
into place last. An interrupted or rejected request can leave an incomplete
directory. Treat it as unusable, and choose a different name for the next run.
The manifest records checkpoint and Hub revision, literal IDs and request, seed,
backend and binary hash, host, phase digest, ordered donor parents, readout,
selection, discarded state, aliases, timing and process peak in KiB. Only a
donor creates an imported parent. A scale, add or zero edit starts from a fresh
evaluation. `execution` records C entry and exit FP status, elapsed kernel time,
packed byte count and ordered event-header hash. Captured exit flags precede
restoration of the caller environment. Timing and FP sticky flags may vary.

Version 2 adds scalar dtype, diagnostic status, compiler command and build
inputs, Python source and promoted weight hashes. Use `make -B all` for fresh
build receipts. The host includes available CPU flags, affinity, load, mapped
libm identity, configured thread variables, task count samples and a null
executing thread count when unmeasured. The C engine checks nearest-even
rounding, gradual underflow and on x86 the MXCSR controls. See entry and
exit `rounding`, `mxcsr`, `ftz`, `daz` and exception flags. Use the original
source and binary revision for historical v1 manifests.

Each `tensors` entry gives a relative filename, little-endian binary32 or
binary64 type (`.f32` or `.f64` respectively),
C-order shape, axis names, strides in bytes, SHA-256, stage and half-open
`valid_intervals` in original coordinates. `key_domain` further restricts key
rows. `after write` denotes the site after the write opportunity. Only the exact
coordinate in `request.edit` is written. `edit.before` and `edit.after` are
separate measured vectors with individual hashes even in logits-only mode.
A selected site need not include the edit location. Arrays are measured, except
for the declared structural tails. The algebraic predictions and diagnostic
reconstructions are kept in separate tables.

```python
import json
from pathlib import Path
import numpy as np
root = Path("evidence/final/removal")
m = json.loads((root / "manifest.json").read_text())
e = m["tensors"]["attention.mix.before_O"]
mix = np.fromfile(root / e["file"], dtype=e["dtype"]).reshape(e["shape"])
print(mix[0, 0, 0], e["valid_intervals"])
```

`numerical_sha256` covers saved forward arrays, always including logits. For
each ascending site name, append UTF-8 `name|dtype.str|shape|` using Python's
tuple spelling of shape, then contiguous C-order bytes. Before/after vectors
are separately hashed. Metadata, wall times and labels stay outside the numerical
hash. Compare like selections. `scripts/check_run.py DIR` regenerates the request,
compares stable fields and checks the stored tensor bytes. It does not certify
historical timing or authenticate the operator.

## Internal recording

R1 and R3 copy events before buffer reuse. An internal record is five little-endian
signed 32-bit integers (position, layer, site number, unit, count) followed by
`count` working-precision values (always FP32 for R1). −1 indicates a global layer or an unsplit vector. For each
token, emit embedding, then layers in order with sites 1–7, sites 8–10 **per
head**, then 11–19. Finish with 20–21. Keys and queries are normally flattened
over all owners for the projection events. A filtered vector names its owner.
Rows of scores and probabilities store only t+1 keys. The reader validates every
header and the end of the stream against the selection. This is a private tape
format. Use the indexed dense files for analysis.
