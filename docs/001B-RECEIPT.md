# Completed 001B review and 001C starting point

The [original handoff](001B.md) and [author matrix](ACCEPTANCE.md) predate the
independent review. Neon reviewed the [PR 1 merge](https://github.com/noctem-o/noetome/commit/d32e71eb7c89fc22ecd64aa914171a57b49fa29d).
Its recommendation was bounded research use. **Protocol v1 portable reference
FAIL** still applies. The founding study archive remains **BLOCKED**. The 001A
reconstruction, including eight recovered token arrays, is a different record.

| Question | 001A author | Independent 001B |
|---|---|---|
| R1/R3 all 22 sites, plain/traced logits | PASS, 97 sequences and separate 16 | PASS, also 48 additional strings |
| Frozen primary distances | FAIL, boundary 24/25 and replication 31/32, pilots 8/8 and first confirmation 32/32 | FAIL, same two witnesses |
| Supplementary strict phase study | FAIL, four further breaches in 16 | FAIL, same four |
| Full interventions and checked readout-only V replay | PASS, 48/48 and 480/480 | PASS, 384 stale divergences and 96 final-block controls. Also 24 rejections and four no-effect checks |
| Pilot 3 negative slope and positive endpoint | Observed, affine residual rival excluded | Corroborated with FP64 autograd, including positive second derivative |
| CLI thread provenance | Reported one unconditionally | FAIL, even outside the pinned launcher |
| New long probes and MPFR | UNTESTED | See below |
| Natural mechanism, speedup, general continuation | UNTESTED | UNTESTED |

## What was measured

[Compact receipt and SHA-256 identities](../results/001c/foundation.json).
On six selected coordinates only, the maximum difference between R2 and the
auditor's MPFR200 result rounded to binary64 was 4.94674e−14. Comparing
binary64 R2 to the printed MPFR decimals instead gives 4.94668e−14. All six
excesses survive. Neither figure bounds the rest of the trajectory. The
[public witness values](../results/witnesses.json) remain unchanged.

| Neon 512-ID challenge | Strict failing strings | Failing entries | Phase64 failing entries | Lower Phase64 logit RMS |
|---|---:|---:|---:|---:|
| Uniform | 8/32 | 13 | 0 | 32/32 |
| Structured probes | 5/16 | 240 | 1 | 13/16 |

Of 253 strict breaches, 237 occurred on four BOS-prefixed random draws
from the pilot vocabulary. These probes cannot distinguish word order from
token frequency. Phase64 also exceeded the final RMS allowance at [398,24]
on the second such draw and worsened RMS on three other probes. Duplicate
boundaries such as attention residual and FFN input count as two sites.
Entries are dependent.

To reconstruct the probes use NumPy 2.5.5 Generator(PCG64) with default int64.
Seed 2026121401 supplies 32 successive arrays of 512 uniform integers in
[0,512). Seed 2026121402 supplies, in order, four 511-index draws into the
sorted unique pilot IDs (prepend 1), four motifs of 3, 5, 7, 13 uniform IDs
cycled to 512, then fixed strings of 0, 1, 256, 346 (no draws), then four
pairs from choice(512, 2, replace=False) tiled 256 times. Hash concatenated
little-endian int32 IDs per split. Apply the original site allowances to every
entry. These are historical probes.

## Author reconciliation on 14 December 2026

001C checked the archived 001A manifest (1,568 files), the extracted handoff
(109), 001B (44) and the separate Sol AEL audit manifest (939). The latter
audit reproduced the portable failure at the PR 2 head. AEL remains optional
research only. The counts cover indexed files only. Hashes identify copies,
without authenticating authorship. Private records stay outside Git.

Using the base version of scripts/crosscheck.py against the 001A reproduction,
the first run and both audits agreed on the checked digests, controls and
reported metrics. We also reconciled the replay CSV, regenerated 48 ID arrays,
recalculated individual threshold exceedances in the audit ledger and checked
the six printed MPFR values. This reconciles prior measurements. The author
did not independently audit 001C.

The [PR 2 merge](https://github.com/noctem-o/noetome/commit/c627cfb4ab4a458e67d3d1e4f56df48edbc59a9c)
descends from PR 1. No changes in src, noetome, reference, experiments, scripts,
tests, results or native. Makefile appends an AEL variable and three optional
targets with no incoming edge from the numerical build. Clean exports of both
merges and the 001A archive matched byte for byte on all ten listed build
products (GCC 16.2.1, Clang 23.1.7, glibc 2.44, Ryzen 5800X3D). Rebuild each
export with the following command.

```sh
scripts/cpu make -f Makefile -f experiments/profiles.mk all build/suffix.so build/reverse.so build/test.so diagnostics
sha256sum build/*
```

At the frozen base on CPU 2, make fetch and scripts/audit.py verified the four
locked files, signed header, 47 learned arrays totalling 260,032 scalars,
tied output and 4,096 unused legacy floats. scripts/witnesses.py reproduced
all six conflicts with only the R1 builds present. The 21 original tests,
three sanitizer programs and all five README CLI requests with check_run.py
passed. The new thread record samples process tasks around inference, keeps
configured thread variables separate and leaves actual executing threads
unknown. With OMP_NUM_THREADS=3, one task was seen at both samples and
the baseline digest was unchanged. Nothing here generalizes across libm or
compiler versions.
