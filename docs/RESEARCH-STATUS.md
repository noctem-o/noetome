# Research status

This is the maintained summary of what Noetome's evidence currently supports.
It interprets the primary records; it does not replace them. Frozen protocols,
historical reports and committed results remain the authority. Where this page
and a primary record disagree, the record wins, and this page should be corrected.

| | |
|---|---|
| Status as of | 14 December 2026 |
| Integrated scientific baseline | [`06a92be`][base] (`06a92be3c220bfe614cb490b71c733d2b350ad38`), tree `4cf5c81811921000f5d3664c056e3c2373f8a2a1` |
| Documentation base | `8998ce8` (`main`; adds only README and banner changes after the baseline) |
| Independently audited verifier revision | [`aa38167`][r2] (`aa381672d33d19ba5e45106009d0f12690def3fa`) |
| Author-verified final remediation | [`3d07b28`][f] (NOETOME-001F; not separately audited) |
| C1 protocol freeze and seal | [`bcdaf6c`][freeze] (protocol) and [`c08c223`][seal] (seal) |

## Reading this page

**Dispositions.** PASS means observed within the stated scope. FAIL means a
requirement was contradicted. BLOCKED records a missing prerequisite. UNTESTED
means there is no measurement or decision. Different protocols may ask different
questions of the same system. A later PASS does not overwrite an earlier FAIL,
and no historical disposition has been changed on this page.

**Assurance.** Evidence about a measurement can be held at five increasing
levels:

1. **Recorded.** The producer reported it.
2. **Integrity-checked.** Hashes, schemas and internal arithmetic agree.
3. **Receipt-reconciled.** Retained per-process receipts agree with the records.
4. **Reconstructed.** The quantity was recomputed directly from retained arrays.
5. **Reproduced.** A fresh, independent execution obtained it again.

Each row below says which level its evidence reached.

## What can be investigated today

- Run the frozen stories260K transformer on any 1–512 explicit token IDs in
  strict FP32, Phase64 or native FP64, and record any of [22 sites](TRACE.md) at
  every position.
- Apply one controlled write per trajectory (zero, scale, add, replace) at a
  pre-block residual, a single head's mix or a grouped value vector. The run
  records the write's bytes and checks that the prefix is unchanged.
- Compare any trajectory with pinned upstream C (R1), an independent binary64
  path (R2) and, on scheduled runs, a 200- and 256-bit MPFR evaluator.
- Measure intervention effects on fixed logit margins across arithmetic
  profiles, including sign, magnitude and finite-difference behaviour.
- Verify retained archives without inference, with distinct outcomes for
  numerical failure, incomplete evidence and integrity faults.

These are capabilities of an experimental instrument on one model. They are not
evidence about natural mechanisms, other models or language behaviour.

## Scientific dispositions

| # | Question | Disposition | Scope | Assurance | Record |
|---:|---|---|---|---|---|
| 1 | Strict FP32 fidelity to pinned upstream llama2.c (R1) | **PASS** within tested scope | 162/162 C1 inputs and 8 prefix cuts bit-identical; 97 + 16 founding sequences; 48 further strings in 001B | Reproduced (001A, 001B, C1) | [001D §2][d-verdicts] #3; [001A report][report] |
| 2 | Original portable reference, Protocol v1 | **FAIL** | Two mandatory breaches in the founding suite; 3,009 on C1 (1,511 on 90 of 162 unedited strings) | Reproduced | [Acceptance matrix][acceptance]; [001D][d-verdicts] #1 |
| 3 | Phase64 compatibility with Protocol v1 | **FAIL**; diagnostic only | 5 breaches on 4 of 162 unedited C1 strings | Reconstructed | [001D][d-verdicts] #4 |
| 4 | Native FP64 versus R2 | **PASS** within frozen C1 scope | 267 trajectories, 2,883,531,800 valid entries, 0 exceedances; maximum 1.1937 × 10⁻¹² (scores), logits 1.2457 × 10⁻¹³ | Reconstructed where arrays are retained; see [coverage](#evidence-and-its-limits) | [001D][d-verdicts] #5 |
| 5 | Native FP64 versus MPFR200 | **PASS** within scope | 118 trajectories, 1,109,883,700 entries; maximum 1.4212 × 10⁻¹², logits 2.3311 × 10⁻¹³ | Reconstructed | [001D][d-verdicts] #6 |
| 6 | R2 versus MPFR200 | **PASS** within scope | 118 trajectories; maximum 1.2434 × 10⁻¹², logits 2.2453 × 10⁻¹³ | Reconstructed | [001D][d-verdicts] #7 |
| 7 | MPFR200 versus MPFR256 convergence | **PASS** within scope | States ≤ 9.3525 × 10⁻⁵⁷ (limit 10⁻⁴⁸); effects ≤ 4.8846 × 10⁻⁵⁸ | Reconstructed | [001D][d-verdicts] #8 |
| 8 | Complete binary32 intervention-sign recovery | **FAIL** | 53 of 82 FP64-resolved signals recovered in strict and in Phase64; 29 unresolved in binary32 | Reconstructed | [001E §4.1][e-f01]; [001D][d-verdicts] #15 |
| 9 | Jointly resolved and coarse sign agreement | **PASS** within tested scope | 53/53 where both resolve; 48/48 with \|Δ\| > 4 × 10⁻⁵; largest fixed-margin error 1.6493 × 10⁻⁵ ≤ 2 × 10⁻⁵ | Reconstructed | [001D][d-verdicts] #16 |
| 10 | Intervention-effect fidelity in FP64, R2 and MPFR200 | **PASS** within C1 scope | 105/105 effect gates; 7/7 winner changes agree across evaluators | Reconstructed | [001D][d-verdicts] #14 |
| 11 | Historical deterministic replay | **PASS** within scope | 480/480 strict suffix branches bit-identical; 384/384 stale-state controls diverge; 96 final-layer cases have no higher cache | Reproduced (001A, 001B, 001D) | [001A report][replay]; [001D][d-verdicts] #13 |
| 12 | Distribution-dependent error ordering | **PASS** within tested panel | Strict−R2 logit RMS ordered shuffle > story > uniform on 48/48 matched triplets; a non-semantic confound is disclosed | Reconstructed | [001D Phase E][d-e] |
| 13 | Original founding archive | **BLOCKED** | The founding study's scripts and raw archive were not available; 001A is a reconstruction | — | [Acceptance matrix][acceptance]; [001B][b-receipt] |
| 14 | Fresh directly encoded native execution | **BLOCKED** | The isolated 001A guest trial passed its isolation and arithmetic checks with no distinct benefit; a fresh run was not authorised | — | [Native trial][native]; [001D][d-verdicts] #21 |
| 15 | General continuation; continuous computational dynamics | **UNTESTED** | The CLI rejects continuation; no dynamics instrumentation exists | — | [Acceptance matrix][acceptance]; [001D][d-verdicts] #22 |

The 001D audit also recorded seven supporting checks, all **PASS** within C1
scope, by its own numbering ([001D §2][d-verdicts]):

| 001D # | Check | Evidence |
|---:|---|---|
| 2 | Reproduction of the historical 001A/001B failures | 6/6 witnesses to the bit; the portable suite still exits with `portable: FAIL` |
| 9 | Attention probability mass and causal zero tail | 267/267; largest row-sum error 3.773 × 10⁻⁶ strict, 5.551 × 10⁻¹⁵ FP64 |
| 10 | Structural, no-op, causal-cone and prefix controls | 267/267 |
| 11 | Ten-process numerical repeat | 10 distinct processes, 0 mismatches |
| 12 | Calibration and interrupted-rehearsal recovery | Recovered run matches the 20 retained results |
| 17 | Finite-difference conditioning | Binary32 collapses at h = 2⁻³⁰; FP64 tracks R2 and MPFR |
| 18 | Pilot 3 response curve | Slope −0.11312484, full effect +0.08268494, reversal between 0.52 and 0.53 |

Two corrections in the record are worth knowing:

- **Sign recovery, 53/70 then 53/82.** The 001D audit reported 53 of 70
  FP64-resolved signals. A reporting defect (001D-F01)
  had replaced the FP64 effects of the 14 steps at h = 2⁻³⁰ with zero, and 12 of
  those are resolved. After the fix, 82 signals are FP64-resolved,
  matching the 82 resolved by MPFR, and 53 are recovered. The FAIL, and both
  PASS results in row 9, were unaffected ([001E §4.1][e-f01]).
- **Phase64.** Phase64 lowered strict logit RMS on most strings but not all.
  It also fails Protocol v1 and breaks upstream identity by construction, so it
  remains diagnostic only.

## C1 in brief

The prospective confirmation (C1) is the central experiment of the current
baseline. Inputs were drawn with a sealed seed from TinyStories validation records
disjoint from the calibration split, on which the limits had been fixed. The run executed
once, on one pinned core of the recorded workstation.

| | |
|---|---|
| Inputs | 162 unedited trajectories: 48 story/shuffle/uniform triplets, 8 boundary lengths, 8 sensitive probes, 2 patterns |
| Interventions | 105 edited trajectories: 15 edits on each of 7 panels; 84 signals and 21 null controls |
| Total | 267 trajectories; 118 also evaluated at 200 and 256 bits |
| Execution | 5,204 s on one core, peak RSS 2.57 GiB; ten-process repeat PASS in 18 min 52 s |
| Result | Every frozen C1 gate passed; Protocol v1 and Phase64 compatibility failed as above |

The compared entries are elements of correlated computations on 267
trajectories, not independent samples. All maxima are observed values on this
panel; they are not error bounds and do not qualify other inputs, builds,
hosts or models.

## Preserved failures

These remain part of the scientific record and are reproducible.

- **Protocol v1, founding suite.** Two mandatory breaches (a logit in
  `boundary-511-0`, a final-norm entry in `replication-511-1`) and four more in
  a separate phase study. R1 alone reproduces all six
  ([witnesses](../results/witnesses.json)).
- **001B challenges.** 253 strict breaches on 48 further strings, 237 of them on
  four BOS-prefixed draws from the pilot vocabulary ([001B][b-receipt]).
- **Protocol v1 on C1.** 3,009 strict breaches; strict logit maximum
  2.4689 × 10⁻⁴.
- **Phase64 on C1.** 5 breaches on 4 strings.
- **Binary32 sign recovery.** 53 of 82.

## Engineering readiness

Engineering checks show that the software behaves as specified. They do not
establish any scientific claim.

| Check | Result | Where it ran |
|---|---|---|
| Core regression suite (`make test`) | 29/29 | Locally, at 001F and again at `8998ce8` |
| Metrology suites (remediation, metrics, oracle, lab) | 37/37 | Locally, at 001F and again at `8998ce8` |
| C sanitizers (ASan/UBSan, five programs plus the oracle) | PASS | Locally, during 001D |
| Rebuilt binaries against the C1 seal | 7/7 SHA-256 identical | Locally, 001D, 001E-R3 and again at `8998ce8` |
| Hosted CI | One informational AEL structural check | GitHub Actions, non-blocking |

There is no hosted scientific regression suite. The AEL check is structural
only and reported 37 pre-existing diagnostics at the baseline (1 broken anchor,
19 unowned files, 17 drift). Reconciling them is the separate
[PR #3](https://github.com/noctem-o/noetome/pull/3) workstream. AEL remains an
optional architectural research track ([AEL-001](AEL-001.md)).

The verifier's final exit-code fix (R3-01) was verified by its author and
was not separately audited.

## Evidence and its limits

The C1 archive retains every logit for all 267 trajectories. It retains all 22
sites only for the 118 trajectories with an MPFR evaluation (and any failed
gate). The other 149 trajectories keep logits only, to save storage.

| Branch-site combinations | Count | What the verifier can do |
|---|---:|---|
| Directly recomputed from retained arrays | 2,745 | Reconstruct every compared statistic |
| Intermediate sites with summaries only | 3,129 | Check internal consistency; cannot reconstruct |
| Total | 5,874 | |

The ten-process repeat retained a receipt per process. An independent
reconciliation matched all 3,633 numerical digests in those receipts (2,670 strict,
267 each for FP64, Phase64 and R2, 162 for R1) across 10 distinct processes.
For 1,547 digests the records they match were themselves rederived from arrays.
The other 2,086 belong to logits-only trajectories. For those the evidence
establishes agreement between record and receipt, not independent reconstruction
of the omitted intermediate arrays. Nothing here is a cryptographic proof that
a computation was executed.

### Evidence availability

| Material | Where |
|---|---|
| Protocols, reports, compact results, seal, fixtures, locks | In Git |
| Model weights and tokenizer | Fetched and verified by `make fetch` |
| TinyStories validation file | Fetched and verified by `python -m metrology.fetch` |
| Binaries, traces, C1 inputs and archives | Regenerated locally ([Reproducibility](REPRODUCIBILITY.md)) |
| Founding 001A run directories, C1 raw archive (about 21 GB), repeat receipts, audit workspaces, native guest evidence | Private, on the research workstation; not published |

Claims marked *Reconstructed* or *Receipt-reconciled* above rest partly on
these private archives. Committed receipts such as
[`results/001d/audit.json`](../results/001d/audit.json) record what was
checked, but an external reader can only reach the *Recorded* level for them
without rerunning the experiment.

## Review history

| Stage | Model and role | Revision | Outcome |
|---|---|---|---|
| 001A implementation | Author (not recorded in the repository) | [`d32e71e`][pr1] (PR #1 merge) | Portable reference FAIL; no release |
| 001B review | Neon, reviewer ([001B][b-receipt]) | PR #1 merge | Bounded research use; FAIL confirmed |
| 001C protocol, calibration and C1 seal | GPT-6.3 Astra, author | [`c08c223`][seal] | Protocol, limits and inputs frozen before confirmation |
| 001D audit and C1 confirmation | Gemini 4 Neon, auditor | [`8e4f23b`][audit] | Engineering ready after specified remediation; 22 dispositions |
| 001E remediation | Gemini 4 Neon, author | `22bd034` | Reporting and verifier fixes for 001D findings |
| 001E-R review | GPT-6.2 Sol, reviewer | `22bd034` | Four residual verifier findings |
| 001E-R2 remediation | Gemini 4 Neon, author | [`aa38167`][r2] | Four findings addressed |
| 001E-R3 final audit | Claude Opus 5.5, auditor | [`aa38167`][r2] | Ready to merge as experimental research |
| 001F remediation and integration | Gemini 4 Neon, author; not separately audited | [`3d07b28`][f] | Integrated at [`06a92be`][base] |

All reviews were carried out by language models working on the same workstation,
under the same human research direction and with shared evidence. They tested
each other's work and found real defects, but they are not external human
peer review and they are not independent laboratories. Model identities come
from local harness telemetry, which cannot verify the provider-side model.

## Keeping this page current

Update this page when a new protocol reports, a disposition changes scope, or an
evidence limitation is removed. Add rows; do not rewrite historical ones. Link
each new claim to the commit that records it, and update the date and base
revision at the top.

[base]: https://github.com/noctem-o/noetome/commit/06a92be3c220bfe614cb490b71c733d2b350ad38
[r2]: https://github.com/noctem-o/noetome/commit/aa381672d33d19ba5e45106009d0f12690def3fa
[f]: https://github.com/noctem-o/noetome/commit/3d07b284f0a23cf8db51336cad391dfec0e2f218
[freeze]: https://github.com/noctem-o/noetome/commit/bcdaf6c1f61f4e92c405066ea1f30c603ae14955
[seal]: https://github.com/noctem-o/noetome/blob/c08c22395f70d8cd21182ea5ea71f0f12f8efa5b/results/001c/seal.json
[audit]: https://github.com/noctem-o/noetome/commit/8e4f23b2f5f8e43edc5b0a0a2af9344aa8a3b577
[pr1]: https://github.com/noctem-o/noetome/commit/d32e71eb7c89fc22ecd64aa914171a57b49fa29d
[d-verdicts]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/001D.md#2-itemized-scientific-dispositions-22-separate-verdicts
[d-e]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/001D.md#phase-e--distribution-dependent-error--mechanistic-diagnostics
[e-f01]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/001E.md#41-001d-f01--fp64-realized-dose-reporting-collision-metrologyreportpy
[report]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/REPORT.md
[replay]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/REPORT.md#b--counterfactual-replay
[acceptance]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/ACCEPTANCE.md
[b-receipt]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/001B-RECEIPT.md
[native]: https://github.com/noctem-o/noetome/blob/06a92be3c220bfe614cb490b71c733d2b350ad38/docs/NATIVE.md
