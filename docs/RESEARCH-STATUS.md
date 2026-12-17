# Research status

This is the maintained summary of what Noetome's evidence currently supports.
It interprets the primary records; it does not replace them. Frozen protocols,
historical reports and committed results remain the authority. Where this page
and a primary record disagree, the record wins, and this page should be corrected.

| | |
|---|---|
| Status as of | 17 December 2026 |
| Integrated scientific baseline (Phase I) | [`06a92be`][base] (`06a92be3c220bfe614cb490b71c733d2b350ad38`), tree `4cf5c81811921000f5d3664c056e3c2373f8a2a1` |
| Integrated engineering baseline (Phase II) | [`0f8178f`][dyn-merge] (`0f8178f96abaebd553fbc7c8a5c332700743efa6`), tree `68ad319cccdb8f5f0af9e3aab71cfcbd22508ebf` |
| Independently audited dynamics revision | [`2b744a8`][dyn-head] (`2b744a8a445b3c8e36a24372eaa19e7a133db1e0`), the same tree as the engineering baseline |
| Earlier documentation base | `8998ce8` (`main`; adds only README and banner changes after the Phase I baseline) |
| Independently audited Phase I verifier revision | [`aa38167`][r2] (`aa381672d33d19ba5e45106009d0f12690def3fa`) |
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

Each scientific disposition below says which level its evidence reached.

**Engineering claims.** Phase II has engineering findings but no scientific
dispositions. Its claims carry a separate set of labels, which are not
equivalent to PASS or FAIL:

| Label | Meaning here |
|---|---|
| ESTABLISHED | Checkable from the public repository: commits, trees, source and documents |
| INDEPENDENTLY REPRODUCED | Obtained or repeated by the auditor in a separate session, on the same workstation. The report is private |
| AUTHOR-REPORTED | Stated by the implementer and not separately reproduced |
| INFERRED | An interpretation of the evidence, not a direct observation |
| UNVERIFIED | Known to be untested |
| PROSPECTIVE | Proposed only. Nothing has been measured |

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
- Record directional derivatives at all 22 sites for one fixed, retired
  development input, by three differently implemented paths, with the Phase II
  [development instrument](../dynamics/README.md). It accepts no other case and
  has no acceptance limits.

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
| 15 | General continuation; continuous computational dynamics | **UNTESTED** | The CLI rejects continuation; no continuous-dynamics instrumentation exists. The discrete instrument ([Phase II](#phase-ii-engineering-status)) does not address this question | — | [Acceptance matrix][acceptance]; [001D][d-verdicts] #22 |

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

The prospective confirmation (C1) is the central experiment of the Phase I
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

## Phase II engineering status

DYN-001B is a bounded development instrument for discrete perturbation
propagation. Its closure audit gave two separate verdicts:

| Decision | Verdict | What it covers |
|---|---|---|
| Engineering acceptance | **READY** | The instrument, its records and its verifier, on one permanently retired development input |
| Scientific calibration and prospective experiments | **NOT READY / NOT AUTHORIZED** | D1–D5, all limits, and any qualification of the instrument |

**No scientific qualification may be inferred from engineering acceptance.** A
closed engineering finding does not resolve a scientific question. Phase II has
no PASS, FAIL or other scientific disposition.

| Claim | Status | Basis |
|---|---|---|
| Design (DYN-001A) and implementation (DYN-001B) are integrated; the merged tree equals the audited tree | ESTABLISHED | [PR #8][pr8], [PR #9][pr9]; tree `68ad319` at `2b744a8` and `0f8178f` |
| The verifier uses only saved bytes, Git objects and the Python standard library, never a model | ESTABLISHED | [`recheck.py`](../dynamics/recheck.py), [`reconstruct.py`](../dynamics/reconstruct.py) |
| 95/95 dynamics tests (65 original, 30 added in remediation) | INDEPENDENTLY REPRODUCED | Closure audit; also rerun for this update |
| 19/19 archive challenges gave the specified exit (15 integrity, 3 contradiction, 1 incomplete) | INDEPENDENTLY REPRODUCED | Closure audit |
| 15 witness suites from the first audit, over 32 scope invocations, now behave as required | INDEPENDENTLY REPRODUCED | Closure audit |
| 65 new adversarial probes found no new P0, P1 or P2 bypass and three P3 observations | INDEPENDENTLY REPRODUCED | Closure audit |
| Three production binaries rebuild bit for bit | INDEPENDENTLY REPRODUCED | Closure audit; also rebuilt for this update |
| Historical archive rechecks cleanly: 240 process receipts, 120 matching pairs, 2 reconstructed executions | INDEPENDENTLY REPRODUCED | Closure audit, same host |
| 2,353 measurement files and 18,869 sealed remediation files match their recorded hashes | INDEPENDENTLY REPRODUCED | Closure audit. This shows unchanged bytes, not how they were produced |
| All 29,681 compared values, for the unperturbed run and each direction, checked against a separate 512-bit evaluator | INDEPENDENTLY REPRODUCED | First audit. Not repeated at closure, because no measured byte had changed |
| Run time, memory use and toolchain of the original measurement | AUTHOR-REPORTED | [DYN-001B report](NOETOME-DYN-001B-REPORT.md) |
| The FP64 discrepancy described below comes from softmax saturation | INFERRED | First audit's analysis of the retained values |
| Behaviour on a second physical host, another toolchain or another input | UNVERIFIED | Only synthetic library mismatches were tested |
| Gains, spectra, transients and local prediction (D1–D5) | PROSPECTIVE | [Draft protocol](DYN-001-PROTOCOL-DRAFT.md), unfrozen |

### Audit findings

The first audit found no P0, three P1, four P2 and two P3 issues. The closure
audit examined the remediated revision [`2b744a8`][dyn-head].

| Finding | Severity | Closure disposition |
|---|---|---|
| F-01 · Controls on completed branches were skipped in interrupted archives | P1 | Closed |
| F-02 · Receipt checks for floating-point state, threads and MPFR flags were inconsistent | P1 | Closed |
| F-03 · Cross-layer continuity and interrupted-archive file checks were missing | P1 | Closed |
| F-04 · A unit shift could hide softmax rounding error | P2 | Closed in engineering scope, by a separate diagnostic |
| F-05 · Correlated FP64 cancellation | P2 | **Visible, not resolved.** Any change of numerical method is deferred |
| F-06 · Libraries loaded at run time were not recorded | P2 | **Partially remediated.** The probe is a synthetic initialisation snapshot, not an attestation of each worker. The historical archive remains `linked-only` |
| F-07 · Bitwise replay depends on the host's mathematics library | P2 | Closed on one host and for synthetic mismatches. A second host is unverified |
| F-08 · A sticky denormal flag was undocumented | P3 | Closed |
| F-09 · Sign changes of zero were not reported | P3 | Closed |
| NEW-01 · The probe can map a different OpenMP library from the real PyTorch worker | P3 | Open, non-blocking |
| NEW-02 · The DYN-001B report predates the remediation | P3 | Kept as a historical record; this page supplements it |
| NEW-03 · Minor verifier edge cases | P3 | Open, non-blocking |

None of the P1 findings changed an archived numerical value.

**F-05 in numbers.** At `attention.mix.before_O [3,1,3,3]`, direction *e*₅, the C
and PyTorch tangents differ by 6.99 × 10⁻²⁰. They lie 8.95 × 10⁻¹⁷ and 8.96 × 10⁻¹⁷
from the 384-bit finite-difference reference, a relative error near 1.6 × 10⁻⁹. The first
audit confirmed the reference at 512 bits. This is one observation on one
input. It is not a general error bound, and it sets no accuracy limit.

## Engineering readiness

Engineering checks show that the software behaves as specified. They do not
establish any scientific claim.

| Check | Result | Where it ran |
|---|---|---|
| Core regression suite (`make test`) | 29/29 | Locally, at 001F, at `8998ce8` and again at `0f8178f` |
| Metrology suites (remediation, metrics, oracle, lab) | 37/37 | Locally, at 001F, at `8998ce8` and again at `0f8178f` |
| Dynamics development suite | 95/95 | Locally, by the closure auditor at `2b744a8` and again at `0f8178f` |
| C sanitizers (ASan/UBSan, five programs plus the oracle) | PASS | Locally, during 001D |
| Rebuilt binaries against the C1 seal | 7/7 SHA-256 identical | Locally, 001D, 001E-R3 and again at `8998ce8` |
| Hosted CI | One informational AEL structural check | GitHub Actions, non-blocking |

There is no hosted scientific regression suite: none of the local suites above
runs in CI. The AEL check is structural only and is not numerical validation. It
reported 37 pre-existing diagnostics at the Phase I baseline (1 broken anchor,
19 unowned files, 17 drift) and 53 on PR #9, where 16 new files under
`dynamics/` have no declared owner. Reconciling them is the separate
[PR #3](https://github.com/noctem-o/noetome/pull/3) workstream. AEL remains an
optional architectural research track ([AEL-001](AEL-001.md)).

The Phase I verifier's final exit-code fix (R3-01) was verified by its author and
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
| DYN-001B measurement and verification archives, audit reports, audit scripts and raw audit output | Private, on the research workstation; not published. [PR #9][pr9] summarises the audit results |

Claims marked *Reconstructed* or *Receipt-reconciled* above rest partly on
these private archives. Committed receipts such as
[`results/001d/audit.json`](../results/001d/audit.json) record what was
checked, but an external reader can only reach the *Recorded* level for them
without rerunning the experiment. The same holds for the Phase II audit claims.
So that a later release can be matched to what was read here, the SHA-256
identities of the two DYN-001B audit reports are:

- first audit: `d15bb98966fe44b8fdc9ed5ae8585f8767d7b1bc25bcf71bc3e7507cbcfacdb5`
- closure audit: `666ce405fbe5e4bf8c7432d4aa8ad555ec610a90f7bdca2d7129bc557f2cdb69`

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
| DYN-001A design | GPT-6.3 Astra, author | `d4eee7a` | Design and draft protocol proposed for review |
| DYN-001A-R and R2 design reviews | Gemini 4 Neon, reviewer; reports private | `d4eee7a`, then [`ca55d58`][dyn-design] | Ready after specified remediation; then ready for bounded development, ten findings closed |
| DYN-001B implementation | GPT-6.3 Astra, author | [`00a499b`][dyn-measured] | One development measurement and a fresh repeat recorded |
| DYN-001B-R1 audit | Gemini 4 Neon, auditor | [`bb57bf7`][dyn-r1] | **READY AFTER SPECIFIED REMEDIATION**: 3 P1, 4 P2, 2 P3 |
| DYN-001B-R1 remediation | GPT-6.3 Astra, author | [`2b744a8`][dyn-head] | Eight commits; no measured value changed |
| DYN-001B-R1 closure audit | Gemini 4 Neon, auditor | [`2b744a8`][dyn-head] | **READY** for engineering acceptance; calibration **NOT READY / NOT AUTHORIZED** |
| DYN-001A design integration | [PR #8][pr8] | [`1fbe56f`][dyn-design-merge] | Merged 17 December 2026 |
| DYN-001B implementation integration | [PR #9][pr9] | [`0f8178f`][dyn-merge] | Merged 17 December 2026; tree identical to the audited revision |

The [DYN-001B report](NOETOME-DYN-001B-REPORT.md) describes the work at
`00a499b`, before either R1 audit. Its test count of 65 is correct for that
revision. The audits supplement that report; they were not part of the original
experiment.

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

[pr8]: https://github.com/noctem-o/noetome/pull/8
[pr9]: https://github.com/noctem-o/noetome/pull/9
[dyn-design]: https://github.com/noctem-o/noetome/commit/ca55d582c22a6c603b72562875298a06e61cd396
[dyn-design-merge]: https://github.com/noctem-o/noetome/commit/1fbe56ff810d0cd808ad174b69f2fec20ca010e0
[dyn-measured]: https://github.com/noctem-o/noetome/commit/00a499bf469f788398775b793999622ccd099ab8
[dyn-r1]: https://github.com/noctem-o/noetome/commit/bb57bf73c9a4a1b3f28aca4f460cbbed7fcfc38c
[dyn-head]: https://github.com/noctem-o/noetome/commit/2b744a8a445b3c8e36a24372eaa19e7a133db1e0
[dyn-merge]: https://github.com/noctem-o/noetome/commit/0f8178f96abaebd553fbc7c8a5c332700743efa6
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
