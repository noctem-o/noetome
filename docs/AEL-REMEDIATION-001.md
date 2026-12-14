# NOETOME-AEL-REMEDIATION-001 — Post-Merge Scientific and Engineering Remediation

**Project:** Noetome — Recension Research  
**Repository:** `https://github.com/noctem-o/noetome`  
**Remediation agent:** Gemini 4 Neon (Extra High reasoning)  
**Independent auditor whose findings are remediated:** GPT-6.2 Sol (`NOETOME-AEL-AUDIT-001`, High reasoning)  
**Original scientific baseline (PR #1 merge):** `d32e71eb7c89fc22ecd64aa914171a57b49fa29d`  
**Audited PR #2 head (`noetome-ael-001`):** `1ece18780014633fb9a2e92a4115d525bfd92f61` (tree `a793969c5b9e1f8d01c1d0f3c9afa08d5129d5ad`)  
**Starting baseline (`origin/main`, PR #2 merge):** `c627cfb4ab4a458e67d3d1e4f56df48edbc59a9c` (tree `a793969c5b9e1f8d01c1d0f3c9afa08d5129d5ad`)  
**Remediation branch:** `noetome-ael-remediation-001`  
**Pinned AEL version:** `@0xff-ai/ael@0.2.0` (Apache-2.0; Linux x86-64 binary SHA-256 `ff46000f92a5188876b5d4d02f449a98fd42a89a87098cfb3cbc1aa3c8c669f8`; npm registry signatures & attestations verified via `npm audit signatures`)  
**Date (UTC):** 2026-12-14  

---

## Executive Verdicts (Separated by Authority)

| Verdict domain | Disposition | Authority / scope |
|---|---|---|
| **Implementation readiness (this PR)** | **`READY FOR INDEPENDENT REMEDIATION AUDIT`** | Author-verified (`NOETOME-AEL-REMEDIATION-001`); **not** independently accepted until GPT-6.2 Sol completes `NOETOME-AEL-AUDIT-001R`. |
| **AEL adoption recommendation** | **`RESEARCH ONLY`** | Supersedes the historical `ADOPT WITH LIMITATIONS` verdict in `docs/AEL-001.md`; pending preregistered independent evaluation (`NOETOME-AEL-002`). |
| **Noetome portable strict reference (Protocol v1)** | **`FAIL`** *(preserved unchanged)* | Independently reproduced across 001A, 001B, `NOETOME-AEL-AUDIT-001`, and this remediation (`6/6` R1-vs-R2 conflict witnesses; full portable suite exit `1`). |
| **Bounded full-recomputation interventions & audited V replay** | **`PASS`** *(preserved unchanged)* | Within recorded fixed-ID stories260K scope (`48/48` edits, `480/480` readout-only V replays, `384/384` stale controls, `96/96` final-layer negative controls). |
| **Native direct-encoding subtrial (`native/`)** | Historical 001A guest **`PASS`** *(attested local archive)* / 001B static **`PASS`** / Fresh guest VM **`BLOCKED`** | Host execution prohibited; direct encoding retired as a prerequisite (`docs/DECISIONS.md §8`). |
| **Founding computational study archive** | **`BLOCKED`** *(preserved unchanged)* | Founding computational archive absent from all searched locations (`rcpt-founding-archive`). |
| **General continuation, L3 residency/speedup, natural circuits, held-out generalization** | **`UNTESTED`** *(preserved unchanged)* | Explicitly excluded from all release and scientific claims (`rcpt-untested-scope`). |

> **Epistemic boundary:** This remediation modifies **zero** lines of Noetome's computational engine (`src/`, `noetome/`, `reference/`, `native/`), existing scientific tests (`tests/test_{arithmetic,contract,inference}.py`, `tests/*.c`), thresholds, fixtures, or historical `results/*`. AEL remains an **optional, zero-runtime-dependency** structural navigation and contract tool — never a mandatory merge gate, never an authority for empirical truth, and never a substitute for executable numerical tests or independent audit.

---

## 1. Epistemic Layering Model

To prevent structured architectural representations from acquiring unjustified epistemic authority, Noetome separates six distinct layers throughout `.ael/`, `docs/evidence/`, `tests/test_numerical_contracts.py`, and CI output:

1. **Declared scientific knowledge** (`.ael/**/*.k` prose, hypotheses, non-claims, historical rationale): structured text authored by humans or agents. *A structurally valid entity can still contain a factually wrong statement.*
2. **Structurally checked representations** (`ael --no-daemon check --strict --depth`, `ael diff`): mechanically checks KCL schema constraints, static C/Python component import bans (`arch/forbidden-dep`), AST symbol resolution (`bind/broken-anchor`), single-line constant signatures (`drift/signature-changed`), `Bound.limit` scalar constants (`ael diff --fail-on-breaking`), and BLAKE3 hashes of bound verifiers (`drift/verifier-modified`). *Does not execute tests or inspect prose truth.*
3. **Resolved and content-bound evidence receipts** (`docs/evidence/receipts.json`, verified by `tools/ael/verify_receipts.py`): binds explicit artifact paths, SHA-256 digests, revisions, producers, reviewers, and resolution states (`verified_in_checkout`, `attested_local_only`, `unavailable_in_public_repo`, `not_executed`). *A resolved SHA-256 digest authenticates bytes only — it does not certify factual truth, test execution, or scientific support.*
4. **Executed experimental verification** (`scripts/cpu make test`, `scripts/cpu make sanitize sanitize-suffix`, `scripts/cpu python scripts/witnesses.py`, `scripts/cpu python scripts/suite.py`, `tests/test_numerical_contracts.py`): actual runtime execution of independent contract checks, sanitizers, and numerical measurements on the pinned hardware/toolchain profile.
5. **Independent scientific corroboration** (`NOETOME-001B`, `NOETOME-AEL-AUDIT-001`, upcoming `NOETOME-AEL-AUDIT-001R`): separate auditor-written or independently executed reproduction challenging author claims.
6. **Human acceptance and release decisions** (commissioning review by Recension Research): formal release or policy decisions informed by all lower layers.

---

## 2. Seven-Finding Disposition Matrix (`NOETOME-AEL-AUDIT-001`)

| Finding | Severity | Root cause | Remediation | Verification | Residual limitations | Status |
|---|---|---|---|---|---|---|
| **AEL-AUD-01** | **P1** | `.ael/` `NumericalEnvelope` entities encoded only scalar floor constants (`Bound.limit`), omitting `2e-5` relative slope, comparators, probability row-sum vs pilot-only split, and FP64 suffix vs last-row split; `ael check` did not test executable thresholds, creating false assurance. | Split into 6 explicit `NumericalEnvelope` entities + 7 `Measure`s (adding `v1_relative_slope_coeff <= 2e-5`, separating `v1_probability_row_sum_envelope` from `v1_pilot_probability_distance_envelope`, and separating `fp64_suffix_full_identity_envelope` from `fp64_last_row_value_identity_envelope`); added mandatory retrieval-time `ael_assurance_limit` and `external_contract_verifier` fields; created independent non-circular `tests/test_numerical_contracts.py` deriving exact `Fraction` formulas from `docs/PROTOCOL.md`. | `scripts/cpu make test` (`28/28` PASS, 0 skipped, including all 7 new contract tests); `tools/ael/run_challenges.py --suite remediation-regression` cases `R01–R08`, `R10` (`9/9` matched expected detection mechanism); `scripts/witnesses.py` (`6/6` reproduced, Protocol v1 `FAIL` preserved). | AEL 0.2.0 itself still cannot parse Python arithmetic expressions or verify prose strings; executable assurance depends on running `make test` / `make ael-contracts`. Independent audit (`001R`) pending. | **`IMPLEMENTED — AUTHOR VERIFIED`** |
| **AEL-AUD-02** | **P2** | Several `.ael/` entities contained provenance errors (`GCC 15` vs `16.2.1`, `mpmath` vs 200-bit `MPFR`, conflated curvature closures `2.15e-14` vs `9.05e-15`/`3.33e-15`, `expf` tied to RoPE), cited private `d1a8aa2` as verified, had no inspectable receipt layer, lacked retrievable `refuted_explanation`, conflated historical falsification with prospective supersession, and omitted explicit native acceptance scope. | Created PROV-inspired `docs/evidence/receipts.json` (12 receipts) + `tools/ael/verify_receipts.py`; corrected all 8 provenance defects in `.ael/`; added `ext.RefutedExplanation(ael.Decision)` with 2 instantiated entities; split `AcceptanceDecision` into `historical_falsification` + `prospective_supersession`; added `native_direct_encoding_subtrial` preserving historical guest `PASS` / static `PASS` / fresh guest `BLOCKED`; replaced self-declared `frozen_before_inference` boolean with `protocol_receipt_id` + `protocol_chronology_status`. | `python tools/ael/verify_receipts.py` (`12` receipts: `5 verified_in_checkout`, `4 attested_local_only`, `1 unavailable_in_public_repo`, `2 not_executed`, `50` `.ael/` refs checked, `0` errors); `ael inspect refuted` returns both `RefutedExplanation`s; `R09–R11` catch ghost receipt, tampered `docs/PROTOCOL.md`, and schema breach. | Local-only historical archives (`001B`, `AEL-AUDIT-001`, `native-02` logs) and private freeze commit `d1a8aa2` cannot be cryptographically verified from a public Git clone alone and remain transparently marked `attested_local_only` / `attested_unverified_in_public_git`. | **`IMPLEMENTED — AUTHOR VERIFIED`** |
| **AEL-AUD-03** | **P2** | Verifier bindings overclaimed scope (`add-zero` attributed to `test_branch_isolation_and_noop` which never tests `add-zero`; `upstream_r1::run_upstream` postcondition implied single-call dual-mode equality; `stale_higher_kv_control` merged first-location and `>1e-9` logit checks) and conflated lock hashes with test execution. | Created `docs/evidence/control_matrix.json` (9 controls mapping intended property, actual assertion, command, outcome, scope, and authority); implemented `tests/test_numerical_contracts.py::test_add_zero_no_effect_controls` (all 3 editable sites) and `test_r1_plain_vs_traced_equality` (dual-mode `build/r1` vs `build/r1-trace`); narrowed `upstream_r1::run_upstream` postcondition; updated `verifier_scope_note` on all `NegativeControl`s and `.ael/ael.lock`. | `scripts/cpu make test` executes both new tests live against `build/libnoetome.so`, `build/r1`, and `build/r1-trace` (`PASS`); `R13` confirms weakening a bound verifier triggers `drift/verifier-modified` and relocking surfaces `locked_changes` in `ael diff`. | AEL still hashes verifier source text without running tests or guaranteeing semantic completeness of a test body; human/auditor inspection of `control_matrix.json` and relocked diffs remains mandatory. | **`IMPLEMENTED — AUTHOR VERIFIED`** |
| **AEL-AUD-04** | **P2** | `.github/workflows/ael-check.yml` could abort before `ael diff` when `ael check` failed, silently substituted `HEAD` when a comparison base was unavailable, obscured operational diff exit codes (e.g. `70`), misdescribed `--no-daemon` as network isolation, and installed npm packages without signature/binary checksum verification. | Created `tools/ael/ci_report.py` and refactored `.github/workflows/ael-check.yml` to run isolated temp-dir `npm install --ignore-scripts --no-audit --no-fund @0xff-ai/ael@0.2.0` + `npm audit signatures` + exact Linux x86-64 SHA-256 check, run structural check, architectural diff, and receipt verification independently with preserved exit codes, emit an unconditional step summary distinguishing all 7 outcome states, never fall back to `HEAD`, and remain strictly informational (`continue-on-error: true`). | `tools/ael/test_ci_cases.py` passed all 7 simulated cases (`case1` initial adoption through `case6` manual dispatch, including structural failure with preserved diff and exit-70 operational failure); live GitHub Actions workflow run verified on this draft PR (see §9). | Informational CI intentionally keeps the PR check non-blocking (`continue-on-error: true`); reviewers must inspect the workflow summary banner (`ATTENTION_*` / `REVIEW_REQUIRED`) rather than relying on the green check icon alone. | **`IMPLEMENTED — AUTHOR VERIFIED`** |
| **AEL-AUD-05** | **P2** | Original 17 structural challenges ran from an uncommitted local `scratch/run_challenges.py`, making exact replay impossible from the committed repository alone. | Packaged verbatim original 17 fixtures and separate 16-case remediation regression suite in `docs/ael/challenge_fixtures.json` + portable runner `tools/ael/run_challenges.py` operating exclusively in disposable temporary clones/worktrees (`tempfile.TemporaryDirectory()`). | `python tools/ael/run_challenges.py --suite all` passed **`33/33`**: `original-17` matched `17/17` historical outcomes verbatim against `40f47af`, and `remediation-regression` matched `16/16` (`R01–R16`) against remediated `HEAD`. | Running `original-17` requires local Git history containing commit `40f47af` (present in any non-shallow clone of `main`) and pinned `ael@0.2.0`. | **`IMPLEMENTED — AUTHOR VERIFIED`** |
| **AEL-AUD-06** | **P2** | Exploratory 2×2 agent benchmark confounded curated knowledge, retrieval instructions, AEL representation, and tool access (`n=1/cell`), lacked independent scoring, omitted `send_message=1` from tool accounting, conflated `62->9` (`-85.5%`) read calls with `62->7` (`-88.7%`) unique files, made unsupported claims (*near-ceiling / zero hallucinations*, local models, compaction), and over-promoted verdict to `ADOPT WITH LIMITATIONS`. | Recovered sanitized prompts, model labels, commands, complete zero-residual tool/token accounting, verbatim Q1–Q4 answer excerpts, and post-hoc author review into `docs/ael/benchmark_pilot_evidence.json` + recalculator `tools/ael/benchmark_audit.py`; added prominent superseding banner to historical `docs/AEL-001.md` (preserving original text & `docs/ael-001-results.json`); retracted "near-ceiling / zero hallucinations" after discovering factual errors in `A_small`/`B_small` and **spec-error propagation** in `B_large`/`B_small`; downgraded adoption verdict to **`RESEARCH ONLY`**; wrote `NOETOME-AEL-002` handoff (§7.3). | `python tools/ael/benchmark_audit.py` exited `0`, matched Sol's `benchmark-recalculated.json` on all `22` paired metrics (`0` diffs), reconciled `0` unaccounted tool calls per cell (`send_message=1`), and verified `0` private-path leaks. | Causal isolation (vs equivalent curated Markdown), blinded independent scoring, repeated trials, local-weight models, and controlled context compaction remain **unperformed** by design until separately preregistered `NOETOME-AEL-002`. | **`IMPLEMENTED — AUTHOR VERIFIED`** *(remediation complete; causal benchmark deferred to `AEL-002`)* |
| **AEL-AUD-07** | **P3** | Structural coverage headline (`206/206`, `100%`) risked misinterpretation as comprehensive code/behavioral verification, did not separate 9 distinct structural metrics (occurrences vs distinct targets), and did not document excluded material or why `206/206` survives a broken anchor. | Documented all 9 pre- vs post-remediation structural metrics (§8), enumerated all 8 excluded/incompletely inspected categories, explained the `R12` (broken anchor still `206/206`) and `R15` (`206/207` with `build/` ignored) diagnostics, and clarified `drift/invariant-changed` as advisory-only. | Programmatically verified pre (`c627cfb4`) vs post metrics (`coverage_before_after.json`) and asserted exact `coverage_modeled`/`coverage_total` outcomes in `R12` (`206/206` with `bind/broken-anchor`) and `R15` (`206/207` with `bind/unowned-file`). | Coverage metrics remain inherent properties of AEL 0.2.0's AST file-ownership model; documentation clarifies interpretation without altering AEL's upstream calculation. | **`IMPLEMENTED — AUTHOR VERIFIED`** |

---

## 3. `AEL-AUD-01` (P1) — Numerical Envelope Assurance

### 3.1 Separated `NumericalEnvelope` Architecture

PR #2 conflated probability row-sum constraints with pilot-only probability-distance constraints, conflated FP64 suffix-vs-full identity with direct last-row value identity, and omitted the `2e-5` relative slope from `ael.Bound` entries. Remediation splits `.ael/system.k` into **six distinct `NumericalEnvelope` entities** and **seven `Measure` entities**, each carrying an explicit retrieval-time `ael_assurance_limit` and `external_contract_verifier`:

| Envelope entity | Formula & comparator | Scope & aggregation | AEL `Bound.limit` protection | Independent executable check (`tests/test_numerical_contracts.py`) |
|---|---|---|---|---|
| `v1_logit_envelope_enforcement` | `\|x - y\| <= 5e-5 + 2e-5 * \|y\|` (`y = R2`) | All sequences, site 21 (`logits`), pointwise mandatory | Floor `0.00005` + slope `0.00002` (`ael diff`) | `test_v1_logit_and_rms_affine_envelopes` + `test_spec_and_witness_envelope_consistency` (exact `Fraction` boundary `>`, witnesses verified failing) |
| `v1_rms_residual_envelope_enforcement` | `\|x - y\| <= 2e-5 + 2e-5 * \|y\|` (`y = R2`) | All sequences, mandatory `RESIDUAL = {1,2,12,13,14,19,20}` | Floor `0.00002` + slope `0.00002` (`ael diff`) | `test_v1_logit_and_rms_affine_envelopes` + `test_spec_and_witness_envelope_consistency` (verifies `RESIDUAL` set + strict `>` at 5 witnesses) |
| `v1_probability_row_sum_envelope` | `max_row \|sum(p) - 1\| <= 1e-5` (FP64 sum), `p >= 0`, finite, tail `+0.0` | Mandatory on **ALL** sequences (lengths 1..512) | Constant `0.00001` (`ael diff`) | `test_v1_probability_row_sum_and_pilot_distance_separated` (verifies `> 1e-5` fails for BOTH `pilot=True` and `pilot=False`) |
| `v1_pilot_probability_distance_envelope` *(alias: `v1_probability_envelope`)* | `\|p_R3 - p_R2\| <= 1e-5` | Mandatory ONLY when `pilot=True`; diagnostic alarm (`alarms`) when `pilot=False` | Constant `0.00001` (`ael diff`) | `test_v1_probability_row_sum_and_pilot_distance_separated` (verifies `1.5e-5` fails `pilot=True` and logs alarm without failing `pilot=False`) |
| `fp64_suffix_full_identity_envelope` *(alias: `fp64_replay_identity_envelope`)* | `max \|suffix64 - full64\| <= 1e-9` | All 480 grouped-V pilot branches (`experiments/stale.py`) | Constant `1e-9` (`ael diff`) | `test_fp64_replay_and_stale_thresholds` (AST inspection of `experiments/stale.py::main` + `1e-9` contract) |
| `fp64_last_row_value_identity_envelope` | `max \|last_row_direct - full64\| <= 1e-9` & `mix_max <= 1e-9` | All 480 grouped-V pilot branches, final token row | Constant `1e-9` (`ael diff`) | `test_fp64_replay_and_stale_thresholds` (independently inspects `last_only > 1.0e-9`, `mix_max > 1.0e-9`, `stale_max > 1.0e-9`) |

### 3.2 Non-Circularity & Mutation Verification Matrix

`tests/test_numerical_contracts.py` derives exact rational limits (`fractions.Fraction(5, 100000) + Fraction(2, 100000) * abs(y)`) directly from `docs/PROTOCOL.md` (authenticated by SHA-256 `4f42dccb...`) rather than importing `noetome/compare.py::allowances` as its own oracle. Every protected coefficient, comparator, and scope rule was challenged via isolated benign mutations in `tools/ael/run_challenges.py --suite remediation-regression`:

| Case | Isolated mutation | `ael check --strict` | `ael diff --fail-on-breaking` | `test_numerical_contracts.py` | Detecting mechanism |
|---|---|---:|---:|---:|---|
| `R01` | Widen prose slope in `.ael/system.k` (`2.0e-5 -> 9.0e-5`, Sol `S04`) | `3` (readonly spec) | `0` *(blind)* | **`1` (FAIL)** | Independent contract test (AEL `diff` blind to prose) |
| `R02` | Widen typed slope `Bound` in `.ael/system.k` (`0.00002 -> 0.00009`) | `3` (readonly spec) | **`1` (BREAKING)** | **`1` (FAIL)** | Both `ael diff` and independent contract test |
| `R03` | Widen logit floor `Bound` in `.ael/system.k` (`0.00005 -> 0.00050`, Sol `S05`) | `3` (readonly spec) | **`1` (BREAKING)** | **`1` (FAIL)** | Both `ael diff` and independent contract test |
| `R04` | Widen executable `noetome/compare.py::allowances` slope (`2e-5 -> 9e-5`, Sol `S10`) | `0` *(advisory limit)* | `0` *(blind)* | **`1` (FAIL)** | Independent contract test (AEL blind; documented in `ael_assurance_limit`) |
| `R05` | Widen executable `noetome/compare.py::allowances` logit floor (`5e-5 -> 6e-5`) | `0` *(advisory limit)* | `0` *(blind)* | **`1` (FAIL)** | Independent contract test |
| `R06` | Widen executable probability row-sum limit in `noetome/compare.py` (`1e-5 -> 1e-3`) | `0` *(advisory limit)* | `0` *(blind)* | **`1` (FAIL)** | Independent contract test |
| `R07` | Widen executable `experiments/stale.py` last-row limit (`1e-9 -> 1e-6`) | **`1` (`verifier-modified`)** | **`1` (BREAKING)** | **`1` (FAIL)** | Both AEL locked verifier hash (`stale.py::main`) and independent contract test |
| `R08` | Drop `final.rms` (index `20`) from `noetome/compare.py::RESIDUAL` | **`1` (`signature-changed`)** | **`1` (BREAKING)** | **`1` (FAIL)** | Both AEL single-line constant lock and independent contract test |
| `R10` | Prepend comment to `docs/PROTOCOL.md` without updating receipt SHA-256 | `0` | `0` | **`1` (FAIL)** | Both `tools/ael/verify_receipts.py` (`exit 1`) and `test_protocol_document_identity` |

---

## 4. `AEL-AUD-02` (P2) — Scientific Evidence Receipts & Provenance Corrections

### 4.1 Compact PROV-Inspired Receipt Layer

`docs/evidence/receipts.json` implements a minimal 12-receipt registry modeled on the W3C PROV Entity–Activity–Agent distinction without adding any external ontology or runtime dependency. Every `.ael/` `ScientificClaim`, `AcceptanceDecision`, `NegativeControl`, `NumericalEnvelope`, and `RefutedExplanation` references one or more `receipt_id`s verified by `tools/ael/verify_receipts.py` (`50` references checked, `0` errors):

- **`verified_in_checkout` (5 receipts):** `rcpt-protocol-v1` (`docs/PROTOCOL.md`), `rcpt-001a-witnesses` (`results/witnesses.json` + `tests/fixtures/witnesses.json`), `rcpt-001a-measurements` (`results/measurements.json`), `rcpt-001a-toolchain` (`results/toolchain.txt`), `rcpt-001a-curvature` (`docs/CURVATURE.md`). Every file's SHA-256 is recomputed from disk by `verify_receipts.py`.
- **`attested_local_only` (4 receipts):** `rcpt-001b-audit`, `rcpt-ael-audit-001`, `rcpt-001a-native-guest` (links verified `docs/NATIVE.md` while explicitly flagging raw `evidence/native-02/*` logs as local-only), `rcpt-001b-native-static`. Clearly surfaced as unresolvable from a public Git clone alone.
- **`unavailable_in_public_repo` (1 receipt):** `rcpt-founding-archive` (original EPYC founding scripts/archive absent from searched locations; `BLOCKED`).
- **`not_executed` (2 receipts):** `rcpt-native-fresh-blocked` (fresh KVM/QEMU guest execution out of scope / host prohibited; `BLOCKED`), `rcpt-untested-scope` (continuation, L3 residency/speedup, natural circuits, generalization; `UNTESTED`).

### 4.2 Eight Provenance Corrections Audited & Applied

| # | Pre-remediation defect (PR #2) | Primary evidence | Remediated representation |
|---|---|---|---|
| 1 | `GCC 15` cited in `.ael/system.k` | `results/toolchain.txt`: `gcc 16.2.1+r23+gd564253eb6c8-1`, `clang 23.1.7-1`, `glibc 2.44` | Updated all references to **`GCC 16.2.1`** + **`Clang 23.1.7`** + **`glibc 2.44`** linked to `rcpt-001a-toolchain`. |
| 2 | `mpmath` attributed to 001B high-precision oracle | 001B `EXECUTIVE_REPORT.md`: 200-bit **MPFR** (`gmpy2`) C/Python oracle (`max \|R2-MPFR200\| = 4.95e-14`) | Replaced `mpmath` with **200-bit MPFR** in `.ael/references/references.k` and `.ael/system.k`. |
| 3 | Conflated project and 001B curvature closures | `docs/CURVATURE.md` / Sol rerun: project closure `2.1481e-14` (`2.15e-14`); 001B PyTorch autograd: `9.05e-15` closure & `3.33e-15` autograd-vs-chainrule diff | Explicitly separated project `2.1481e-14` (`rcpt-001a-curvature`) from 001B autograd `9.05e-15` / `3.33e-15` (`rcpt-001b-audit`). |
| 4 | `expf` associated with RoPE phase computation | `src/core.c::nt_phase` calls `powf`, `cosf`, `sinf` only; `expf` is in softmax and SiLU | Separated `powf/cosf/sinf` (runtime RoPE) from `expf` (softmax/SiLU) in `host_libm_transcendentals_stable` and `strict_c_core`. |
| 5 | Private commit `d1a8aa2` stated as verified pre-inference freeze | Public Git history (`git log --all`) first introduces `docs/PROTOCOL.md` at `19371cba` (SHA-256 `4f42dccb...`); `d1a8aa2` is absent from public repo | Replaced self-declared `frozen_before_inference = True` with `protocol_receipt_id = "rcpt-protocol-v1"` and `protocol_chronology_status = "attested_unverified_in_public_git"`. |
| 6 | `refuted_explanation` was an unused enum value on `Assumption` | Using `Assumption(status="challenged")` creates fake migration debt (`lint/challenged-assumption`) | Added `ext.RefutedExplanation(ael.Decision)` (`subtype = "refuted_explanation"`) with 2 permanent entities (`refuted_affine_residual_plus_final_rmsnorm`, `refuted_short_pilot_v1_bounds_generalize_to_512`), retrievable via `ael inspect refuted` or `ael inspect --kind decision --json`. *(Note: AEL 0.2.0 `ael inspect <text>` searches `id/title/statement/aliases`, not `subtype`.)* |
| 7 | Single `falsification_criterion` mixed historical falsification with future protocol supersession | Protocol v1 `FAIL` is a fixed historical fact even if a future Protocol v2 passes on fresh splits | Split `AcceptanceDecision` into `historical_falsification` and `prospective_supersession`. |
| 8 | Missing dedicated native execution acceptance scope | 001A guest archive `PASS` vs 001B static review `PASS` vs fresh guest VM `BLOCKED` | Added `AcceptanceDecision("native_direct_encoding_subtrial")` with `disposition="pass"`, `independent_audit="pass"`, `fresh_execution_status="blocked"`, and all 3 receipts (`rcpt-001a-native-guest`, `rcpt-001b-native-static`, `rcpt-native-fresh-blocked`). |

---

## 5. `AEL-AUD-03` (P2) — Verifier Scope & Control-to-Evidence Matrix

AEL `verified_by` bindings hash the text of bound tests to catch silent weakening (`drift/verifier-modified`), **not** to execute tests or certify that a test covers every clause in an entity's prose statement. Every control is now explicitly audited in `docs/evidence/control_matrix.json`:

| Control ID | Intended property | Bound verifier(s) | Actual executable assertion | Verification command | Recorded result | Scope & authority |
|---|---|---|---|---|---|---|
| `ctrl-fault-gqa-rope-skip-w1w3` | Compiled `NT_TEST` faults `1..4` (GQA, RoPE, skip, W1/W3) caught at first affected site | `file:scripts/interventions.py` | Runs `build/test.so` faults `1..4` and asserts exact `first_difference()` site/index (+ 48 edited branches) | `scripts/cpu python scripts/interventions.py <dir>` | **PASS** (5/5 faults + 48/48 branches) | Pilot fixtures; Author (001A) + Independent (001B, `AEL-AUDIT-001`) |
| `ctrl-fault-donor-alias` | Mutable `bytearray` donor alias with identical bytes rejected pre-dispatch | `tests/test_contract.py::Contracts::test_reject_alias_before_dispatch` | Patches `donor_value` to return `bytearray(raw)` and asserts `prepare()` raises `ValueError('at snapshot')` | `scripts/cpu make test` | **PASS** | Unit test; Author (001A) + Independent (001B, `AEL-AUDIT-001`) |
| `ctrl-noop-scale-and-prefix` | `factor=1.0` no-op at 3 editable sites + pre-edit prefix invariance + baseline immutability | `tests/test_contract.py::Contracts::test_branch_isolation_and_noop` | Asserts `first_difference is None` for `factor=1.0`, prefix `[:4]` byte equality, baseline digest unchanged *(does NOT test `add-zero`)* | `scripts/cpu make test` | **PASS** | `pilot-3`, L1, pos 4; Author (001A) + Independent (001B, `AEL-AUDIT-001`) |
| `ctrl-noop-outside-cone` | Final-block zeroing at pos 3 leaves prefix `[:3]` and (for `before_O`) suffix `[4:]` unchanged | `tests/test_contract.py::Contracts::test_outside_cone` | Asserts exact logit bytes on `[:3]` and `[4:]` *(does NOT test `add-zero`)* | `scripts/cpu make test` | **PASS** | `pilot-3`, L4, pos 3; Author (001A) + Independent (001B, `AEL-AUDIT-001`) |
| `ctrl-noop-add-zero` | Additive zero (`[0.0]*width`) at `residual.pre`, `attention.v`, `attention.mix.before_O` is bit-identical to baseline | `tests/test_numerical_contracts.py::NumericalContracts::test_add_zero_no_effect_controls` | Executes `operation='add'` with exact zero vectors at all 3 editable sites on `build/libnoetome.so` and asserts all 22 site byte arrays equal baseline | `scripts/cpu make test` | **PASS** *(new in remediation; corroborates 001B)* | `[1,42,128,310,511]`, L2, pos 2; Remediation Author + Prior 001B |
| `ctrl-stale-higher-kv-location` | Stale higher-layer KV diverges first at `attention.v` of `(p, level+1)` | `experiments/stale.py::first_stale` | Scans all 22 FP64 sites in timeline order; `main()` asserts `['attention.v', [p, level+1, ...]]` for `L<4` and `None` for `L=4` | `scripts/cpu python experiments/stale.py <dir>` | **PASS** (`384/384` `L<4`; `96/96` `L=4` `None`) | 480 pilot V branches; Author (001A) + Independent (001B, `AEL-AUDIT-001`) |
| `ctrl-stale-higher-kv-logit-threshold` | Stale KV causes `>1e-9` FP64 logit error in `384/384` `L<4` cases and `0.0` in `96/96` `L=4` controls; valid suffix/last/mix stay `<=1e-9` | `experiments/stale.py::main` | Asserts `(stale_max > 1e-9) == (level < 4)`, `replay_max <= 1e-9`, `last_only <= 1e-9`, `mix_max <= 1e-9`, reverse order, 8 SIGINT restores | `scripts/cpu python experiments/stale.py <dir>` | **PASS** (stale min `0.020851`, max `3.190388`; suffix max `4.2633e-14`) | 480 pilot V branches; Author (001A) + Independent (001B, `AEL-AUDIT-001`) |
| `ctrl-r1-dual-mode-equality` | Plain unmodified `build/r1` stdout logits equal traced `build/r1-trace` stdout & unpacked logits bit-for-bit | `test_inference.py::test_reference_chain`, `scripts/witnesses.py::upstream`, `test_numerical_contracts.py::test_r1_plain_vs_traced_equality` | Invokes **BOTH** `build/r1` and `build/r1-trace` and asserts byte equality *(single-call `reference/r1.py::run` runs one mode only; postcondition narrowed accordingly)* | `scripts/cpu make test && scripts/cpu python scripts/witnesses.py` | **PASS** | Strict profile; Author (001A) + Independent (001B, `AEL-AUDIT-001`) |
| `ctrl-numerical-envelopes-v1` | Executable `noetome/compare.py`, `experiments/stale.py`, `results/witnesses.json`, and `.ael/system.k` match frozen Protocol v1 | `tests/test_numerical_contracts.py` (4 contract methods) | Exact `Fraction` tolerances from `docs/PROTOCOL.md`, strict `>` boundaries, separated probability row-sum vs pilot distance, AST `1e-9` check, 6 witnesses failing | `scripts/cpu make test` | **PASS** *(author-verified; preserves Protocol v1 `FAIL`)* | Protocol v1 rules; Remediation Author (pending `001R`) |

---

## 6. `AEL-AUD-04` (P2) & `AEL-AUD-05` (P2) — CI Reporting & Reproducible Structural Challenges

### 6.1 Informational CI Workflow (`.github/workflows/ael-check.yml` + `tools/ael/ci_report.py`)

The workflow remains strictly informational (`continue-on-error: true` at the job level — never a merge gate) while eliminating silent failure masking:
- **Scoped installation & provenance:** Creates an isolated temp directory with a local `package.json`, installs `@0xff-ai/ael@0.2.0` via `npm install --ignore-scripts --no-audit --no-fund`, verifies registry signatures and build attestations via `npm audit signatures`, and verifies the Linux x86-64 binary SHA-256 (`ff46000f92a5188876b5d4d02f449a98fd42a89a87098cfb3cbc1aa3c8c669f8`).
- **Decoupled phases & unconditional summary:** `tools/ael/ci_report.py` runs `ael --no-daemon check --strict --depth`, `ael --no-daemon diff --base <base> --fail-on-breaking` (only when a valid comparison base exists — **never** silently substituting `HEAD`), and `tools/ael/verify_receipts.py` independently, preserving every exit code and generating a Markdown summary + JSON report even when one or more phases fail.
- **Accurate `--no-daemon` documentation:** Explicitly notes that `--no-daemon` disables the local AEL background daemon process and does **not** enforce kernel network isolation (true offline isolation is verified locally via `unshare -rn`).
- **Local verification of all 6 Sol CI cases + operational non-base failure (`tools/ael/test_ci_cases.py`):**

| Case | Scenario | Expected & observed classification | Internal exit |
|---|---|---|---:|
| `case1_initial_adoption` | Base commit without `.ael/` (`d32e71eb`) | `INITIAL_ADOPTION_CLEAN` (check `0`, diff skipped as initial adoption) | `0` |
| `case2_structural_failure_with_diff` | Broken symbol anchor (`nt_phase -> audit_phase`) | `ATTENTION_STRUCTURAL_FAILURE` (check `1`, diff **still executed** and drift surfaced in summary) | `1` |
| `case3_breaking_change` | Static forbidden import in `reference/fp64.py` | `ATTENTION_BREAKING_CHANGE` (check `1`, diff `1`, `arch/forbidden-dep`) | `1` |
| `case4_lock_update_review` | Relocked verifier modification (`test_outside_cone`) | `REVIEW_REQUIRED` (check `0`, diff `0`, `locked_changes` highlighted for review) | `0` |
| `case5a_unavailable_base` | Missing/unfetched commit SHA `0000...` | `ATTENTION_OPERATIONAL_ERROR` (never falls back to `HEAD`) | `1` |
| `case5b_operational_diff_error` | KCL schema error causing `ael diff` exit `70` | `ATTENTION_OPERATIONAL_ERROR` (exit `70` preserved & surfaced) | `1` |
| `case6_manual_dispatch` | `workflow_dispatch` without base | `MANUAL_DISPATCH_CLEAN` (diff explicitly skipped; check + receipts reported) | `0` |

### 6.2 Reproducible Structural Challenge Suites (`docs/ael/challenge_fixtures.json` + `tools/ael/run_challenges.py`)

Both suites execute inside disposable `tempfile.TemporaryDirectory()` clones/worktrees and never run destructive Git commands against the caller's checkout:
1. **`original-17` (exact historical replay against `40f47af2428628e0f98757737ebd4b176d2821ac`):** Recovered verbatim from local `scratch/run_challenges.py` with zero alteration to historical inputs or outcomes. All **`17/17`** cases reproduced their exact recorded exit codes and diagnostic rules (`C01a`–`C09`, including the 6 verified AEL blind spots `C02b`, `C04a`, `C05a`, `C05b`, `C06b`, `C09`).
2. **`remediation-regression` (`R01`–`R16` against remediated `HEAD`):** **`16/16`** matched expected classifications, covering Sol's structural findings (`S02`–`S15`), numerical envelope mutations (`R01`–`R08`, `R10`), ghost receipt detection (`R09`), `RefutedExplanation` schema check (`R11`), `206/206` broken-anchor paradox (`R12`), relocked verifier review (`R13`), static forbidden import (`R14`), `206/207` unowned-file + ignored `build/` (`R15`), and unverified invariant (`R16`).

---

## 7. `AEL-AUD-06` (P2) — Exploratory Pilot Benchmark Calibration & `NOETOME-AEL-002` Handoff

### 7.1 Corrected Descriptive Metrics (Zero Accounting Residual)

All metrics below are regenerable from shareable compact evidence (`docs/ael/benchmark_pilot_evidence.json`) via `python tools/ael/benchmark_audit.py` and match Sol's `benchmark-recalculated.json` identically across all 22 paired cells. Tool accounting is now closed to **zero** unaccounted calls per cell by explicitly recording `send_message_calls = 1` (each subagent's final reply call to the parent).

| Metric | `A_large` (Control) | `B_large` (AEL bundle) | Large Δ | `A_small` (Control) | `B_small` (AEL bundle) | Small Δ |
|---|---:|---:|---:|---:|---:|---:|
| Model config label *(both hosted; 0 local models)* | `gemini-4-neon-xhigh` | `gemini-4-neon-xhigh` | — | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` | — |
| Direct `read_file` calls | `62` | `9` | **−85.5%** | `12` | `0` | **−100.0%** |
| Unique directly read files | `62` | `7` | **−88.7%** | `12` | `0` | **−100.0%** |
| Indirect AEL CLI commands (`ael ...`) | `0` | `31` | `+31` | `0` | `6` | `+6` |
| Other shell commands (`find`/`grep`/`ls`) | `3` | `0` | `−3` | `2` | `0` | `−2` |
| Final reply tool call (`send_message`) | `1` | `1` | `0` | `1` | `1` | `0` |
| Total tool calls *(residual = 0 in all 4 cells)* | `66` | `41` | **−37.9%** | `15` | `7` | **−53.3%** |
| Planner turns | `17` | `15` | −11.8% | `16` | `8` | −50.0% |
| Tool output characters (direct + AEL stdout) | `327,471` | `278,059` | −15.1% | `94,128` | `51,803` | −45.0% |
| Peak reported context occupancy (tokens) | `164,423` | `116,618` | −29.1% | `49,114` | `31,653` | −35.6% |
| Summed new input tokens | `166,499` | `118,690` | −28.7% | `67,519` | `37,084` | −45.1% |
| Summed cache-read tokens | `1,368,705` | `818,832` | −40.2% | `399,419` | `132,468` | −66.8% |
| Summed total input tokens (`new + cache`) | `1,535,204` | `937,522` | −38.9% | `466,938` | `169,552` | −63.7% |
| Summed output tokens | `31,403` | `26,393` | −16.0% | `6,600` | `6,339` | −4.0% |
| Wall clock time (seconds) | `273.0` | `217.0` | −20.5% | `32.0` | `20.0` | −37.5% |

### 7.2 Retraction of Quality Claim & Empirical Finding of Spec-Error Propagation

Post-hoc re-inspection of the four recovered subagent answers **falsified** the original `docs/AEL-001.md` narrative claim of *"near-ceiling architectural accuracy on Q1–Q4 with zero hallucinations"* and exposed a consequential failure mode directly relevant to Recension Research's core question:

1. **Spec-error propagation in AEL-assisted runs (`B_large` and `B_small`):** Because Condition B instructed agents to orient from `.ael/` first, **`B_large` inherited all three pre-remediation `.ael/` provenance defects** (`GCC 15` instead of `GCC 16.2.1`, `mpmath` instead of 200-bit `MPFR`, and unverified public `d1a8aa2`), plus one script misattribution (`scripts/crosscheck.py` for Clang cross-check instead of `experiments/profiles.py`). By contrast, **`A_large` read `results/toolchain.txt` directly and accurately reported `GCC 16.2.1` and `Clang 23.1.7`**. Likewise, **`B_small` (0 direct file reads) propagated `mpmath` and unverified `d1a8aa2` verbatim.**
2. **Shallow-query omission and paraphrase hallucination in `B_small`:** Running only 6 high-level AEL queries and zero file reads, `B_small` retrieved exact component forbids and all 5 verifier symbols on `noetome/compare.py`, but omitted the Rust rejected-alternative rationale on Q1(b), omitted all pilot-3 numbers on Q4(a), and fabricated vague filler (*"rules out arbitrary non-convex artifacts and bounds local response variations"*) instead of the actual $B \ge 0$ convexity inequality.
3. **Direct-inspection errors in `A_small`:** Without AEL, `A_small` accurately extracted pilot-3 numbers and the $B \ge 0$ convexity inequality from `docs/CURVATURE.md`, but **falsely claimed** that *"`noetome/compare.py` does not contain an `evaluate` function"* (it does) and recommended `pytest tests/` instead of Noetome's `unittest` suite.

**Methodological confounds & adoption verdict:** This pilot (`n=1/cell`, author-written questions, no blinded scoring, bundled curated knowledge + retrieval prompt + AEL CLI, zero local models, zero compaction tests) **cannot isolate AEL's causal contribution**. Accordingly, AEL's adoption recommendation is formally downgraded to **`RESEARCH ONLY`**.

### 7.3 Methodological Handoff for Future `NOETOME-AEL-002` (Not Executed Here)

Any future evaluation intended to test whether AEL merits broader adoption should be preregistered before held-out tasks are written and satisfy six design requirements:
1. **Four-arm factorial decomposition:** (i) raw repo access, (ii) equivalent curated Markdown knowledge with matched retrieval prompt (isolating curation from AEL), (iii) AEL retrieval over equivalent knowledge, and (iv) progressive AEL retrieval **with mandatory primary-source verification** (directly testing mitigation of spec-error propagation).
2. **Independent task authorship & blinded rubric scoring:** Held-out architecture, bug-localization, and epistemic-boundary tasks authored by a separate reviewer and scored blindly against verifiable ground-truth checklists.
3. **Seeded spec-error injection probe:** Intentionally plant a controlled provenance error in both curated Markdown and `.ael/` in a dedicated stress arm to measure whether agents verify primary artifacts or propagate curated errors.
4. **Actual local-weight models & controlled context compaction:** Evaluate real local models alongside frontier models, and inject deterministic mid-task context compaction rather than extrapolating from hosted Flash-Lite runs.
5. **Repeated trials (`n >= 3`–`5` per cell) & paired accounting:** Report medians/IQRs alongside per-call tool counts, direct vs indirect bytes, and primary-source verification rates.
6. **Zero runtime coupling:** Retain strict separation between AEL tooling and Noetome's computational instrument.

---

## 8. `AEL-AUD-07` (P3) — Structural Coverage & Diagnostic Interpretation

### 8.1 Pre- vs Post-Remediation Structural Inventory (9 Distinct Metrics)

| Metric | Baseline PR #2 (`c627cfb4`) | Post-remediation (`noetome-ael-remediation-001`) | Interpretation |
|---|---:|---:|---|
| Loaded typed entities | `78` | `86` (`+8`) | `+3` decisions (`native_direct_encoding_subtrial` + 2 `RefutedExplanation`s), `+2` separated `NumericalEnvelope`s, `+3` `Measure`s |
| Components | `11` | `11` | Production module partitioning unchanged |
| Owned production files | `48` (`0` unowned, `0` multi-owned) | `48` (`0` unowned, `0` multi-owned) | File-level ownership of Noetome's production Python/C tree unchanged |
| Ignored files (`kcl.mod` `[ael] ignore`) | `8` | `14` (`+6`) | Excludes `tests/**`, `build/**`, `data/**`, and remediation tooling (`tools/ael/**`) from the production denominator |
| Indexed public declarations | `206 / 206` (`100.0%`) | `206 / 206` (`100.0%`) | Public C/Python declarations inside owned files **only** — **not** code/behavior/scientific coverage |
| Concrete code anchors parsed (`code = [...]`) | `92` sym occ (`83` distinct), `9` file (`9` distinct) | `92` sym occ (`83` distinct), `9` file (`9` distinct) | Anchors binding operations/interfaces/components to concrete symbols/files |
| Locked entities (`.ael/ael.lock`) | `47` | `52` (`+5`) | Entities owning at least one locked verifier or locked signature |
| Verifier binding occurrences (`distinct targets`) | `88` (`31` distinct: `29` sym + `2` file) | `111` (`37` distinct: `35` sym + `2` file) | `+6` distinct new independent contract test methods in `tests/test_numerical_contracts.py` |
| Signature entries (`distinct keys`) | `92` (`81` distinct) | `92` (`81` distinct) | Unchanged — confirms zero edits to Noetome's computational signatures |

### 8.2 Excluded / Incompletely Inspected Material & Diagnostic Caveats

- **Explicitly outside AEL 0.2.0's coverage denominator:** (1) private/internal helper symbols, (2) function bodies outside explicitly `@ael-label`-marked blocks or `verified_by` BLAKE3 hashes, (3) experimental JSON/CSV fixtures (`tests/fixtures/**`, `results/**`), (4) build configuration (`Makefile`, `experiments/profiles.mk`), (5) native assembly & machine code (`native/dot.S`, `native/encode.py` byte semantics), (6) generated binaries/artifacts (`build/**`, `data/**`), (7) external local-only evidence archives, and (8) dynamic runtime edges (`ctypes.CDLL`, `subprocess.run`, `importlib`).
- **Why `206/206` survives a broken anchor (verified in `R12` / Sol `S02`):** AEL computes `modeled_public_symbols / total_public_symbols` by checking whether each indexed public declaration resides in a file owned by a component. Renaming `nt_phase -> audit_phase` in `src/core.h`/`src/core.c` keeps `206` declarations inside component-owned files — so coverage stays `206/206` even while `ael check` fails with `bind/broken-anchor:error`! Conversely, adding an unowned root file (`audit_extra.py`) alongside an ignored `build/audit_extra.py` (`R15` / Sol `S13`) moves coverage to `206/207` with `bind/unowned-file:error` while ignoring `build/`.
- **Why `drift/invariant-changed` is advisory only:** When a bound implementation symbol's body changes while its signature stays identical, AEL can emit an advisory cue (`drift/invariant-changed`) — this neither proves a semantic bug nor proves behavioral equivalence when absent (as demonstrated by `C09` and `R04`).

---

## 9. Verification Summary, Lockfile Delta & Preservation of Scientific Integrity

### 9.1 Full Verification Results (Author-Verified on Arch Workstation)

| Check | Exact command | Observed result |
|---|---|---|
| Protected computational diff | `git diff --stat c627cfb4 -- src/ noetome/ reference/ native/ results/ experiments/ scripts/ tests/fixtures/ tests/test_{arithmetic,contract,inference}.py tests/*.c docs/PROTOCOL.md docs/ACCEPTANCE.md docs/ael-001-results.json` | **Empty (0 files changed)** |
| AEL strict/deep check | `ael --no-daemon check --strict --depth` | **`0` errors, `0` warnings**, `86` entities, `206/206` indexed public declarations, `111/111` verifiers resolved |
| Offline kernel-isolated determinism | `unshare -rn ael --no-daemon check --strict --depth --json` (×2) | **Exit `0`**, byte-identical JSON SHA-256 across both runs |
| Evidence receipt verification | `python tools/ael/verify_receipts.py` | **`12` receipts** (`5 verified_in_checkout`, `4 attested_local_only`, `1 unavailable_in_public_repo`, `2 not_executed`), `50` `.ael/` refs checked, **`0` errors** |
| Build & unit tests (+ 7 new contract tests) | `make fetch && scripts/cpu make all build/probe build/suffix.so build/bench && scripts/cpu make test` | **`28/28` PASS in `2.323s` (`0` skipped)** — all 21 original tests + all 7 `tests/test_numerical_contracts.py` tests |
| Sanitizers (ASan + UBSan) | `scripts/cpu make sanitize sanitize-suffix` | **PASS** (`10` attention + `104` safety + `6` suffix controls) |
| Independent witness oracle (R1 vs R2) | `scripts/cpu python scripts/witnesses.py` | **`reproduced: True`, `6/6` witnesses** (Protocol v1 `FAIL` preserved) |
| Complete portable suite | `scripts/cpu python scripts/suite.py <fresh_dir>` | **Exit `1` (`25` steps, `561.44s`)**; nonzero ONLY in `boundary` (`1`) and `replication` (`1`); `decisions.json`: `pilots=PASS`, `boundary=FAIL`, `confirmation=PASS`, `replication=FAIL`, `edits=PASS`, `replay=PASS`, `repeat=PASS`, `repeat-edits=PASS`, `portable=FAIL` |
| CI 7-case reporting harness | `python tools/ael/test_ci_cases.py` | **`7/7` PASS** (all 6 Sol cases + exit-70 operational diff case) |
| Structural challenge suites | `python tools/ael/run_challenges.py --suite all` | **`33/33` PASS** (`17/17` `original-17` vs `40f47af` + `16/16` `remediation-regression` vs `HEAD`) |
| Pilot benchmark recalculator | `python tools/ael/benchmark_audit.py` | **Exit `0`**, `0` diffs vs Sol's `benchmark-recalculated.json`, `0` unaccounted tools, `0` private-path leaks |
| Live GitHub Actions CI | `.github/workflows/ael-check.yml` on Draft PR | Informational (`continue-on-error: true`); scoped temp install + `npm audit signatures` + binary SHA-256 + decoupled check/diff/receipts + unconditional step summary (verified on draft PR Actions run; see PR Checks tab & handoff record) |

### 9.2 Reviewed `.ael/ael.lock` & `ael diff --base c627cfb4` Summary

Against starting baseline `c627cfb4`, `ael diff --base c627cfb4` reports exactly **4 intentional breaking structural changes** (all required by `AEL-AUD-01`/`03`/`07`):
1. `invariant.v1_pilot_probability_distance_envelope.bounds`: narrowed `workload` scope from conflated all-sequences+pilot wording to pilot-only (`pilot=True`), while creating separate `v1_probability_row_sum_envelope` for all sequences.
2. `operation.upstream_r1::run_upstream.post`: narrowed single-call postcondition to reflect single-mode execution (`trace=False` OR `trace=True`), moving dual-mode comparison exclusively to dual-mode verifiers.
3. `operation.upstream_r1::run_upstream.errors`: updated error documentation alongside postcondition scope fix.
4. `.ael/kcl.mod`: added `tools/ael/**` to `[ael] ignore` so remediation helper scripts do not pollute Noetome's production `48`-file / `206`-declaration denominator.

All **5 newly locked entities** (`v1_probability_row_sum_envelope`, `fp64_last_row_value_identity_envelope`, `v1_relative_slope_coeff`, `probability_row_sum_limit`, `fp64_last_row_logit_error`) and **23 newly locked verifier occurrences** (`88 -> 111`, adding the 6 distinct test methods in `tests/test_numerical_contracts.py` plus corrected `experiments/stale.py::main` and `scripts/witnesses.py::upstream` bindings) were reviewed directly via `ael diff`. Zero computational signatures changed (`92` entries / `81` distinct keys unchanged).

---

## 10. Fresh-Checkout Reproduction Instructions

```bash
# 1. Clone and check out remediation branch
git clone https://github.com/noctem-o/noetome.git noetome-rem
cd noetome-rem
git checkout noetome-ael-remediation-001

# 2. Install pinned @0xff-ai/ael@0.2.0 in an isolated temp directory with signature + SHA-256 verification
AEL_DIR=$(mktemp -d)
printf '{"name":"ael-tool","private":true}\n' > "$AEL_DIR/package.json"
npm --prefix "$AEL_DIR" install --ignore-scripts --no-audit --no-fund @0xff-ai/ael@0.2.0
npm --prefix "$AEL_DIR" audit signatures
printf '%s  %s\n' \
  "ff46000f92a5188876b5d4d02f449a98fd42a89a87098cfb3cbc1aa3c8c669f8" \
  "$AEL_DIR/node_modules/@0xff-ai/ael-linux-x64/bin/ael" | sha256sum -c -
export PATH="$AEL_DIR/node_modules/.bin:$PATH"

# 3. Run AEL structural check (and optional true network-isolated offline check on Linux)
ael --no-daemon check --strict --depth
unshare -rn ael --no-daemon check --strict --depth --json > /tmp/ael_1.json
unshare -rn ael --no-daemon check --strict --depth --json > /tmp/ael_2.json
cmp -s /tmp/ael_1.json /tmp/ael_2.json && echo "DETERMINISTIC_OFFLINE_OK"

# 4. Verify evidence receipts, pilot benchmark packet, CI 7-case harness, and 33 structural challenges
python tools/ael/verify_receipts.py
python tools/ael/benchmark_audit.py > /tmp/benchmark_recalc.json
python tools/ael/test_ci_cases.py
python tools/ael/run_challenges.py --suite all --out /tmp/challenges.json

# 5. Run Noetome's scientific verification (zero AEL runtime dependency)
make fetch
scripts/cpu make all build/probe build/suffix.so build/bench
scripts/cpu make test sanitize sanitize-suffix
scripts/cpu python scripts/witnesses.py
# Optional full portable suite (expected exit 1: portable=FAIL, edits=PASS, replay=PASS):
# scripts/cpu python scripts/suite.py /tmp/noetome-portable-suite
```

---

## 11. Handoff for Independent Remediation Audit (`NOETOME-AEL-AUDIT-001R`)

Recommended independent checks for GPT-6.2 Sol:
1. **Commit & protected-diff check:** Verify `git diff c627cfb4..HEAD` leaves `src/`, `noetome/`, `reference/`, `native/`, `results/`, `experiments/`, `scripts/`, existing `tests/*`, `docs/PROTOCOL.md`, `docs/ACCEPTANCE.md`, and `docs/ael-001-results.json` byte-identical, and confirm `NOETOME-001C` isolation.
2. **Adversarial contract mutations (`AEL-AUD-01`):** Independently mutate `noetome/compare.py` (slope, floors, comparator `>` to `>=`, `RESIDUAL` set, row-sum `1e-5`, pilot vs non-pilot branch), `experiments/stale.py` (`1e-9` thresholds), and `.ael/system.k` (prose and `Bound.limit`) and verify `tests/test_numerical_contracts.py` catches each without circularity.
3. **Receipt & provenance verification (`AEL-AUD-02`):** Run `python tools/ael/verify_receipts.py`, inspect `ael inspect refuted`, inspect `native_direct_encoding_subtrial` and `rcpt-protocol-v1` chronology notes, and verify a mutated receipt/document triggers exit `1`.
4. **Control-matrix audit (`AEL-AUD-03`):** Verify `test_add_zero_no_effect_controls` and `test_r1_plain_vs_traced_equality` execute real C/upstream binaries (not mocks) and confirm `control_matrix.json` accurately maps every assertion.
5. **CI & structural replay (`AEL-AUD-04`/`05`):** Run `python tools/ael/test_ci_cases.py`, inspect the live GitHub Actions workflow run and step summary on the draft PR, and execute `python tools/ael/run_challenges.py --suite all` from a clean clone (confirming zero mutations to the source checkout).
6. **Benchmark & coverage audit (`AEL-AUD-06`/`07`):** Run `python tools/ael/benchmark_audit.py` against `docs/ael/benchmark_pilot_evidence.json`, cross-check against Sol's `benchmark-recalculated.json`, verify the spec-error propagation findings against local transcripts if desired, and confirm all 9 structural coverage counts and `RESEARCH ONLY` adoption framing.
7. **Scientific preservation check:** Confirm `scripts/witnesses.py` (`reproduced: True`, 6/6) and `scripts/suite.py` (exit `1`, `portable=FAIL`, `edits=PASS`, `replay=PASS`) remain unchanged.
