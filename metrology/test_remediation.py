"""Targeted regression tests for NOETOME-001E (F01-F04) and NOETOME-001E-R2 (001E-R-01..04)."""

import copy
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from metrology import edits, metrics, oracle, pilot, plan, recheck, report, run


def dummy_sites(n, dtype=np.float64):
    arrays = {k: np.zeros(oracle.shape(i, n), dtype) for i, k in enumerate(oracle.NAMES)}
    arrays[metrics.PROB][:, :, :, 0] = 1.0
    return arrays


def make_effect_record(
    *,
    strict_delta,
    phase64_delta,
    fp64_delta,
    r2_delta,
    mp_delta=None,
    realized=None,
    pair=(271, 277),
):
    estimates = {}
    for k, d in (
        ("strict", strict_delta),
        ("phase64", phase64_delta),
        ("fp64", fp64_delta),
        ("r2", r2_delta),
    ):
        db = plan.DEADBAND[k]
        sgn = "positive" if d > db else "negative" if d < -db else "unresolved"
        estimates[k] = dict(
            m0=3.0,
            m1=3.0 + d,
            delta=d,
            absolute=abs(d),
            sign=sgn,
            cancellation=None if d == 0 else (6.0 + abs(d)) / abs(d),
            top_before=[pair[0], pair[1]],
            top_after=[pair[0], pair[1]],
            pair_ranks=[0, 1],
            rank_slots=0,
            logit_delta_abs=[0.0, 0.0, abs(d)],
        )
    contrasts = {}
    for k, d in (("strict", strict_delta), ("phase64", phase64_delta), ("r2", r2_delta)):
        e = d - fp64_delta
        contrasts[k] = dict(
            E=e,
            absolute=abs(e),
            baseline_error=0.0,
            edited_error=e,
            relative=None if abs(fp64_delta) <= plan.DEADBAND["fp64"] else abs(e / fp64_delta),
            all_logits_abs=[0.0, 0.0, abs(e)],
            max_index=[0, 0],
            signed_at_max=e,
        )
    eff = dict(pair=list(pair), estimates=estimates, contrasts=contrasts)
    if realized is not None:
        eff["realized"] = realized
    if mp_delta is not None:
        eff["mpfr"] = dict(
            delta=mp_delta,
            decimal=f"{mp_delta:.30e}",
            decimal256=f"{mp_delta:.30e}",
            convergence=0.0,
            strict_minus_mp=strict_delta - mp_delta,
            phase64_minus_mp=phase64_delta - mp_delta,
            fp64_minus_mp=fp64_delta - mp_delta,
            r2_minus_mp=r2_delta - mp_delta,
        )
        eff["oracle_logits"] = {
            k: dict(index=[0, 0], signed=0.0, maximum=0.0)
            for k in ("strict", "phase64", "fp64", "r2")
        }
    return dict(pair=list(pair), effect=eff)


class TestF01RealizedDoseReporting(unittest.TestCase):
    def test_effect_row_separates_requested_and_realized_fp64_delta(self):
        case = dict(key="prefix-00-shuffle")
        h = 2**-30
        req_factor = 1.0 - h
        true_fp64 = -8.096812109670282e-11
        branch = dict(
            key="plus_2",
            spec=dict(site="attention.mix.before_O", operation="scale", factor=req_factor),
            oracle=True,
        )
        rec = make_effect_record(
            strict_delta=0.0,
            phase64_delta=0.0,
            fp64_delta=true_fp64,
            r2_delta=-8.100187187665142e-11,
            mp_delta=-8.09865800680899e-11,
            realized=dict(
                factor=1.0,
                fp64_delta=0.0,
                dose_component=-true_fp64,
                arithmetic_component=0.0,
            ),
        )
        row = report.effect_row(case, branch, rec)
        self.assertEqual(row["fp64_delta"], true_fp64)
        self.assertEqual(row["requested_factor"], req_factor)
        self.assertEqual(row["realized_factor"], 1.0)
        self.assertEqual(row["realized_fp64_delta"], 0.0)
        self.assertEqual(row["dose_component"], -true_fp64)
        self.assertEqual(row["arithmetic_component"], 0.0)
        self.assertAlmostEqual(
            row["dose_component"] + row["arithmetic_component"],
            row["strict_delta"] - row["fp64_delta"],
            places=20,
        )
        self.assertNotIn("factor", row)

        # Case without realized-dose discrepancy must remain unaffected.
        branch_exact = dict(
            key="plus_0",
            spec=dict(site="attention.mix.before_O", operation="scale", factor=1.0 - 2**-10),
            oracle=True,
        )
        rec_exact = make_effect_record(
            strict_delta=-8.77e-5,
            phase64_delta=-7.44e-5,
            fp64_delta=-8.48e-5,
            r2_delta=-8.48e-5,
            mp_delta=-8.48e-5,
            realized=None,
        )
        row_exact = report.effect_row(case, branch_exact, rec_exact)
        self.assertEqual(row_exact["fp64_delta"], -8.48e-5)
        self.assertNotIn("realized_fp64_delta", row_exact)
        self.assertNotIn("realized_factor", row_exact)

    def test_responses_preserves_fp64_resolution_and_h_2m30_finite_differences(self):
        case = dict(key="boundary-31")
        rows = []
        # Populate h = 2^-10, 2^-20, 2^-30
        specs = [
            (0, 2**-10, 3.55e-5, -3.55e-5, 3.55e-5, -3.55e-5, False),
            (1, 2**-20, 3.467e-8, -3.467e-8, 0.0, 0.0, False),
            (2, 2**-30, 3.385203228845057e-11, -3.385025593161117e-11, 0.0, 0.0, True),
        ]
        for idx, h, fp_p, fp_m, b32_p, b32_m, collapsed in specs:
            for sgn, sign_val, fp_d, b32_d in (
                ("plus", 1, fp_p, b32_p),
                ("minus", -1, fp_m, b32_m),
            ):
                req_f = 1.0 - sign_val * h
                br = dict(
                    key=f"{sgn}_{idx}",
                    spec=dict(site="attention.mix.before_O", operation="scale", factor=req_f),
                    oracle=True,
                )
                realized = (
                    dict(
                        factor=1.0,
                        fp64_delta=0.0,
                        dose_component=-fp_d,
                        arithmetic_component=b32_d,
                    )
                    if collapsed
                    else None
                )
                rec = make_effect_record(
                    strict_delta=b32_d,
                    phase64_delta=b32_d,
                    fp64_delta=fp_d,
                    r2_delta=fp_d - 1e-15,
                    mp_delta=fp_d,
                    realized=realized,
                )
                rows.append(report.effect_row(case, br, rec))

        res = report.responses(rows, plan.DEADBAND)
        # All 6 rows have |fp64_delta| > 2e-11, so all 6 must be counted as FP64-resolved.
        self.assertEqual(res["strict"]["resolved_fp64"], 6)
        self.assertEqual(res["phase64"]["resolved_fp64"], 6)
        self.assertEqual(res["strict"]["raw_zero"], 4)

        h2 = 2**-30
        a, b = 3.385203228845057e-11, -3.385025593161117e-11
        d2 = res["differences"]["boundary-31"][2]
        self.assertEqual(d2["strict"], [0.0, 0.0])
        self.assertEqual(d2["phase64"], [0.0, 0.0])
        self.assertEqual(d2["fp64"], [report.clean((a - b) / (2 * h2)), report.clean((a + b) / (h2 * h2))])
        self.assertEqual(d2["fp64_realized"], [0.0, 0.0])


class TestF02PilotJsonSerialization(unittest.TestCase):
    def test_pilot_execute_serializes_native_booleans_without_typeerror(self):
        # Mock heavy evaluators to run pilot.execute() end-to-end quickly on exact pilot-3 shape.
        ids = json.loads(Path("tests/fixtures/pilot-3.json").read_bytes())
        n = len(ids)

        class FakeEngine:
            def run(self, tokens, mode="full"):
                out = dummy_sites(len(tokens), np.float64)
                out["logits"][-1, 346] = 2.0
                out["logits"][-1, 385] = 1.445
                return out, {}

        def fake_weights():
            w = {"norm.weight": np.ones(64, dtype=np.float64), "output.weight": np.zeros((512, 64), dtype=np.float64)}
            w["output.weight"][346, 0] = 1.0
            return w

        def fake_fp64_eval(w, tokens):
            out = dummy_sites(len(tokens), np.float64)
            out["residual.post"][-1, 4, 0] = 1.0
            out["logits"][-1, 346] = 2.0
            out["logits"][-1, 385] = 1.445
            return out

        def margin_shift(alpha):
            # Smooth curve matching pilot-3 qualitative signs: slope -0.113125, root ~0.52807681
            return -0.113125 * alpha + 0.21422 * (alpha * alpha)

        def fake_native(engine, tokens, spec, base):
            alpha = 1.0 - spec["factor"]
            out = {"logits": base["logits"].copy()}
            out["logits"][-1, 346] += margin_shift(alpha)
            return out, {}, None

        def fake_ref(w, tokens, spec):
            alpha = 1.0 - spec["factor"]
            out = {"logits": np.zeros((len(tokens), 512), dtype=np.float64)}
            out["logits"][-1, 346] = 2.0 + margin_shift(alpha)
            out["logits"][-1, 385] = 1.445
            return out

        def fake_oracle(tokens, pair, spec=None):
            alpha = 0.0 if spec is None else (1.0 - spec["factor"])
            v346 = 2.0 + margin_shift(alpha)
            v385 = 1.445
            mp = dict(p200=[f"{v346:.30f}", f"{v385:.30f}"], p256=[f"{v346:.30f}", f"{v385:.30f}"])
            return None, None, None, mp

        engines = {k: FakeEngine() for k in ("strict", "phase64", "fp64")}
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(pilot, "engines_and_weights", return_value=(engines, fake_weights())),
            patch.object(pilot, "identity", return_value={"mock": True}),
            patch.object(pilot.fp64, "evaluate", side_effect=fake_fp64_eval),
            patch.object(pilot.fp64, "block_weights", return_value={}),
            patch.object(pilot, "tangent", return_value=np.full((n, 64), -0.113125 / 64.0)),
            patch.object(pilot.edits, "native", side_effect=fake_native),
            patch.object(pilot.edits, "reference", side_effect=fake_ref),
            patch.object(pilot.oracle, "evaluate", side_effect=fake_oracle),
            redirect_stdout(io.StringIO()),
        ):
            out_dir = Path(td) / "pilot_out"
            rc = pilot.execute(out_dir)
            self.assertIn(rc, (0, 1))
            self.assertTrue((out_dir / "pilot.csv").is_file())
            self.assertTrue((out_dir / "mpfr.json").is_file())
            self.assertTrue((out_dir / "pilot.json").is_file())
            data = json.loads((out_dir / "pilot.json").read_text())
            self.assertIsInstance(data["checks"]["positive_baseline"], bool)
            self.assertTrue(all(type(v) is bool for v in data["checks"].values()))


class TestF03RecheckCoverageAndExits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.td = Path(cls._td.name)

        # Build two tiny real runs: one full=True (oracle=True) and one logits-only (oracle=False).
        def make_run(name, oracle_flag, include_unit=False):
            root = cls.td / name
            branches = [dict(key="base", spec=None, oracle=oracle_flag)]
            if include_unit:
                branches.append(dict(key="unit", spec=edits.treatments(4)["unit"], oracle=oracle_flag))
            case = dict(key="toy", arm="fixture", tokens=[1, 71, 200, 94], branches=branches)
            with (
                patch.object(edits, "PANEL", ("toy",)),
                patch.object(plan, "inventory", return_value=([case], {})),
                redirect_stdout(io.StringIO()),
            ):
                rc = run.run(root, "calibration")
            assert rc == 0, f"setup run {name} failed"
            return root

        cls.full_root = make_run("full_valid", True, include_unit=True)
        cls.logits_root = make_run("logits_only", False, include_unit=False)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "metrology.recheck", *map(str, args)],
            capture_output=True,
            text=True,
        )

    def test_1_complete_valid_evidence(self):
        cp = self.run_cli(self.full_root)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["nonpassing"], {})
        self.assertTrue(data["coverage"]["all_22_sites_recomputed_from_disk"])
        self.assertEqual(data["coverage"]["logits_only_branches"], 0)
        self.assertEqual(data["coverage"]["summary_only_intermediate_sites"], 0)
        self.assertIsNone(data["coverage"]["repeat_corroboration"])

    def test_2_valid_logits_only_limited_coverage_and_repeat_corroboration(self):
        cp = self.run_cli(self.logits_root)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertFalse(data["coverage"]["all_22_sites_recomputed_from_disk"])
        self.assertEqual(data["coverage"]["logits_only_branches"], 1)
        self.assertEqual(data["coverage"]["summary_only_intermediate_sites"], 21)
        self.assertEqual(data["coverage"]["recomputed_site_comparisons"], 1)
        self.assertIsNone(data["coverage"]["repeat_corroboration"])

        # Summary-only repeat receipt (no sibling 00.json..09.json) validates schema/totals only
        # and must NOT promote coverage to verified per-process reconciliation (001E-R-02).
        idx = recheck.read(self.logits_root / "index.json")
        manifest = recheck.read(self.logits_root / "manifest.json")
        rec = recheck.read(self.logits_root / "toy/base/record.json")
        sum_dir = self.td / "repeat_summary_only"
        sum_dir.mkdir(exist_ok=True)
        rep_path = sum_dir / "summary.json"
        pids = list(range(100, 110))
        rep_payload = dict(
            status="PASS",
            pids=pids,
            mismatches=[],
            totals=dict(fp64=1, phase64=1, r1=1, r2=1, strict=10),
            manifest_sha256=idx["manifest_sha256"],
        )
        rep_path.write_text(json.dumps(rep_payload))
        cp2 = self.run_cli(self.logits_root, "--repeat", rep_path)
        self.assertEqual(cp2.returncode, 0, cp2.stderr)
        data2 = json.loads(cp2.stdout)
        rc2 = data2["coverage"]["repeat_corroboration"]
        self.assertEqual(data2["coverage"]["scope"], "partial_disk_logits_plus_repeat_summary_only")
        self.assertTrue(rc2["summary_integrity_verified"])
        self.assertFalse(rc2["per_process_receipts_reconciled"])
        self.assertFalse(rc2["verified"])
        self.assertFalse(rc2["covers_all_22_sites_for_all_branches"])
        self.assertEqual(rc2["assurance_level"], "recorded_aggregate_summary")

        # Providing all 10 per-process receipts bound to record["digests"] yields reconciled receipt assurance.
        full_rep_dir = self.td / "repeat_with_receipts"
        full_rep_dir.mkdir(exist_ok=True)
        full_rep_path = full_rep_dir / "summary.json"
        full_rep_path.write_text(json.dumps(rep_payload))
        strict_bin = manifest["identity"]["build"]["strict"]["sha256"]
        for i, pid in enumerate(pids):
            dig = (
                dict(
                    strict=rec["digests"]["strict"],
                    phase64=rec["digests"]["phase64"],
                    fp64=rec["digests"]["fp64"],
                    r2=rec["digests"]["r2"],
                    r1=rec["digests"]["strict"],
                )
                if i == 0
                else dict(strict=rec["digests"]["strict"])
            )
            (full_rep_dir / f"{i:02d}.json").write_text(
                json.dumps(
                    dict(
                        pid=pid,
                        all_paths=(i == 0),
                        manifest_sha256=idx["manifest_sha256"],
                        binary=strict_bin,
                        rows={"toy/base": dict(digests=dig, mismatch=[])},
                    )
                )
            )
        cp3 = self.run_cli(self.logits_root, "--repeat", full_rep_path)
        self.assertEqual(cp3.returncode, 0, cp3.stderr)
        data3 = json.loads(cp3.stdout)
        rc3 = data3["coverage"]["repeat_corroboration"]
        self.assertEqual(
            data3["coverage"]["scope"], "partial_disk_logits_plus_reconciled_repeat_receipts"
        )
        self.assertEqual(rc3["assurance_level"], "independently_reconciled_repeat_receipts")
        self.assertTrue(rc3["verified"])
        self.assertTrue(rc3["per_process_receipts_reconciled"])
        self.assertFalse(data3["coverage"]["all_22_sites_recomputed_from_disk"])
        self.assertFalse(rc3["all_22_sites_independently_reproduced"])

    def test_3_measured_failure_and_failure_with_blocked(self):
        # Create a genuine FAIL on toy/base logits (with full=True, updated hashes/stats)
        d = self.td / "measured_fail"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(self.full_root, d)
        idx = recheck.read(d / "index.json")
        rec = recheck.read(d / "toy/base/record.json")
        # Inject real fp64 logit discrepancy exceeding 5e-12 and recompute stats & digest consistently
        with np.load(d / "toy/base/raw.npz", allow_pickle=False) as z:
            mod = {k: z[k].copy() for k in z.files}
        mod["fp64/logits"][0, 0] += 1e-6
        np.savez(d / "toy/base/raw.npz", **mod)
        rec["raw_sha256"] = run.hash_file(d / "toy/base/raw.npz")
        # Recompute fp64 digest and fp64_r2 + fp64_mp logits stats
        h = recheck.hashlib.sha256()
        for name in sorted(recheck.SHAPES):
            a = mod["fp64/" + name]
            h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
            h.update(memoryview(a).cast("B"))
        rec["digests"]["fp64"] = h.hexdigest()
        # Update logits stats for fp64_r2 and fp64_mp (including operands for 001E-R-04)
        for key, err, cand, ref, low in (
            ("fp64_r2", mod["fp64/logits"] - mod["r2/logits"], mod["fp64/logits"], mod["r2/logits"], None),
            (
                "fp64_mp",
                (mod["fp64/logits"].astype(np.longdouble) - mod["mpfr/logits"]) - mod["low/logits"],
                mod["fp64/logits"],
                mod["mpfr/logits"],
                mod["low/logits"],
            ),
        ):
            abs_e = np.abs(err)
            p50, p99 = np.quantile(abs_e, [0.50, 0.99], method="inverted_cdf")
            lim = plan.LIMITS["logits"]
            arg = np.unravel_index(int(np.argmax(abs_e)), err.shape)
            rec["results"][key]["sites"]["logits"].update(
                max=float(abs_e.max()),
                p50=float(p50),
                p99=float(p99),
                rms=float(np.sqrt(np.mean(err**2))),
                over=int(np.count_nonzero(abs_e > lim)),
            )
            if "max_excess" in rec["results"][key]["sites"]["logits"]:
                rec["results"][key]["sites"]["logits"]["max_excess"].update(
                    index=list(map(int, arg)),
                    candidate=float(cand[arg]),
                    reference=float(ref[arg]),
                    reference_low=0.0 if low is None else float(low[arg]),
                    signed=float(err[arg]),
                    limit=lim,
                    excess=float(abs_e[arg] - lim),
                    exceeded=bool(abs_e[arg] > lim),
                )
            rec["results"][key]["over"] = sum(s["over"] for s in rec["results"][key]["sites"].values())
        rec["gates"]["fp64_r2"] = False
        rec["gates"]["fp64_mp"] = False
        rec["status"] = "FAIL"
        # Mark toy/unit BLOCKED to also verify FAIL remains visible alongside BLOCKED!
        blk = dict(
            key="toy/unit",
            manifest_sha256=idx["manifest_sha256"],
            status="BLOCKED",
            error="interrupted after base fail",
            finished_utc="2026-12-14T19:00:00Z",
        )
        idx["branches"]["toy/base"] = dict(status="FAIL", sha256=run.publish(d / "toy/base/record.json", rec))
        idx["branches"]["toy/unit"] = dict(status="BLOCKED", sha256=run.publish(d / "toy/unit/record.json", blk))
        run.publish(d / "index.json", idx)

        cp = self.run_cli(d)
        self.assertEqual(cp.returncode, 1, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data["status"], "FAIL")
        self.assertEqual(data["nonpassing"], {"toy/base": "FAIL", "toy/unit": "BLOCKED"})
        self.assertEqual(data["coverage"]["failed_branches"], 1)
        self.assertEqual(data["coverage"]["blocked_branches"], 1)

    def test_4_missing_mandatory_evidence(self):
        d = self.td / "missing_raw"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(self.logits_root, d)
        (d / "toy/base/raw.npz").unlink()
        cp = self.run_cli(d)
        self.assertEqual(cp.returncode, 4, cp.stderr)

    def test_5_duplicate_and_inconsistent_records(self):
        # 5a: Duplicate branch in manifest
        d1 = self.td / "dup_branch"
        if d1.exists():
            shutil.rmtree(d1)
        shutil.copytree(self.logits_root, d1)
        m = recheck.read(d1 / "manifest.json")
        m["cases"][0]["branches"].append(m["cases"][0]["branches"][0])
        m["inventory_sha256"] = run.sha(run.encode(m["cases"]))
        mh = run.publish(d1 / "manifest.json", m)
        idx = recheck.read(d1 / "index.json")
        idx["manifest_sha256"] = mh
        r = recheck.read(d1 / "toy/base/record.json")
        r["manifest_sha256"] = mh
        idx["branches"]["toy/base"]["sha256"] = run.publish(d1 / "toy/base/record.json", r)
        run.publish(d1 / "index.json", idx)
        cp1 = self.run_cli(d1)
        self.assertEqual(cp1.returncode, 4)

        # 5b: Summary-only non-logit site inconsistency (max=999.0 while over=0) on full=False
        d2 = self.td / "inconsistent_summary"
        if d2.exists():
            shutil.rmtree(d2)
        shutil.copytree(self.logits_root, d2)
        idx2 = recheck.read(d2 / "index.json")
        r2 = recheck.read(d2 / "toy/base/record.json")
        r2["results"]["fp64_r2"]["sites"]["attention.scores"]["max"] = 999.0
        idx2["branches"]["toy/base"]["sha256"] = run.publish(d2 / "toy/base/record.json", r2)
        run.publish(d2 / "index.json", idx2)
        cp2 = self.run_cli(d2)
        self.assertEqual(cp2.returncode, 4)

    def test_6_nonpassing_unreconstructible_intermediate_comparison(self):
        d = self.td / "unreconstructible_fail"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(self.logits_root, d)
        idx = recheck.read(d / "index.json")
        rec = recheck.read(d / "toy/base/record.json")
        # Mark a recorded intermediate site as failing while raw.npz retains only logits (full=False)
        site = rec["results"]["fp64_r2"]["sites"]["attention.scores"]
        site["max"] = 1e-9
        site["rms"] = max(site["rms"], 1e-9 / math.sqrt(site["n"]))
        site["worst"]["signed"] = 1e-9
        if "candidate" in site["worst"] and "reference" in site["worst"]:
            site["worst"]["candidate"] = site["worst"]["reference"] + 1e-9
        site["over"] = 1
        if "max_excess" in site:
            lim = plan.LIMITS["attention.scores"]
            site["max_excess"].update(
                signed=1e-9,
                limit=lim,
                excess=1e-9 - lim,
                exceeded=True,
            )
        rec["results"]["fp64_r2"]["over"] = 1
        rec["gates"]["fp64_r2"] = False
        rec["status"] = "FAIL"
        idx["branches"]["toy/base"] = dict(status="FAIL", sha256=run.publish(d / "toy/base/record.json", rec))
        run.publish(d / "index.json", idx)

        cp = self.run_cli(d)
        self.assertEqual(cp.returncode, 1, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data["status"], "FAIL")
        self.assertIn("toy/base", data["nonpassing"])
        self.assertIn("toy/base", data["coverage"]["summary_only_nonpassing_branches"])

    def test_blocked_only_exit_and_report_withholding(self):
        d = self.td / "blocked_only"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(self.full_root, d)
        idx = recheck.read(d / "index.json")
        blk = dict(
            key="toy/unit",
            manifest_sha256=idx["manifest_sha256"],
            status="BLOCKED",
            error="simulated timeout",
            finished_utc="2026-12-14T19:00:00Z",
        )
        idx["branches"]["toy/unit"] = dict(status="BLOCKED", sha256=run.publish(d / "toy/unit/record.json", blk))
        run.publish(d / "index.json", idx)

        cp = self.run_cli(d)
        self.assertEqual(cp.returncode, 3, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data["status"], "BLOCKED")
        self.assertEqual(data["coverage"]["blocked_branches"], 1)
        cp_census = self.run_cli("--census", d)
        self.assertEqual(cp_census.returncode, 3, cp_census.stderr)
        self.assertEqual(json.loads(cp_census.stdout)["status"], "BLOCKED")
        rec_file = self.td / "blocked_check.json"
        rec_file.write_text(cp.stdout)
        rep_dir = self.td / "blocked_report"
        if rep_dir.exists():
            shutil.rmtree(rep_dir)
        report.render(d, rep_dir, rec_file)
        summary = json.loads((rep_dir / "summary.json").read_text())
        self.assertEqual(summary["missing"], 1)
        self.assertNotIn("states", summary)

    def test_7_operational_cli_error(self):
        cp_bad_flag = self.run_cli("--not-a-real-flag")
        self.assertEqual(cp_bad_flag.returncode, 2)
        cp_missing_dir = self.run_cli(self.td / "does_not_exist")
        self.assertEqual(cp_missing_dir.returncode, 2)


class TestF04MetricsMaxExcess(unittest.TestCase):
    def test_max_abs_within_tolerance_vs_smaller_abs_exceeding_tighter_tolerance(self):
        ref = dummy_sites(2, np.float64)
        cand = dummy_sites(2, np.float32)
        # Channel 5 has large reference (|ref|=10.0 -> L = 2e-5 + 2e-5*10 = 2.2e-4), |delta|=1e-4 (within limit!)
        ref["final.rms"][0, 5] = 10.0
        cand["final.rms"][0, 5] = np.float32(10.0 + 1e-4)
        # Channel 50 has tiny reference (|ref|=0.0 -> L = 2e-5), |delta|=3e-5 (exceeds by +1e-5!)
        ref["final.rms"][1, 50] = 0.0
        cand["final.rms"][1, 50] = np.float32(-3e-5)

        out = metrics.compare(cand, ref, plan.LIMITS, f32=True)
        fr = out["sites"]["final.rms"]
        self.assertEqual(fr["over"], 1)
        self.assertEqual(out["over"], 1)
        # Existing worst tracks maximum absolute discrepancy ([0, 5])
        self.assertEqual(fr["worst"]["index"], [0, 5])
        self.assertEqual(fr["worst_criterion"], "max_abs")
        # max_excess cleanly distinguishes the violating coordinate ([1, 50])
        ex = fr["max_excess"]
        self.assertEqual(ex["index"], [1, 50])
        self.assertTrue(ex["exceeded"])
        self.assertAlmostEqual(ex["limit"], 2e-5, places=12)
        self.assertGreater(ex["excess"], 9.9e-6)
        self.assertLess(ex["signed"], -2.99e-5)

    def test_no_exceedances_and_exact_equality_passes(self):
        ref = dummy_sites(2, np.float64)
        cand = dummy_sites(2, np.float64)
        # Exact equality at limit 5e-12 on logits [1, 7]
        cand["logits"][1, 7] = 5e-12
        out = metrics.compare(cand, ref, plan.LIMITS, f32=False)
        lg = out["sites"]["logits"]
        self.assertEqual(lg["over"], 0)
        self.assertEqual(out["over"], 0)
        self.assertFalse(lg["max_excess"]["exceeded"])
        self.assertEqual(lg["max_excess"]["excess"], 0.0)
        self.assertEqual(lg["max_excess"]["index"], [1, 7])

    def test_deterministic_tie_breaking(self):
        ref = dummy_sites(2, np.float64)
        cand = dummy_sites(2, np.float64)
        cand["logits"][0, 10] = 9e-12
        cand["logits"][1, 3] = -9e-12
        out = metrics.compare(cand, ref, plan.LIMITS, f32=False)
        lg = out["sites"]["logits"]
        self.assertEqual(lg["over"], 2)
        self.assertEqual(lg["worst"]["index"], [0, 10])
        self.assertEqual(lg["max_excess"]["index"], [0, 10])
        self.assertTrue(lg["max_excess"]["exceeded"])

    def test_masked_causal_tail_cannot_become_extrema(self):
        ref = dummy_sites(3, np.float64)
        cand = dummy_sites(3, np.float32)
        # Give ALL valid entries of attention.scores large |ref|=100.0 with 0 error -> excess = -2.02e-3
        # Masked upper-triangle entries (k > t) have ref=0, cand=0 -> unmasked excess would be -2e-5 > -2.02e-3!
        for t in range(3):
            ref["attention.scores"][t, :, :, : t + 1] = 100.0
            cand["attention.scores"][t, :, :, : t + 1] = np.float32(100.0)
        # Also inject large invalid value into masked upper triangle (t=0, k=2) to verify mask protection
        cand["attention.scores"][0, 0, 0, 2] = np.float32(5.0)
        out = metrics.compare(cand, ref, plan.LIMITS, f32=True)
        sc = out["sites"]["attention.scores"]
        t_w, _, _, k_w = sc["worst"]["index"]
        t_e, _, _, k_e = sc["max_excess"]["index"]
        self.assertLessEqual(k_w, t_w, "worst picked masked upper-triangle entry")
        self.assertLessEqual(k_e, t_e, "max_excess picked masked upper-triangle entry")
        self.assertEqual(sc["over"], 0)
        self.assertFalse(sc["max_excess"]["exceeded"])

    def test_historical_report_marks_missing_max_excess_unavailable(self):
        # Historical archives pre-dating F04 omit max_excess; report.states() must mark it unavailable.
        legacy_site = dict(
            n=100,
            rms=1e-6,
            p50=1e-7,
            p99=1e-6,
            max=2e-6,
            over=0,
            worst=dict(site="logits", index=[0, 1], signed=2e-6, candidate=1.0, reference=1.0),
        )
        branches = {
            "case-0/base": dict(
                results=dict(
                    strict_r2=dict(over=0, sites={name: dict(legacy_site) for name in recheck.SHAPES}),
                )
            )
        }
        summary = report.states(branches)
        lg = summary["strict_r2"]["sites"]["logits"]
        self.assertEqual(lg["worst_criterion"], "max_abs")
        self.assertEqual(
            lg["max_excess"],
            dict(available=False, reason="not_recorded_in_historical_archive"),
        )
        # When records include max_excess, report.states() aggregates the maximum excess case.
        new_site = dict(
            legacy_site,
            worst_criterion="max_abs",
            max_excess=dict(
                site="logits",
                index=[0, 2],
                candidate=1.0,
                reference=1.0,
                reference_low=0.0,
                signed=-1.5e-6,
                limit=5e-5,
                excess=-4.85e-5,
                exceeded=False,
            ),
        )
        branches_new = {
            "case-0/base": dict(
                results=dict(
                    strict_r2=dict(over=0, sites={name: dict(new_site) for name in recheck.SHAPES}),
                )
            )
        }
        summary_new = report.states(branches_new)
        lg_new = summary_new["strict_r2"]["sites"]["logits"]
        self.assertTrue(lg_new["max_excess"]["available"])
        self.assertEqual(lg_new["max_excess"]["case"], "case-0/base")
        self.assertEqual(lg_new["max_excess"]["index"], [0, 2])
        self.assertFalse(lg_new["max_excess"]["exceeded"])


class TestR2VerifierRemediation(unittest.TestCase):
    """Targeted regression tests for NOETOME-001E-R2 findings (001E-R-01..001E-R-04)."""

    def _run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "metrology.recheck", *map(str, args)],
            capture_output=True,
            text=True,
        )

    def _make_archive(self, root: Path, statuses: dict[str, str], *, full: bool = False):
        sizes = {
            name: (1,) + tuple(1 if dim == -1 else dim for dim in dims)
            for name, dims in recheck.SHAPES.items()
        }
        manifest = dict(
            format="noetome.panel.v2",
            cases=[
                dict(key=k, tokens=[0], branches=[dict(key="base", spec=None, oracle=False)])
                for k in statuses
            ],
            identity=dict(
                build=dict(strict=dict(sha256="a" * 64)),
                controls=dict(
                    limits=dict.fromkeys(sizes, 0.01),
                    mass=dict.fromkeys(recheck.EVALUATORS, 0.01),
                ),
            ),
        )
        raw_inv = json.dumps(manifest["cases"], sort_keys=True, separators=(",", ":")) + "\n"
        manifest["inventory_sha256"] = run.sha(raw_inv.encode())
        root.mkdir(parents=True, exist_ok=True)
        m_sha = run.publish(root / "manifest.json", manifest)
        index = dict(
            manifest_sha256=m_sha,
            complete="UNTESTED" not in statuses.values(),
            branches={},
        )
        if index["complete"]:
            index.update(manifest_stable=True, identity_stable=True)
        for key, status in statuses.items():
            label = f"{key}/base"
            folder = root / label
            if status == "UNTESTED":
                index["branches"][label] = dict(status="UNTESTED")
                continue
            rec = dict(
                key=label,
                manifest_sha256=m_sha,
                status="FAIL" if status == "RECORDED" else status,
            )
            if status != "BLOCKED":
                wanted = dict(r1_identity=True, r1_neutral=True)
                runstate = dict(mxcsr=0x1F80, rounding=0, ftz=False, daz=False, exceptions=0)
                event = dict(entry=runstate, exit=runstate)
                execution = dict(
                    r1_digest="", r1=[dict(mxcsr_entry=0x1F80, mxcsr_exit=0x1F80)]
                )
                payload, results, digests = {}, {}, {}
                for profile in recheck.EVALUATORS:
                    if profile != "r2":
                        wanted.update({profile + "_order": True, profile + "_neutral": True})
                        execution[profile] = [event]
                    h = recheck.hashlib.sha256()
                    for name in sorted(sizes) if full else ["logits"]:
                        arr = np.zeros(
                            sizes[name],
                            dtype="<f4" if profile in ("strict", "phase64") else "<f8",
                        )
                        if name == "attention.probabilities":
                            arr.fill(1.0)
                        if status == "FAIL" and name == "logits" and profile == "fp64":
                            arr.flat[0] = 0.125
                        payload[profile + "/" + name] = arr
                        h.update(f"{name}|{arr.dtype.str}|{arr.shape}|".encode())
                        h.update(arr.tobytes())
                    digests[profile] = h.hexdigest()
                execution["r1_digest"] = digests["strict"]
                for profile in recheck.NATIVE:
                    sites = {}
                    for name, dims in sizes.items():
                        cnt = int(np.prod(dims))
                        dev = (
                            0.125
                            if profile == "fp64"
                            and (status, name) in (("FAIL", "logits"), ("RECORDED", "attention.output"))
                            else 0.0
                        )
                        sites[name] = dict(
                            n=cnt,
                            over=int(bool(dev)),
                            max=dev,
                            p50=0.0,
                            p99=0.0,
                            rms=dev / math.sqrt(cnt),
                            worst=dict(signed=dev),
                        )
                    results[profile + "_r2"] = dict(
                        sites=sites, over=sum(x["over"] for x in sites.values())
                    )
                folder.mkdir(parents=True, exist_ok=True)
                np.savez(folder / "raw.npz", **payload)
                rec.update(
                    full=full,
                    shared_prefix=0,
                    oracle=None,
                    pair=[0, 1],
                    controls=wanted,
                    execution=execution,
                    digests=digests,
                    row_errors=dict.fromkeys(recheck.EVALUATORS, 0.0),
                    results=results,
                    gates=dict(
                        controls=True,
                        probability=True,
                        fp64_r2=status not in ("FAIL", "RECORDED"),
                    ),
                    raw_sha256=run.hash_file(folder / "raw.npz"),
                )
            rec_sha = run.publish(folder / "record.json", rec)
            index["branches"][label] = dict(status=rec["status"], sha256=rec_sha)
        run.publish(root / "index.json", index)
        return root

    def _mutate(self, root: Path, branch: str, fn):
        p = root / branch / "record.json"
        rec = recheck.read(p)
        fn(rec)
        idx = recheck.read(root / "index.json")
        idx["branches"][branch]["sha256"] = run.publish(p, rec)
        run.publish(root / "index.json", idx)

    def test_r01_interrupted_runs_types_and_census_scope(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Live interruption: PASS + UNTESTED -> exit 3 in both verify and census
            inter = self._make_archive(base / "inter", dict(ok="PASS", pending="UNTESTED"))
            v = self._run_cli(inter)
            c = self._run_cli("--census", inter)
            self.assertEqual(v.returncode, 3, v.stderr)
            self.assertEqual(c.returncode, 3, c.stderr)
            vdata, cdata = json.loads(v.stdout), json.loads(c.stdout)
            self.assertEqual(vdata["status"], "BLOCKED")
            self.assertEqual(vdata["coverage"]["untested_branches"], 1)
            self.assertEqual(vdata["coverage"]["scope"], "incomplete_interrupted")
            self.assertEqual(cdata["coverage"]["scope"], "inventory_only_non_numerical")
            self.assertFalse(cdata["coverage"]["numerical_arrays_verified"])

            # Measured FAIL + UNTESTED -> exit 1 in both verify and census, preserving UNTESTED
            mixed = self._make_archive(base / "mixed", dict(bad="FAIL", pending="UNTESTED"))
            mv = self._run_cli(mixed)
            mc = self._run_cli("--census", mixed)
            self.assertEqual(mv.returncode, 1, mv.stderr)
            self.assertEqual(mc.returncode, 1, mc.stderr)
            mvdata = json.loads(mv.stdout)
            self.assertEqual(mvdata["nonpassing"], {"bad/base": "FAIL", "pending/base": "UNTESTED"})
            self.assertEqual(mvdata["coverage"]["untested_branches"], 1)

            # Invalid index JSON type ([]) -> exit 4 in both verify and census
            bad_idx = self._make_archive(base / "bad_idx", dict(ok="PASS"))
            (bad_idx / "index.json").write_text("[]")
            self.assertEqual(self._run_cli(bad_idx).returncode, 4)
            self.assertEqual(self._run_cli("--census", bad_idx).returncode, 4)

            # Truthy string closure ("false") -> exit 4 in both verify and census
            truthy = self._make_archive(base / "truthy", dict(ok="PASS"))
            idx = recheck.read(truthy / "index.json")
            idx["complete"] = "false"
            run.publish(truthy / "index.json", idx)
            self.assertEqual(self._run_cli(truthy).returncode, 4)
            self.assertEqual(self._run_cli("--census", truthy).returncode, 4)

            # Census must not return 0 on conflicting record status or missing raw.npz
            conflict = self._make_archive(base / "conflict", dict(ok="PASS"))
            self._mutate(conflict, "ok/base", lambda r: r.update(status="FAIL"))
            self.assertEqual(self._run_cli(conflict).returncode, 4)
            self.assertEqual(self._run_cli("--census", conflict).returncode, 4)

            miss_raw = self._make_archive(base / "miss_raw", dict(ok="PASS"))
            (miss_raw / "ok/base/raw.npz").unlink()
            self.assertEqual(self._run_cli(miss_raw).returncode, 4)
            self.assertEqual(self._run_cli("--census", miss_raw).returncode, 3)

    def test_r02_repeat_rejections_and_receipt_reconciliation(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = self._make_archive(base / "ok", dict(ok="PASS"))
            m_sha = recheck.digest(root / "manifest.json")
            rec = recheck.read(root / "ok/base/record.json")
            valid_10 = dict(
                manifest_sha256=m_sha,
                status="PASS",
                mismatches=[],
                pids=list(range(10, 20)),
                totals=dict(fp64=1, phase64=1, r2=1, r1=1, strict=10),
            )
            bad_cases = [
                ("one_pid", {**valid_10, "pids": [7], "totals": {**valid_10["totals"], "strict": 1}}),
                ("wrong_count", {**valid_10, "totals": {**valid_10["totals"], "fp64": 0}}),
                ("extra_profile", {**valid_10, "totals": {**valid_10["totals"], "extra": 1}}),
                ("bool_totals", {**valid_10, "totals": dict.fromkeys(valid_10["totals"], True)}),
                ("extra_schema_keys", {**valid_10, "index_sha256": "wrong", "rows": {}}),
                ("dup_pids", {**valid_10, "pids": [10] * 10}),
            ]
            for label, payload in bad_cases:
                d = base / ("rep_" + label)
                d.mkdir()
                p = d / "summary.json"
                p.write_text(json.dumps(payload))
                cp = self._run_cli(root, "--repeat", p)
                self.assertEqual(cp.returncode, 4, (label, cp.stdout, cp.stderr))

            # Partial process receipts (00.json only, missing 01..09.json) -> rejected (exit 4)
            part_dir = base / "rep_partial"
            part_dir.mkdir()
            (part_dir / "summary.json").write_text(json.dumps(valid_10))
            (part_dir / "00.json").write_text(
                json.dumps(
                    dict(
                        pid=10,
                        all_paths=True,
                        manifest_sha256=m_sha,
                        binary="a" * 64,
                        rows={"ok/base": dict(digests={**rec["digests"], "r1": rec["digests"]["strict"]}, mismatch=[])},
                    )
                )
            )
            self.assertEqual(self._run_cli(root, "--repeat", part_dir / "summary.json").returncode, 4)

            # Complete 10 receipts with one tampered digest -> rejected (exit 4)
            tamper_dir = base / "rep_tamper"
            tamper_dir.mkdir()
            (tamper_dir / "summary.json").write_text(json.dumps(valid_10))
            for i, pid in enumerate(valid_10["pids"]):
                dig = (
                    {**rec["digests"], "r1": rec["digests"]["strict"]}
                    if i == 0
                    else dict(strict=rec["digests"]["strict"])
                )
                if i == 5:
                    dig["strict"] = "0" * 64
                (tamper_dir / f"{i:02d}.json").write_text(
                    json.dumps(
                        dict(
                            pid=pid,
                            all_paths=(i == 0),
                            manifest_sha256=m_sha,
                            binary="a" * 64,
                            rows={"ok/base": dict(digests=dig, mismatch=[])},
                        )
                    )
                )
            self.assertEqual(self._run_cli(root, "--repeat", tamper_dir / "summary.json").returncode, 4)

    def test_r03_omitted_site_counts_and_affine_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Compensating +1/-1 site counts -> exit 4
            off = self._make_archive(base / "offset", dict(ok="PASS"))
            def do_offset(r):
                s = r["results"]["fp64_r2"]["sites"]
                s["embedding"]["n"] += 1
                s["attention.output"]["n"] -= 1
            self._mutate(off, "ok/base", do_offset)
            self.assertEqual(self._run_cli(off).returncode, 4)

            # String site count -> exit 4 (not uncaught exit 1)
            str_n = self._make_archive(base / "str_n", dict(ok="PASS"))
            self._mutate(str_n, "ok/base", lambda r: r["results"]["fp64_r2"]["sites"]["embedding"].update(n="64"))
            self.assertEqual(self._run_cli(str_n).returncode, 4)

            # Impossible affine exceedance (over=1 while max=0.0 < 2e-5) -> exit 4
            aff = self._make_archive(base / "aff", dict(ok="PASS"))
            self._mutate(aff, "ok/base", lambda r: r["results"]["strict_r2"]["sites"]["attention.output"].update(over=1))
            self.assertEqual(self._run_cli(aff).returncode, 4)

            # Impossible RMS below max/sqrt(n) -> exit 4
            rms_low = self._make_archive(base / "rms_low", dict(ok="PASS"))
            self._mutate(
                rms_low,
                "ok/base",
                lambda r: r["results"]["strict_r2"]["sites"]["attention.output"].update(
                    max=1e-4, rms=0.0, worst=dict(signed=1e-4), over=1
                ),
            )
            self.assertEqual(self._run_cli(rms_low).returncode, 4)

            # Consistent omitted-site FP64 failure -> exit 1 + recorded summary-only label
            rec_fail = self._make_archive(base / "rec_fail", dict(omitted="RECORDED"))
            cp = self._run_cli(rec_fail)
            self.assertEqual(cp.returncode, 1, cp.stderr)
            data = json.loads(cp.stdout)
            self.assertEqual(data["coverage"]["recorded_summary_only_nonpassing_branches"], ["omitted/base"])
            self.assertEqual(
                data["coverage"]["summary_only_verification"]["basis"],
                "recorded_internal_consistency_only_not_reconstructed",
            )

    def test_r04_verify_stats_rejects_bad_max_excess_fields_and_causal_coords(self):
        ref = dummy_sites(2, np.float64)
        cand = dummy_sites(2, np.float32)
        ref["final.rms"][0, 0] = 32.0
        cand["final.rms"][0, 0] = np.float32(32.0004)
        cand["final.rms"][0, 1] = np.float32(-2.5e-5)
        cand["final.rms"][0, 2] = np.float32(2.5e-5)
        out = metrics.compare(cand, ref, {}, f32=True)
        stat = out["sites"]["final.rms"]
        err = cand["final.rms"].astype(np.float64) - ref["final.rms"]
        lim = 2e-5 + 2e-5 * np.abs(ref["final.rms"])

        # Valid descriptor passes both 3-arg and full-kwarg forms.
        recheck.verify_stats(err.ravel(), stat, lim.ravel())
        recheck.verify_stats(
            err, stat, lim, site="final.rms", n_tokens=2, candidate=cand["final.rms"], reference=ref["final.rms"]
        )

        # Every tampered field (including wrong tie-break [0, 2] and bad candidate/reference) is rejected.
        for key, bad_val in (
            ("index", [1, 33]),
            ("index", [0, 2]),
            ("signed", 0.1),
            ("limit", 0.1),
            ("excess", 0.1),
            ("exceeded", False),
            ("site", "logits"),
            ("candidate", 99.0),
            ("reference", 99.0),
            ("reference_low", 1.0),
        ):
            wrong = copy.deepcopy(stat)
            wrong["max_excess"][key] = bad_val
            with self.assertRaises(ValueError, msg=f"3-arg verify_stats did not reject {key}={bad_val}"):
                recheck.verify_stats(err.ravel(), wrong, lim.ravel())
            with self.assertRaises(ValueError, msg=f"full verify_stats did not reject {key}={bad_val}"):
                recheck.verify_stats(
                    err, wrong, lim, site="final.rms", n_tokens=2, candidate=cand["final.rms"], reference=ref["final.rms"]
                )

        # Causal site (attention.scores) coordinate unflatten & rejection check
        ref["attention.scores"][1, 2, 3, 1] = 1.0
        cand["attention.scores"][1, 2, 3, 1] = np.float32(1.0 + 1e-3)
        out_c = metrics.compare(cand, ref, {}, f32=True)
        sc_stat = out_c["sites"]["attention.scores"]
        self.assertEqual(sc_stat["max_excess"]["index"], [1, 2, 3, 1])
        flat_cand = np.concatenate([cand["attention.scores"][t, ..., : t + 1].ravel() for t in range(2)])
        flat_ref = np.concatenate([ref["attention.scores"][t, ..., : t + 1].ravel() for t in range(2)])
        flat_err = flat_cand.astype(np.float64) - flat_ref
        flat_lim = 2e-5 + 2e-5 * np.abs(flat_ref)
        recheck.verify_stats(
            flat_err, sc_stat, flat_lim, site="attention.scores", n_tokens=2, candidate=flat_cand, reference=flat_ref
        )
        bad_sc = copy.deepcopy(sc_stat)
        bad_sc["max_excess"]["index"] = [1, 2, 3, 0]
        with self.assertRaises(ValueError):
            recheck.verify_stats(
                flat_err, bad_sc, flat_lim, site="attention.scores", n_tokens=2, candidate=flat_cand, reference=flat_ref
            )


class TestR301ExceptionHandling(unittest.TestCase):
    """Regression tests for NOETOME-001F / R3-01 discriminating exit-code handling."""

    def _run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "metrology.recheck", *map(str, args)],
            capture_output=True,
            text=True,
        )

    def test_r3_01_malformed_npz_and_deeply_nested_json_return_exit_4(self):
        helper = TestR2VerifierRemediation()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 1. Truncated rehashed raw.npz (zipfile.BadZipFile) -> exit 4
            trunc = helper._make_archive(base / "trunc_npz", dict(x="PASS"))
            raw = trunc / "x/base/raw.npz"
            blob = raw.read_bytes()
            raw.write_bytes(blob[: len(blob) // 2])
            helper._mutate(trunc, "x/base", lambda r: r.update(raw_sha256=run.hash_file(raw)))
            cp_trunc = self._run_cli(trunc)
            self.assertEqual(cp_trunc.returncode, 4, (cp_trunc.stdout, cp_trunc.stderr))
            self.assertIn("integrity error", cp_trunc.stderr)

            # 2. Empty rehashed raw.npz (EOFError) -> exit 4
            empty = helper._make_archive(base / "empty_npz", dict(x="PASS"))
            raw_e = empty / "x/base/raw.npz"
            raw_e.write_bytes(b"")
            helper._mutate(empty, "x/base", lambda r: r.update(raw_sha256=run.hash_file(raw_e)))
            cp_empty = self._run_cli(empty)
            self.assertEqual(cp_empty.returncode, 4, (cp_empty.stdout, cp_empty.stderr))

            # 3. Excessively nested index.json (RecursionError inside json.loads) -> exit 4 in verify & census
            deep = helper._make_archive(base / "deep_json", dict(x="PASS"))
            (deep / "index.json").write_text("[" * 100000 + "]" * 100000)
            cp_deep_v = self._run_cli(deep)
            cp_deep_c = self._run_cli("--census", deep)
            self.assertEqual(cp_deep_v.returncode, 4, (cp_deep_v.stdout, cp_deep_v.stderr))
            self.assertEqual(cp_deep_c.returncode, 4, (cp_deep_c.stdout, cp_deep_c.stderr))
            self.assertIn("RecursionError", cp_deep_v.stderr)

    def test_r3_01_internal_and_serialization_errors_return_exit_2_and_keep_interrupts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Unexpected internal software exception -> exit 2 with traceback (never 1 or 4)
            err_buf = io.StringIO()
            with (
                patch.object(recheck, "verify", side_effect=RuntimeError("synthetic internal bug")),
                patch("sys.stderr", err_buf),
            ):
                rc = recheck.main([str(root)])
            self.assertEqual(rc, 2)
            self.assertIn("RuntimeError", err_buf.getvalue())
            self.assertIn("Traceback", err_buf.getvalue())

            # Output serialization failure (e.g. NaN / non-serializable output) -> exit 2 (never 1)
            ser_buf = io.StringIO()
            with (
                patch.object(recheck, "verify", return_value={"status": "PASS", "bad": float("nan")}),
                patch("sys.stderr", ser_buf),
            ):
                rc_ser = recheck.main([str(root)])
            self.assertEqual(rc_ser, 2)
            self.assertIn("recheck internal error", ser_buf.getvalue())

            # BaseException / KeyboardInterrupt must NOT be suppressed
            with patch.object(recheck, "verify", side_effect=KeyboardInterrupt()):
                with self.assertRaises(KeyboardInterrupt):
                    recheck.main([str(root)])


if __name__ == "__main__":
    unittest.main()
