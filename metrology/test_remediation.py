"""Targeted regression tests for NOETOME-001E (F01-F04)."""

import io
import json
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

        # Now provide a matching repeat summary receipt -> corroborated explicitly
        idx = recheck.read(self.logits_root / "index.json")
        rep_path = self.td / "repeat_summary.json"
        rep_path.write_text(
            json.dumps(
                dict(
                    status="PASS",
                    pids=list(range(100, 110)),
                    mismatches=[],
                    totals=dict(fp64=1, phase64=1, r1=1, r2=1, strict=10),
                    manifest_sha256=idx["manifest_sha256"],
                )
            )
        )
        cp2 = self.run_cli(self.logits_root, "--repeat", rep_path)
        self.assertEqual(cp2.returncode, 0, cp2.stderr)
        data2 = json.loads(cp2.stdout)
        self.assertTrue(data2["coverage"]["repeat_corroboration"]["verified"])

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
        # Update logits stats for fp64_r2 and fp64_mp
        for key, err in (
            ("fp64_r2", mod["fp64/logits"] - mod["r2/logits"]),
            ("fp64_mp", (mod["fp64/logits"].astype(np.longdouble) - mod["mpfr/logits"]) - mod["low/logits"]),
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
        site["worst"]["signed"] = 1e-9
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


if __name__ == "__main__":
    unittest.main()
