"""Small public fixtures for the measurement and reporting layer."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from metrology import edits, effects, plan, recheck, report, run
from noetome.provenance import build_record


class Lab(unittest.TestCase):
    def test_fresh_branches_and_recovered_prefix(self):
        branches = [dict(key="base", spec=None, oracle=True)] + [
            dict(key=k, spec=b, oracle=True) for k, b in edits.treatments(5).items()
        ]
        case = dict(key="toy", arm="fixture", tokens=[1, 71, 200, 94, 511], branches=branches)
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(edits, "PANEL", ("toy",)),
            patch.object(plan, "inventory", return_value=([case], {})),
            redirect_stdout(io.StringIO()) as log,
            np.errstate(),
        ):
            p = Path(td) / "measurement"
            self.assertEqual(run.run(p, "calibration"), 0, log.getvalue())
            checks = recheck.verify(p)
            self.assertEqual((checks["edits"], checks["paired_precisions"]), (15, 16))
            self.assertEqual(checks["nonpassing"], {})
            with np.load(p / "toy/remove/raw.npz", allow_pickle=False) as z:
                self.assertEqual(z["mpfr/logits"].shape, (5, 512))
                self.assertEqual(z["mpfr/embedding"].shape, (1, 64))
            index = recheck.read(p / "index.json")
            path = p / "toy/remove/record.json"
            record = recheck.read(path)
            record["digests"]["mpfr"] = "0" * 64
            index["branches"]["toy/remove"]["sha256"] = run.publish(path, record)
            run.publish(p / "index.json", index)
            with self.assertRaisesRegex(ValueError, "digest mpfr"):
                recheck.verify(p)

    def test_receipt_output_binding(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "test"
            b = Path(td) / "phase"
            a.write_bytes(b"fixture")
            record = {"inputs": {}, "command": ["cc", "-o", str(a)], "sha256": recheck.digest(a)}
            Path(str(a) + ".json").write_text(json.dumps(record))
            self.assertEqual(build_record(a), record)
            b.write_bytes(a.read_bytes())
            Path(str(b) + ".json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "build"):
                build_record(b)

    def test_blind_before_generation(self):
        with (
            patch.object(run, "identity", return_value={}),
            patch.object(run, "code_seal", return_value={}),
            patch.object(Path, "read_bytes", return_value=b'{"identity": {"unknown": 1}}'),
            patch.object(plan, "inventory") as assemble,
        ):
            with self.assertRaises(ValueError):
                run.manifest("confirmation", {})
            assemble.assert_not_called()

    def test_missing_and_duplicate_cases(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            case = dict(key="a", branches=[dict(key="base")])
            m = dict(identity=dict(controls=dict(limits=plan.LIMITS)), cases=[case])
            index = dict(
                branches={"a/base": {}}, complete=True, manifest_stable=True, identity_stable=True
            )
            index["manifest_sha256"] = run.publish(p / "manifest.json", m)
            run.publish(p / "index.json", index)
            self.assertEqual(recheck.census(p)["branches"], {"a/base": "UNTESTED"})
            with self.assertRaisesRegex(ValueError, "files"):
                recheck.inventory(p)
            (p / "a/base").mkdir(parents=True)
            run.publish(p / "a/base/record.json", {})
            self.assertEqual(recheck.inventory(p)[0], m)
            m["cases"].append(case)
            index["manifest_sha256"] = run.publish(p / "manifest.json", m)
            with self.assertRaisesRegex(ValueError, "manifest"):
                recheck.inventory(p)
            run.publish(p / "index.json", index)
            with self.assertRaisesRegex(ValueError, "inventory"):
                recheck.inventory(p)

    def test_closed_limit_and_wrong_exceedance_count(self):
        x = np.array([1e-11, 0.0, -2.0e-11, 1.0e-11])
        stat = dict(n=4, p50=1e-11, p99=2e-11, max=2e-11, rms=(6e-22 / 4) ** 0.5, over=1)
        recheck.verify_stats(x, stat, 1e-11)
        stat["over"] = 0
        with self.assertRaisesRegex(ValueError, "exceedances"):
            recheck.verify_stats(x, stat, 1e-11)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            recheck.near(float("nan"), 0)

    def test_pairing_and_units(self):
        rows = []
        for stratum in ["prefix", "short"]:
            for i in range(2):
                for arm, v in zip(["story", "shuffle", "uniform"], [1e-6, 1e-6, 1e-7], strict=True):
                    rows.append(
                        dict(case=f"{stratum}-{i:02d}-{arm}", strict_rms=v, phase_rms=0.1 * v)
                    )
        s = report.paired(rows)["all"]
        self.assertEqual(s["story_minus_shuffle"]["outcome"], "null")
        self.assertEqual(s["story_minus_uniform"]["outcome"], "higher")
        self.assertEqual(s["story_phase_minus_strict"]["outcome"], "lower")
        self.assertEqual(s["story_phase_minus_strict"]["n"], 4)

    def test_effect_subtraction_before_export(self):
        b = dict(p200=["3.0", "2.0"], p256=["3.0", "2.0"])
        a = dict(p200=["3.00000000000000000001", "2.0"], p256=["3.00000000000000000001", "2.0"])
        v = effects.mp_effect(b, a)
        self.assertEqual(v["delta"], 1e-20)
        self.assertEqual(v["convergence"], 0)
        self.assertEqual(
            effects.sign(plan.DEADBAND["strict"], plan.DEADBAND["strict"]), "unresolved"
        )
