import ctypes
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from noetome.engine import PROFILES, Engine
from noetome.experiment import check_edit, donor_value, prepare, run_to
from noetome.model import decode, sha
from noetome.trace import SITES, numerical_digest, select
from reference import fp64
from scripts.check_run import verify


class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = decode(Path("tests/fixtures/pilot-3.json").read_bytes())
        cls.engines = {p: Engine(profile=p) for p in PROFILES}

    def test_isolated_phase_and_promoted_weights(self):
        strict, phase, double = (self.engines[k] for k in ("strict", "phase64", "fp64"))
        self.assertEqual(phase.phases().tobytes(), double.phases().astype("<f4").tobytes())
        self.assertNotEqual(strict.phases().tobytes(), phase.phases().tobytes())
        self.assertEqual(strict.weights.astype("<f8").tobytes(), double.weights.tobytes())
        for engine in self.engines.values():
            with self.assertRaises(ValueError):
                engine.weights.flags.writeable = True
        a, b = [e.run(self.ids, "full")[0] for e in (strict, phase)]
        for site in SITES[:6]:
            self.assertEqual(a[site][:, 0].tobytes(), b[site][:, 0].tobytes())

    def test_full_selection_causality_and_r2(self):
        reference = fp64.evaluate(fp64.weights(), self.ids)
        subset = dict(sites=list(SITES[:-1]), position=12, layer=4, head=7, group=3)
        order = None
        for key, e in self.engines.items():
            arrays, info = e.run(self.ids, "full")
            self.assertEqual(len(arrays), 22)
            self.assertEqual(info["order"], order or info["order"])
            order = info["order"]
            self.assertEqual(arrays["logits"].tobytes(), e.run(self.ids)[0]["logits"].tobytes())
            filtered = e.run(self.ids, subset)[0]
            other = e.run(self.ids[:-1] + [(self.ids[-1] + 1) % 512], "full")[0]
            for i, k in enumerate(SITES):
                v = arrays[k]
                self.assertEqual(v.dtype, e.dtype)
                self.assertEqual(v[:-1].tobytes(), other[k][:-1].tobytes())
                ranges = select(subset if i != 21 else "full", len(self.ids)).axes(i, len(self.ids))
                expected = v[tuple(slice(r.start, r.stop) for r in ranges.values())]
                self.assertEqual(expected.tobytes(), filtered[k].tobytes())
                if i in (8, 9):
                    for t in range(len(self.ids)):
                        self.assertFalse(v[t, ..., t + 1 :].tobytes().strip(b"\0"))
                if key == "fp64":
                    self.assertLess(float(np.max(abs(v - reference[k]))), 1e-11, k)

    def test_edit_precision_ownership_and_noops(self):
        ids = self.ids[:5]
        for engine in self.engines.values():
            baseline, _ = engine.run(ids, "full")
            for site, axis, width in [
                (SITES[1], {}, 64),
                (SITES[5], dict(group=3), 8),
                (SITES[10], dict(head=7), 8),
            ]:
                where = dict(layer=2, position=2, site=site, **axis)
                snap, _ = donor_value(engine, where, ids, 2)
                for op, operand in (
                    ("scale", dict(factor=1)),
                    ("add", dict(vector=[0] * width)),
                    ("replace", dict(donor=snap)),
                    ("zero", {}),
                ):
                    edit, raw = prepare(engine, ids, dict(**where, operation=op, **operand), 4)
                    edited, _ = engine.run(ids, "full", edit)
                    before, after = check_edit(edit, raw)
                    at = (2, 2, *axis.values())
                    self.assertEqual(before, baseline[site][at].tobytes())
                    self.assertEqual(after, edited[site][at].tobytes())
                    if op != "zero":
                        self.assertEqual(numerical_digest(edited), numerical_digest(baseline))
                    else:
                        self.assertEqual(after, bytes(width * engine.dtype.itemsize))
                        for k in SITES:
                            self.assertEqual(baseline[k][:2].tobytes(), edited[k][:2].tobytes())
                for other in self.engines.values():
                    if engine != other:
                        with self.assertRaises(ValueError):
                            prepare(other, ids, dict(**where, operation="replace", donor=snap), 4)
            self.assertEqual(sha(engine.weights.tobytes()), engine.weights_hash)

    def test_double_not_rounded_through_float(self):
        engine = self.engines["fp64"]
        spec = dict(
            site=SITES[10], layer=0, position=0, head=3, operation="scale", factor=1 - 2**-31
        )
        e, d = prepare(engine, [1], spec, 0)
        engine.run([1], edit=e)
        x, y = (np.frombuffer(raw, "<f8") for raw in check_edit(e, d))
        self.assertEqual((x * spec["factor"]).tobytes(), y.tobytes())
        self.assertNotEqual(x.tobytes(), y.tobytes())
        with self.assertRaises(ctypes.ArgumentError):
            self.engines["strict"].run([1], edit=e)
        spec = dict(site=SITES[1], position=0, layer=2, operation="add", vector=[1e200] * 64)
        with self.assertRaisesRegex(ValueError, "overflow"):
            engine.run([1], edit=prepare(engine, [1], spec, 0)[0])
        for bad in [float("inf"), float("nan"), True, 10**500]:
            with self.assertRaises(ValueError):
                prepare(engine, [1], dict(spec, vector=[bad] * 64), 0)

    def test_cli_and_evidence_damage(self):
        with TemporaryDirectory() as d:
            for profile in PROFILES:
                out = Path(d) / profile
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "noetome",
                        "--tokens",
                        "tests/fixtures/pilot-3.json",
                        "--request",
                        "experiments/removal.json",
                        "--profile",
                        profile,
                        "--out",
                        out,
                    ],
                    capture_output=True,
                    check=True,
                )
                m = out / "manifest.json"
                record = decode(m.read_bytes())
                self.assertEqual(record["backend"], profile)
                self.assertEqual(record["build"]["sha256"], record["binary_sha256"])
                self.assertEqual(verify(out), record["numerical_sha256"])
                for key in ("phase_sha256", "binary_sha256", "dtype", "backend"):
                    m.write_text(json.dumps(dict(record, **{key: "invalid"})))
                    with self.assertRaises(ValueError):
                        verify(out)
                record["execution"]["exit"]["mxcsr"] |= 32768
                m.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "FP control"):
                    verify(out)

    def test_pilot_regression(self):
        expected = decode(Path("results/001c/foundation.json").read_text())["author_001c_baseline"]
        e = self.engines["strict"]
        if sha(e.phases().tobytes()) != expected["phase_sha256"]:
            self.skipTest("different strict phase table on this host")
        with TemporaryDirectory() as d:
            for name, digest in expected["pilot_3_cli_numerical_sha256"].items():
                request = decode(Path(f"experiments/{name}.json").read_bytes())
                run = run_to(self.ids, request, Path(d) / name, e)
                self.assertEqual(run["numerical_sha256"], digest)
