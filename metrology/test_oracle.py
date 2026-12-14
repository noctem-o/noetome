"""Optional laboratory tests. Build the oracle before running these tests."""

import json
import subprocess
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np

from metrology import oracle
from noetome.engine import Engine
from noetome.experiment import check_edit, donor_value, prepare
from noetome.trace import SITES
from reference import fp64


class Oracle(unittest.TestCase):
    def test_parser(self):
        for bad in (b"", b"\x00" * 80, oracle.HEADER.pack(-1, 0, 0, 64) + bytes(1)):
            with self.assertRaises(ValueError):
                oracle.unpack(BytesIO(bad), 1)
        for ids in [[], [512], [-1], [1] * 513, [True]]:
            with self.assertRaises(ValueError):
                oracle.request(ids, [1, 2])
        for bad in (b"", oracle.request([1], [0, 1])[:-1], oracle.request([1], [0, 1]) + b"\x01"):
            p = subprocess.run(["build/oracle"], input=bad, capture_output=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertEqual(p.stdout, b"")

    def test_first_row_and_convergence(self):
        ids = [1, 0, 511]
        a, tail, gap, summary = oracle.evaluate(ids, [0, 511])
        r = fp64.evaluate(fp64.weights(), ids)
        self.assertEqual(tuple(a), SITES)
        self.assertEqual(a["embedding"].tobytes(), r["embedding"].tobytes())
        self.assertTrue((a["attention.probabilities"][0, :, :, 0] == 1).all())
        self.assertTrue((a["attention.q"][0] == a["attention.q.rotated"][0]).all())
        self.assertTrue((a["attention.k"][0] == a["attention.k.rotated"][0]).all())
        self.assertTrue(np.array_equal(a[SITES[10]][0], np.repeat(a[SITES[5]][0], 2, axis=1)))
        self.assertEqual(summary["entries"], 22140)
        for k in a:
            self.assertEqual(a[k].shape, r[k].shape)
            self.assertLess(float(np.max(abs((r[k] - a[k]) - tail[k]))), 1e-11, k)
            self.assertLess(gap[k].max(), 1e-50, k)

    def test_four_interventions(self):
        native = Engine(profile="fp64")
        ids = [1, 43, 123, 271]
        for spec in [
            dict(site=SITES[1], layer=0, position=1, operation="zero"),
            dict(site=SITES[1], layer=2, position=2, operation="add", vector=[0.00001] * 64),
            dict(site=SITES[10], layer=4, position=3, operation="scale", factor=-0.25, head=7),
            dict(
                site=SITES[5],
                layer=1,
                position=1,
                operation="replace",
                group=3,
                donor=dict(tokens=[5, 23, 9], position=1),
            ),
        ]:
            a, tail, gap, _ = oracle.evaluate(ids, [1, 2], spec)
            if spec["operation"] == "replace":
                spec["donor"], _ = donor_value(native, spec, [5, 23, 9], 1)
            edit, donor = prepare(native, ids, spec, len(ids) - 1)
            r, _ = native.run(ids, "full", edit)
            check_edit(edit, donor)
            for k in a:
                self.assertLess(float(np.max(abs((r[k] - a[k]) - tail[k]))), 1e-11, k)
                self.assertLess(gap[k].max(), 1e-50, k)

    def test_known_pilot(self):
        ids = json.loads(Path("tests/fixtures/pilot-3.json").read_text())
        high, _, _, report = oracle.evaluate(ids, [346, 385])
        x, y = map(float, report["p200"])
        self.assertAlmostEqual(x - y, 0.5549009273541188, places=11)
        self.assertEqual(high["logits"][-1].argmax(), 346)
