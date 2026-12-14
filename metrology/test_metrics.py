"""Small adversarial fixtures, outside both experimental splits."""

import unittest

import numpy as np

from metrology import effects, metrics, oracle, workload


def dummy(n):
    x = {k: np.zeros(oracle.shape(i, n), np.float64) for i, k in enumerate(oracle.NAMES)}
    x[metrics.PROB][:, :, :, 0] = 1.0
    return x


class Metrics(unittest.TestCase):
    def test_domain_and_chronology(self):
        y = dummy(3)
        x = dummy(3)
        limits = {k: 1e-11 for k in x}
        self.assertEqual(metrics.validate(x, 3, np.float64), 0)
        x["attention.scores"][1, 2, 4, 0] = 1e-10
        x[metrics.PROB][1, 2, 3, 1] = 1e-10
        x["logits"][2, 45] = 1e-11
        report = metrics.compare(x, y, limits, stratify=True)
        self.assertEqual(report["over"], 2)
        self.assertEqual(report["first"]["material"]["site"], metrics.PROB)
        for k, r in report["sites"].items():
            for kind in ("layer", "magnitude", "position"):
                if r[kind]:
                    self.assertEqual(sum(pair[0] for pair in r[kind]), r["n"])
        x[metrics.PROB][0, 0, 1, 1] = -0.0
        with self.assertRaisesRegex(ValueError, "causal"):
            metrics.validate(x, 3, np.float64)
        x[metrics.PROB][0, 0, 1, 1] = 0.0
        x["ffn.w2"][0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finiteness"):
            metrics.validate(x, 3, np.float64)
        del x["attention.v"]
        with self.assertRaises(ValueError):
            metrics.compare(x, y, limits)

    def test_small_difference_and_tail(self):
        a, b = dummy(1), dummy(1)
        low = {k: np.zeros_like(v) for k, v in a.items()}
        a["logits"][0, 0] = b["logits"][0, 0] = 10.0
        low["logits"][0, 0] = 1e-18
        metrics.validate(a, 1, np.float64)
        out = metrics.compare(a, b, {k: 1e-19 for k in a}, low=low)
        self.assertEqual(out["first"]["material"]["signed"], -1e-18)
        self.assertEqual(out["entries"], 7300)
        self.assertEqual(out["over"], 1)

    def test_differences_within_profiles(self):
        init = {k: np.zeros((2, 512), dtype=float) for k in ("strict", "phase64", "fp64", "r2")}
        init["strict"][-1, :2] = [4.0, 2.0]
        init["fp64"][-1, :2] = [7.0, 1.0]
        spec = {k: x.copy() for k, x in init.items()}
        spec["strict"][-1, 0] += 1.0
        spec["fp64"][-1, 1] += 3.0
        e = effects.estimate(init, spec, [0, 1], dict.fromkeys(init, 1e-6))
        self.assertEqual(e["contrasts"]["strict"]["E"], 4.0)
        self.assertEqual(e["estimates"]["fp64"]["delta"], -3.0)
        self.assertEqual(e["estimates"]["phase64"]["sign"], "unresolved")

    def test_duplicates(self):
        self.assertTrue(
            workload.related(
                workload.family("Ann went to the blue lake", []),
                workload.family("Jim went to the blue lake", []),
            )
        )
        self.assertTrue(workload.near([1] * 9 + [0], [[1] * 10]))
        self.assertFalse(workload.near([1] * 8 + [0, 0], [[1] * 10]))
