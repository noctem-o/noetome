"""Independent arithmetic and source-binding checks, no trained limits."""

import json
import math
import struct
import sys
import unittest
from fractions import Fraction as F
from unittest.mock import patch

from . import recheck as r
from . import reconstruct as v


class Rebuild(unittest.TestCase):
    def test_no_numerical_import(self):
        # An isolated interpreter needs only Python's stdlib plus the verifier.
        import subprocess

        code = """import sys
from dynamics import recheck
assert all('dynamics.'+x not in sys.modules for x in
    ['layout','run','compare','native','ad'])
assert 'torch' not in sys.modules and 'numpy' not in sys.modules"""
        subprocess.run([sys.executable, "-S", "-c", code], check=True)

    def test_ieee_fields(self):
        for x in (0.0, -0.0, 1.0, math.nextafter(1.0, 0.0), 2**-1074, sys.float_info.max, -3.5):
            bits = struct.unpack("<Q", struct.pack("<d", x))[0]
            self.assertEqual(F(v.binary(bits, 1074), 2**1074), F(x))
        for nonfinite in (math.inf, -math.inf, math.nan):
            self.assertRaises(
                r.Integrity, v.binary, struct.unpack("<Q", struct.pack("<d", nonfinite))[0], 1200
            )

    def test_wide_scalar(self):
        x = bytes.fromhex("01 00 00000000 01 ff ff ffffffff 07 00 00")
        v.check_vector(x, 3, [2, -7, 0], 1)
        for bad in [
            x[:-1],
            x + b"1",
            x[:-1] + b"\1",
            b"\0\x80" + x[2:],
            x[:6] + b"\2" + x[7:],
            b"\2" + x[1:7] + b"\0" + x[7:],
            x[:2] + b"\xff" * 4 + x[6:],
        ]:
            self.assertRaises(r.Integrity, v.check_vector, bad, 3, [2, -7, 0], 1)
        self.assertRaises(r.Integrity, v.check_vector, x, 3, [2, -6, 0], 1)

    def test_first_and_worst(self):
        self.assertEqual(
            v.statistics([2, -4, 4], [0, 40, 20], [2, 1, 0], 1),
            [3, 3, 2, 2, "1@1", 0, "1@0", "1@0", "9@0", 0],
        )
        self.assertEqual(
            v.statistics([0, 0], [1, 2], [0, 1], 0), [2, 0, None, 0, "0", 0, "0", "1@1", "0", 0]
        )

    def test_drift_cannot_move_budget(self):
        def decision(d6, d7, d8, n, coarse):
            if coarse * 2**96 > 1 or n * 2**180 > 1:
                return "precision"
            s = F(1, 2**54)
            branches = v.mask(d6, d7, d8, n)
            if d8 > s:
                return "cap"
            if branches in (1, 3):
                return "ordinary"
            if branches == 2 and max(d7, d8) <= s / 256:
                return "long"
            return "shape"

        self.assertEqual(decision(0, F("1e-18"), F("5e-17"), 0, F("1e-17")), "precision")
        self.assertEqual(decision(0, F("1e-18"), F("5e-17"), 0, 0), "shape")
        self.assertEqual(decision(0, 0, 0, F(1, 2**179), 0), "precision")
        self.assertEqual(decision(0, F("3e-20"), F("3e-20") / 256, 0, 0), "ordinary")
        h = {i: F(1, 2 ** (8 + 4 * i)) for i in (5, 6, 7, 8)}

        def central(k):
            b = h[k] ** 2
            return 1 + (2**64) * b * (b - h[6] ** 2 - h[7] ** 2)

        changes = [abs(central(i) - central(i - 1)) for i in (6, 7, 8)]
        self.assertEqual(decision(*changes, 0, 0), "long")
        self.assertEqual(decision(2**10, 0, F(1, 2**55), 0, 0), "shape")
        self.assertEqual(decision(2**10, 2**10, F(1, 2**53), 0, 0), "cap")

    def test_separate_accuracy_and_duality(self):
        # Exact dyadics in artificial unit cells, no fitting.
        self.assertLess(2 * F(15, 10**6), F(1, 32768))
        self.assertTrue(F(1, 2**36) < F(1, 32768) < F(1, 1000))
        self.assertLess(F(1, 2**52), F(1, 2**50))

        def contradiction(delta, limit):
            return abs(delta) > limit

        self.assertTrue(contradiction(math.ulp(1), 0))
        self.assertTrue(contradiction(F(1, 2**45), F(1, 2**48)))
        self.assertFalse(contradiction(F(1, 2**45), F(1, 2**40)))
        self.assertFalse(contradiction(1, 1))
        self.assertTrue(contradiction(math.nextafter(1, 2), 1))

    def test_scope_dependencies(self):
        qualified = dict.fromkeys(r.GATES, 0)
        for scope, gate in r.NEEDS.items():
            for missing in [{}, {**qualified, gate: 3}, {**qualified, "P.D1": 1}]:
                self.assertEqual(r.decide(scope, None, missing, True), 3)
            self.assertEqual(r.decide(scope, None, qualified, True), 1)
        self.assertEqual(r.decide("qualification", "P.gains", qualified), 0)

    def test_request_binding(self):
        raw = r.body_bytes()
        self.assertEqual(r.hexd(raw), "26fb213c5db9340f59d9febf2f3170dea70dff9878bf66234aea1fb28d62bbad")
        q = {"path": "A", "key": "A"}
        status = {"entry": [0, 8064, 0], "exit": [0, 8096, 32], "detail": [44, 16, 3440]}
        with self.assertRaisesRegex(r.Integrity, "authentication"):
            r.collect({"0": {"native": b"locked"}}, "0-A", q, b"", b"wrong", status, "engineering")
        fake = {**status, "exit": [0, 8065, 1]}
        self.assertEqual(r.child_controls(q, fake), ["FP-policy"])

    def test_unknown_precision_status(self):
        job = {"path": "C", "sign": 1, "p": 256}
        fp = {"entry": [0, 8064, 0], "exit": [0, 8064, 0]}
        self.assertRaises(
            r.Integrity, r.child_controls, job, {**fp, "detail": [256, 0, 0, 8, 2, 1, 1, 1]}
        )
        self.assertEqual(
            r.child_controls(job, {**fp, "detail": [256, 1, 1, 9, 2, 1, 1, 1]}), ["MPFR-status"]
        )

    def test_complete_result_conflicting_pin(self):
        with patch.object(v, "coordinates", return_value=([], {})):
            self.assertRaises(
                r.Integrity,
                v.inspect_results,
                None,
                {},
                {},
                [],
                None,
                True,
                None,
                json.dumps,
                json.loads,
            )
