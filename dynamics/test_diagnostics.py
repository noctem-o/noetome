"""Diagnostic-only fixtures, no learned numerical limits."""

import struct
import unittest
from fractions import Fraction

from . import diagnostics as d


class Diagnostics(unittest.TestCase):
    def test_scale_and_domain(self):
        for scale in (1, 3):
            self.assertEqual(d.ordered_shift([0.25, 0.75], scale), [0, 0])
            # Deliberately non-unit mass tests scaling independent of libtorch rounding.
            raw = d.ordered_shift([0.25, 0.25], scale)
            self.assertEqual(raw, [scale / 8] * 2)
            self.assertEqual(d.shift_report(raw, scale)["peak_per_unit"], 0.125)
        data = struct.pack("<640d", *range(640))
        values = d.active(data)
        self.assertEqual(len(values), 400)
        self.assertEqual(values[:3], [0, 4, 8])
        self.assertEqual(values[-4:], [636, 637, 638, 639])

    def test_two_probes(self):
        scores = bytes(640 * 8)
        probabilities = struct.pack("<4d", 1, 0, 0, 0) * 160
        report = d.shifts(probabilities, scores, {"A": scores, "B": scores})
        for path in "AB":
            self.assertTrue(report["1"][path]["archived_hex_equal"])
            for scale in "13":
                self.assertEqual(report[scale][path]["valid"], 400)
                self.assertEqual(report[scale][path]["nonzero"], 0)

    def test_small_response(self):
        ref = d.k8_central((1, 0), ((1 << 100) + 1, -100))
        self.assertEqual(ref, Fraction(1, 2**61))
        cell = d.discrepancy(0.0, 0.0, ref)
        self.assertEqual(cell["A-B"], 0)
        self.assertEqual(cell["A-C"], -(2**-61))
        self.assertEqual(cell["abs_BC_over_abs_C"], 1)
        self.assertIsNone(cell["abs_AC_over_abs_AB"])
        self.assertIsNone(d.discrepancy(1.0, 2.0, Fraction(0))["abs_AC_over_abs_C"])
