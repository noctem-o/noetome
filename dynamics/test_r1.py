"""Audit regressions on synthetic development-format packets, without model execution."""

import struct
import unittest

from . import layout, recheck
from .test_roundtrip import fp_fixture


def fp_rows(path, *edits):
    spec = next(s for s in layout.schedule() if s["path"] == path)
    packet = bytearray(fp_fixture(spec))
    offsets = {f["name"]: f["offset"] for f in layout.describe(spec, packet)}
    for name, element, value in edits:
        struct.pack_into("<d", packet, offsets[name] + 8 * element, value)
    return recheck.check_fp_rows(recheck.expected(spec, b"", None)[0], bytes(packet))[1]


class CompletedBranch(unittest.TestCase):
    def test_slope(self):
        for path in "AB":
            self.assertFalse(fp_rows(path))
            self.assertIn("slope/e5", fp_rows(path, ("slope", 0, 999999.0)))
            self.assertIn(
                "slope/alternating", fp_rows(path, ("push/alternating/logits", 3 * 512 + 19, 1.0))
            )
            self.assertIn("slope/zero", fp_rows(path, ("slope", 2, 1.0)))

    def test_after_and_pre(self):
        for path in "AB":
            self.assertIn("write/e5", fp_rows(path, ("after", 5, 0.0)))
            self.assertIn(
                "write/alternating", fp_rows(path, ("push/alternating/residual.pre", 960, 0.0))
            )
            # Agreement between two wrong values must not erase the literal direction.
            self.assertIn(
                "write/e5", fp_rows(path, ("after", 5, 3.0), ("push/e5/residual.pre", 965, 3.0))
            )

    def test_before(self):
        for path in "AB":
            self.assertIn("before", fp_rows(path, ("before", 0, 42.0)))

    def test_conditional(self):
        self.assertIn("conditional/e5", fp_rows("B", ("conditional/e5/logits", 3 * 512, 12345.0)))
        self.assertIn("conditional/zero", fp_rows("B", ("conditional/zero/ffn.w3", 3439, 1.0)))
        self.assertIn(
            "conditional/alternating", fp_rows("B", ("conditional/alternating/attention.q", 1279, 1.0))
        )
        # Arithmetic controls admit either zero sign. Byte copies and repeats are separate.
        self.assertFalse(fp_rows("B", ("conditional/e5/logits", 3 * 512, -0.0)))
