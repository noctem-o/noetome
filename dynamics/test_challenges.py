"""Hand-solvable controls from the design. No learned spectrum or finite-dose study."""

import math
import struct
import subprocess
import sys
import unittest
from fractions import Fraction as F

import numpy as np
import torch
from torch import func

from . import ad, challenge


class Counterexamples(unittest.TestCase):
    def test_chain_orientation(self):
        a = np.array([[1, 0], [3, 1]])
        b = np.array([[2, 0], [5, 2]])
        modified = np.array([[2, 0], [5, 4]])
        self.assertEqual((b @ a)[1, 0], 11)
        self.assertEqual((modified @ a)[1, 0], 17)
        self.assertEqual((a @ modified)[1, 0], 11)
        self.assertEqual((a.T @ b.T)[1, 0], 0)
        self.assertEqual((b @ np.diag([0, 1]) @ a)[1, 0], 6)
        # The two signed basis combinations also expose a silent transpose.
        for d in ([1, 1], [-1, 1]):
            self.assertFalse(np.array_equal(b @ a @ d, a.T @ b.T @ d))

    def test_rank_and_gap(self):
        truth = np.array([2.0, 2.0, 2.0**-55, 0.0])
        q = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0.0]])
        matrix = q @ np.diag(truth) @ q.T
        np.testing.assert_array_equal(np.linalg.svd(matrix, compute_uv=False), truth)
        self.assertTrue(np.isinf(np.linalg.cond(matrix)))
        self.assertTrue(truth[2] > 0 and truth[-1] == 0)
        self.assertEqual(np.count_nonzero(truth == 2.0), 2)
        gap = F(21, 10)
        self.assertGreater(gap, 2)
        self.assertGreater(2 / (gap - 1), 1)  # disjoint values still insufficient
        self.assertAlmostEqual(math.degrees(math.atan2(1.4, 2.1) / 2), 16.845, places=3)

    def test_operator_counterexamples(self):
        ident = np.eye(2)
        shear = np.array([[0.5, 2], [0, 0.5]])
        seed = ident[1]

        def discrepancy(a):
            return a.T @ a - a @ a.T

        self.assertTrue(discrepancy(shear).any())
        self.assertEqual(np.linalg.norm(shear @ seed), math.sqrt(17) / 2)
        self.assertEqual(np.linalg.norm(shear.T @ seed), 0.5)
        self.assertEqual(np.linalg.norm(np.linalg.matrix_power(shear, 5) @ seed), math.sqrt(401) / 32)
        np.testing.assert_allclose(
            np.linalg.svd(shear, compute_uv=False), np.linalg.svd(shear.T, compute_uv=False)
        )
        x = seed
        peaks = []
        for a in (2 * ident, ident, ident, ident, ident / 4):
            self.assertFalse(discrepancy(a).any())
            x = a @ x
            peaks.append(np.linalg.norm(x))
        self.assertEqual(peaks, [2, 2, 2, 2, 0.5])
        np.testing.assert_array_equal(np.diag([2, 0.25]) @ np.diag([0.25, 2]), ident / 2)
        # A change of units at just the intermediate boundary can fake growth.
        scale = np.diag([1.0, 4.0])
        self.assertEqual(np.linalg.norm(scale @ seed), 4.0)
        np.testing.assert_array_equal(np.linalg.inv(scale) @ scale, ident)

    def test_affine_and_rounding(self):
        def f(z):
            return z + 2

        for k in range(9):
            h = F(1, 2 ** (8 + 4 * k))
            for sign in (-1, 1):
                self.assertEqual(f(sign * h) - f(0) - sign * h, 0)
        small = F(1, 2**50)
        rows = [[1, 1], [1, 1 - small]]
        slope = rows[0][1] - rows[1][1]
        self.assertEqual(slope, small)
        self.assertEqual(rows[0][0] - rows[1][0], 0)
        self.assertEqual(struct.pack("<f", float(rows[0][1])), struct.pack("<f", float(rows[1][1])))
        # One extra FP32 rounding drops a nonzero FP64 difference.
        x = 1.0 + 2**-28
        fault = struct.unpack("<f", struct.pack("<f", x))[0]
        self.assertGreater(abs(x - fault), 2**-36)
        # Aliasing of the entire finite grid, with unit derivative at zero.
        grid = [F(1, 2 ** (8 + 4 * k)) for k in range(9)]

        def g(t):
            return t * math.prod(1 - t * t / (h * h) for h in grid)

        self.assertTrue(all(g(sign * t) == 0 for t in grid for sign in (-1, 1)))
        self.assertEqual(math.prod(1 - 0 / (h * h) for h in grid), 1)

    def test_synthetic_future_token(self):
        # Tiny synthetic lookup table and fresh causal recomputation.
        book = torch.arange(4 * 4 * 8, dtype=ad.F).reshape(4, 4, 8)

        def observe(ids):
            v = book[ids]
            q = torch.zeros(3, 8, 8, dtype=ad.F)
            return ad.attention(q, v, v)

        a = observe([0, 1, 2])
        b = observe([0, 1, 3])
        for left, right in zip(a, b, strict=True):
            self.assertEqual(ad.octets(left[:2]), ad.octets(right[:2]))
        self.assertFalse(a[-1][-1].equal(b[-1][-1]))

    def test_gates_and_skips(self):
        # Both product contributions are observable here. An accidental swap
        # or a lost residual cannot be excused by saturation.
        a = torch.tensor(2.0, dtype=ad.F)
        c = torch.tensor(-1.0, dtype=ad.F)
        zero = a * 0

        def action(fn, x, y):
            return func.jvp(fn, (a, c), (x, y))[1].item()

        full = action(ad.product, a, c)
        for alt in (
            action(ad.product, zero, c),
            action(ad.product, a, zero),
            action(lambda x, y: ad.product(y, x), a, c),
        ):
            self.assertGreater(abs(full - alt), 0.1)
        self.assertEqual(func.jvp(lambda x: x + 0 * x, (a,), (c,))[1], c)
        self.assertEqual(func.jvp(lambda x: x - x, (a,), (c,))[1], zero)
        self.assertNotEqual(func.jvp(lambda x: 0 * x, (a,), (c,))[1], c)

    def test_write_derivatives(self):
        def writes(x, b):
            return 0 * x, b * x, x + b, b, 0 * x + 4.0

        x, b = torch.tensor([2.0, 0.0], dtype=ad.F)
        _, result = func.jvp(writes, (x, b), (x + 1, x + 3))
        self.assertEqual([r.item() for r in result], [0.0, 10.0, 8.0, 5.0, 0.0])
        _, result = func.jvp(writes, (x, b + 1), (x + 1, b))
        self.assertEqual([r.item() for r in result], [0.0, 3.0, 3.0, 0.0, 0.0])

    def test_entry_and_target_roles(self):
        self.assertEqual(len(challenge.TARGETS), 19)
        for argv, code in [(["--help"], 0), ([], 2)]:
            p = subprocess.run(
                [sys.executable, "-m", "dynamics.challenge", *argv], capture_output=True, check=False
            )
            self.assertEqual(p.returncode, code)
