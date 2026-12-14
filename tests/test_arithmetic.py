import ctypes as c
import unittest
from fractions import Fraction as Q

import numpy as np

from noetome.compare import decisions
from noetome.engine import Engine


def nearest32(x):
    if not x:
        return Q()
    # Exact binade and ulp (including gradual underflow). Fraction rounds ties to even.
    e = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < Q(2) ** e:
        e -= 1
    step = Q(2) ** max(e - 23, -149)
    return round(x / step) * step


def exact_steps(a, b):
    terms = [Q(float(x)) * Q(float(y)) for x, y in zip(a, b, strict=True)]
    s = Q()
    for term in terms:
        s = nearest32(s + nearest32(term))
        yield s


class Arithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.lib = cls.engine.lib
        cls.lib.nt_dot.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        cls.lib.nt_dot.restype = c.c_float
        cls.lib.nt_softmax.argtypes = [c.c_void_p, c.c_int]
        cls.lib.nt_softmax.restype = None
        cls.lib.nt_norm.argtypes = [c.c_void_p] * 3
        cls.lib.nt_norm.restype = None

    def dot(self, x, y):
        a, b = np.array(x, "f"), np.array(y, "f")
        for i, expected in enumerate(exact_steps(a, b), 1):
            got = self.lib.nt_dot(a.ctypes.data, b.ctypes.data, i)
            self.assertEqual(Q(got), expected, f"first different prefix {i}")
        return got

    def test_nearest_even_subnormal_and_cancellation(self):
        self.assertEqual(self.dot([1, 2**-24], [1, 1]), 1.0)
        self.assertEqual(self.dot([1, 3 * 2**-24], [1, 1]), 1 + 2**-22)
        self.assertEqual(self.dot([2**24, 1, -(2**24)], [1, 1, 1]), 0)
        self.assertEqual(self.dot([2**-126, 2**-149], [0.5, 1]), 2**-127 + 2**-149)
        self.assertEqual(self.dot([2**-149], [0.5]), 0)
        self.assertEqual(self.dot([2**-149], [1.5]), 2**-148)
        self.assertEqual(self.dot([1.5, -2.5], [2.0, 2.0]), -2.0)

    def test_exact_dot_gamma(self):
        rng = np.random.default_rng(1056540)
        for n in (8, 64, 172, 512):
            a, b = rng.normal(size=(2, n)).astype("f")
            got = self.dot(a, b)
            terms = [Q(float(x)) * Q(float(y)) for x, y in zip(a, b)]
            gamma = Q(n, 2**24 - n)
            self.assertLessEqual(abs(Q(got) - sum(terms)), gamma * sum(map(abs, terms)))

    def test_softmax(self):
        for scores in (
            [0.0] * 512,
            [2.0] * 8,
            [0, 50],
            [0, -120],
            [1000, 999, -1000],
            [3.0e38, -3.0e38, 0.0],
            [-1.0e30, -1.0e30, 0.0],
            [0.0, 1.0e-7],
        ):
            a = np.array(scores, "f")
            expected = np.exp(a.astype(float) - a.max())
            expected /= expected.sum()
            self.lib.nt_softmax(a.ctypes.data, a.size)
            self.assertTrue(np.isfinite(a).all() and np.all(a >= 0))
            self.assertAlmostEqual(a.sum(dtype=float), 1.0, delta=1.0e-5)
            np.testing.assert_allclose(a, expected, atol=1.0e-7, rtol=2.0e-6)

    def test_zero_norm(self):
        a = np.zeros(64, "f")
        y = np.empty_like(a)
        w = np.ones_like(a)
        self.lib.nt_norm(y.ctypes.data, a.ctypes.data, w.ctypes.data)
        self.assertEqual(y.tobytes(), a.tobytes())

    def test_repeated_keys_and_gqa(self):
        arrays, _ = self.engine.run([511] * 8, "full")
        # At layer 0 repeated IDs give identical values. Independent GQA indexing.
        v = arrays["attention.v"][:, 0]
        self.assertTrue((v == v[0]).all())
        for h, g in enumerate([0, 0, 1, 1, 2, 2, 3, 3]):
            z = arrays["attention.mix.before_O"][:, 0, h]
            np.testing.assert_allclose(z, v[:, g], atol=2.0e-6, rtol=1.0e-6)
        self.assertEqual(arrays["logits"].shape, (8, 512))

    def test_all_competitors(self):
        ref = np.array([[1.0, 1.0 - 1.0e-6, 0.0], [1.0, -1.0, 0.0]])
        got = np.array([[0.999998, 1.0, 0.0], [0.0, -1.0, 1.0]])
        r = decisions(got, ref)
        self.assertEqual(len(r["changed_winners"]), 2)
        self.assertEqual(r["unresolved"][0]["overlap"], [1])
        self.assertEqual(r["failed"], [1])
