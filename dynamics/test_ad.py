"""Analytic B fixtures, independent of the candidate and C. No model budgets."""

import math
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch import func
from torch.nn.functional import pad

from . import ad


def t(data):
    return torch.tensor(data, dtype=ad.F)


def push(op, x, direction):
    return func.jvp(op, (x,), (direction,))[1]


class Reference(unittest.TestCase):
    def test_rectangular(self):
        w = t([[1, -2, 0.5], [0, 2, 3]])
        y, back = func.vjp(lambda x: w @ x, t([1, 2, 4]))
        self.assertTrue(y.equal(t([-1, 16])))
        self.assertTrue(back(t([2, 1]))[0].equal(t([2, -2, 4])))
        self.assertTrue(push(lambda x: w @ x, t([1, 2, 4]), t([1, 0, 2])).equal(t([2, 6])))

    def test_rms(self):
        gains = t([1, -2])
        for s in (0.0, math.sqrt(1e-5), 2.0):
            x = t([s, s])
            r = math.sqrt(s * s + 1e-5)
            for d, factor in ((t([1, 1]), 1e-5 / r**3), (t([1, -1]), 1 / r)):
                got = push(lambda z: ad.rms(z, gains), x, d)
                # Absolute allowance for cancellation in this 2-coordinate fixture only.
                torch.testing.assert_close(got, gains * d * factor, rtol=0, atol=2e-13)

    def test_rotation(self):
        x = t([1, 0] * 4).expand(2, 1, 8)
        rotated = push(ad.rotate, x, x)
        self.assertTrue(rotated[0].equal(x[0]))
        for j in range(4):
            angle = 10 ** (-j)
            self.assertAlmostEqual(float(rotated[1, 0, 2 * j]), math.cos(angle), places=15)
            self.assertAlmostEqual(float(rotated[1, 0, 2 * j + 1]), math.sin(angle), places=15)

    def test_gate_skip(self):
        for a, b in ((0.0, 3.0), (2.0, 0.0), (2.0, -3.0)):

            def f(x, a=a, b=b):
                return x + ad.product(a + 2 * x, b + 5 * x)

            s = 1 / (1 + math.exp(-a))
            self.assertAlmostEqual(
                float(push(f, t(0), t(1))), 1 + 2 * s * (1 + a * (1 - s)) * b + 5 * a * s, places=13
            )

    def test_softmax(self):
        for row in [[9.0], [1.0, 1.0], [0.0, 2**-50], [999.0, -1000.0]]:
            v = torch.arange(len(row), dtype=ad.F)
            _, d = func.jvp(lambda x: torch.softmax(x, dim=0), (t(row),), (v,))
            self.assertAlmostEqual(float(d.sum()), 0, places=15)
            if row == [1.0, 1.0]:
                self.assertTrue(d.equal(t([-0.25, 0.25])))
            if len(row) == 1:
                self.assertEqual(float(d), 0)
        self.assertEqual(ad.shifts(torch.zeros(4, 1, 1, 4, dtype=ad.F)).abs().max().item(), 0)

    def test_two_key(self):
        def f(z):
            data = pad(z.reshape(1, 1, 1), (0, 7, 0, 0, 1, 0))
            q = t([1] + [0] * 7).expand(2, 2, 8).clone()
            v = data + pad(t([[[4.0]]]), (0, 7, 0, 0, 1, 0))
            return ad.attention(q, data * math.sqrt(8), v)[2][1, 0, 0]

        self.assertAlmostEqual(float(push(f, t(0), t(1))), 1.5)

    def test_all_paths(self):
        q = pad(t([[[1, 1]]]), (0, 6)).expand(2, 2, 8).clone()
        k = pad(t([[[1, 0]], [[0, 1]]]), (0, 6))
        v = pad(t([[[0, 0]], [[4, 2]]]), (0, 6))
        dq = pad(t([[[2, 0]]]), (0, 6, 0, 0, 1, 0)).expand_as(q).clone()
        dk = pad(t([[[0, 3]]]), (0, 6, 0, 0, 1, 0))
        dv = pad(t([[[1, -1]]]), (0, 6, 0, 0, 1, 0))

        def op(a, b, c):
            return ad.attention(a, b, c)[-1][-1, 0, :2]

        def action(args, tangents):
            return func.jvp(op, args, tangents)[1]

        seeds = (dq, dk, dv)
        expected = t([0.5, -0.5]) + t([1, 0.5]) / math.sqrt(8)
        torch.testing.assert_close(action((q, k, v), seeds), expected, atol=2e-16, rtol=0)
        for drop in range(3):
            wrong = tuple(d if j != drop else 0 * d for j, d in enumerate(seeds))
            self.assertFalse(torch.allclose(action((q, k, v), wrong), expected))
        self.assertFalse(
            torch.allclose(action((q[1:], k[1:], v[1:]), (dq[1:], dk[1:], dv[1:])), expected)
        )
        # Blind controls. Constant values hide both score paths. Constant keys hide dQ.
        self.assertTrue(action((q, k, 0 * v), seeds).equal(t([0.5, -0.5])))
        self.assertTrue(action((q, 0 * k, v), seeds).equal(action((q, 0 * k, v), (0 * dq, dk, dv))))

    def test_group_and_causality(self):
        q = torch.zeros(3, 8, 8, dtype=ad.F)
        k = torch.zeros(3, 4, 8, dtype=ad.F)
        impulse = pad(t([[[1]]]), (0, 7, 1, 2, 1, 1))

        def mix(v):
            return ad.attention(q, k, v)[2]

        def modulo(v):
            return torch.stack([v[: i + 1].mean(0).repeat(2, 1) for i in range(3)])

        expected = pad(t([[0, 0], [0.5, 0.5], [1 / 3, 1 / 3]]).unsqueeze(-1), (0, 7, 2, 4))
        change = push(mix, k, impulse)
        self.assertTrue(change.equal(expected))
        self.assertEqual(ad.octets(mix(k)[0]), ad.octets(mix(impulse)[0]))
        # Even a dual-consistent wrong graph must lose against the owner fixture.
        w = pad(t([[[1]]]), (0, 7, 2, 5, 1, 1))
        for fn, truth in [(mix, 0.5), (modulo, 0.0)]:
            _, backward = func.vjp(fn, k)
            self.assertEqual(float((push(fn, k, impulse) * w).sum()), truth)
            self.assertEqual(float((backward(w)[0] * impulse).sum()), truth)

    def test_audit_named_weights(self):
        weights = ad.parameters()
        suffixes = (
            "attention_norm",
            "attention.wq",
            "attention.wk",
            "attention.wv",
            "attention.wo",
            "ffn_norm",
            "feed_forward.w1",
            "feed_forward.w2",
            "feed_forward.w3",
        )
        names = ["tok_embeddings", *(f"layers.{l}.{s}" for s in suffixes for l in range(5)), "norm"]
        data = b"".join(ad.octets(weights[k]) for k in names)
        raw = Path("data/stories260K.bin").read_bytes()
        self.assertEqual(
            sha256(raw).hexdigest(), "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"
        )
        promoted = torch.frombuffer(bytearray(raw[28:]), dtype=torch.float32, count=260032).double()
        self.assertEqual(sha256(data).digest(), sha256(ad.octets(promoted)).digest())
        with patch.object(ad.Path, "read_bytes", return_value=b"bad"), self.assertRaises(ValueError):
            ad.parameters()
