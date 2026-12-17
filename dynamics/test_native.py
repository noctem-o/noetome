"""Native entry points, packet authentication, structural and FP controls."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256

import numpy as np

from . import layout


def process(command, data=b"", expected=0):
    result = subprocess.run(command, input=data, capture_output=True, timeout=30, check=False)
    if result.returncode != expected:
        raise AssertionError((result.returncode, result.stderr[:300]))
    return result


def tangent(data, rc, auth=None):
    return process(["build/dyn-tangent", auth or sha256(data).hexdigest()], data, rc)


class Candidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n, cls.a = list(layout.schedule())[:2]
        reply = process([sys.executable, "-m", "dynamics.native"], layout.request(cls.n))
        cls.primal = reply.stdout
        cls.info = json.loads(reply.stderr[4:])
        cls.packet = layout.request(cls.a, cls.primal)

    def test_native_control(self):
        self.assertEqual(self.info["detail"][0], 253680)
        self.assertEqual(self.primal[-2048 * 8 :], self.primal[-4096 * 8 : -2048 * 8])
        self.assertEqual(len(layout.describe(self.n, self.primal)), 23)
        process([sys.executable, "-m", "dynamics.native"], struct.pack("<4i", 1, 17, 91, 18), 1)

    def test_packet(self):
        result = tangent(self.packet, 0)
        self.assertEqual(json.loads(result.stderr[4:])["detail"], [44, 16, 3440])
        data = {}
        for f in layout.describe(self.a, result.stdout):
            raw = np.frombuffer(result.stdout, "<f8", f["size"] // 8, f["offset"])
            self.assertTrue(np.isfinite(raw).all())
            data[f["name"]] = raw.reshape(f["shape"])
        for d in layout.CASE["labels"]:
            for site in layout.SITES:
                x = data[f"push/{d}/{site}"]
                self.assertFalse(x[:-1].any())
                if d == "zero":
                    self.assertFalse(x.any())
        self.assertFalse(data["before"].any())
        np.testing.assert_array_equal(data["after"], layout.CASE["directions"])

    def test_packets_rejected(self):
        p = self.packet
        tangent(p, 4, "f" * 64)
        process(["build/dyn-tangent"], p, 2)
        tangent(p[:-1], 4)
        tangent(p + b"\0", 4)
        for pos in [4, 9, 46, 72, 100, 2136]:
            bad = bytearray(p)
            bad[pos] ^= 1
            tangent(bad, 4)

    def test_rehashed_trace(self):
        # Rehash even the nested trace. Independent local replay must object
        # at every boundary including the returned/plain logit pair.
        for f in layout.describe(self.n, self.primal):
            buf = bytearray(self.primal)
            buf[f["offset"]] ^= 1
            if f["name"] == "primal/logits":
                buf[-2048 * 8] ^= 1
            with self.subTest(field=f["name"]):
                tangent(layout.request(self.a, buf), 4)
        scores = layout.describe(self.n, self.primal)[8]
        for index, raw in [(1, -0.0), (0, float("nan")), (0, float("inf"))]:
            buf = bytearray(self.primal)
            struct.pack_into("<d", buf, scores["offset"] + 8 * index, raw)
            tangent(layout.request(self.a, buf), 4)

    def test_no_alias(self):
        with tempfile.TemporaryFile() as f:
            f.write(self.packet)
            f.seek(0)
            result = subprocess.run(
                ["build/dyn-tangent", sha256(self.packet).hexdigest()],
                stdin=f,
                stdout=f,
                stderr=subprocess.PIPE,
                check=False,
                timeout=3,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(f.read(), self.packet)

    def test_c_units(self):
        process(["build/dyn-tangent-test"])

    def test_fp_rejections(self):
        for key in ("traps", "ftz", "daz", "round"):
            process(["build/dyn-tangent-test", key], expected=2)
