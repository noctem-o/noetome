"""Lossless wire controls and an independent adapter to the Phase I export."""

import json
import math
import struct
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

from metrology import oracle


def header(p, kind, n, tag=b"DYI1"):
    return struct.pack("<4sHBI", tag, p, kind, n)


def scalar(bits, n, e):
    shift = bits - abs(n).bit_length() if n else 0
    return struct.pack("<Bq", n < 0, e - shift) + (abs(n) << shift).to_bytes(bits // 8, "little")


def call(data, exe="build/dyn-mpfr", rc=0):
    proc = subprocess.run([exe], input=data, capture_output=True, check=False, timeout=60)
    if proc.returncode != rc:
        raise AssertionError((proc.returncode, proc.stderr[:512]))
    return proc.stdout, proc.stderr


def exact(payload, p, kind, n):
    stride = 9 + p // 8
    if payload[:11] != header(p, kind, n, b"DYO1") or len(payload) != 11 + n * stride:
        raise ValueError("endpoint header")
    result = []
    for start in range(11, len(payload), stride):
        sign, exp = struct.unpack_from("<Bq", payload, start)
        if sign not in (0, 1) or abs(exp) > 65536:
            raise ValueError("bounds")
        value = int.from_bytes(payload[start + 9 : start + stride], "little")
        if value and value.bit_length() != p or not value and exp:
            raise ValueError("normalisation")
        result.append(
            Fraction(-value if sign else value) * 2**exp
            if exp >= 0
            else Fraction(-value if sign else value, 2**-exp)
        )
    return result


def legacy(x, y):
    hi = float(x)
    lo = float(x - Fraction(hi))
    gap = abs(x - y)
    outward = float(gap)
    if Fraction(outward) < gap:
        outward = math.nextafter(outward, math.inf)
    return struct.pack("<ddd", hi, lo, outward)


class Primal(unittest.TestCase):
    def test_golden_codec(self):
        g = json.loads(Path("dynamics/golden.json").read_bytes())
        for bits in (160, 200, 256, 384):
            head = header(bits, 1, 64)
            minus = scalar(bits, -7, -1)
            negative = b"\1" + bytes(8 + bits // 8)
            if bits == 160:
                self.assertEqual(head.hex(), g["c160_add"])
                self.assertEqual(minus.hex(), g["negative_three_and_half"])
                self.assertEqual(negative.hex(), g["negative_zero"])
            row = [
                minus,
                negative,
                scalar(bits, 1, -65536 + bits - 1),
                scalar(bits, 1, 65536 + bits - 1),
                scalar(bits, 2 ** (bits - 1) + 1, 1 - bits),
                scalar(bits, 1, 0),
            ]
            payload = b"".join(row + [scalar(bits, 0, 0)] * (64 - len(row)))
            out, _ = call(head + payload, "build/dyn-wire-test")
            self.assertEqual(out, header(bits, 4, 64, b"DYO1") + payload)
            numbers = exact(out, bits, 4, 64)
            self.assertEqual(numbers[0], Fraction(-7, 2))
            self.assertEqual(float(numbers[4]), float(numbers[5]))
            self.assertEqual(numbers[4] - numbers[5], Fraction(1, 2 ** (bits - 1)))

    def test_bad_frames(self):
        h = header(160, 1, 64)
        z = bytes(29)
        positive = scalar(160, 1, -8)
        for row in (
            bytes([2]) + z[1:],
            z[:1] + b"\1" + z[2:],
            z[:-1] + b"\1",
            b"\1" + z[1:],
            *(b"\0" + struct.pack("<q", i) + positive[9:] for i in (-(2**63), -65537, 65537)),
        ):
            call(h + row + z * 63, rc=2)
        for data in (
            h[:-1],
            h + z * 64 + b"\0",
            h + z * 63,
            header(8, 0, 0),
            header(160, 0, 1),
            header(160, 0, 0, b"DYO1"),
            header(160, 2, 1) + positive,
            header(160, 1, 2**32 - 1),
            h + positive + z * 63,
            header(200, 1, 64) + bytes(34 * 64),
        ):
            call(data, rc=2)

    def test_active_zero(self):
        bits = 160
        anchor, _ = call(header(bits, 0, 0))
        frame_bytes = len(anchor)
        self.assertEqual(frame_bytes, 29680 * 29 + 11)
        for _sign in (-1, 1):
            payload, log = call(header(bits, 1, 64) + bytes(29 * 64))
            self.assertEqual(json.loads(log[4:])["detail"][:3], [160, 1, 1])
            self.assertEqual(payload[:frame_bytes], anchor)
            cut = 11 + 64 * 29
            before, after = payload[frame_bytes : frame_bytes + cut], payload[frame_bytes + cut :]
            self.assertEqual(exact(before, 160, 4, 64), exact(after, 160, 5, 64))

    def test_small_exact_dose(self):
        for p in (160, 256, 384):
            z = scalar(p, 0, 0)
            dose = header(p, 1, 64) + 5 * z + scalar(p, -1, -40) + 58 * z
            result, log = call(dose)
            self.assertEqual(json.loads(log[4:])["detail"][:3], [p, 1, 1])
            frame_size = 64 * (9 + p // 8) + 11
            before = exact(result[-2 * frame_size : -frame_size], p, 4, 64)
            after = exact(result[-frame_size:], p, 5, 64)
            self.assertEqual(
                [b - a for a, b in zip(before, after, strict=True)],
                [0] * 5 + [Fraction(-1, 2**40)] + [0] * 58,
            )
            endpoint = exact(result[: -2 * frame_size], p, 3, 29680)
            start = (4 + 3 * 5) * 64
            self.assertEqual(endpoint[start : start + 64], after)

    def test_historical_exports(self):
        # The original stream is layer-major. Independently reassemble its
        # valid rows and round the two exact archives to each legacy field.
        hi, lo, gap, meta = oracle.evaluate([1, 17, 91, 17], [7, 19])
        self.assertEqual(meta["entries"], 29680)
        actual = bytearray()
        for i, name in enumerate(oracle.NAMES):
            for pos in range(4):
                for a in zip(
                    *(
                        row[name][pos, ..., : pos + 1].flat if i in (8, 9) else row[name][pos].flat
                        for row in (hi, lo, gap)
                    ),
                    strict=True,
                ):
                    actual.extend(struct.pack("<ddd", *a))
        low, high = (exact(call(header(p, 0, 0))[0], p, 3, 29680) for p in (200, 256))
        expected = b"".join(legacy(x, y) for x, y in zip(low, high, strict=True))
        if expected != actual:
            i = next(n for n, (a, b) in enumerate(zip(expected, actual, strict=True)) if a != b) // 24
            self.fail(
                f"first legacy disagreement at {i}, {expected[i * 24 :][:24].hex()} vs {actual[i * 24 :][:24].hex()}"
            )
