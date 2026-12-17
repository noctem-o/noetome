"""A sparse, hand-solvable fake of the worker interfaces, no checkpoint.

Exercise the full comparison grid in a temporary sandbox before relying on
network measurements. There is deliberately no manifest or process evidence.
This cannot be presented to the verifier as a recorded run.
"""

import json
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from . import compare, layout, recheck, reconstruct


def fp_fixture(spec):
    blobs = []
    for name, _, shape, dtype in layout.outputs(spec):
        raw = bytearray(layout.size(shape, dtype))
        for i, label in enumerate(layout.CASE["labels"]):
            seed = layout.CASE["directions"][i]
            if name.endswith("/" + label + "/residual.pre"):
                struct.pack_into("<64d", raw, 960 * 8, *seed)
            if name == "after":
                struct.pack_into("<64d", raw, i * 512, *seed)
            if name.endswith("/" + label + "/logits"):
                struct.pack_into("<d", raw, (3 * 512 + 7) * 8, 3 * seed[5])
            if name == "slope":
                struct.pack_into("<d", raw, i * 8, 3 * seed[5])
        if name in ("plain", "primal/logits"):
            struct.pack_into("<d", raw, (3 * 512 + 7) * 8, 1.0)
        if name == "pull":
            struct.pack_into("<d", raw, 8 * (5 * 256 + 3 * 64 + 5), 3.0)
        blobs.append(raw)
    return b"".join(blobs)


def c_fixture(job):
    p = job["p"]
    width = p // 8 + 9

    def number(z):
        z = Fraction(z)
        if not z:
            return bytes(width)
        left = p - abs(z.numerator).bit_length()
        e = 1 - z.denominator.bit_length() - left
        return struct.pack("<Bq", int(z < 0), e) + (abs(z.numerator) << left).to_bytes(
            width - 9, "little"
        )

    def frame(kind, n):
        return struct.pack("<4sHBI", b"DYO1", p, kind, n)

    out = bytearray(frame(3, 29680) + bytes(width * 29680))
    x = 0
    if job["direction"]:
        # Build with exact fractions, independently of the emitted C input codec.
        step = job["sign"] * Fraction(1, 2 ** (8 + 4 * job["k"]))
        seeds = layout.CASE["directions"][layout.CASE["labels"].index(job["direction"])]
        x = Fraction(seeds[5]) * step
        dose = b"".join(number(Fraction(v) * step) for v in seeds)
        off = 11 + (4 + 3 * 5) * 64 * width
        out[off : off + 64 * width] = dose
        out += frame(4, 64) + bytes(64 * width) + frame(5, 64) + dose
    start = 11 + (29680 - 512 + 7) * width
    out[start : start + width] = number(1 + 3 * x + 5 * x * x + 7 * x**3)
    return bytes(out)


class Roundtrip(unittest.TestCase):
    def test_polynomial_full_grid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "analysis"
            out.mkdir()
            original = {}
            for job in layout.schedule():
                name = job["key"]
                branch = root / "branches" / ("0-" + name)
                branch.mkdir(parents=True)
                if name.startswith("C"):
                    data = c_fixture(job)
                    original[name] = data
                else:
                    data = fp_fixture(job)
                    fields = recheck.expected(job, b"", None)[0]
                    original[name] = recheck.separate(fields, data)
                (branch / "payload.bin").write_bytes(data)
            inventory = {}
            addresses, cells = compare.address_book()
            compare.Recorder(root, 0, inventory, addresses, cells).process()
            table, groups = reconstruct.coordinates(recheck.SITES, recheck.axes)
            self.assertEqual(recheck.canon(table), layout.encode(addresses))
            self.assertEqual(groups, cells)
            wanted = reconstruct.expected_vectors()
            self.assertEqual(set(inventory), {"0.json"} | {"0-" + k + ".bin" for k in wanted})

            def confirm(key, claim, bits):
                raw = (out / ("0-" + key + ".bin")).read_bytes()
                reconstruct.check_vector(raw, wanted.pop(key), claim, bits)

            report = reconstruct.Rebuild(original, recheck.SITES, table, groups, confirm).recompute()
            self.assertFalse(wanted)
            self.assertFalse(report["violations"])
            reconstruct.coverage(report, reconstruct.expected_vectors(), groups)
            self.assertEqual(recheck.canon(report), (out / "0.json").read_bytes())
            # e5 at the smallest dose. The exact central bias survives below an FP64 ulp.
            self.assertEqual(report["loss"]["AC-e5"]["margin.last"][4], "-7@-80")
            self.assertEqual(report["loss"]["AC-e5"]["margin.last"][8], "31@-160")
            self.assertEqual(report["dual"]["A-e5"][5], ["3@0", "3@0", "0", "1@2"])
            self.assertEqual(
                report["taylor"]["B-e5-0p"][2], [format((5 * 256 + 7) ** 2, "x") + "@-48", "0"]
            )
            self.assertEqual(report["writes"], {"A": 3, "B": 3, "C": 114})
            self.assertEqual(
                json.loads((out / "0.json").read_bytes())["unresolved"], report["unresolved"]
            )
