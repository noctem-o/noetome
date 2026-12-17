"""Producer and first comparator challenges. All example budgets are test-local."""

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

from . import compare as c
from . import layout, run


class Arithmetic(unittest.TestCase):
    def test_wire(self):
        self.assertEqual(c.dyad(-14, 2), "-7@-1")
        self.assertEqual(
            c.pack([-14, 0, 12], 2), bytes.fromhex("ffff ffffffff 07 0000 0100 00000000 03")
        )
        wide = (1 << 400) + 1
        self.assertEqual(c.pack([wide], 10), struct.pack("<hi", 51, -10) + wide.to_bytes(51, "little"))

    def test_exact_losses(self):
        # Worst absolute and mixed entries differ. Reverse traversal breaks ties.
        actual = [101, 0, 99, 2]
        expected = [100, 1, 100, 2]
        errors = c.difference(actual, expected)
        self.assertEqual(
            c.loss(actual, expected, errors, [3, 2, 1, 0], 0),
            [4, 3, 2, 2, "-1@0", 1, "-1@0", "1@1", "3@0", 1],
        )
        # Trigger the maximum on only one valid key.
        loc, groups = c.address_book()
        self.assertEqual(len(loc), 29681)
        self.assertEqual([len(groups[n]) for n in c.READOUTS], [64, 512, 1])
        physical = [loc[i][2] for i in groups["all"]]
        self.assertEqual(physical, list(range(29680)))
        for name, coord, _ in loc:
            if name in ("attention.probabilities", "attention.scores"):
                self.assertLessEqual(coord[3], coord[0])

    def test_mass_shift_independence(self):
        flat = [12 // n for n in range(1, 5) for _ in range(40 * n)]
        # Scale=2, first probability row has mass 3, deliberately unnormalised.
        rows = c.mass(flat, True, 2, [0] * 400)
        self.assertEqual(rows[0], ["1@1", "3@0", "0", "3@1"])
        flat[0] = 4
        rows = c.mass(flat, True, 2, [1] * 400)
        self.assertEqual(rows[0], ["0", "1@0", "1@-2", "0"])

    def test_two_precision_and_step_branches(self):
        # Draft review examples. The higher precision drift cannot excuse H12.
        h12, h23, s = F(1, 2**96), F(1, 2**180), F(1, 2**54)

        def grade(d6, d7, d8, coarse, fine):
            bits = c.step_mask(d6, d7, d8, fine)
            return (
                coarse <= h12,
                fine <= h23,
                d8 <= s and bool(bits & 1 or (bits & 2 and 256 * max(d7, d8) <= s)),
            )

        self.assertEqual(grade(0, F("1e-18"), F("5e-17"), F("1e-17"), 0), (False, True, False))
        self.assertEqual(grade(1, 1, 0, h12 * 2, 0), (False, True, True))
        self.assertEqual(grade(0, 0, 0, 0, h23 * 2), (True, False, True))
        self.assertEqual(grade(0, F("3e-20"), F("3e-20") / 256, 0, 0), (True, True, True))
        self.assertLessEqual(F("3e-47"), F(1, 2**140))
        h = [F(1, 2 ** (8 + 4 * i)) for i in range(9)]

        def g(t):
            return t + 2**64 * (t**5 - (h[6] ** 2 + h[7] ** 2) * t**3)

        y = [(g(t) - g(-t)) / (2 * t) for t in h]
        ds = [abs(y[i] - y[i - 1]) for i in (6, 7, 8)]
        self.assertTrue(ds[2] and not ds[1])
        self.assertEqual(c.step_mask(*ds, 0), 2)
        self.assertTrue(all(grade(*ds, 0, 0)))

    def test_accuracy_not_utility(self):
        # No model data, selectable budgets or threshold estimator.
        floor = F(1, 2**50)
        proposed = F(1, 2**15)
        maximum = F("1.5e-5")
        self.assertTrue(proposed / 2 < 2 * maximum <= proposed)
        self.assertTrue(F(1, 2**36) < proposed <= F("1e-3"))
        self.assertLessEqual(F(math.ulp(1)), floor)
        residual = F(1, 2**45)
        self.assertTrue(F(1, 2**48) < residual < F(1, 2**40))  # separate duality budgets
        self.assertNotEqual(struct.unpack("<f", struct.pack("<f", 1 + 2**-30))[0], 1 + 2**-30)
        for sign in (-1, 1):
            self.assertEqual(struct.unpack("<f", struct.pack("<f", 1 + sign * 2**-30))[0], 1.0)
        self.assertGreater(1e-5 / (1 + 1e-5) ** 1.5, float(F(1, 2**36)))

    def test_taylor_contrasts(self):
        def poly(t):
            return 1 + 3 * t + 5 * t * t + 7 * t**3

        last = None
        for k in range(9):
            h = F(1, 2 ** (8 + 4 * k))
            q = (poly(h) - poly(-h)) / (2 * h)
            self.assertEqual(q, 3 + 7 * h * h)
            if last is not None:
                self.assertEqual(last - 3, 256 * (q - 3))
            for step in (-h, h):
                res = poly(step) - poly(0) - 3 * step
                self.assertEqual(res, 5 * h * h + 7 * step**3)
                bad = res + step
                self.assertGreater(abs(bad), h / 2)
            last = q


class Producer(unittest.TestCase):
    def test_help_usage(self):
        for args, code in [(["--help"], 0), ([], 2), (["."], 2), (["--calibrate"], 2)]:
            result = subprocess.run(
                [sys.executable, "-m", "dynamics.run", *args], capture_output=True, check=False
            )
            self.assertEqual(result.returncode, code)

    def test_exclusive_files_and_child_failure(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "partial"
            with (
                patch.object(
                    run,
                    "command",
                    return_value=[
                        sys.executable,
                        "-c",
                        "import sys; sys.stdout.buffer.write(b'partial'); sys.exit(7)",
                    ],
                ),
                self.assertRaisesRegex(RuntimeError, "exited 7"),
            ):
                run.perform(path, {"plan": layout.plan(), "build": {}})
            index = json.loads((path / "index.json").read_bytes())
            self.assertEqual(index["state"], "interrupted")
            self.assertEqual(index["rows"][0]["state"], "error")
            self.assertEqual(index["rows"][1]["state"], "planned")
            self.assertEqual((path / "branches/0-N/payload.bin").read_bytes(), b"partial")
            self.assertEqual(json.loads((path / "receipts/0-N.json").read_bytes())["code"], 7)
            self.assertRaises(FileExistsError, run.perform, path, {})
            self.assertRaises(FileExistsError, run.write, path / "manifest.json", b"")

    def test_interrupt(self):
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(run, "execute", side_effect=KeyboardInterrupt),
        ):
            path = Path(name) / "stop"
            self.assertRaises(KeyboardInterrupt, run.perform, path, {"plan": layout.plan(), "build": {}})
            index = json.loads((path / "index.json").read_bytes())
            self.assertEqual(index["reason"], "interrupt")
            self.assertEqual(len(index["rows"]), 240)
            self.assertFalse(any(r["state"] == "complete" for r in index["rows"]))
