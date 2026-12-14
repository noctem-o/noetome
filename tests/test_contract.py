import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from noetome.compare import first_difference
from noetome.engine import Engine
from noetome.experiment import check_edit, donor_value, prepare, run_to, validate
from noetome.model import DEFAULT, Model, decode, sha, tokens
from noetome.trace import SITES, numerical_digest, select, unpack
from reference import r1


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = json.loads(Path("tests/fixtures/pilot-3.json").read_text())
        cls.engine = Engine()
        cls.full, _ = cls.engine.run(cls.ids, "full")

    def test_checked_file(self):
        raw = DEFAULT.read_bytes()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad"

            def bad(data, pattern):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, pattern):
                    Model(path)

            for image in (b"", raw[:27], raw[:-1], raw + b"x"):
                bad(image, "length")
            for i in range(7):
                p = 4 * i
                bad(raw[:p] + struct.pack("<i", -512) + raw[p + 4 :], "header")
            for p in (28, 1040156, len(raw) - 4):
                for value in (np.nan, np.inf, -np.inf):
                    bad(raw[:p] + struct.pack("<f", value) + raw[p + 4 :], "finite")
            bad(raw[:-4] + b"\x00" * 4, "hash")
            with self.assertRaises(ValueError):
                r1.run(self.ids, path=path)
        with self.assertRaises(ValueError):
            self.engine.model.flat[0] = 0.0
        self.assertEqual(self.engine.model.flat.size, 264128)

    def test_json(self):
        for bad in (
            [],
            [-1],
            [False],
            [True],
            [512],
            [1.0],
            [1.5],
            ["3"],
            [None],
            [[5]],
            {},
            [1] * 513,
            [2**64],
            "[]",
            None,
        ):
            with self.assertRaises(ValueError):
                self.engine.run(bad)
        for invalid in ("[1,]", "[NaN]", "[Infinity]", '{"x":1,"x":2}', "[1] 4", "[01]"):
            with self.assertRaises(ValueError):
                decode(invalid)
        self.assertEqual(tokens(decode("[0,511,1]")), [0, 511, 1])
        self.assertEqual(self.engine.run([0])[0]["logits"].shape, (1, 512))
        self.assertFalse(
            np.array_equal(self.engine.run([0])[0]["logits"], self.engine.run([1])[0]["logits"])
        )

    def test_selective(self):
        plan = {"sites": list(SITES[:-1]), "layer": 4, "position": 5, "head": 7, "group": 3}
        small, meta = self.engine.run(self.ids, plan)
        sel = select(plan, len(self.ids))
        self.assertLess(meta["event_bytes"], 10000)
        for i, name in enumerate(SITES[:-1]):
            expected = self.full[name]
            indices = tuple(slice(r.start, r.stop) for r in sel.axes(i, len(self.ids)).values())
            self.assertEqual(expected[indices].tobytes(), small[name].tobytes(), name)
        self.assertEqual(small["logits"].tobytes(), self.full["logits"].tobytes())
        for invalid in (
            {"sites": ["attention.v"], "head": 7},
            {"sites": ["attention.q"], "group": 0},
            {"sites": ["embedding"], "layer": 0},
            {"sites": ["x"]},
            {"sites": []},
            {"sites": ["attention.k"], "position": 21},
            {"sites": ["attention.k"], "group": 4},
            {"sites": ["attention.q"], "head": 8},
        ):
            with self.assertRaises(ValueError):
                self.engine.run(self.ids, invalid)
        with self.assertRaises(ValueError):
            unpack(b"\0" * 100, 1, select("full", 1))

    def test_event_faults(self):
        mutant = Engine(profile="test")
        for fault, site in enumerate(
            ("attention.scores", "attention.q.rotated", "residual.attention", "ffn.w1"), 1
        ):
            bad, _ = mutant.run(self.ids, "full", fault=fault)
            first = first_difference(bad, self.full)
            self.assertEqual(first["site"], site)
            self.assertEqual(first["index"][:2], [0, 0])
            if fault == 1:
                self.assertEqual(first["index"][2], 1)
                # Softmax of a single key is invariant even when its score is wrong.
                self.assertEqual(bad["attention.probabilities"][0, 0, 1, 0], 1.0)
        with self.assertRaises(ValueError):
            self.engine.run(self.ids, fault=1)

    def test_manifest_and_fresh_directory(self):
        plan = json.loads(Path("experiments/removal.json").read_text())
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            meta = run_to(self.ids, plan, out)
            self.assertEqual(meta, json.loads((out / "manifest.json").read_text()))
            for name, row in meta["tensors"].items():
                data = (out / row["file"]).read_bytes()
                self.assertEqual(sha(data), row["sha256"])
                arr = np.frombuffer(data, "<f4").reshape(row["shape"])
                self.assertEqual(list(arr.strides), row["strides_bytes"])
            self.assertFalse(meta["continuation"])
            self.assertNotEqual(
                meta["tensors"]["edit.before"]["sha256"], meta["tensors"]["edit.after"]["sha256"]
            )
            with self.assertRaises(FileExistsError):
                run_to(self.ids, plan, out)
            second = run_to(self.ids, plan, Path(d) / "duplicate")
            self.assertEqual(meta["numerical_sha256"], second["numerical_sha256"])

    def test_manifest_rejections(self):
        for invalid in (
            {"continuation": True},
            {"seed": True},
            {"extra": "x"},
            {"readout": {"position": 0, "logit_ids": [0, 0]}},
            {"readout": {"position": 21, "logit_ids": [511]}},
        ):
            with self.assertRaises(ValueError):
                validate(self.ids, invalid)

    def test_edit_rejections(self):
        base = dict(site="attention.v", layer=2, position=6, operation="zero", group=3)
        for overrides in (
            {"site": "attention.k"},
            {"head": 6},
            {"group": 4},
            {"group": False},
            {"group": -1},
            {"group": 2.0},
            {"layer": -1},
            {"layer": 5},
            {"position": 8},
            {"position": 21},
            {"position": -1},
            {"factor": 1},
            {"operation": "subtract"},
            {"operation": "add", "vector": [1] * 7},
            {"operation": "add", "vector": [np.nan] * 8},
            {"operation": "scale", "factor": np.inf},
            {"operation": "scale", "factor": 1.0e100},
            {"operation": "scale", "factor": True},
            {"site": "residual.pre"},
            {"site": "attention.mix.before_O"},
        ):
            with self.assertRaises(ValueError, msg=str(overrides)):
                prepare(self.engine, self.ids, {**base, **overrides}, 7)

    def test_donor_and_alias(self):
        spec = dict(site="attention.v", layer=0, position=3, operation="replace", group=3)
        donor, raw = donor_value(self.engine, spec, [1, 511], 1)
        spec["donor"] = donor
        for override in (
            {"shape": [64]},
            {"shape": [8.0]},
            {"dtype": "<f8"},
            {"sha256": "00" * 32},
            {"tokens": [1, 0]},
            {"position": 2},
            {"tokens": [1] * 6, "position": 5},
        ):
            with self.assertRaises(ValueError):
                prepare(self.engine, self.ids, {**spec, "donor": {**donor, **override}}, 10)
        edit, copy = prepare(self.engine, self.ids, spec, 10)
        self.assertEqual(copy, raw)
        self.engine.run(self.ids, edit=edit)
        check_edit(edit, copy)
        with self.assertRaisesRegex(ValueError, "alias"):
            check_edit(edit, memoryview(edit.after).cast("B")[:32])
        edit.operand[0] += 1
        with self.assertRaisesRegex(ValueError, "mutation"):
            check_edit(edit, copy)
        self.assertEqual(raw, donor_value(self.engine, spec, [1, 511], 1)[1])

    def test_reject_alias_before_dispatch(self):
        from unittest.mock import patch

        spec = dict(site="attention.v", layer=0, position=3, operation="replace", group=3)
        spec["donor"], raw = donor_value(self.engine, spec, [1], 0)
        for bad in [memoryview(bytearray(raw)), raw[:-1], raw[:-1] + bytes([raw[-1] ^ 1])]:
            with patch("noetome.experiment.donor_value", return_value=(spec["donor"], bad)):
                with self.assertRaisesRegex(ValueError, "at snapshot"):
                    prepare(self.engine, self.ids, spec, 20)

    def test_branch_isolation_and_noop(self):
        baseline = numerical_digest(self.full)
        for site, kw in (
            ("attention.v", {"group": 0}),
            ("residual.pre", {}),
            ("attention.mix.before_O", {"head": 0}),
        ):
            spec = dict(site=site, layer=1, position=4, operation="scale", factor=1.0, **kw)
            edit, _ = prepare(self.engine, self.ids, spec, 20)
            noop, _ = self.engine.run(self.ids, "full", edit)
            self.assertIsNone(first_difference(noop, self.full))
            spec["factor"] = 0.2
            edit, _ = prepare(self.engine, self.ids, spec, 20)
            changed, _ = self.engine.run(self.ids, "full", edit)
            self.assertEqual(first_difference(changed, self.full)["site"], site)
            for k, a in changed.items():
                self.assertEqual(a[:4].tobytes(), self.full[k][:4].tobytes())
            self.assertNotEqual(changed["logits"][4].tobytes(), self.full["logits"][4].tobytes())
        self.assertEqual(numerical_digest(self.engine.run(self.ids, "full")[0]), baseline)

    def test_hidden_arithmetic_overflow(self):
        spec = dict(site="residual.pre", layer=0, position=0, operation="add", vector=[1.0e25] * 64)
        edit, _ = prepare(self.engine, [1], spec, 0)
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.engine.run([1], edit=edit)
        self.assertTrue(np.isfinite(self.engine.run([1])[0]["logits"]).all())

    def test_outside_cone(self):
        for site, kw in (("residual.pre", {}), ("attention.mix.before_O", {"head": 6})):
            spec = dict(site=site, layer=4, position=3, operation="zero", **kw)
            edit, _ = prepare(self.engine, self.ids, spec, 20)
            branch, _ = self.engine.run(self.ids, edit=edit)
            # A final-block head mix has no higher block with which to communicate.
            if site == "attention.mix.before_O":
                self.assertEqual(branch["logits"][4:].tobytes(), self.full["logits"][4:].tobytes())
            self.assertEqual(branch["logits"][:3].tobytes(), self.full["logits"][:3].tobytes())
