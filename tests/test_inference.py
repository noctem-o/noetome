import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from noetome.compare import evaluate, first_difference
from noetome.engine import Engine
from noetome.experiment import donor_value, run_to
from noetome.model import decode
from noetome.trace import SITES
from reference import fp64, r1
from scripts.check_run import verify


class Inference(unittest.TestCase):
    def test_reference_chain(self):
        ids = decode(Path("tests/fixtures/pilot-3.json").read_text())
        candidate, info = Engine().run(ids, "full")
        upstream, r1info = r1.run(ids)
        plain, _ = r1.run(ids, False)
        self.assertEqual(info["order"], r1info["order"])
        self.assertEqual(plain["logits"].tobytes(), upstream["logits"].tobytes())
        self.assertIsNone(first_difference(candidate, upstream))
        other = fp64.evaluate(fp64.weights(), ids)
        result = evaluate(candidate, other, True)
        self.assertFalse(result["failures"] or result["alarms"])
        self.assertEqual(len(result["sites"]), 22)
        for key in [SITES[8], SITES[9]]:
            for t in range(len(ids)):
                self.assertFalse(candidate[key][t, :, :, t + 1 :].view("u4").any())

    def test_negative_causal_tail(self):
        ids = [1, 511]
        candidate, _ = Engine().run(ids, "full")
        other = {key: x.astype(float) for key, x in candidate.items()}
        other[SITES[9]][0, 0, 0, 1] = 1.0
        with self.assertRaisesRegex(ValueError, "causal tail"):
            evaluate(candidate, other, False)

    def test_roundtrip_donor_and_detect_damage(self):
        ids = [1, 290, 510]
        spec = dict(site="attention.v", layer=0, group=3, position=1, operation="replace")
        spec["donor"], _ = donor_value(Engine(), spec, [1], 0)
        with TemporaryDirectory() as d:
            root = Path(d) / "test"
            meta = run_to(ids, {"edit": spec, "trace": "full"}, root)
            self.assertEqual(verify(root), meta["numerical_sha256"])
            self.assertEqual(meta["ordered_parents"][0]["source"], spec["donor"])
            path = root / "attention.v.f32"
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "altered tensor"):
                verify(root)
