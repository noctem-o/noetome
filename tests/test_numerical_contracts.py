"""Independent executable numerical contract checks for frozen Protocol v1.

Derived directly from docs/PROTOCOL.md (without calling noetome.compare.allowances
to synthesize expected thresholds) to close AEL-AUD-01 and AEL-AUD-03.

Zero dependency on the optional AEL CLI binary. Existing scientific tests,
thresholds, inputs, witnesses, and the Protocol v1 portable FAIL remain unchanged.
"""

import ast
import hashlib
import json
import re
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from noetome.compare import RESIDUAL, allowances, evaluate, statistics
from noetome.engine import Engine
from noetome.experiment import prepare
from noetome.trace import GLOBAL, GROUPS, HEADS, SITES, WIDTH
from reference import r1

ROOT = Path(__file__).resolve().parent.parent

# Independently transcribed frozen Protocol v1 specification table (docs/PROTOCOL.md).
PROTOCOL_V1_PATH = ROOT / "docs/PROTOCOL.md"
PROTOCOL_V1_SHA256 = "4f42dccbc15ea50bcaa32850197e28fe2f9af3b8adadeaeca602bbd8a23cc003"

FROZEN_V1_SPEC = {
    "logit_site_index": 21,
    "logit_abs_floor": Fraction(5, 100_000),        # 5e-5
    "rms_residual_abs_floor": Fraction(2, 100_000), # 2e-5
    "relative_slope": Fraction(2, 100_000),         # 2e-5
    "mandatory_residual_sites": frozenset({
        "residual.pre",
        "attention.rms.output",
        "residual.attention",
        "ffn.rms.input",
        "ffn.rms.output",
        "residual.post",
        "final.rms",
    }),
    "prob_site_index": 9,
    "prob_row_sum_limit": Fraction(1, 100_000),     # 1e-5 (all sequences)
    "prob_pilot_dist_limit": Fraction(1, 100_000),  # 1e-5 (pilots mandatory)
    "fp64_suffix_limit": Fraction(1, 1_000_000_000),    # 1e-9
    "fp64_last_row_limit": Fraction(1, 1_000_000_000),  # 1e-9
    "fp64_stale_diag_limit": Fraction(1, 1_000_000_000), # 1e-9
}


def protocol_v1_allowance_exact(y_val: float, is_logit: bool) -> float:
    """Independent reference allowance from exact Fraction arithmetic."""
    floor = FROZEN_V1_SPEC["logit_abs_floor"] if is_logit else FROZEN_V1_SPEC["rms_residual_abs_floor"]
    slope = FROZEN_V1_SPEC["relative_slope"]
    return float(floor + slope * abs(Fraction(y_val)))


def make_synthetic_22_sites(n: int = 3):
    """Build valid 22-site FP32 candidate and FP64 reference dictionaries."""
    cand = {}
    ref = {}
    for idx, name in enumerate(SITES):
        w = WIDTH[idx] or n
        if idx in GLOBAL:
            shape = (n, w)
        elif idx in HEADS:
            shape = (n, 5, 8, w)
        elif idx in GROUPS:
            shape = (n, 5, 4, w)
        else:
            shape = (n, 5, w)
        arr64 = np.zeros(shape, dtype=np.float64)
        if idx == 9:
            # Uniform valid causal probabilities; strictly +0 on future tail k > t.
            for t in range(n):
                arr64[t, :, :, : t + 1] = 1.0 / float(t + 1)
        elif idx == 8:
            for t in range(n):
                arr64[t, :, :, : t + 1] = 0.25
        elif idx in (1, 2, 12, 13, 14, 19, 20, 21):
            arr64[...] = 1.0
        ref[name] = arr64
        cand[name] = arr64.astype(np.float32)
    return cand, ref


def parse_ael_envelopes(path: Path) -> dict:
    """Parse ext.NumericalEnvelope blocks from .ael/system.k without invoking ael CLI."""
    text = path.read_text()
    pattern = re.compile(r'ext\.NumericalEnvelope\("([^"]+)"\)\s*\{', re.MULTILINE)
    envelopes = {}
    for match in pattern.finditer(text):
        slug = match.group(1)
        start = match.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[start : i - 1]
        entry = {"raw": body}
        for field in ("formula", "comparator", "protocol_receipt_id", "ael_assurance_limit"):
            m = re.search(rf'^\s*{field}\s*=\s*"([^"]+)"', body, re.MULTILINE)
            if m:
                entry[field] = m.group(1)
        for field in ("abs_coefficient", "rel_coefficient"):
            m = re.search(rf'^\s*{field}\s*=\s*([0-9eE.+-]+)', body, re.MULTILINE)
            if m:
                entry[field] = float(m.group(1))
        bounds = []
        for bm in re.finditer(
            r'measure\s*=\s*ref\.measure\("([^"]+)"\)\s*op\s*=\s*"([^"]+)"\s*limit\s*=\s*([0-9eE.+-]+)',
            body,
            re.DOTALL,
        ):
            bounds.append({"measure": bm.group(1), "op": bm.group(2), "limit": float(bm.group(3))})
        entry["bounds"] = bounds
        envelopes[slug] = entry
    return envelopes


class NumericalContracts(unittest.TestCase):
    def test_protocol_document_identity(self):
        """Frozen Protocol v1 document matches its recorded SHA-256."""
        digest = hashlib.sha256(PROTOCOL_V1_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, PROTOCOL_V1_SHA256)

    def test_v1_logit_and_rms_affine_envelopes(self):
        """Independently check additive floors, 2e-5 relative slope, RESIDUAL sites, and strict > comparator."""
        # 1. Exact mandatory RESIDUAL site set matches Protocol v1.
        actual_residual_names = frozenset(SITES[i] for i in RESIDUAL)
        self.assertEqual(actual_residual_names, FROZEN_V1_SPEC["mandatory_residual_sites"])

        # 2. Exact affine allowances across wide |y| range for logits (21) and all non-logit sites.
        probe_y = np.array([-100.0, -10.0, -1.0, -1e-4, 0.0, 1e-4, 0.25, 1.0, 7.76904015, 50.0, 100.0])
        for site_idx in range(len(SITES)):
            is_logit = site_idx == FROZEN_V1_SPEC["logit_site_index"]
            got = allowances(probe_y, site_idx)
            expected = np.array([protocol_v1_allowance_exact(float(y), is_logit) for y in probe_y])
            np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-18)

        # 3. Verify BOTH additive floor AND relative slope (at |y|=10) independently trigger mandatory fail.
        for site_name, site_idx, y_val in (
            ("logits", 21, 0.0),      # tests additive floor 5e-5 alone
            ("logits", 21, 10.0),     # tests 5e-5 + 2e-5*10 = 2.5e-4 (sensitive to slope!)
            ("final.rms", 20, 0.0),   # tests additive floor 2e-5 alone
            ("final.rms", 20, 10.0),  # tests 2e-5 + 2e-5*10 = 2.2e-4 (sensitive to slope!)
        ):
            limit = protocol_v1_allowance_exact(y_val, site_idx == 21)
            # Just inside limit -> MUST pass
            cand_ok, ref_ok = make_synthetic_22_sites()
            ref_ok[site_name][...] = y_val
            cand_ok[site_name][...] = np.float32(y_val)
            cand_ok[site_name].ravel()[0] = np.float32(y_val + 0.5 * limit)
            res_ok = evaluate(cand_ok, ref_ok, pilot=False)
            self.assertNotIn(site_name, res_ok["failures"])

            # Just outside limit -> MUST fail (mandatory!)
            cand_bad, ref_bad = make_synthetic_22_sites()
            ref_bad[site_name][...] = y_val
            cand_bad[site_name][...] = np.float32(y_val)
            cand_bad[site_name].ravel()[0] = np.float32(y_val + 1.05 * limit)
            res_bad = evaluate(cand_bad, ref_bad, pilot=False)
            self.assertIn(site_name, res_bad["failures"])

        # 4. Non-residual intermediate site (e.g. attention.q, site 3) triggers alarm, NOT mandatory failure.
        cand_al, ref_al = make_synthetic_22_sites()
        cand_al["attention.q"][0, 0, 0, 0] = np.float32(5.0e-5)
        res_al = evaluate(cand_al, ref_al, pilot=False)
        self.assertIn("attention.q", res_al["alarms"])
        self.assertNotIn("attention.q", res_al["failures"])

    def test_v1_probability_row_sum_and_pilot_distance_separated(self):
        """Independently verify probability row-sum invariant (all sequences) vs pilot-only distance."""
        # 1. Pointwise |p_R3 - p_R2| > 1e-5 with valid row sum == 1.0:
        #    MUST fail when pilot=True, and MUST be alarm-only when pilot=False.
        cand, ref = make_synthetic_22_sites(n=3)
        # At t=1, keys 0 and 1 each have 0.5 in ref; perturb by +2e-5 and -2e-5 keeping sum == 1.0.
        cand["attention.probabilities"][1, 0, 0, 0] = np.float32(0.5 + 2.0e-5)
        cand["attention.probabilities"][1, 0, 0, 1] = np.float32(0.5 - 2.0e-5)

        res_pilot = evaluate(cand, ref, pilot=True)
        self.assertIn("attention.probabilities", res_pilot["failures"])
        self.assertNotIn("probability invariant", res_pilot["failures"])

        res_long = evaluate(cand, ref, pilot=False)
        self.assertNotIn("attention.probabilities", res_long["failures"])
        self.assertIn("attention.probabilities", res_long["alarms"])
        self.assertNotIn("probability invariant", res_long["failures"])

        # 2. Row sum deviation > 1e-5 MUST fail even on non-pilot (pilot=False) and even if each entry <= 1e-5!
        cand_sum, ref_sum = make_synthetic_22_sites(n=3)
        # At t=2, 3 causal keys each perturbed by +6e-6 (< 1e-5 pointwise) -> sum error = 1.8e-5 (> 1e-5)!
        cand_sum["attention.probabilities"][2, 0, 0, :3] = np.float32(1.0 / 3.0 + 6.0e-6)
        res_sum = evaluate(cand_sum, ref_sum, pilot=False)
        self.assertIn("probability invariant", res_sum["failures"])
        self.assertEqual(res_sum["sites"]["attention.probabilities"]["breaches"], 0)

        # 3. Negative probability MUST fail probability invariant.
        cand_neg, ref_neg = make_synthetic_22_sites(n=2)
        cand_neg["attention.probabilities"][1, 0, 0, 0] = np.float32(-1.0e-6)
        cand_neg["attention.probabilities"][1, 0, 0, 1] = np.float32(1.0 + 1.0e-6)
        res_neg = evaluate(cand_neg, ref_neg, pilot=False)
        self.assertIn("probability invariant", res_neg["failures"])

    def test_fp64_replay_and_stale_thresholds(self):
        """Independently verify experiments/stale.py enforces 1e-9 for suffix, last_only, mix, and stale."""
        stale_src = (ROOT / "experiments/stale.py").read_text()
        tree = ast.parse(stale_src)
        # Verify the exact 4 diagnostic comparisons against 1.0e-9 in experiments/stale.py::main.
        found_thresholds = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                comp = node.comparators[0]
                if isinstance(comp, ast.Constant) and isinstance(comp.value, float):
                    left_src = ast.unparse(node.left)
                    for key in ("replay_max", "last_only", "mix_max", "stale_max"):
                        if key in left_src:
                            found_thresholds.setdefault(key, set()).add(comp.value)
        for key in ("replay_max", "last_only", "mix_max", "stale_max"):
            self.assertEqual(
                found_thresholds.get(key),
                {1.0e-9},
                f"Expected exact 1e-9 threshold for {key} in experiments/stale.py, got {found_thresholds.get(key)}",
            )

    def test_spec_and_witness_envelope_consistency(self):
        """Cross-check .ael/system.k NumericalEnvelopes and results/witnesses.json against Protocol v1."""
        envelopes = parse_ael_envelopes(ROOT / ".ael/system.k")
        expected_envelopes = {
            "v1_logit_envelope_enforcement": {
                "abs_coefficient": 5.0e-5,
                "rel_coefficient": 2.0e-5,
                "comparator": "<=",
                "formula_tokens": ("5.0e-5", "2.0e-5", "|y|"),
                "bounds": {("logit_abs_floor", "<=", 5.0e-5), ("v1_relative_slope_coeff", "<=", 2.0e-5)},
            },
            "v1_rms_residual_envelope_enforcement": {
                "abs_coefficient": 2.0e-5,
                "rel_coefficient": 2.0e-5,
                "comparator": "<=",
                "formula_tokens": ("2.0e-5", "2.0e-5", "|y|"),
                "bounds": {("rms_residual_abs_floor", "<=", 2.0e-5), ("v1_relative_slope_coeff", "<=", 2.0e-5)},
            },
            "v1_probability_row_sum_envelope": {
                "abs_coefficient": 1.0e-5,
                "rel_coefficient": None,
                "comparator": "<=",
                "formula_tokens": ("1.0e-5", "1.0"),
                "bounds": {("probability_row_sum_limit", "<=", 1.0e-5)},
            },
            "v1_pilot_probability_distance_envelope": {
                "abs_coefficient": 1.0e-5,
                "rel_coefficient": None,
                "comparator": "<=",
                "formula_tokens": ("1.0e-5", "pilot=True"),
                "bounds": {("pilot_probability_max_error", "<=", 1.0e-5)},
            },
            "fp64_suffix_full_identity_envelope": {
                "abs_coefficient": 1.0e-9,
                "rel_coefficient": None,
                "comparator": "<=",
                "formula_tokens": ("1.0e-9", "logits_suffix64"),
                "bounds": {("fp64_suffix_full_logit_error", "<=", 1.0e-9)},
            },
            "fp64_last_row_value_identity_envelope": {
                "abs_coefficient": 1.0e-9,
                "rel_coefficient": None,
                "comparator": "<=",
                "formula_tokens": ("1.0e-9", "logits_last_only_fp64"),
                "bounds": {("fp64_last_row_logit_error", "<=", 1.0e-9)},
            },
        }
        self.assertEqual(set(envelopes.keys()), set(expected_envelopes.keys()))
        for slug, exp in expected_envelopes.items():
            got = envelopes[slug]
            self.assertEqual(got.get("abs_coefficient"), exp["abs_coefficient"], slug)
            self.assertEqual(got.get("rel_coefficient"), exp["rel_coefficient"], slug)
            self.assertEqual(got.get("comparator"), exp["comparator"], slug)
            for tok in exp["formula_tokens"]:
                self.assertIn(tok, got.get("formula", ""), f"{slug} formula missing {tok}")
            # Verify formula doesn't silently drift to another coefficient via regex on affine terms.
            if exp["rel_coefficient"] is not None:
                self.assertRegex(
                    got["formula"],
                    r"\+\s*2\.0e-5\s*\*\s*\|y\|",
                    f"{slug} formula relative slope drifted from 2.0e-5 * |y|",
                )
            got_bounds = {(b["measure"], b["op"], b["limit"]) for b in got["bounds"]}
            self.assertEqual(got_bounds, exp["bounds"], slug)
            self.assertIn("tests/test_numerical_contracts.py", got.get("ael_assurance_limit", ""), slug)

        # Verify all 6 recorded witnesses preserve Protocol v1 FAIL under exact Fraction arithmetic.
        recorded = json.loads((ROOT / "results/witnesses.json").read_text())
        self.assertTrue(recorded["reproduced"])
        self.assertEqual(len(recorded["witnesses"]), 6)
        for w in recorded["witnesses"]:
            is_logit = w["site"] == "logits"
            exact_lim = protocol_v1_allowance_exact(w["fp64"], is_logit)
            err = abs(w["upstream"] - w["fp64"])
            self.assertAlmostEqual(w["limit"], exact_lim, places=15)
            self.assertGreater(err, exact_lim, f"Witness {w['fixture']} must exceed frozen v1 limit")
            self.assertTrue(w["conflict"])

    def test_add_zero_no_effect_controls(self):
        """Exercise add-zero no-effect controls across all 3 editable sites (closes AEL-AUD-03)."""
        if not (ROOT / "data/stories260K.bin").is_file() or not (ROOT / "build/libnoetome.so").is_file():
            self.skipTest("weights or libnoetome.so not built in this checkout")
        engine = Engine()
        ids = [1, 42, 128, 310, 511]
        base, _ = engine.run(ids, "full")
        for site, width, extra in (
            ("residual.pre", 64, {}),
            ("attention.v", 8, {"group": 2}),
            ("attention.mix.before_O", 8, {"head": 5}),
        ):
            spec = dict(
                site=site,
                layer=2,
                position=2,
                operation="add",
                vector=[0.0] * width,
                **extra,
            )
            edit, _ = prepare(engine, ids, spec, len(ids) - 1)
            branch, _ = engine.run(ids, "full", edit)
            for name in SITES:
                self.assertEqual(
                    branch[name].tobytes(),
                    base[name].tobytes(),
                    f"add-zero at {site} perturbed {name}",
                )

    def test_r1_plain_vs_traced_equality(self):
        """Invoke BOTH plain build/r1 and traced build/r1-trace and assert exact logit byte equality."""
        if not (ROOT / "data/stories260K.bin").is_file() or not (ROOT / "build/r1").is_file() or not (ROOT / "build/r1-trace").is_file():
            self.skipTest("weights or R1 executables not built in this checkout")
        ids = [1, 17, 255, 511]
        plain, _ = r1.run(ids, trace=False)
        traced, _ = r1.run(ids, trace=True)
        self.assertEqual(plain["logits"].tobytes(), traced["logits"].tobytes())


if __name__ == "__main__":
    unittest.main()
