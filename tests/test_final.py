"""Tests for the final-model work (experiments/final): decision rule, statistics, regression set.

CPU only, no images or GPU needed, except the optional engine test which runs when
PATHOXAG_ENGINE_TEST=1, CAMEL_ROOT is set and src/pathoxag/engine.py exists.
"""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/final/code"
EXPECTED = ROOT / "tests/regression/expected_final.json"
sys.path.insert(0, str(CODE))

import decision as D  # noqa: E402
import fstats as S  # noqa: E402

RULE = dict(temperature=1.5, threshold=0.4, delta_logit=0.5, tissue_min=0.05,
            evidence=dict(enabled=True, apply_to="adenoma_predictions", min_verified=1))


class DecisionRuleTests(unittest.TestCase):
    def test_order_of_checks(self):
        centre = np.log(0.4 / 0.6) * 1.5
        z = np.array([5.0, 5.0, centre, 5.0, -5.0])
        tissue = np.array([0.5, 0.01, 0.5, 0.5, 0.5])
        verified = np.array([2, 2, 2, 0, 0])
        out = D.decide_many(z, tissue, RULE, verified)
        self.assertEqual(list(out["decision"]), ["accept", "abstain", "abstain", "abstain", "accept"])
        self.assertEqual(list(out["reason"]), [None, "insufficient_tissue", "uncertain", "no_verified_evidence", None])
        self.assertEqual(list(out["label"]), ["adenoma", "adenoma", "adenoma", "adenoma", "normal"])

    def test_evidence_gate_only_for_adenoma(self):
        out = D.decide(-4.0, 0.5, RULE, n_verified=0)
        self.assertEqual((out["label"], out["decision"]), ("normal", "accept"))

    def test_evidence_gate_needs_counts(self):
        with self.assertRaises(ValueError):
            D.decide_many([1.0], [0.5], RULE, None)

    def test_calibration_is_monotonic_and_band_is_symmetric(self):
        z = np.linspace(-6, 6, 101)
        p = D.decide_many(z, np.ones_like(z), dict(RULE, evidence={"enabled": False}))["prob_calibrated"]
        self.assertTrue(np.all(np.diff(p) > 0))
        low, high = D.band(RULE)
        self.assertAlmostEqual(S.logit(high) - np.log(0.4 / 0.6), np.log(0.4 / 0.6) - S.logit(low), places=9)

    def test_single_and_vectorised_agree(self):
        rng = np.random.default_rng(0)
        z, t, v = rng.normal(0, 3, 50), rng.random(50), rng.integers(0, 3, 50)
        many = D.decide_many(z, t, RULE, v)
        for i in range(50):
            one = D.decide(z[i], t[i], RULE, v[i])
            self.assertEqual(one["decision"], many["decision"][i])
            self.assertAlmostEqual(one["prob_calibrated"], many["prob_calibrated"][i], places=12)


class StatisticsTests(unittest.TestCase):
    def test_sensitivity_threshold_reaches_target(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 2000)
        p = np.clip(0.5 * y + rng.normal(0.25, 0.2, 2000), 0, 1)
        for target in [0.8, 0.9, 0.95, 0.99]:
            t = S.sensitivity_threshold(y, p, target)
            self.assertGreaterEqual(S.classification(y, p, t)["sensitivity"], target)
            above = np.sort(p[y == 1])
            higher = above[above > t]
            if len(higher):
                self.assertLess(S.classification(y, p, higher.min())["sensitivity"], target)

    def test_temperature_recovers_known_scale(self):
        rng = np.random.default_rng(2)
        z_true = rng.normal(0, 2, 20000)
        y = (rng.random(20000) < S.sigmoid(z_true)).astype(int)
        self.assertAlmostEqual(S.fit_temperature(y, 3 * z_true), 3.0, delta=0.15)

    def test_perfect_calibration_has_small_ece(self):
        rng = np.random.default_rng(3)
        p = rng.random(50000)
        y = (rng.random(50000) < p).astype(int)
        self.assertLess(S.ece(y, p, 15, "positive"), 0.01)
        self.assertLess(S.ece(y, p, 15, "top"), 0.01)

    def test_risk_coverage_ends_at_overall_error(self):
        rng = np.random.default_rng(4)
        y = rng.integers(0, 2, 500)
        p = rng.random(500)
        cov, risk, _ = S.risk_coverage(y, p, 0.5, np.abs(p - 0.5))
        self.assertAlmostEqual(cov[-1], 1.0)
        self.assertAlmostEqual(risk[-1], np.mean((p >= 0.5).astype(int) != y))


@unittest.skipUnless(EXPECTED.exists(), "tests/regression/expected_final.json not committed yet (step 7)")
class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = json.loads(EXPECTED.read_text(encoding="utf-8"))

    def test_rule_reproduces_expected_decisions(self):
        rule, tol = self.expected["rule"], self.expected["prob_tolerance"]
        for case in self.expected["cases"]:
            out = D.decide(case["logit_ens"], case["tissue"], rule, case["n_verified"])
            self.assertEqual(out["decision"], case["expected"]["decision"], case["roi_id"])
            self.assertEqual(out["abstain_reason"], case["expected"]["abstain_reason"], case["roi_id"])
            self.assertAlmostEqual(out["prob_calibrated"], case["expected"]["prob_calibrated"], delta=tol)
            if self.expected.get("evidence_mode") == "advisory":  # flag = accepted adenoma without verified evidence
                flagged = (out["decision"] == "accept" and out["label"] == "adenoma"
                           and case["n_verified"] is not None and case["n_verified"] < rule["evidence"]["min_verified"])
                self.assertEqual(case["expected"].get("evidence_flag") == "no_verified_evidence", flagged, case["roi_id"])

    def test_ensemble_is_mean_of_seed_logits(self):
        for case in self.expected["cases"]:
            self.assertAlmostEqual(np.mean(list(case["logits"].values())), case["logit_ens"], places=9)

    @unittest.skipUnless(os.environ.get("PATHOXAG_ENGINE_TEST") == "1" and os.environ.get("CAMEL_ROOT")
                         and (ROOT / "src/pathoxag/engine.py").exists(), "engine test disabled")
    def test_engine_matches_expected(self):
        sys.path.insert(0, str(ROOT / "src"))
        from pathoxag.engine import analyze
        tol = self.expected["prob_tolerance"]
        for case in self.expected["cases"]:
            contract = analyze(Path(os.environ["CAMEL_ROOT"]) / case["path"], case_id=case["roi_id"])
            self.assertEqual(contract["prediction"]["decision"], case["expected"]["decision"], case["roi_id"])
            self.assertAlmostEqual(contract["prediction"]["prob_calibrated"], case["expected"]["prob_calibrated"],
                                   delta=tol)


if __name__ == "__main__":
    unittest.main()
