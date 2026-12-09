"""Tests for experiments/final/code/step10_stats.py (viec 14): run lookup, BCa interval, paired AUROC CI,
equivalence verdict. CPU only, synthetic data, a few seconds."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/final/code"))

import step10_stats as T  # noqa: E402


def synthetic(n_wsi=30, per_wsi=20, signal=1.0, seed=0):
    """Labels constant within a WSI (like CAMEL), a WSI-level random effect, two scores of different quality."""
    rng = np.random.default_rng(seed)
    wsi = np.repeat([f"{i:03d}" for i in range(n_wsi)], per_wsi)
    y = np.repeat(rng.integers(0, 2, n_wsi), per_wsi)
    y[:per_wsi], y[per_wsi:2 * per_wsi] = 0, 1
    effect = np.repeat(rng.normal(0, 0.5, n_wsi), per_wsi)
    good = signal * (2 * y - 1) + effect + rng.normal(0, 1, len(y))
    weak = 0.4 * signal * (2 * y - 1) + effect + rng.normal(0, 1, len(y))
    return y, wsi, 1 / (1 + np.exp(-good)), 1 / (1 + np.exp(-weak))


class StatsTests(unittest.TestCase):
    def test_run_key_from_config_or_folder_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "whatever"
            a.mkdir()
            (a / "config.json").write_text(json.dumps(dict(experiment="E1", branch="mil", size=1280, seed=43)))
            self.assertEqual(T.run_key(a, "rq1"), ("E1_mil_1280", 43))
            self.assertEqual(T.run_key(Path(tmp) / "E3_whole_640_s44", "rq1"), ("E3_whole_640", 44))
            self.assertEqual(T.run_key(Path(tmp) / "transmil_s46", "rq2"), ("transmil", 46))
            self.assertIsNone(T.run_key(Path(tmp) / "transmil_s42_old", "rq2"))

    def test_bca_close_to_percentile_when_symmetric(self):
        rng = np.random.default_rng(1)
        boots = rng.normal(0.02, 0.01, 4000)
        jack = 0.02 + rng.normal(0, 0.001, 40)
        jack = np.concatenate([jack, 0.04 - jack])  # symmetric around 0.02 -> acceleration 0
        bca, z0, accel = T.bca_interval(0.02, boots, jack, 0.95)
        self.assertAlmostEqual(accel, 0.0, places=6)
        self.assertLess(abs(z0), 0.1)
        np.testing.assert_allclose(bca, T.percentile_interval(boots, 0.95), atol=0.002)

    def test_paired_difference_finds_better_score(self):
        y, wsi, good, weak = synthetic()
        out = T.difference_ci(y, good, weak, wsi, samples=300, seed=7, levels=(0.95, 0.90))
        self.assertGreater(out["difference"], 0)
        self.assertGreater(out["ci95_bca"][0], 0)
        self.assertLessEqual(out["ci95_bca"][0], out["ci90_bca"][0])
        self.assertGreaterEqual(out["ci95_bca"][1], out["ci90_bca"][1])
        same = T.difference_ci(y, good, good, wsi, samples=50, seed=7)
        self.assertEqual(same["difference"], 0.0)

    def test_fast_auroc_equals_sklearn(self):
        from sklearn.metrics import roc_auc_score
        y, _, good, _ = synthetic(seed=3)
        tied = np.round(good, 1)  # many ties
        for score in (good, tied):
            self.assertAlmostEqual(T.auroc(y, score), roc_auc_score(y, score), places=12)

    def test_equivalence_verdict(self):
        self.assertTrue(T.equivalence([-0.004, 0.006], 0.01)["equivalent"])
        self.assertFalse(T.equivalence([-0.004, 0.012], 0.01)["equivalent"])

    def test_missing_runs_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            folder = runs / "transmil_s42"
            folder.mkdir(parents=True)
            pd.DataFrame(dict(roi_id=["a", "b"], wsi_id=["1", "2"], label=[0, 1], probability=[0.2, 0.9])).to_csv(
                folder / "test.csv", index=False)
            with self.assertRaises(SystemExit) as stop:
                T.load_runs(tmp, "rq2", {"transmil"}, {42, 43})
            self.assertIn("transmil_s43", str(stop.exception))
            found = T.load_runs(tmp, "rq2", {"transmil"}, {42})
            self.assertEqual(list(found), [("transmil", 42)])
            self.assertIsNone(found[("transmil", 42)]["val"])


if __name__ == "__main__":
    unittest.main()
