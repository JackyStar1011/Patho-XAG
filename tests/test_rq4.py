"""Tests for the RQ4 scripts (việc 20-21): frozen config, ROI lists, winner rule, bootstrap, resumable result files.
CPU only; uses the committed Phần B results (docs/reports/final), no images, features or GPU."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq4/code"))
try:
    import pathoxag  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))
import rcommon as R  # noqa: E402
import summarize as S  # noqa: E402
from pathoxag import evidence as E  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_config_matches_package_and_decision_rule(self):
        cfg = R.CONFIG
        self.assertEqual(set(cfg["winner"]["cost_order"]), set(E.METHODS))
        self.assertEqual(set(k for k in cfg["methods"] if k.startswith("X")), set(E.METHODS))
        for m, name in E.METHODS.items():
            self.assertEqual(cfg["methods"][m]["name"], name)
        self.assertEqual(cfg["model"]["seeds"], [42, 43, 44, 45, 46])
        self.assertEqual(cfg["faithfulness"]["steps"], E.STEPS)
        self.assertGreaterEqual(cfg["faithfulness"]["random_orders"], 10)
        self.assertEqual(cfg["gate"]["top_k"], 5)
        self.assertEqual(cfg["data"]["select_on"], "val")
        self.assertEqual(cfg["data"]["report_on"], "test")
        rule = R.C.load_json(R.REFERENCE / "decision_rule.json")["rule"]
        self.assertEqual(rule["evidence"]["min_verified"], R.C.CONFIG["evidence_gate"]["min_verified"])
        self.assertIsInstance(cfg["localization"]["enabled"], bool)
        self.assertEqual(len(R.config_hash()), 64)


class RoiListTests(unittest.TestCase):
    def test_full_lists(self):
        lists = R.roi_lists(smoke=False)
        self.assertEqual(len(lists["val"]), 2165)
        self.assertEqual(len(lists["test"]), 2185)
        cfg = R.CONFIG
        n_illus = sum(cfg["illustrative_cases"]["groups"].values())
        self.assertEqual(len(lists["illustrative"]), n_illus)
        self.assertEqual(len(lists["pixel"]), n_illus + cfg["pixel_gradcam"]["sample_test_rois"])
        self.assertEqual(len(set(lists["pixel"])), len(lists["pixel"]))
        self.assertTrue(set(lists["pixel"]) <= set(lists["test"]))
        self.assertEqual(len(lists["sigma"]), cfg["sigma_sensitivity"]["n_rois"])
        self.assertTrue(set(lists["sigma"]) <= set(lists["val"]))
        self.assertEqual(len(lists["encode_check"]), cfg["reproduction_check"]["encode_check_rois"])
        self.assertEqual(lists, R.roi_lists(smoke=False))  # deterministic
        dec = R.decisions("test").set_index("roi_id")
        for group, rois in R.illustrative_cases().items():
            for roi in rois:
                self.assertTrue(R.GROUPS[group](dec.loc[[roi]].reset_index()).all(), (group, roi))

    def test_smoke_lists(self):
        lists = R.roi_lists(smoke=True)
        s = R.CONFIG["smoke"]
        self.assertEqual((len(lists["val"]), len(lists["test"])), (s["val"], s["test"]))
        self.assertEqual(len(lists["pixel"]), s["pixel_gradcam_rois"])
        self.assertTrue(set(lists["pixel"]) <= set(lists["test"]) and set(lists["sigma"]) <= set(lists["val"]))
        dec = pd.concat([R.decisions("val"), R.decisions("test")]).set_index("roi_id")
        self.assertTrue((dec.loc[lists["val"] + lists["test"], "decision"] == "accept").all())


class SummaryRuleTests(unittest.TestCase):
    def test_winner_rule_prefers_cheaper_method_within_margin(self):
        table = pd.DataFrame(dict(split="val", method=["X1", "X2", "X3", "X4"], deletion_auc=[0.300, 0.295, 0.400, 0.290]))
        winner, info = S.choose_winner(table)
        self.assertEqual(winner, "X1")  # 0.300 <= 0.290 + 0.01
        self.assertEqual(info["best_method"], "X4")
        table.loc[0, "deletion_auc"] = 0.31
        self.assertEqual(S.choose_winner(table)[0], "X2")
        table.loc[1, "deletion_auc"] = 0.33
        self.assertEqual(S.choose_winner(table)[0], "X4")

    def test_wsi_bootstrap(self):
        mean, ci = S.wsi_bootstrap(np.full(30, 0.4), np.repeat(["a", "b", "c"], 10), 200, 1)
        self.assertAlmostEqual(mean, 0.4)
        self.assertAlmostEqual(ci[0], 0.4)
        self.assertAlmostEqual(ci[1], 0.4)
        values = np.r_[np.zeros(10), np.ones(10)]
        mean, ci = S.wsi_bootstrap(values, np.repeat(["a", "b"], 10), 500, 1)
        self.assertEqual(mean, 0.5)
        self.assertTrue(ci[0] <= 0.5 <= ci[1] and ci[0] == 0.0 and ci[1] == 1.0)  # whole WSIs resampled

    def test_stability_of_identical_seeds_is_perfect(self):
        scores = np.random.default_rng(0).random(25)
        r = dict(per_seed={m: np.tile(scores, (5, 1)) for m in E.METHODS})
        out = S.stability({"roi": r}, ["roi"], 5)
        self.assertTrue(np.allclose(out.spearman, 1) and np.allclose(out.topk_iou, 1))


class ResultFileTests(unittest.TestCase):
    def test_round_trip_and_resume_marker(self):
        rng = np.random.default_rng(0)
        curves = {m: dict(deletion=rng.random(26), insertion=rng.random(26)) for m in E.METHODS}
        result = dict(roi_id="image_x", z_seed=rng.normal(size=5), prob_calibrated=0.7, predicted_adenoma=True,
                      p_predicted=0.7, p_all_blurred=0.2, delta_p=rng.normal(size=25), delta_p_seed=rng.normal(size=(5, 25)),
                      scores={m: rng.random(25) for m in E.METHODS}, per_seed={m: rng.random((5, 25)) for m in E.METHODS},
                      random_orders=np.tile(np.arange(25), (10, 1)), curves=curves,
                      random_curves=dict(deletion=rng.random((10, 26)), insertion=rng.random((10, 26))))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            path = R.result_path(d, "rois", "val", "image_x")
            self.assertFalse(R.is_done(path))
            blurred = rng.normal(size=(25, 8)).astype(np.float32)
            R.save_npz(path, **R.pack_result(result), split=np.array("val"), label=np.array(1), wsi_id=np.array("000001"),
                       tissue=np.ones(25), blurred=blurred)
            self.assertTrue(R.is_done(path))
            back = R.unpack_result(path)
            self.assertEqual(back["roi_id"], "image_x")
            self.assertTrue(back["predicted_adenoma"])
            np.testing.assert_array_equal(back["curves"]["X3"]["deletion"], curves["X3"]["deletion"])
            np.testing.assert_array_equal(back["per_seed"]["X4"], result["per_seed"]["X4"])
            self.assertEqual(str(back["extra"]["wsi_id"]), "000001")
            self.assertNotIn("blurred", back["extra"])  # big array stays on disk unless asked for
            with np.load(path) as z:
                np.testing.assert_array_equal(z["blurred"], blurred)
            f = E.faithfulness(back, "X1")
            self.assertAlmostEqual(f["deletion_auc"], E.auc(curves["X1"]["deletion"]))
            np.savez(path, config_hash=np.array("0" * 64))  # result of another config is not trusted
            self.assertFalse(R.is_done(path))
            Path(path).write_bytes(b"broken")
            self.assertFalse(R.is_done(path))


if __name__ == "__main__":
    unittest.main()
