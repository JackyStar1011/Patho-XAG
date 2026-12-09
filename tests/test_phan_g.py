"""Tests for Phần G (việc 25-28): committing the RQ4 results with the hand labels, RQ4 decisions without the
evidence gate, and the evidence section of the model card. CPU only, no images; fake RQ4 runs in a temp folder."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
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

# experiments/final/code has a collect_for_git.py too: load the RQ4 one under its own name
_spec = importlib.util.spec_from_file_location("rq4_collect_for_git", ROOT / "experiments/rq4/code/collect_for_git.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

sys.path.insert(0, str(ROOT / "experiments/final/code"))
import step8_model_card as M  # noqa: E402

LABELS = ["mo"] * 40 + ["nen"] * 4 + ["muc"] * 3 + ["artifact"] * 2 + ["khac"]


def write_labels(path, labels):
    rows = pd.DataFrame(dict(stt=range(1, 51), roi_id=[f"image_{i:06d}_0_0" for i in range(50)], patch_index=7, rank=1,
                             tissue_ratio=0.9, delta_p=0.02, verified=[i % 2 == 0 for i in range(50)]))
    rows["nhan"] = labels
    rows.to_csv(path, index=False)


def fake_run(root, **changes):
    run = root / "full"
    for d in ["summary", "figures/cases", "rois/val"]:
        (run / d).mkdir(parents=True, exist_ok=True)
    results = dict(version=R.VERSION, smoke=False, flags=[], config_sha256=R.config_hash(), n_rois=dict(val=2, test=2),
                   tau=0.0123, winner="X1", winner_name="attention")
    results.update(changes)
    (run / "summary/rq4_results.json").write_text(json.dumps(results), encoding="utf-8")
    (run / "summary/tau.json").write_text(json.dumps(dict(tau=0.0123, winner="X1")), encoding="utf-8")
    (run / "summary/RQ4_REPORT.md").write_text("# RQ4\n", encoding="utf-8")
    for split in R.SPLITS:
        (run / f"summary/evidence_summary_{split}.csv").write_text("roi_id,n_verified\na,1\n", encoding="utf-8")
    (run / "roi_lists.json").write_text(json.dumps(dict(val=["a", "b"], test=["c", "d"])), encoding="utf-8")
    (run / "figures/deletion_insertion_test.png").write_bytes(b"png")
    (run / "figures/contact_sheet_evidence.jpg").write_bytes(b"jpg")
    (run / "figures/cases/c.png").write_bytes(b"png")
    (run / "progress.log").write_text("log\n", encoding="utf-8")
    (run / "check.json").write_text("{}", encoding="utf-8")
    (run / "rois/val/a.npz").write_bytes(b"npz")
    write_labels(run / "figures/contact_sheet_labels.csv", LABELS)
    return run


def collect(root, *extra):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, str(ROOT / "experiments/rq4/code/collect_for_git.py"),
                           "--output-root", str(root), "--to", str(root / "docs"), *map(str, extra)],
                          cwd=ROOT, env=env, capture_output=True, text=True)


class LabelTests(unittest.TestCase):
    def test_table_and_wilson_interval(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "labels.csv"
            write_labels(path, LABELS)
            t = G.label_table(path)
        self.assertEqual(t["labels"], dict(mo=40, nen=4, muc=3, artifact=2, khac=1))
        self.assertEqual(t["shortcut"], 9)
        self.assertAlmostEqual(t["shortcut_rate"], 0.18)
        lo, hi = t["shortcut_rate_ci95_wilson"]
        self.assertAlmostEqual(lo, 0.0977, places=3)
        self.assertAlmostEqual(hi, 0.3082, places=3)
        self.assertEqual(t["by_verified"]["verified"]["n"] + t["by_verified"]["not_verified"]["n"], 50)

    def test_missing_or_misspelt_labels_stop(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "labels.csv"
            write_labels(path, LABELS[:48] + ["", "Mo"])
            with self.assertRaises(SystemExit) as stop:
                G.label_table(path)
        text = str(stop.exception)
        self.assertIn("no label on rows stt [49]", text)
        self.assertIn("'Mo'", text)


class CollectTests(unittest.TestCase):
    def test_copy_once_without_npz(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_run(root)
            first = collect(root, "--archive-sha256", "a" * 64)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            docs = root / "docs"
            for rel in ["summary/rq4_results.json", "summary/RQ4_REPORT.md", "figures/contact_sheet_labels.csv",
                        "figures/cases/c.png", "run/progress.txt", "run/check.json", "run/roi_lists.json",
                        "shortcut_labels.json", "SOURCE.json"]:
                self.assertTrue((docs / rel).exists(), rel)
            self.assertFalse(list(docs.rglob("*.npz")))
            self.assertFalse(list(docs.rglob("*.log")))
            source = json.loads((docs / "SOURCE.json").read_text(encoding="utf-8"))
            self.assertEqual(source["archive_sha256"], "a" * 64)
            self.assertEqual(json.loads((docs / "shortcut_labels.json").read_text(encoding="utf-8"))["shortcut"], 9)
            again = collect(root, "--archive-sha256", "a" * 64)
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("already exists", again.stdout + again.stderr)

    def test_refuses_smoke_flags_and_bad_sha(self):
        for changes, expect in [(dict(smoke=True), "smoke run"), (dict(flags=["tau_near_zero"]), "tau_near_zero"),
                                (dict(config_sha256="0" * 64), "config_sha256")]:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                fake_run(root, **changes)
                result = collect(root, "--archive-sha256", "a" * 64)
                self.assertNotEqual(result.returncode, 0, changes)
                self.assertIn(expect, result.stdout + result.stderr)
                self.assertFalse((root / "docs").exists())
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_run(root)
            self.assertIn("64 hex", collect(root, "--archive-sha256", "xyz").stderr)
            only = collect(root, "--labels-only")
            self.assertEqual(only.returncode, 0, only.stderr)
            self.assertIn("Labels OK.", only.stdout)


class DecisionsWithoutGateTests(unittest.TestCase):
    def test_gated_rows_are_accepted_for_rq4(self):
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d)
            (ref / "decisions").mkdir()
            pd.DataFrame(dict(roi_id=["a", "b", "c"], wsi_id=["1", "1", "2"], decision=["accept", "abstain", "abstain"],
                              reason=[None, "no_verified_evidence", "uncertain"], n_verified=[2, 0, 0])
                         ).to_csv(ref / "decisions/test.csv", index=False)
            saved, R.REFERENCE = R.REFERENCE, ref
            try:
                dec = R.decisions("test").set_index("roi_id")
            finally:
                R.REFERENCE = saved
        self.assertEqual(list(dec.decision), ["accept", "accept", "abstain"])
        self.assertTrue(pd.isna(dec.loc["b", "reason"]))
        self.assertEqual(dec.loc["c", "reason"], "uncertain")
        self.assertNotIn("n_verified", dec.columns)

    def test_committed_roi_lists_are_reproduced(self):
        committed = ROOT / "docs/reports/rq4/run/roi_lists.json"
        if not committed.exists():
            self.skipTest("RQ4 results not committed yet (Phần G, 25.7)")
        self.assertEqual(json.loads(committed.read_text(encoding="utf-8")), R.roi_lists(smoke=False))


def run_script(*args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, capture_output=True, text=True)


class AdvisoryGateTests(unittest.TestCase):
    """Phần G decision: the RQ4 evidence gate is advisory (flag, no abstention); the hard gate is reported."""

    @classmethod
    def setUpClass(cls):
        import shutil
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.out, ev = Path(cls.tmp.name) / "final", Path(cls.tmp.name) / "ev"
        shutil.copytree(ROOT / "docs/reports/final", cls.out)
        ev.mkdir()
        rng = np.random.default_rng(3)
        for split in R.SPLITS:
            d = pd.read_csv(ROOT / f"docs/reports/final/decisions/{split}.csv")
            n = (rng.random(len(d)) < 0.12).astype(int)
            pd.DataFrame(dict(roi_id=d.roi_id, n_verified=n)).to_csv(ev / f"evidence_summary_{split}.csv", index=False)
        cls.step5 = run_script(ROOT / "experiments/final/code/step5_decision.py", "--output", cls.out, "--evidence-dir", ev)
        cls.step7 = run_script(ROOT / "experiments/final/code/step7_regression.py", "--output", cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_decisions_unchanged_and_flagged(self):
        self.assertEqual(self.step5.returncode, 0, self.step5.stdout + self.step5.stderr)
        self.assertIn("a hard gate would give coverage", self.step5.stdout)
        rule = json.loads((self.out / "decision_rule.json").read_text(encoding="utf-8"))
        self.assertEqual(rule["evidence_mode"], "advisory")
        self.assertFalse(rule["rule"]["evidence"]["enabled"])
        for split in R.SPLITS:
            new = pd.read_csv(self.out / f"decisions/{split}.csv")
            old = pd.read_csv(ROOT / f"docs/reports/final/decisions/{split}.csv")
            self.assertTrue((new.decision == old.decision).all())
            self.assertTrue((new.reason.fillna("") == old.reason.fillna("")).all())
            flagged = new.evidence_flag.fillna("") == "no_verified_evidence"
            expect = (new.decision == "accept") & (new.pred_label == "adenoma") & (new.n_verified < 1)
            self.assertTrue((flagged == expect).all())
            ev = rule["evaluation"][split]
            self.assertEqual(ev["evidence"]["accepted_adenoma_without_verified"], int(flagged.sum()))
            hard = ev["hard_gate_counterfactual"]
            self.assertEqual(hard["abstain_by_reason"]["no_verified_evidence"], int(flagged.sum()))
            self.assertLess(hard["coverage"], ev["coverage"])

    def test_regression_set_tests_the_flag(self):
        self.assertEqual(self.step7.returncode, 0, self.step7.stdout + self.step7.stderr)
        expected = json.loads((self.out / "regression/expected_final.json").read_text(encoding="utf-8"))
        self.assertEqual(expected["evidence_mode"], "advisory")
        groups = [c["group"] for c in expected["cases"]]
        self.assertEqual(len(groups), 20)
        self.assertEqual(groups.count("accept_adenoma_without_verified"), 2)
        self.assertNotIn("no_verified_evidence", groups)
        for c in expected["cases"]:
            if c["group"] == "accept_adenoma_without_verified":
                self.assertEqual((c["expected"]["decision"], c["expected"]["evidence_flag"]), ("accept", "no_verified_evidence"))

    def test_model_card_gate_lines(self):
        rule = json.loads((self.out / "decision_rule.json").read_text(encoding="utf-8"))
        item, sentence = M.gate_lines(rule)
        self.assertIn("chế độ tư vấn", item)
        self.assertIn("độ phủ trên test chỉ còn", sentence)


class ModelCardTests(unittest.TestCase):
    def test_evidence_section(self):
        with tempfile.TemporaryDirectory() as d:
            rq4 = Path(d)
            self.assertIn("Chưa có kết quả RQ4", M.evidence_section(rq4))
            (rq4 / "summary").mkdir()
            row = dict(deletion_auc=0.31, deletion_auc_ci=[0.30, 0.32], random_deletion_auc=0.45, deletion_gain=0.14,
                       deletion_gain_ci=[0.13, 0.15], insertion_auc=0.70, random_insertion_auc=0.55)
            results = dict(version="rq4-v1", winner="X1", winner_name="attention", n_metric_rois=dict(val=2000, test=1992),
                           winner_selection=dict(values=dict(X1=0.30, X2=0.33, X3=0.32, X4=0.29)),
                           faithfulness=[dict(row, split="test", method="X1")],
                           stability=[dict(split="test", method="X1", spearman=0.81, topk_iou=0.62)],
                           gate=dict(val=dict(adenoma_with_verified=0.93, adenoma_predictions=900),
                                     test=dict(adenoma_with_verified=0.91, adenoma_predictions=880)))
            (rq4 / "summary/rq4_results.json").write_text(json.dumps(results), encoding="utf-8")
            (rq4 / "summary/tau.json").write_text(json.dumps(dict(tau=0.0123, percentile=95, sigma_px=10, winner="X1",
                                                                  top_k=5, min_patch_tissue=0.1)), encoding="utf-8")
            (rq4 / "shortcut_labels.json").write_text(json.dumps(dict(
                n=50, labels=dict(mo=41, nen=4, muc=3, artifact=2, khac=0), shortcut_rate=0.18,
                shortcut_rate_ci95_wilson=[0.0977, 0.3082])), encoding="utf-8")
            text = M.evidence_section(rq4)
        self.assertIn("## 7. Bằng chứng (RQ4, rq4-v1)", text)
        self.assertIn("X1 (attention của TransMIL)", text)
        self.assertIn("τ = 0,0123", text)
        self.assertIn("deletion AUC 0,3100 (CI95 0,3000–0,3200)", text)
        self.assertIn("test 91,0%", text)
        self.assertIn("Spearman 0,8100", text)
        self.assertIn("tỉ lệ rơi vào nền, mực hoặc artifact 18,0%", text)


if __name__ == "__main__":
    unittest.main()
