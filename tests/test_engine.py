"""Tests for the full Evidence Engine (việc 29).

Uses a tiny synthetic bundle 1.1.0 (2 seeds, random TransMIL weights) and deterministic fake
encode_fn / cam_fn so tests run on CPU in seconds without Virchow2.
"""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import pathoxag  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from pathoxag import bundle as B, contract as K
from pathoxag.engine import EvidenceEngine
from test_bundle import DIM, make_gated, make_inputs, run


def make_roi_bytes(colour=(160, 60, 140)):
    buf = io.BytesIO()
    Image.new("RGB", (1280, 1280), colour).save(buf, format="PNG")
    return buf.getvalue()


def make_bundle_110(folder, mode="advisory"):
    rq3, final = make_inputs(folder)
    final, summary = make_gated(folder, final, mode=mode)
    out = folder / "models" / "pathoxag-v1"
    res = run(ROOT / "scripts/build_bundle.py", "--rq3-output", rq3, "--final-dir", final,
              "--rq4-summary", summary, "--out", out)
    if res.returncode != 0:
        raise RuntimeError(res.stdout + "\n" + res.stderr)
    return out


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.tmp.name)
        cls.bundle_110 = make_bundle_110(cls.root / "b110", mode="advisory")
        cls.bundle_100 = cls.root / "b100" / "models" / "pathoxag-v1"
        rq3, final = make_inputs(cls.root / "b100")
        res = run(ROOT / "scripts/build_bundle.py", "--rq3-output", rq3, "--final-dir", final, "--out", cls.bundle_100)
        assert res.returncode == 0, res.stderr

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rejects_pre_rq4_bundle(self):
        with self.assertRaises(B.BundleError):
            EvidenceEngine(self.bundle_100, load_encoder=False)

    def test_analyze_bytes_saves_contract_heatmap_and_crops(self):
        engine = EvidenceEngine(self.bundle_110, load_encoder=False)
        rng = np.random.default_rng(7)
        feat_orig = rng.normal(size=(25, DIM)).astype(np.float32)
        feat_blur = rng.normal(size=(25, DIM)).astype(np.float32)
        calls = {"n": 0}

        def fake_encode(patches):
            calls["n"] += 1
            return feat_orig if calls["n"] == 1 else feat_blur

        def fake_cam(patches, features, adenoma):
            return np.ones((25, 16, 16), dtype=np.float32) * 0.5

        out_dir = self.root / "out_single"
        c = engine.analyze_bytes(
            make_roi_bytes(), "roi_test_01", source_name="roi_test_01.png",
            out_dir=out_dir, encode_fn=fake_encode, cam_fn=fake_cam
        )
        K.validate(c)
        self.assertEqual(c["evidence_status"], "computed")
        self.assertEqual(len(c["evidence"]), 5)
        self.assertTrue((out_dir / "roi_test_01.json").is_file())
        heatmap_uri = c["maps"]["heatmap_uri"]
        self.assertEqual(heatmap_uri, "roi_test_01/heatmap.png")
        self.assertTrue((out_dir / heatmap_uri).is_file())
        for item in c["evidence"]:
            self.assertIsNotNone(item["crop_uri"])
            self.assertFalse(Path(item["crop_uri"]).is_absolute())
            self.assertTrue((out_dir / item["crop_uri"]).is_file())

    def test_analyze_batch_processes_directory(self):
        engine = EvidenceEngine(self.bundle_110, load_encoder=False)
        in_dir = self.root / "batch_in"
        out_dir = self.root / "batch_out"
        in_dir.mkdir(exist_ok=True)
        for name in ("a.png", "b.png"):
            (in_dir / name).write_bytes(make_roi_bytes())
        (in_dir / "ignore.txt").write_text("not an image", encoding="utf-8")

        rng = np.random.default_rng(11)
        f1 = rng.normal(size=(25, DIM)).astype(np.float32)
        f2 = rng.normal(size=(25, DIM)).astype(np.float32)
        state = {"i": 0}

        def fake_encode(_patches):
            state["i"] += 1
            return f1 if state["i"] % 2 == 1 else f2

        contracts = engine.analyze_batch(in_dir, out_dir=out_dir, encode_fn=fake_encode, include_heatmap=False)
        self.assertEqual([c["case_id"] for c in contracts], ["a", "b"])
        self.assertTrue((out_dir / "a.json").is_file())
        self.assertTrue((out_dir / "b.json").is_file())


if __name__ == "__main__":
    unittest.main()
