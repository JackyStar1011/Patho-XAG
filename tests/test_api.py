"""Tests for the FastAPI REST API (việc 30)."""
import io
from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import pathoxag  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from pathoxag import contract as K
from pathoxag.api import create_app
from pathoxag.engine import EvidenceEngine
from test_bundle import DIM
from test_engine import make_bundle_110, make_roi_bytes


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.tmp.name)
        bundle_dir = make_bundle_110(cls.root / "b110", mode="advisory")
        cls.engine = EvidenceEngine(bundle_dir, load_encoder=False)
        rng = np.random.default_rng(19)
        feat_a = rng.normal(size=(25, DIM)).astype(np.float32)
        feat_b = rng.normal(size=(25, DIM)).astype(np.float32)
        state = {"i": 0}

        def fake_encode(_patches):
            state["i"] += 1
            return feat_a if state["i"] % 2 == 1 else feat_b

        def fake_cam(_patches, _features, _adenoma):
            return np.ones((25, 16, 16), dtype=np.float32) * 0.5

        cls.out_dir = cls.root / "api_out"
        cls.app = create_app(
            engine=cls.engine,
            out_dir=cls.out_dir,
            analyze_kwargs={"encode_fn": fake_encode, "cam_fn": fake_cam},
        )
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_health_and_models(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")
        self.assertTrue(r.json()["model_loaded"])

        m = self.client.get("/v1/models")
        self.assertEqual(m.status_code, 200)
        body = m.json()
        self.assertEqual(body["name"], "pathoxag-v1")
        self.assertEqual(body["version"], "1.1.0")
        self.assertIn("evidence", body)

    def test_analyze_valid_and_asset(self):
        r = self.client.post(
            "/v1/analyze",
            files={"file": ("sample01.png", make_roi_bytes(), "image/png")},
            data={"case_id": "api_case_01", "include_heatmap": "true"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        contract = r.json()
        K.validate(contract)
        self.assertEqual(contract["case_id"], "api_case_01")
        self.assertEqual(contract["evidence_status"], "computed")
        asset = self.client.get(f"/v1/assets/{contract['maps']['heatmap_uri']}")
        self.assertEqual(asset.status_code, 200)

    def test_analyze_rejects_bad_size_and_corrupt_file(self):
        buf = io.BytesIO()
        Image.new("RGB", (640, 640), (100, 100, 100)).save(buf, format="PNG")
        r1 = self.client.post("/v1/analyze", files={"file": ("small.png", buf.getvalue(), "image/png")})
        self.assertEqual(r1.status_code, 400)
        self.assertIn("invalid roi image", r1.json()["detail"].lower())

        r2 = self.client.post("/v1/analyze", files={"file": ("bad.png", b"not-an-image", "image/png")})
        self.assertEqual(r2.status_code, 400)

    def test_analyze_batch(self):
        r = self.client.post(
            "/v1/analyze/batch",
            files=[
                ("files", ("roi_a.png", make_roi_bytes(), "image/png")),
                ("files", ("roi_b.png", make_roi_bytes(), "image/png")),
            ],
            data={"include_heatmap": "false"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["count"], 2)
        for c in body["contracts"]:
            K.validate(c)


if __name__ == "__main__":
    unittest.main()
