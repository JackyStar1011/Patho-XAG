"""The RQ3 field-of-view table reads each encoder's transform without its feature archive.

Only features_virchow2.tar is restored for the final model; the other encoders' transforms come from
benchmarks/<encoder>/batch_plan.json, written by the same create() call as features/<encoder>/config.json.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/final/code"))

import rq3_addendum as A  # noqa: E402

TIMM = "Compose(\n    Resize(size=224, interpolation=bicubic, max_size=None, antialias=True)\n    CenterCrop(size=(224, 224))\n)"
TORCHVISION = "ImageClassification(\n    crop_size=[224]\n    resize_size=[232]\n)"


class FieldOfViewTests(unittest.TestCase):

    def _write(self, root, rel, transform):
        path = Path(root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"provenance": {"transform": transform}}), encoding="utf-8")

    def test_benchmark_record_fills_missing_feature_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "features/virchow2/config.json", TIMM)
            self._write(tmp, "benchmarks/virchow2/batch_plan.json", TIMM)
            self._write(tmp, "benchmarks/resnet50/batch_plan.json", TORCHVISION)
            out = Path(tmp) / "out"
            out.mkdir()
            A.field_of_view(Path(tmp), out)
            raw = json.loads((out / "transforms_raw.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["transforms"]["virchow2"]["source"], "features")
            self.assertEqual(raw["transforms"]["resnet50"]["source"], "benchmark")
            self.assertEqual(raw["features_vs_benchmark_agree"], {"virchow2": True})
            self.assertIn("uni", raw["missing"])
            table = (out / "field_of_view.md").read_text(encoding="utf-8")
            self.assertIn("| ResNet-50 | 232 | 224 | 96,6% | 93,2% | benchmark |", table)
            self.assertIn("| Virchow2 | 224 | 224 | 100,0% | 100,0% | features |", table)


if __name__ == "__main__":
    unittest.main()
