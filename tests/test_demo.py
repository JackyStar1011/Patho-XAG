"""Smoke tests for the Gradio web demo (việc 31). No API and no model: a packaged example contract."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
try:
    import pathoxag  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from pathoxag import demo as D, evidence as E

EXAMPLE = ROOT / "src/pathoxag/schemas/examples/accept_adenoma.json"


class DemoTests(unittest.TestCase):
    def test_build_demo_with_precomputed_sample(self):
        example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            samples_dir = Path(d)
            (samples_dir / "sample_01.json").write_text(json.dumps(example), encoding="utf-8")
            Image.new("RGB", (1280, 1280), (150, 70, 130)).save(samples_dir / "sample_01.png")
            self.assertEqual(list(D.discover_samples(samples_dir)), ["sample_01"])
            self.assertIsNotNone(D.build_demo(api_url="http://127.0.0.1:8000", samples_dir=samples_dir))
        self.assertIn("ADENOMA", D.format_summary(example))
        self.assertIsNotNone(D.plot_patch_grid(example))
        self.assertIsNotNone(D.plot_deletion_curve(example))

    def test_opacity_slider_reproduces_the_engine_overlay(self):
        rng = np.random.default_rng(3)
        roi = Image.fromarray(rng.integers(0, 256, (1280, 1280, 3), dtype=np.uint8))
        heat = E.hierarchical_map(rng.random(25), rng.random((25, 16, 16)))
        engine_overlay = E.overlay(roi, heat)  # what the Engine saves as heatmap.png
        for alpha in (0.2, 0.8):
            expected = np.asarray(E.overlay(roi, heat, alpha=alpha), dtype=np.int16)
            got = np.asarray(D.heatmap_at_alpha(roi, engine_overlay, alpha), dtype=np.int16)
            self.assertLessEqual(int(np.abs(got - expected).max()), 3)  # 8-bit rounding only
        self.assertIs(D.heatmap_at_alpha(roi, None, 0.5), roi)


if __name__ == "__main__":
    unittest.main()
