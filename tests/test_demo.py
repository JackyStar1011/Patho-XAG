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
EXAMPLE_ABSTAIN = ROOT / "src/pathoxag/schemas/examples/abstain_insufficient_tissue.json"


class DemoTests(unittest.TestCase):
    def test_build_demo_with_precomputed_sample(self):
        example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            samples_dir = Path(d)
            (samples_dir / "sample_01.json").write_text(json.dumps(example), encoding="utf-8")
            Image.new("RGB", (1280, 1280), (150, 70, 130)).save(samples_dir / "sample_01.png")
            self.assertEqual(list(D.discover_samples(samples_dir)), ["sample_01"])
            app = D.build_demo(api_url="http://127.0.0.1:8000", samples_dir=samples_dir)
            self.assertIsNotNone(app)
            buttons = [c.value for c in app.blocks.values() if getattr(c, "value", None) and c.__class__.__name__ == "Button"]
            self.assertIn("Bắt đầu phân tích", buttons)
            self.assertIn("Xem kết quả mẫu", buttons)
            for b in buttons:
                self.assertNotIn("API", b)
        summary_html = D.format_summary(example)
        self.assertIn("ADENOMA", summary_html)
        self.assertIn("Đủ tin cậy", summary_html)
        self.assertIsNotNone(D.plot_patch_grid(example))
        self.assertIsNotNone(D.plot_deletion_curve(example))

    def test_format_summary_for_abstain_case(self):
        abstain = json.loads(EXAMPLE_ABSTAIN.read_text(encoding="utf-8"))
        summary_html = D.format_summary(abstain)
        self.assertIn("ADENOMA", summary_html)
        self.assertIn("Cần bác sĩ xem lại", summary_html)
        self.assertIn("Vùng mô trong ảnh quá ít", summary_html)

    def test_build_demo_without_samples(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            app = D.build_demo(api_url="http://127.0.0.1:8000", samples_dir=Path(d))
            self.assertIsNotNone(app)

    def test_history_keeps_latest_ten_and_formats_metadata(self):
        self.assertEqual(D.MAX_HISTORY, 10)
        history = []
        for i in range(12):
            history = D.push_history(
                history,
                {
                    "image_name": f"case_{i:02d}.png",
                    "timestamp": f"10/12/2026 11:{i:02d}",
                    "label": "ADENOMA",
                    "decision": "accept",
                },
            )
        self.assertEqual(len(history), 10)
        self.assertEqual(history[0]["image_name"], "case_11.png")
        self.assertEqual(history[-1]["image_name"], "case_02.png")

        btn_text = D.format_history_button(history[0], active=True)
        self.assertIn("case_11.png", btn_text)
        self.assertIn("10/12/2026 11:11", btn_text)

        banner_html = D.format_current_image_html("image_000082_44800_5120.png", "10/12/2026 11:45")
        self.assertIn("image_000082_44800_5120.png", banner_html)
        self.assertIn("10/12/2026 11:45", banner_html)

    def test_extract_image_and_name_preserves_filename(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            p = Path(d) / "patient_roi_42.png"
            Image.new("RGB", (64, 64), (100, 120, 140)).save(p)
            img, name = D.extract_image_and_name(str(p))
            self.assertEqual(name, "patient_roi_42.png")
            self.assertEqual(img.size, (64, 64))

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
