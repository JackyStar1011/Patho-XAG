"""Tests for the shared package src/pathoxag (việc 16).

CPU only, no CAMEL images, no RQ3 outputs, no Virchow2 download: every check compares the
package with the experiment code it replaces, on synthetic inputs. The check on the real
checkpoints and features is scripts/check_package_features.py.
"""
import gzip
import csv
import importlib.metadata
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
try:
    import pathoxag
except ImportError:  # not installed yet: use the source folder directly
    sys.path.insert(0, str(ROOT / "src"))
    import pathoxag
from pathoxag import decision as PD
from pathoxag import grid, tissue as PT


def load_module(name, path, extra_path=None):
    """Import an experiment script under a unique name (several folders define decision.py / tissue.py)."""
    if name in sys.modules:
        return sys.modules[name]
    if extra_path:
        sys.path.insert(0, str(extra_path))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if extra_path:
            sys.path.remove(str(extra_path))


def random_roi(seed, blank=False):
    from PIL import Image
    rng = np.random.default_rng(seed)
    if blank:
        pixels = np.full((1280, 1280, 3), 245, np.uint8)
        pixels[600:700, 100:400] = rng.integers(120, 200, (100, 300, 3))
    else:
        pixels = rng.integers(0, 256, (1280, 1280, 3), dtype=np.uint8)
        pixels[:, :640, 1] //= 3  # left half more saturated, like stained tissue on glass
    return Image.fromarray(pixels, "RGB")


class PackageTests(unittest.TestCase):
    def test_version_matches_installed_metadata(self):
        try:
            installed = importlib.metadata.version("pathoxag")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("pathoxag not installed (run: python -m pip install -e .)")
        self.assertEqual(installed, pathoxag.__version__)


class GridTests(unittest.TestCase):
    def test_boxes_are_row_major(self):
        boxes = grid.patch_boxes()
        self.assertEqual(len(boxes), 25)
        self.assertEqual(boxes[12], dict(patch_index=12, grid=[2, 2], bbox=[512, 512, 768, 768]))
        self.assertEqual(boxes[7]["grid"], [1, 2])
        self.assertEqual(boxes[7]["bbox"], [512, 256, 768, 512])
        for b in boxes:
            self.assertEqual(grid.patch_index(*b["grid"]), b["patch_index"])

    def test_boxes_match_frozen_tissue_survey(self):
        with gzip.open(ROOT / "data/metadata/v2/patches.csv.gz", "rt", newline="") as f:
            rows = [r for _, r in zip(range(25), csv.DictReader(f))]
        for r in rows:
            i = int(r["patch_index"])
            self.assertEqual(grid.grid_position(i), (int(r["row"]), int(r["col"])))
            self.assertEqual(grid.patch_box(i), [int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"])])

    def test_crops_match_rq3_encoder(self):
        image = random_roi(1)
        rq3 = [image.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256)) for r in range(5) for c in range(5)]
        mine = grid.crop_patches(image)
        self.assertEqual(len(mine), 25)
        for a, b in zip(mine, rq3):
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))

    def test_rejects_other_sizes(self):
        from PIL import Image
        with self.assertRaises(ValueError):
            grid.check_roi(Image.new("RGB", (1024, 1280)))
        with self.assertRaises(ValueError):
            grid.grid_position(25)
        self.assertEqual(grid.check_roi(Image.new("RGBA", (1280, 1280))).mode, "RGB")


class TissueTests(unittest.TestCase):
    def test_identical_to_experiment_copy(self):
        exp = load_module("exp_final_tissue", ROOT / "experiments/final/code/tissue.py")
        for image in [random_roi(2), random_roi(3, blank=True), random_roi(4).convert("L").convert("RGB")]:
            self.assertEqual(PT.roi_tissue(image), exp.roi_tissue(image))


class DecisionTests(unittest.TestCase):
    def test_identical_to_experiment_copy(self):
        exp = load_module("exp_final_decision", ROOT / "experiments/final/code/decision.py")
        self.assertEqual(PD.VERSION, exp.VERSION)
        self.assertEqual(PD.REASONS, exp.REASONS)
        rng = np.random.default_rng(0)
        z = rng.normal(0, 4, 3000)
        tissue = rng.uniform(0, 0.3, 3000)
        n_verified = rng.integers(0, 3, 3000)
        for enabled in [False, True]:
            rule = dict(temperature=1.0184, threshold=0.4034, delta_logit=2.0414, tissue_min=0.05,
                        evidence=dict(enabled=enabled, apply_to="adenoma_predictions", min_verified=1))
            a = PD.decide_many(z, tissue, rule, n_verified if enabled else None)
            b = exp.decide_many(z, tissue, rule, n_verified if enabled else None)
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assertTrue(np.array_equal(a[key], b[key]), key)
            self.assertEqual(PD.decide(z[5], tissue[5], rule, n_verified[5] if enabled else None),
                             exp.decide(z[5], tissue[5], rule, n_verified[5] if enabled else None))
            self.assertEqual(PD.band(rule), exp.band(rule))


class TransMILTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        self.torch = torch
        self.rq3 = load_module("rq3_transmil_adapted", ROOT / "experiments/rq3/code/transmil_adapted.py",
                               ROOT / "experiments/rq3/code")

    def test_same_weights_same_logits_as_rq3(self):
        from pathoxag.transmil import TransMIL
        torch = self.torch
        torch.manual_seed(7)
        reference = self.rq3.TransMIL(2, input_dim=64).eval()
        model = TransMIL(2, input_dim=64).eval()
        self.assertEqual(list(model.state_dict()), list(reference.state_dict()))
        model.load_state_dict(reference.state_dict(), strict=True)
        x = torch.randn(4, 25, 64)
        with torch.no_grad():
            torch.testing.assert_close(model(data=x)["logits"], reference(data=x)["logits"], rtol=0, atol=0)

    def test_batch_independence(self):
        from pathoxag.transmil import TransMIL
        torch = self.torch
        torch.manual_seed(42)
        model = TransMIL(2, input_dim=96).eval()
        x = torch.randn(3, 25, 96)
        with torch.no_grad():
            batch = model(data=x)["logits"]
            single = torch.cat([model(data=row[None])["logits"] for row in x])
        torch.testing.assert_close(batch, single, rtol=1e-5, atol=1e-6)


class EnsembleTests(unittest.TestCase):
    def test_checkpoints_hashes_and_mean_logit(self):
        import torch
        from pathoxag import ensemble as E
        rq3 = load_module("rq3_transmil_adapted", ROOT / "experiments/rq3/code/transmil_adapted.py",
                          ROOT / "experiments/rq3/code")
        x = np.random.default_rng(1).normal(size=(6, 25, 32)).astype(np.float32)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            paths, digests, expected = {}, {}, {}
            for seed in [42, 43]:
                torch.manual_seed(seed)
                reference = rq3.TransMIL(2, input_dim=32).eval()
                paths[seed] = Path(d) / f"s{seed}.pt"
                torch.save(dict(model=reference.state_dict(), epoch=2, val_auroc=0.98), paths[seed])  # RQ3 format
                digests[str(seed)] = E.sha256_file(paths[seed])
                with torch.no_grad():
                    logits = reference(data=torch.from_numpy(x))["logits"]
                expected[seed] = (logits[:, 1] - logits[:, 0]).numpy().astype(np.float64)
            model = E.Ensemble.from_checkpoints(paths, 32, expected_sha256=digests)
            self.assertEqual(model.seeds, [42, 43])
            out = model.logits(x, batch=4)
            for seed in [42, 43]:  # batch size changes float rounding only (~1e-7)
                np.testing.assert_allclose(out["per_seed"][seed], expected[seed], rtol=0, atol=1e-6)
            np.testing.assert_allclose(out["ensemble"], (out["per_seed"][42] + out["per_seed"][43]) / 2, rtol=0, atol=1e-12)
            with self.assertRaises(E.ChecksumError):
                E.Ensemble.from_checkpoints(paths, 32, expected_sha256={"42": "0" * 64, "43": digests["43"]})


@unittest.skipUnless(importlib.util.find_spec("timm") and importlib.util.find_spec("safetensors"),
                     "timm/safetensors not installed")
class EncoderTests(unittest.TestCase):
    """A tiny ViT with Virchow2's layout (CLS + 4 registers, SwiGLU) stands in for the gated weights."""

    CONFIG = {
        "architecture": "vit_tiny_patch16_224",
        "model_args": {"img_size": 224, "init_values": 1e-5, "num_classes": 0, "reg_tokens": 4,
                       "mlp_ratio": 5.3375, "global_pool": "", "dynamic_img_size": True},
        "pretrained_cfg": {"tag": "test", "custom_load": False, "input_size": [3, 224, 224], "fixed_input_size": False,
                           "interpolation": "bicubic", "crop_pct": 1.0, "crop_mode": "center",
                           "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "num_classes": 0,
                           "pool_size": None, "first_conv": "patch_embed.proj", "classifier": "head"},
    }

    def make_snapshot(self, folder):
        import json
        import timm
        import torch
        from torch import nn
        from timm.layers import SwiGLUPacked
        from safetensors.torch import save_file
        torch.manual_seed(0)
        kwargs = dict(self.CONFIG["model_args"], mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
        model = timm.create_model(self.CONFIG["architecture"], pretrained=False, **kwargs)
        (folder / "config.json").write_text(json.dumps(self.CONFIG))
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(folder / "model.safetensors"))

    def test_features_match_rq3_recipe_and_checks_fire(self):
        import timm
        import torch
        from torch import nn
        from timm.data import create_transform, resolve_model_data_config
        from timm.layers import SwiGLUPacked
        from safetensors.torch import load_file
        from pathoxag import encoder as V
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            folder = Path(d)
            self.make_snapshot(folder)
            enc = V.Virchow2Encoder("test-revision", snapshot_dir=folder, verify=True, batch=5)
            self.assertEqual(enc.dim, 384)
            image = random_roi(5)
            features = enc.encode_roi(image)
            self.assertEqual(features.shape, (25, 384))
            # RQ3 recipe written out by hand (experiments/rq3/code/encoders.py + encode.py)
            kwargs = dict(self.CONFIG["model_args"], num_classes=0, mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
            ref = timm.create_model(self.CONFIG["architecture"], pretrained=False, **kwargs)
            ref.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
            ref.pretrained_cfg = self.CONFIG["pretrained_cfg"]
            transform = create_transform(**resolve_model_data_config(ref), is_training=False)
            ref.eval().float().requires_grad_(False)
            tiles = [image.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256)) for r in range(5) for c in range(5)]
            with torch.inference_mode():
                out = ref(torch.stack([transform(t) for t in tiles]))
                expected = torch.cat([out[:, 0], out[:, 5:].mean(1)], dim=-1).numpy()
            np.testing.assert_allclose(features, expected, rtol=1e-5, atol=1e-5)
            self.assertEqual(enc.weights_state_sha256, V.state_sha256(ref))
            record = dict(files_sha256=V.files_sha256(folder), weights_state_sha256=V.state_sha256(ref),
                          transform=str(transform).replace("(224, 224)", "[224, 224]"))
            V.Virchow2Encoder("test-revision", snapshot_dir=folder, expected=record)  # all checks pass
            for key, value in [("files_sha256", {"config.json": "0" * 64}), ("weights_state_sha256", "0" * 64),
                               ("transform", "Compose(Resize(size=256))")]:
                with self.assertRaises(V.EncoderMismatch):
                    V.Virchow2Encoder("test-revision", snapshot_dir=folder, expected=dict(record, **{key: value}))


if __name__ == "__main__":
    unittest.main()
