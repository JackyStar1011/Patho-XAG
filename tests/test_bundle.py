"""Tests for the model bundle and the prediction-only Engine path (việc 18).

A tiny fake RQ3 output (2 seeds, random TransMIL weights) and fake Phần B JSON files stand in for
the real ones; Virchow2 is not loaded (features are given directly). The real bundle is checked by
python -m pathoxag verify-bundle and scripts/check_package_images.py.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
try:
    import pathoxag
except ImportError:  # not installed yet: use the source folder directly
    sys.path.insert(0, str(ROOT / "src"))
    import pathoxag
from pathoxag import bundle as B, contract as K, decision as D
from pathoxag.ensemble import sha256_file

SEEDS = [42, 43]
DIM = 2560
RULE = dict(temperature=1.02, threshold=0.40, delta_logit=1.0, tissue_min=0.05,
            evidence=dict(enabled=False, apply_to="adenoma_predictions", min_verified=1))


def run(*args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, capture_output=True, text=True)


def make_inputs(folder):
    import torch
    from pathoxag.transmil import TransMIL
    rq3, final = folder / "rq3", folder / "final"
    checkpoints = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        run_dir = rq3 / "runs" / f"virchow2_s{seed}"
        run_dir.mkdir(parents=True)
        torch.save(dict(model=TransMIL(2, input_dim=DIM).state_dict(), epoch=2, val_auroc=0.98), run_dir / "best.pt")
        checkpoints[str(seed)] = dict(path=f"runs/virchow2_s{seed}/best.pt", sha256=sha256_file(run_dir / "best.pt"),
                                      epoch=2, best_val_auroc=0.98)
    final.mkdir()
    provenance = dict(repo="paige-ai/Virchow2", revision="a" * 40, pooling="CLS_concat_mean_patch_exclude_4_registers",
                      files_sha256={"config.json": "b" * 64, "model.safetensors": "c" * 64},
                      transform="Compose(Resize(size=224))")
    files = {
        "final_model.json": dict(version="final-v1", encoder="virchow2", aggregator="transmil", seeds=SEEDS,
                                 ensemble="mean_logit_difference", feature_dim=DIM, checkpoints=checkpoints,
                                 features=dict(encoder_provenance=provenance, weights_state_sha256="d" * 64),
                                 manifest_sha256="e" * 64, split_sha256="f" * 64,
                                 ensemble_auroc=dict(val=dict(auroc=0.98), test=dict(auroc=0.97))),
        "decision_rule.json": dict(version="decision-v1", rule=RULE),
        "calibration.json": dict(temperature=RULE["temperature"]),
        "thresholds.json": dict(threshold=RULE["threshold"]),
        "tissue_gate.json": dict(tissue_min=RULE["tissue_min"]),
    }
    for name, value in files.items():
        (final / name).write_text(json.dumps(value), encoding="utf-8")
    return rq3, final


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.folder = Path(cls.tmp.name)
        cls.rq3, cls.final = make_inputs(cls.folder)
        cls.out = cls.folder / "models" / "pathoxag-v1"
        cls.result = run(ROOT / "scripts/build_bundle.py", "--rq3-output", cls.rq3, "--final-dir", cls.final, "--out", cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_build_verify_and_refuse_overwrite(self):
        self.assertEqual(self.result.returncode, 0, self.result.stdout + self.result.stderr)
        self.assertIn("Verify: all files match bundle.json", self.result.stdout)
        bundle = B.load(self.out)
        self.assertEqual(bundle.seeds, SEEDS)
        self.assertEqual(sorted(bundle.manifest["files"]), sorted(
            ["README.md", "calibration.json", "decision_rule.json", "final_model.json", "thresholds.json",
             "tissue_gate.json"] + [f"checkpoints/transmil_s{s}.pt" for s in SEEDS]))
        self.assertFalse(bundle.manifest["encoder"]["included"])
        self.assertFalse(any(name.endswith(".safetensors") for name in bundle.manifest["files"]))
        again = run(ROOT / "scripts/build_bundle.py", "--rq3-output", self.rq3, "--final-dir", self.final, "--out", self.out)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("already exists", again.stdout + again.stderr)
        cli = run("-m", "pathoxag", "verify-bundle", "--bundle", self.out)
        self.assertEqual(cli.returncode, 0, cli.stdout + cli.stderr)
        self.assertIn("all SHA256 OK", cli.stdout)

    def test_altered_or_missing_files_are_detected(self):
        import shutil
        copy = self.folder / "altered"
        shutil.copytree(self.out, copy)
        self.assertEqual(B.check(copy), ([], []))
        (copy / "notes.txt").write_text("x")
        self.assertEqual(B.check(copy), ([], ["notes.txt"]))
        with open(copy / "checkpoints/transmil_s42.pt", "r+b") as f:
            f.seek(100)
            byte = f.read(1)
            f.seek(100)
            f.write(bytes([byte[0] ^ 1]))
        (copy / "thresholds.json").unlink()
        problems, _ = B.check(copy)
        self.assertTrue(any("transmil_s42.pt" in p for p in problems), problems)
        self.assertTrue(any("missing file thresholds.json" in p for p in problems), problems)
        with self.assertRaises(B.BundleError):
            B.load(copy)
        self.assertNotEqual(run("-m", "pathoxag", "verify-bundle", "--bundle", copy).returncode, 0)

    def test_pack(self):
        target = self.folder / "pack" / "pathoxag-v1.zip"
        result = run(ROOT / "scripts/build_bundle.py", "pack", "--out", self.out, "--zip", target,
                     "--rq3-output", self.rq3)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with zipfile.ZipFile(target) as z:
            names = z.namelist()
        self.assertIn("pathoxag-v1/bundle.json", names)
        self.assertIn("pathoxag-v1/checkpoints/transmil_s43.pt", names)
        self.assertIn(sha256_file(target), (target.parent / "pathoxag-v1.zip.sha256").read_text())

    def test_prediction_only_contract(self):
        from PIL import Image
        from pathoxag.predictor import Predictor, safe_case_id
        predictor = Predictor(self.out, load_encoder=False)
        rng = np.random.default_rng(3)
        pixels = rng.integers(0, 256, (1280, 1280, 3), dtype=np.uint8)
        image = self.folder / "roi #1.png"
        Image.fromarray(pixels).save(image)
        features = rng.normal(size=(25, DIM)).astype(np.float32)
        contract, _ = predictor.analyze_bytes(image.read_bytes(), safe_case_id(image.stem), source_name=image.name,
                                              features=features)
        K.validate(contract)
        self.assertEqual(contract["case_id"], "roi__1")
        self.assertEqual(contract["evidence_status"], "not_computed")
        self.assertEqual(contract["model"]["bundle_sha256"], sha256_file(self.out / "bundle.json"))
        self.assertEqual(contract["image"]["sha256"], sha256_file(image))
        logits = predictor.ensemble.logits(features[None])
        self.assertAlmostEqual(contract["prediction"]["logit_ensemble"], float(logits["ensemble"][0]), places=9)
        expected = D.decide(logits["ensemble"][0], contract["quality"]["tissue_fraction"], RULE)
        self.assertEqual(contract["prediction"]["decision"], expected["decision"])
        with self.assertRaises(ValueError):
            predictor.analyze_bytes(image.read_bytes(), "x", features=features[:, :100])


if __name__ == "__main__":
    unittest.main()
