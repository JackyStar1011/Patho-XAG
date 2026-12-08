"""Tests for pathoxag.evidence (việc 21): CPU only, synthetic features, tiny TransMIL and a tiny ViT with
Virchow2's layout. The real-data trial is experiments/rq4/code/run_all.py --smoke."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
try:
    import pathoxag
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))
    import pathoxag
from pathoxag import contract as K, decision as D, evidence as E, grid

DIM = 32
RULE = json.loads((ROOT / "docs/reports/final/decision_rule.json").read_text(encoding="utf-8"))["rule"]


def make_ensemble(folder, dim=DIM, seeds=(42, 43, 44), scale=8.0):
    """Small TransMIL seeds in RQ3 checkpoint format; _fc2 scaled so predictions are confident."""
    import torch
    from pathoxag.ensemble import Ensemble
    from pathoxag.transmil import TransMIL
    paths = {}
    for seed in seeds:
        torch.manual_seed(seed)
        model = TransMIL(2, input_dim=dim)
        with torch.no_grad():
            model._fc2.weight.mul_(scale)
        paths[seed] = Path(folder) / f"s{seed}.pt"
        torch.save(dict(model=model.state_dict(), epoch=1, val_auroc=0.9), paths[seed])
    return Ensemble.from_checkpoints(paths, dim)


def features(seed, n=25, dim=DIM):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, dim)).astype(np.float32)
    b = (f * 0.2 + rng.normal(scale=0.1, size=f.shape)).astype(np.float32)  # "blurred": weaker signal
    return f, b


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.ensemble = make_ensemble(cls.tmp.name)
        cls.scorer = E.Scorer(cls.ensemble, RULE["temperature"], RULE["threshold"])
        cls.f, cls.b = features(0)
        cls.result = E.explain(cls.scorer, cls.f, cls.b, "image_test_roi", random_orders=10, seed=42)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rewritten_forward_reproduces_transmil(self):
        import torch
        x = torch.from_numpy(np.stack([self.f, self.b]))
        for model in self.scorer.models:
            with torch.no_grad():
                expected = model(data=x)["logits"]
                for layer in (None, 1, 2):
                    h, side = E._tokens(model, x)
                    logits, attn = E._forward_from_tokens(model, h, side, layer)
                    self.assertLess(float((logits - expected).abs().max()), 1e-5)
                    if layer:
                        self.assertEqual(tuple(attn.shape), (2, 25))

    def test_attention_and_gradcam_are_normalised_per_seed(self):
        for name in ["X1", "X2", "X3"]:
            per_seed = self.result["per_seed"][name]
            self.assertEqual(per_seed.shape, (3, 25))
            self.assertTrue((per_seed >= 0).all())
            np.testing.assert_allclose(per_seed.sum(axis=1)[per_seed.sum(axis=1) > 0], 1, atol=1e-9)
        np.testing.assert_allclose(self.result["scores"]["X1"], self.result["per_seed"]["X1"].mean(0))

    def test_model_weights_are_never_changed_or_given_gradients(self):
        before = [copy.deepcopy(m.state_dict()) for m in self.scorer.models]
        E.explain(self.scorer, self.f, self.b, "again")
        for model, state in zip(self.scorer.models, before):
            for name, p in model.named_parameters():
                self.assertIsNone(p.grad, name)
                self.assertFalse(p.requires_grad, name)
                self.assertTrue(bool((p.detach() == state[name]).all()), name)

    def test_curve_end_points_and_x4(self):
        r = self.result
        for curves in list(r["curves"].values()) + [dict(deletion=r["random_curves"]["deletion"][i],
                                                          insertion=r["random_curves"]["insertion"][i]) for i in range(10)]:
            # same bags run in batches of another size: float32 rounding differs by ~1e-7 (CPU/BLAS dependent)
            self.assertEqual(len(curves["deletion"]), 26)
            self.assertAlmostEqual(curves["deletion"][0], r["p_predicted"], delta=1e-6)
            self.assertAlmostEqual(curves["deletion"][-1], r["p_all_blurred"], delta=1e-6)
            self.assertAlmostEqual(curves["insertion"][0], r["p_all_blurred"], delta=1e-6)
            self.assertAlmostEqual(curves["insertion"][-1], r["p_predicted"], delta=1e-6)
        # X4 = drop of P(predicted class) when only patch i is blurred, computed here independently (other batch)
        z = self.scorer.seed_logits(np.stack([E.replace_rows(self.f, self.b, [i]) for i in range(25)])).mean(0)
        p = 1 / (1 + np.exp(-z / RULE["temperature"]))
        pc = p if r["predicted_adenoma"] else 1 - p
        np.testing.assert_allclose(r["scores"]["X4"], r["p_predicted"] - pc, rtol=0, atol=1e-6)
        self.assertEqual(r["predicted_adenoma"], r["prob_calibrated"] >= RULE["threshold"])
        # deletion in X4 order starts with the patch whose single blur hurts most
        self.assertEqual(int(np.argmax(r["delta_p"])), int(r["orders"]["X4"][0]))

    def test_auc_and_aopc(self):
        self.assertAlmostEqual(E.auc(np.ones(26)), 1.0)
        self.assertAlmostEqual(E.auc(np.linspace(1, 0, 26)), 0.5)
        self.assertAlmostEqual(E.aopc(np.linspace(1, 0, 26), 5), np.mean(np.arange(6) / 25))
        f = E.faithfulness(self.result, "X1", 5)
        self.assertTrue(0 <= f["deletion_auc"] <= 1 and 0 <= f["random_deletion_auc"] <= 1)

    def test_random_orders_depend_only_on_roi_and_seed(self):
        again = E.explain(self.scorer, self.f, self.b, "image_test_roi")
        other = E.explain(self.scorer, self.f, self.b, "image_other_roi")
        np.testing.assert_array_equal(again["random_orders"], self.result["random_orders"])
        self.assertFalse(np.array_equal(other["random_orders"], self.result["random_orders"]))
        for order in self.result["random_orders"]:
            self.assertEqual(sorted(order), list(range(25)))
        np.testing.assert_allclose(again["curves"]["X2"]["deletion"], self.result["curves"]["X2"]["deletion"])

    def test_gate_skips_background_patches(self):
        scores = np.linspace(1, 0, 25)
        dp = np.full(25, 0.2)
        dp[2] = 0.0
        tissue = np.ones(25)
        tissue[[0, 1]] = 0.05  # two best-scoring patches are background
        top, verified, n = E.verify(scores, dp, tissue, tau=0.1, k=5, min_patch_tissue=0.10)
        self.assertEqual(top, [2, 3, 4, 5, 6])
        self.assertEqual(verified, [False, True, True, True, True])
        self.assertEqual(n, 4)
        es = E.evidence_scores(scores, dp, top, tau=0.1)
        self.assertTrue(all(0 <= v <= 1 for v in es))
        self.assertAlmostEqual(es[1], 0.5 * scores[3] / scores.max() + 0.5 * 1.0)

    def test_tau_ignores_background_and_weights_rois_equally(self):
        dp = [np.full(25, 0.3), np.full(25, 0.1)]
        tissue = [np.ones(25), np.ones(25)]
        dp[1][:5] = 9.0
        tissue[1][:5] = 0.0  # never drawn
        tau, n = E.tau_from(dp, tissue, percentile=95, draws_per_roi=20, seed=1)
        self.assertEqual(n, 40)
        self.assertAlmostEqual(tau, 0.3)
        tau50, _ = E.tau_from(dp, tissue, percentile=25, draws_per_roi=20, seed=1)
        self.assertAlmostEqual(tau50, 0.1)

    def contract_with(self, gate_enabled, tau):
        base = json.loads((Path(pathoxag.__file__).parent / "schemas/examples/accept_adenoma.json").read_text("utf-8"))
        tissue = np.full(25, 0.8)
        tissue[0] = 0.0
        items, maps, faith = E.contract_blocks(self.result, "X2", tau, tissue, crop_uri=lambda i: f"crops/p{i:02d}.png")
        c = copy.deepcopy(base)
        c.update(evidence=items, maps=maps, faithfulness=faith, evidence_status="computed")
        c["quality"]["patch_tissue"] = [float(t) for t in tissue]
        c["quality"]["tissue_fraction"] = float(np.mean(tissue))
        c["decision_rule"]["evidence_gate"]["enabled"] = gate_enabled
        n = sum(e["verified"] for e in items) if gate_enabled else None
        rule = dict(RULE, evidence=dict(c["decision_rule"]["evidence_gate"]))
        d = D.decide(c["prediction"]["logit_ensemble"], c["quality"]["tissue_fraction"], rule, n)
        c["prediction"]["decision"], c["prediction"]["abstain_reason"] = d["decision"], d["abstain_reason"]
        return c, items

    def test_contract_blocks_pass_validation(self):
        for gate in (False, True):
            for tau in (0.0, 0.05, -0.2):
                c, items = self.contract_with(gate, tau)
                K.validate(c)
                self.assertEqual(len(items), 5)
                self.assertNotIn(0, [e["patch_index"] for e in items])  # background patch never listed
                self.assertGreaterEqual(c["faithfulness"]["tau"], 0)
        c, _ = self.contract_with(True, 1.0)  # nothing verified -> adenoma prediction abstains
        if c["prediction"]["label"] == "adenoma" and c["prediction"]["abstain_reason"] != "uncertain":
            self.assertEqual(c["prediction"]["abstain_reason"], "no_verified_evidence")
        K.validate(c)

    def test_blur(self):
        from PIL import Image
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        patch = Image.fromarray(pixels)
        np.testing.assert_array_equal(np.asarray(E.blur_patch(patch, 0)), pixels)
        flat = Image.fromarray(np.full((256, 256, 3), 77, np.uint8))
        np.testing.assert_array_equal(np.asarray(E.blur_patch(flat, 10)), 77)
        blurred = np.asarray(E.blur_patch(patch, 10)).astype(int)
        self.assertLess(blurred.std(), pixels.std() / 5)
        k = E.gaussian_kernel(10)
        self.assertEqual(len(k), 61)
        self.assertAlmostEqual(k.sum(), 1.0)
        if importlib.util.find_spec("scipy"):
            from scipy.ndimage import gaussian_filter
            ref = np.rint(gaussian_filter(pixels.astype(np.float64), (10, 10, 0), mode="mirror", truncate=3.0))
            self.assertLessEqual(np.abs(blurred - ref).max(), 1)  # float32 vs float64 rounding only

    def test_hierarchical_map_and_overlay(self):
        from PIL import Image
        scores = np.zeros(25)
        scores[7] = 2.0
        scores[8] = 1.0
        cams = np.zeros((25, 16, 16))
        cams[7, 8, 8] = 1.0
        heat = E.hierarchical_map(scores, cams)
        self.assertEqual(heat.shape, (1280, 1280))
        self.assertTrue(0.5 < float(heat.max()) <= 1.0)
        self.assertEqual(int(np.argmax(heat) // 1280) // 256, 1)  # peak inside patch 7 (row 1)
        x1, y1, x2, y2 = grid.patch_box(8)
        np.testing.assert_allclose(heat[y1:y2, x1:x2], 0.5)  # flat in-patch map -> patch score only
        self.assertEqual(float(heat[:256, :256].max()), 0.0)
        img = E.overlay(Image.new("RGB", (1280, 1280), "white"), heat)
        self.assertEqual(img.size, (1280, 1280))


@unittest.skipUnless(importlib.util.find_spec("timm") and importlib.util.find_spec("safetensors"),
                     "timm/safetensors not installed")
class InPatchGradCamTests(unittest.TestCase):
    def test_gradcam_through_vit_with_registers(self):
        import torch
        from pathoxag.encoder import Virchow2Encoder
        from test_package import EncoderTests, random_roi
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            EncoderTests("test_features_match_rq3_recipe_and_checks_fire").make_snapshot(Path(d))
            enc = Virchow2Encoder("test-revision", snapshot_dir=Path(d), batch=5)
            patches = grid.crop_patches(random_roi(2))
            feats = enc.encode(patches)
            ens = make_ensemble(d, dim=enc.dim, seeds=(42, 43))
            scorer = E.Scorer(ens, RULE["temperature"], RULE["threshold"])
            before = {k: v.clone() for k, v in enc.model.state_dict().items()}
            cams = E.virchow2_gradcam(enc, scorer, patches, feats, adenoma=True, chunk=5)
            self.assertEqual(cams.shape, (25, 14, 14))  # 224 / 16 for the tiny ViT (16 x 16 for Virchow2)
            self.assertTrue(np.isfinite(cams).all() and (cams >= 0).all())
            for name, p in enc.model.named_parameters():
                self.assertIsNone(p.grad, name)
                self.assertTrue(bool((p.detach() == before[name]).all()), name)
            np.testing.assert_allclose(enc.encode(patches), feats, atol=1e-6)  # hook removed, model unchanged
            self.assertEqual(len(enc.model.blocks[-1]._forward_hooks), 0)
            one = E.virchow2_gradcam(enc, scorer, patches[:2], feats, adenoma=False, chunk=1)
            self.assertEqual(one.shape, (2, 14, 14))


if __name__ == "__main__":
    unittest.main()
