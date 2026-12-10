"""Evidence Engine: full end-to-end ROI analysis (classification + RQ4 evidence + contract + visuals).

Connects all stages for a 1280x1280 ROI (việc 29):
  25 patches (grid) -> Otsu tissue survey (tissue) -> Virchow2 features (encoder)
  -> 5-seed TransMIL ensemble -> single-patch blur and explanation (X1-X4, deletion/insertion, tau gate)
  -> decision rule of the bundle (evidence gate on, or advisory warning)
  -> Evidence Contract v1 (validated), hierarchical heatmap and evidence patch crops.

The RQ4 settings (tau, winning method, top-k, minimum patch tissue) and the frozen RQ4 protocol (blur sigma,
attention layer, random orders, evidence score weight) come from the model bundle (>= 1.1.0), so the Engine
verifies evidence exactly as RQ4 did. Model weights are frozen; nothing is trained here.
"""
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np

from . import __version__, contract as K, decision as D, evidence as E, grid, tissue as T
from .bundle import Bundle, BundleError, evidence_mode as bundle_evidence_mode, load as load_bundle
from .predictor import safe_case_id
from .transmil import VARIANT

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
ADVISORY_PREFIX = "no_verified_evidence:"


def decode_roi(data):
    """File bytes -> 1280x1280 RGB PIL image. Raises ValueError for unreadable images or a wrong size."""
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            rgb = image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"cannot read image: {exc}") from exc
    return grid.check_roi(rgb)


def list_images(input_dir, recursive=False):
    input_dir = Path(input_dir)
    it = input_dir.rglob("*") if recursive else input_dir.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


class EvidenceEngine:
    """Full Patho-XAG Evidence Engine. Not thread-safe: callers serving requests concurrently must serialise
    analyze calls (the in-patch Grad-CAM registers a hook on the shared Virchow2 model)."""

    def __init__(self, bundle=None, device="cpu", load_encoder=True, cache_dir=None, local_files_only=False,
                 snapshot_dir=None, batch=8):
        self.bundle = bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
        self.device = device
        self.ev_meta = self.bundle.evidence
        if not self.ev_meta:
            raise BundleError("model bundle has no RQ4 evidence settings: the Engine needs bundle >= 1.1.0 "
                              "(pathoxag-v1-1.1.0.zip)")
        self.rule_file = self.bundle.decision_rule
        self.rule_version, self.rule = self.rule_file["version"], self.rule_file["rule"]
        self.evidence_mode = bundle_evidence_mode(self.rule_file)
        self.rq4_cfg = self.ev_meta["config"]
        self.ensemble = self.bundle.ensemble(device)
        self.scorer = E.Scorer(self.ensemble, self.rule["temperature"], self.rule["threshold"])
        self.last_timings = {}
        self.encoder = None
        if load_encoder:
            from .encoder import Virchow2Encoder
            enc = self.bundle.encoder
            self.encoder = Virchow2Encoder(enc["revision"], expected=enc, device=device, cache_dir=cache_dir,
                                           local_files_only=local_files_only, snapshot_dir=snapshot_dir, batch=batch)
            if self.encoder.dim != self.bundle.input_dim:
                raise ValueError(f"encoder gives {self.encoder.dim} features, TransMIL expects {self.bundle.input_dim}")

    # ------------------------------------------------------------ stages
    def _encode(self, patches, encode_fn=None):
        if encode_fn is not None:
            return np.asarray(encode_fn(patches), dtype=np.float32)
        if self.encoder is None:
            raise RuntimeError("EvidenceEngine was created with load_encoder=False and no encode_fn was given")
        return self.encoder.encode(patches)

    def _in_patch_cams(self, patches, features, adenoma, cam_fn=None):
        if cam_fn is not None:
            return cam_fn(patches, features, adenoma)
        if self.encoder is None:
            return None  # patch-level heatmap only
        px = self.rq4_cfg.get("pixel_gradcam", {})
        chunk = px.get("chunk_gpu", 5) if str(self.device).startswith("cuda") else px.get("chunk_cpu", 1)
        return E.virchow2_gradcam(self.encoder, self.scorer, patches, features, adenoma, chunk=int(chunk))

    # ------------------------------------------------------------ one ROI
    def analyze_bytes(self, data, case_id, source_name=None, out_dir=None, features=None, blurred_features=None,
                      include_heatmap=True, save_crops=True, encode_fn=None, cam_fn=None):
        """Analyze one ROI given as file bytes; returns a validated Evidence Contract v1.

        out_dir: when given, writes <out_dir>/<case_id>.json and the assets <out_dir>/<case_id>/heatmap.png and
        E1.png ... (crop_uri / heatmap_uri are relative to out_dir). Without out_dir no asset is computed.
        Timings of the stages (seconds) are left in self.last_timings."""
        t = {}
        started = time.perf_counter()
        safe_id = safe_case_id(case_id)
        roi = decode_roi(data)
        tissue_fraction, ratios, otsu = T.roi_tissue(roi)
        patches = grid.crop_patches(roi)
        t["tissue"] = time.perf_counter() - started

        mark = time.perf_counter()
        features = self._encode(patches, encode_fn) if features is None else np.asarray(features, np.float32)
        t["encode"] = time.perf_counter() - mark

        blur = self.rq4_cfg.get("blur", {})
        mark = time.perf_counter()
        if blurred_features is None:
            blurred = E.blur_patches(patches, sigma=float(blur.get("sigma_px", 10)), device=self.device,
                                     truncate=float(blur.get("truncate", 3.0)))
            blurred_features = self._encode(blurred, encode_fn)
        else:
            blurred_features = np.asarray(blurred_features, np.float32)
        t["encode_blurred"] = time.perf_counter() - mark

        faith_cfg = self.rq4_cfg.get("faithfulness", {})
        mark = time.perf_counter()
        result = E.explain(self.scorer, features, blurred_features, safe_id,
                           attention_layer=int(self.rq4_cfg.get("methods", {}).get("X1", {}).get("transmil_layer", 2)),
                           random_orders=int(faith_cfg.get("random_orders", 10)),
                           seed=int(faith_cfg.get("random_seed", 42)))
        items, maps, faith = E.contract_blocks(
            result, self.ev_meta["winner"], float(self.ev_meta["tau"]), ratios, k=int(self.ev_meta["top_k"]),
            min_patch_tissue=float(self.ev_meta["min_patch_tissue"]),
            weight=float(self.rq4_cfg.get("evidence_score", {}).get("weight_score", 0.5)))
        t["evidence"] = time.perf_counter() - mark

        out_path = Path(out_dir) if out_dir is not None else None
        asset_dir = out_path / safe_id if out_path is not None else None
        mark = time.perf_counter()
        if asset_dir is not None and (save_crops or include_heatmap):
            asset_dir.mkdir(parents=True, exist_ok=True)
        if asset_dir is not None and save_crops:
            for item in items:
                name = f"{item['evidence_id']}.png"
                patches[item["patch_index"]].save(asset_dir / name)
                item["crop_uri"] = f"{safe_id}/{name}"
        if asset_dir is not None and include_heatmap:
            cams = self._in_patch_cams(patches, features, result["predicted_adenoma"], cam_fn=cam_fn)
            E.overlay(roi, E.hierarchical_map(maps["patch_scores"], cams)).save(asset_dir / "heatmap.png")
            maps["heatmap_uri"] = f"{safe_id}/heatmap.png"
        t["assets"] = time.perf_counter() - mark

        n_verified = sum(1 for item in items if item["verified"])
        per_seed = {str(seed): float(z) for seed, z in zip(self.scorer.seeds, result["z_seed"])}
        z_ens = float(np.mean(result["z_seed"]))
        dec = D.decide(z_ens, tissue_fraction, self.rule, n_verified=n_verified)
        prediction = dict(label=dec["label"], prob_raw=dec["prob_raw"], prob_calibrated=dec["prob_calibrated"],
                          uncertainty=dec["uncertainty"], decision=dec["decision"],
                          abstain_reason=dec["abstain_reason"], margin_logit=dec["margin_logit"],
                          logit_ensemble=z_ens, logits_per_seed=per_seed)
        warnings = []
        if self.evidence_mode == "advisory" and dec["decision"] == "accept" and dec["label"] == "adenoma" \
                and n_verified < int(self.rule["evidence"].get("min_verified", 1)):
            warnings.append(f"{ADVISORY_PREFIX} accepted adenoma with {n_verified} verified evidence patch(es) "
                            f"(tau {float(self.ev_meta['tau']):.4f}); RQ4 evidence is advisory in "
                            f"{self.rule_version}, review recommended")

        manifest, enc = self.bundle.manifest, self.bundle.encoder
        contract = K.assemble(
            case_id=safe_id,
            image=dict(width=roi.size[0], height=roi.size[1], mode="RGB", sha256=hashlib.sha256(data).hexdigest(),
                       mpp=None, stain_norm="none", source_name=source_name),
            model=dict(name=manifest["name"], version=manifest["model_version"], bundle_sha256=self.bundle.sha256,
                       encoder=dict(name="virchow2", repo=enc["repo"], revision=enc["revision"],
                                    weights_sha256=enc["files_sha256"]["model.safetensors"], frozen=True,
                                    dim=self.bundle.input_dim),
                       aggregator=dict(name="transmil", variant=VARIANT),
                       ensemble=dict(method=self.ensemble.method, seeds=self.ensemble.seeds),
                       checkpoints_sha256=self.bundle.checkpoints_sha256),
            quality=dict(method=T.METHOD, tissue_fraction=tissue_fraction, patch_tissue=ratios, otsu_threshold=otsu),
            prediction=prediction,
            decision_rule=dict(version=self.rule_version, temperature=self.rule["temperature"],
                               threshold=self.rule["threshold"], delta_logit=self.rule["delta_logit"],
                               tissue_min=self.rule["tissue_min"],
                               evidence_gate=dict(enabled=bool(self.rule["evidence"].get("enabled")),
                                                  apply_to=self.rule["evidence"]["apply_to"],
                                                  min_verified=int(self.rule["evidence"]["min_verified"]))),
            evidence=items, maps=maps, faithfulness=faith,
            provenance=dict(created_at=K.now_utc(), package_version=__version__,
                            preprocessing_version=grid.PREPROCESSING_VERSION,
                            manifest_sha256=manifest["data"]["manifest_sha256"],
                            split_sha256=manifest["data"]["split_sha256"],
                            device="cuda" if str(self.device).startswith("cuda") else "cpu",
                            seconds=round(time.perf_counter() - started, 3)),
            warnings=warnings)
        K.validate(contract)
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / f"{safe_id}.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
        t["total"] = time.perf_counter() - started
        self.last_timings = {k: round(v, 3) for k, v in t.items()}
        return contract

    def analyze(self, path, case_id=None, out_dir=None, **kwargs):
        """Analyze one ROI image file; returns a validated Evidence Contract v1."""
        path = Path(path)
        return self.analyze_bytes(path.read_bytes(), case_id or path.stem, source_name=path.name,
                                  out_dir=out_dir, **kwargs)

    # ------------------------------------------------------------ many ROIs
    def iter_batch(self, input_dir, out_dir=None, recursive=False, skip_existing=False, **kwargs):
        """Analyze every image of a folder, one at a time. Yields (path, contract or None, error or None, timings).
        A failing image is reported and skipped, never stops the batch; with skip_existing an image whose
        <out_dir>/<case_id>.json already exists is skipped (resume an interrupted run)."""
        for path in list_images(input_dir, recursive):
            if skip_existing and out_dir is not None and (Path(out_dir) / f"{safe_case_id(path.stem)}.json").exists():
                continue
            try:
                contract = self.analyze(path, out_dir=out_dir, **kwargs)
                yield path, contract, None, dict(self.last_timings)
            except Exception as exc:  # noqa: BLE001 - one bad image must not stop a 2,185-ROI run
                yield path, None, f"{type(exc).__name__}: {exc}", {}

    def analyze_batch(self, input_dir, out_dir=None, recursive=False, **kwargs):
        """Analyze all images of a folder; returns the contracts and raises on the first failing image."""
        return [self.analyze(p, out_dir=out_dir, **kwargs) for p in list_images(input_dir, recursive)]
