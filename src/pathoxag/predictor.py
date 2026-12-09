"""Image -> prediction-only Evidence Contract, with the model bundle and Virchow2.

This is the classification half of the Evidence Engine: image checks, tissue survey, Virchow2
features, 5-seed TransMIL ensemble, decision rule, contract. The evidence half (RQ4) is added
in Phần H; until then contracts have evidence_status "not_computed".

A prediction-only contract never applies the evidence gate, even when the bundle's decision rule has
it on (bundle 1.1.0, after Phần G): no evidence was computed, so the contract records the rule it
really applied (evidence_gate.enabled = false) and says so in warnings. The full Engine applies the
gate with the verified evidence of RQ4.
"""
import hashlib
import io
from pathlib import Path
import re
import time

import numpy as np

from . import __version__, contract as K, decision as D, grid, tissue as T
from .bundle import Bundle, load as load_bundle
from .transmil import VARIANT


def safe_case_id(text):
    """A case_id the contract accepts: letters, digits, '_', '.', '-' (max 128), starting alphanumeric."""
    text = re.sub(r"[^A-Za-z0-9_.-]", "_", str(text)).lstrip("_.-")[:128]
    return text or "case"


class Predictor:
    def __init__(self, bundle=None, device="cpu", load_encoder=True, cache_dir=None, local_files_only=False,
                 snapshot_dir=None, batch=8):
        self.bundle = bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
        self.device = device
        rule_file = self.bundle.decision_rule
        self.rule_version, self.rule = rule_file["version"], rule_file["rule"]
        self.evidence_mode = rule_file.get("evidence_mode")
        # rule applied without evidence (prediction only): the bundle rule with the evidence gate off
        self.prediction_only_rule = dict(self.rule, evidence=dict(self.rule["evidence"], enabled=False))
        self.ensemble = self.bundle.ensemble(device)
        self.encoder = None
        if load_encoder:
            from .encoder import Virchow2Encoder
            enc = self.bundle.encoder
            self.encoder = Virchow2Encoder(enc["revision"], expected=enc, device=device, cache_dir=cache_dir,
                                           local_files_only=local_files_only, snapshot_dir=snapshot_dir, batch=batch)
            if self.encoder.dim != self.bundle.input_dim:
                raise ValueError(f"encoder gives {self.encoder.dim} features, TransMIL expects {self.bundle.input_dim}")

    def logits(self, features):
        """features [25, D] -> (logits_per_seed {seed: float}, logit_ensemble)."""
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (grid.N_PATCHES, self.bundle.input_dim):
            raise ValueError(f"features must be [{grid.N_PATCHES}, {self.bundle.input_dim}], got {list(features.shape)}")
        out = self.ensemble.logits(features[None])
        per_seed = {str(seed): float(z[0]) for seed, z in out["per_seed"].items()}
        return per_seed, float(out["ensemble"][0])

    def analyze_bytes(self, data, case_id, source_name=None, features=None):
        """Contract and features for one ROI given as file bytes. features: skip Virchow2 and use these."""
        from PIL import Image
        started = time.perf_counter()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            roi = grid.check_roi(image.convert("RGB"))
        tissue_fraction, ratios, threshold = T.roi_tissue(roi)
        if features is None:
            if self.encoder is None:
                raise RuntimeError("Predictor was created with load_encoder=False")
            features = self.encoder.encode_roi(roi)
        per_seed, z = self.logits(features)
        rule = self.prediction_only_rule
        out = D.decide(z, tissue_fraction, rule)
        prediction = dict(label=out["label"], prob_raw=out["prob_raw"], prob_calibrated=out["prob_calibrated"],
                          uncertainty=out["uncertainty"], decision=out["decision"],
                          abstain_reason=out["abstain_reason"], margin_logit=out["margin_logit"],
                          logit_ensemble=z, logits_per_seed=per_seed)
        manifest, enc = self.bundle.manifest, self.bundle.encoder
        warnings = []
        if self.rule["evidence"].get("enabled"):
            warnings.append(f"prediction only: evidence was not computed, so the evidence gate of {self.rule_version} "
                            "was not applied; an adenoma accepted here may be abstained (no_verified_evidence) by "
                            "the full Engine")
        elif self.evidence_mode == "advisory":
            warnings.append(f"prediction only: evidence was not computed; in {self.rule_version} RQ4 evidence is advisory "
                            "(the full Engine flags an adenoma without verified evidence but never abstains for it)")
        else:
            warnings.append("evidence gate disabled: decision uses tissue and uncertainty only (RQ4 pending)")
        contract = K.assemble(
            case_id=safe_case_id(case_id),
            image=dict(width=roi.size[0], height=roi.size[1], mode="RGB", sha256=hashlib.sha256(data).hexdigest(),
                       mpp=None, stain_norm="none", source_name=source_name),
            model=dict(name=manifest["name"], version=manifest["model_version"], bundle_sha256=self.bundle.sha256,
                       encoder=dict(name="virchow2", repo=enc["repo"], revision=enc["revision"],
                                    weights_sha256=enc["files_sha256"]["model.safetensors"], frozen=True,
                                    dim=self.bundle.input_dim),
                       aggregator=dict(name="transmil", variant=VARIANT),
                       ensemble=dict(method=self.ensemble.method, seeds=self.ensemble.seeds),
                       checkpoints_sha256=self.bundle.checkpoints_sha256),
            quality=dict(method=T.METHOD, tissue_fraction=tissue_fraction, patch_tissue=ratios, otsu_threshold=threshold),
            prediction=prediction,
            decision_rule=dict(version=self.rule_version, temperature=rule["temperature"], threshold=rule["threshold"],
                               delta_logit=rule["delta_logit"], tissue_min=rule["tissue_min"],
                               evidence_gate=dict(enabled=bool(rule["evidence"].get("enabled")),
                                                  apply_to=rule["evidence"]["apply_to"],
                                                  min_verified=int(rule["evidence"]["min_verified"]))),
            provenance=dict(created_at=K.now_utc(), package_version=__version__,
                            preprocessing_version=grid.PREPROCESSING_VERSION,
                            manifest_sha256=manifest["data"]["manifest_sha256"],
                            split_sha256=manifest["data"]["split_sha256"],
                            device="cuda" if str(self.device).startswith("cuda") else "cpu",
                            seconds=round(time.perf_counter() - started, 3)),
            warnings=warnings)
        return K.validate(contract), np.asarray(features)

    def analyze(self, path, case_id=None):
        """Prediction-only contract for an image file (validated before it is returned)."""
        path = Path(path)
        return self.analyze_bytes(path.read_bytes(), case_id or path.stem, source_name=path.name)[0]
