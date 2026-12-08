"""TransMIL checkpoints and the 5-seed ensemble.

A checkpoint is RQ3's runs/<encoder>_s<seed>/best.pt: a dict with "model" (state dict),
"epoch" and "val_auroc". The score of one model is the adenoma logit minus the normal logit,
exactly as RQ3 turned TransMIL output into a probability; the ensemble averages these
logit differences over the seeds (config "mean_logit_difference").
"""
import hashlib
import pickle
from pathlib import Path

import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class ChecksumError(RuntimeError):
    """A file does not have the SHA256 recorded for it."""


def load_checkpoint(path, expected_sha256=None):
    """Read a best.pt dict. With expected_sha256 the file is hashed first and must match."""
    import torch
    path = Path(path)
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise ChecksumError(f"{path}: sha256 {actual} != expected {expected_sha256}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        if expected_sha256 is None:
            raise
        # The file is byte-identical to the recorded RQ3 checkpoint, so the full unpickler is safe.
        return torch.load(path, map_location="cpu", weights_only=False)


def load_transmil(path, input_dim, device="cpu", expected_sha256=None):
    """TransMIL(2 classes) with the checkpoint's weights, in eval mode. Returns (model, checkpoint dict)."""
    from .transmil import TransMIL
    state = load_checkpoint(path, expected_sha256)
    model = TransMIL(2, input_dim=input_dim)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    return model, state


def logit_difference(model, features, device="cpu", batch=256):
    """Adenoma logit minus normal logit for features [N, 25, D] (numpy or torch). Returns float64 [N]."""
    import torch
    out = []
    with torch.inference_mode():
        for start in range(0, len(features), batch):
            chunk = features[start:start + batch]
            if not isinstance(chunk, torch.Tensor):
                chunk = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32))
            logits = model(data=chunk.to(device))["logits"].float()
            out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


class Ensemble:
    """Several TransMIL seeds; logits() returns per-seed logit differences and their mean."""

    method = "mean_logit_difference"

    def __init__(self, models, device="cpu"):
        if not models:
            raise ValueError("an ensemble needs at least one model")
        self.models = {int(seed): model for seed, model in sorted(models.items(), key=lambda kv: int(kv[0]))}
        self.device = device

    @property
    def seeds(self):
        return list(self.models)

    @classmethod
    def from_checkpoints(cls, paths, input_dim, device="cpu", expected_sha256=None):
        """paths: {seed: best.pt}; expected_sha256: optional {seed: sha256}."""
        expected = {str(k): v for k, v in (expected_sha256 or {}).items()}
        models = {}
        for seed, path in paths.items():
            if expected_sha256 is not None and str(seed) not in expected:
                raise KeyError(f"no expected sha256 for seed {seed}")
            models[int(seed)] = load_transmil(path, input_dim, device, expected.get(str(seed)))[0]
        return cls(models, device)

    def logits(self, features, batch=256):
        """features [N, 25, D] -> {"per_seed": {seed: [N]}, "ensemble": [N]} (float64)."""
        per_seed = {seed: logit_difference(model, features, self.device, batch) for seed, model in self.models.items()}
        ensemble = np.mean(np.stack(list(per_seed.values())), axis=0)
        return {"per_seed": per_seed, "ensemble": ensemble}
