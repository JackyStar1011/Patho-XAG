"""Frozen Virchow2 patch encoder, built exactly as RQ3 built it (experiments/rq3/code/encoders.py).

Virchow2 weights are gated (CC-BY-NC-ND-4.0) and are never stored in this repository or in the
model bundle: download() fetches them into the Hugging Face cache (HF_HOME) with the user's own
access, pinned to the revision used in RQ3. A folder holding config.json and model.safetensors can
be given instead (snapshot_dir, or the PATHOXAG_VIRCHOW2_DIR environment variable).
Virchow2Encoder then checks, against the values RQ3 recorded, the SHA256 of the files, the hash of
the loaded state dict and the image transform, so the features are the ones TransMIL was trained on.

Patch feature = [CLS token, mean of the 256 patch tokens] (the 4 register tokens are skipped),
2 x 1280 = 2560 values, float32, no autocast.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from .ensemble import sha256_file
from .grid import crop_patches

REPO_ID = "paige-ai/Virchow2"
FILES = ("config.json", "model.safetensors")
POOLING = "CLS_concat_mean_patch_exclude_4_registers"
REGISTERS = 4


class EncoderMismatch(RuntimeError):
    """The downloaded or loaded encoder differs from the one RQ3 used."""


def download(revision, cache_dir=None, local_files_only=False):
    """Fetch config.json and model.safetensors at the pinned revision; returns the snapshot folder."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO_ID, revision=revision, allow_patterns=list(FILES),
                                  cache_dir=cache_dir, local_files_only=local_files_only))


def files_sha256(snapshot_dir, names=FILES):
    return {name: sha256_file(Path(snapshot_dir) / name) for name in names if (Path(snapshot_dir) / name).exists()}


def state_sha256(model):
    """Hash of every tensor of the state dict, in order (same as RQ3's weights_state_sha256)."""
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def normalize_transform(text):
    """Compare transforms without whitespace and bracket style (torchvision prints (224, 224) or [224, 224])."""
    return re.sub(r"\s+", "", str(text)).replace("(", "[").replace(")", "]")


def _is_head(key):
    # Classification checkpoints include the unused head
    return key.startswith("head.fc.") or key.startswith("head.weight") or key.startswith("head.bias")


def _copy_safetensors(model, weights):
    """Same result as model.load_state_dict(load_file(weights) minus head, strict=True), one tensor at a time,
    so only one copy of the 2.5 GB weights is in memory."""
    import torch
    from safetensors import safe_open
    own = model.state_dict()  # tensors share storage with the parameters
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if not _is_head(k)]
        missing, unexpected = sorted(set(own) - set(keys)), sorted(set(keys) - set(own))
        if missing or unexpected:
            raise RuntimeError(f"Virchow2 state dict mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
        with torch.no_grad():
            for key in keys:
                tensor = f.get_tensor(key)
                if tensor.shape != own[key].shape:
                    raise RuntimeError(f"Virchow2 {key}: shape {tuple(tensor.shape)} != {tuple(own[key].shape)}")
                own[key].copy_(tensor)


def build(snapshot_dir):
    """Virchow2 model and transform from a snapshot folder, as in RQ3 encoders.create('virchow2')."""
    import timm
    import torch
    from torch import nn
    from timm.data import create_transform, resolve_model_data_config
    from timm.layers import SwiGLUPacked
    snapshot_dir = Path(snapshot_dir)
    hf_cfg = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    kwargs = dict(hf_cfg.get("model_args", {}))
    kwargs["num_classes"] = 0
    kwargs.update(mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
    model = timm.create_model(hf_cfg["architecture"], pretrained=False, **kwargs)
    weights = snapshot_dir / "model.safetensors"
    if weights.exists():
        _copy_safetensors(model, weights)
    else:
        state = torch.load(snapshot_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        model.load_state_dict({k: v for k, v in state.items() if not _is_head(k)}, strict=True)
        del state
    model.pretrained_cfg = hf_cfg["pretrained_cfg"]
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    model.eval().float().requires_grad_(False)
    return model, transform


def pool(tokens):
    """[B, 1 + registers + patches, C] -> [B, 2C]: CLS and mean of patch tokens."""
    import torch
    return torch.cat([tokens[:, 0], tokens[:, 1 + REGISTERS:].mean(1)], dim=-1)


class Virchow2Encoder:
    """Loads Virchow2 once; encode() turns PIL patches into 2560-d features."""

    def __init__(self, revision, expected=None, device="cpu", cache_dir=None, local_files_only=False,
                 snapshot_dir=None, verify=True, batch=8):
        """expected: the bundle's encoder record (files_sha256, weights_state_sha256, transform)."""
        import torch
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False  # RQ3 encoded in true float32
            torch.backends.cudnn.allow_tf32 = False
        self.revision, self.device, self.batch = revision, device, batch
        snapshot_dir = snapshot_dir or os.environ.get("PATHOXAG_VIRCHOW2_DIR")  # e.g. weights mounted into Docker
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else download(revision, cache_dir, local_files_only)
        expected = expected or {}
        problems = []
        if verify and expected.get("files_sha256"):
            actual = files_sha256(self.snapshot_dir, list(expected["files_sha256"]))
            for name, digest in expected["files_sha256"].items():
                if actual.get(name) != digest:
                    problems.append(f"{name}: sha256 {actual.get(name, 'missing')} != {digest}")
        if problems:
            raise EncoderMismatch("Virchow2 files differ from RQ3:\n  " + "\n  ".join(problems))
        self.model, self.transform = build(self.snapshot_dir)
        self.dim = 2 * self.model.embed_dim
        self.weights_state_sha256 = state_sha256(self.model) if verify else None
        if verify and expected.get("weights_state_sha256") and self.weights_state_sha256 != expected["weights_state_sha256"]:
            problems.append(f"state dict hash {self.weights_state_sha256} != {expected['weights_state_sha256']} "
                            "(different timm version?)")
        if verify and expected.get("transform") and \
                normalize_transform(self.transform) != normalize_transform(expected["transform"]):
            problems.append(f"transform {self.transform!r} != {expected['transform']!r}")
        if problems:
            raise EncoderMismatch("Virchow2 differs from RQ3:\n  " + "\n  ".join(problems))
        self.model.to(device)

    @property
    def provenance(self):
        return dict(repo=REPO_ID, revision=self.revision, pooling=POOLING, dim=self.dim, transform=str(self.transform),
                    weights_state_sha256=self.weights_state_sha256)

    def encode(self, patches):
        """List of PIL patches -> float32 [n, dim]."""
        import torch
        parts = []
        with torch.inference_mode():
            for start in range(0, len(patches), self.batch):
                x = torch.stack([self.transform(p) for p in patches[start:start + self.batch]]).to(self.device)
                y = pool(self.model(x)).float()
                if not torch.isfinite(y).all():
                    raise FloatingPointError("non-finite Virchow2 features")
                parts.append(y.cpu().numpy())
        return np.concatenate(parts).astype(np.float32)

    def encode_roi(self, image):
        """1280x1280 ROI -> features [25, dim] in patch order."""
        return self.encode(crop_patches(image))
