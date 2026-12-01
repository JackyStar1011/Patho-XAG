import hashlib
import json
import platform
import subprocess

import h5py
import mlflow
import numpy as np
import PIL
import torch
import torchvision
from torchvision.models import resnet50, ResNet50_Weights

from common import ROOT, SETTINGS, digest, save_json, validate_metadata


def prepare():
    df = validate_metadata()
    for folder in ["artifacts/encode", "runs", "logs", "reports", "cache"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    parameter_hashes = {k: hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()
                        for k, v in model.state_dict().items()}
    fingerprint = hashlib.sha256(json.dumps(parameter_hashes, sort_keys=True).encode()).hexdigest()
    assert fingerprint == "a1c0d06e2f6d1daaceaf125321d27e8acfa117010ca9bbb25e58e86f3d24adec", "Unexpected pretrained weights"
    environment = dict(python=platform.python_version(), torch=torch.__version__,
                       torchvision=torchvision.__version__, numpy=np.__version__,
                       h5py=h5py.__version__, pillow=PIL.__version__,
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                       checkpoint_state_sha256=fingerprint)
    save_json(ROOT / "runs/environment.json", environment)
    save_json(ROOT / "runs/code_sha256.json", {p.name: digest(p) for p in (ROOT / "code").glob("*.py")})
    (ROOT / "runs/pip_freeze.txt").write_text(subprocess.check_output([__import__("sys").executable, "-m", "pip", "freeze"]).decode())
    config = dict(settings=SETTINGS, environment=environment,
                  metadata_hashes={"manifest": digest(ROOT / "artifacts/manifest.csv"),
                                   "frozen_split": digest(ROOT / "artifacts/splits/frozen.json"),
                                   "patches": digest(ROOT / "artifacts/patches.csv")},
                  mask="all_true", feature_dtype="float32", amp=False, patch_batch_size=16)
    path = ROOT / "artifacts/encode/config.json"
    if path.exists():
        assert json.loads(path.read_text()) == config, "Cache configuration changed; use a new output root"
    else:
        save_json(path, config)
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("Patho-XAG-RQ1")
    print("PREPARED", len(df), "ROI", fingerprint, flush=True)


if __name__ == "__main__":
    prepare()
