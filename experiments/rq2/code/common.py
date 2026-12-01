import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("PATHOXAG_ROOT", Path(__file__).resolve().parents[3] / "outputs/rq2"))
SEEDS = [42, 43, 44, 45, 46]
SETTINGS = json.loads((ROOT / "config/experiment.json").read_text())


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def status(name, **values):
    save_json(ROOT / "logs" / (name + ".json"), dict(updated=time.time(), **values))


def rows():
    parts = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(ROOT / "artifacts/splits" / (split + ".csv"),
                         dtype={"wsi_id": str, "roi_id": str})
        df["split"] = split
        parts.append(df)
    return pd.concat(parts, ignore_index=True).sort_values("filename").reset_index(drop=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def validate_metadata():
    df = rows()
    manifest = pd.read_csv(ROOT / "artifacts/manifest.csv", dtype={"wsi_id": str})
    assert set(df.roi_id) == set(manifest.roi_id)
    assert len(df) == len(manifest) == 14401
    assert df.roi_id.is_unique and df.pixel_sha256.is_unique
    assert df.groupby("wsi_id")["split"].nunique().max() == 1
    assert df.groupby("pixel_sha256")["split"].nunique().max() == 1
    assert (df.width == 1280).all() and (df.height == 1280).all()
    assert df.label.isin([0, 1]).all()
    for split in ["train", "val", "test"]:
        assert df[df.split == split].label.nunique() == 2
    report = {"rows": len(df), "wsi": df.wsi_id.nunique(),
              "split_counts": df.groupby("split").size().to_dict(),
              "label_counts": df.groupby(["split", "label"]).size().to_string(),
              "wsi_disjoint": True, "pixel_hash_disjoint": True,
              "hashes": {str(p.relative_to(ROOT / "artifacts")): digest(p)
                         for p in (ROOT / "artifacts").rglob("*.csv")},
              "frozen_split_sha256": digest(ROOT / "artifacts/splits/frozen.json")}
    save_json(ROOT / "runs/data_validation.json", report)
    return df


def image_tensor(image):
    x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
    return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def tiles(image):
    return [image.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256))
            for r in range(5) for c in range(5)]


def coordinates():
    return np.array([[r, c, c * 256, r * 256] for r in range(5) for c in range(5)], dtype=np.int32)

DATA_ROOT = Path(os.environ.get("CAMEL_ROOT", ROOT / "data")).resolve()
FEATURE_ROOT = Path(os.environ.get("PATHOXAG_RQ1_ROOT", ROOT)).resolve() / "artifacts/encode"
