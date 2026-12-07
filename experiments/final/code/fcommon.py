"""Shared helpers for the final-model work (TV1): paths, metadata, features and checkpoints.

Everything here reads the published RQ3 outputs; nothing writes into them.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):  # Windows terminals: never crash on Vietnamese/Greek characters
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
LOCAL_PATHS = HERE / "local_paths.json"  # personal paths, ignored by Git (see local_paths.example.json)
META = REPO / "data/metadata/v2"
RQ3_CODE = REPO / "experiments/rq3/code"
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
SPLITS = ["train", "val", "test"]


# ---------------------------------------------------------------- io helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_jsonable), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def local_paths():
    if LOCAL_PATHS.exists():
        return json.loads(LOCAL_PATHS.read_text(encoding="utf-8"))
    return {}


def save_local_path(key, value):
    paths = local_paths()
    paths[key] = Path(value).resolve().as_posix()
    LOCAL_PATHS.write_text(json.dumps(paths, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {key} = {paths[key]} in {LOCAL_PATHS}")


def default_path(env, key, fallback=None):
    """Command-line option > environment variable > local_paths.json > fallback."""
    if os.environ.get(env):
        return Path(os.environ[env])
    if local_paths().get(key):
        return Path(local_paths()[key])
    return fallback


def parse_args(description, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--rq3-output", type=Path, default=default_path("PATHOXAG_RQ3_ROOT", "rq3_output", REPO / "outputs/rq3"),
                   help="RQ3 output root (contains runs/, features/, config/)")
    p.add_argument("--output", type=Path, default=default_path("PATHOXAG_FINAL_ROOT", "output", REPO / "outputs/final"),
                   help="Where this work writes its results")
    p.add_argument("--data", type=Path, default=default_path("CAMEL_ROOT", "data"),
                   help="CAMEL_dedup image root (patches-0..5); only some steps need it")
    if extra:
        extra(p)
    args = p.parse_args()
    print(f"[paths] rq3={args.rq3_output}  output={args.output}  data={args.data}", flush=True)
    args.rq3_output = args.rq3_output.resolve()
    args.output = args.output.resolve()
    if args.data is not None:
        args.data = args.data.resolve()
    for name in ["data", "experiments", "docs", "tests", "scripts", ".git"]:
        assert not args.output.is_relative_to(REPO / name), "Output overlaps versioned files"
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def require(path, hint):
    if not Path(path).exists():
        raise SystemExit(f"Missing: {path}\n-> {hint}")
    return Path(path)


# ---------------------------------------------------------------- metadata
def verify_metadata():
    expected = load_json(META / "checksums.json")
    for name, digest in expected.items():
        assert sha256(META / name) == digest, f"Canonical metadata changed: {name}"


def rows():
    """All ROIs in the same order as RQ3 (sorted by filename), with a split column."""
    parts = []
    for split in SPLITS:
        df = pd.read_csv(META / f"splits/{split}.csv", dtype={"wsi_id": str})
        df["split"] = split
        parts.append(df)
    return pd.concat(parts).sort_values("filename").reset_index(drop=True)


def tissue_table():
    """Per-ROI tissue statistics from the frozen Otsu survey (patches.csv.gz)."""
    p = pd.read_csv(META / "patches.csv.gz")
    g = p.groupby("roi_id")
    out = pd.DataFrame({
        "tissue": g.tissue_ratio.mean(),
        "background_patches": g.tissue_ratio.apply(lambda s: int((s < 0.10).sum())),
        "otsu_threshold": g.otsu_threshold.first(),
    }).reset_index()
    assert len(out) == 14401
    return out


def patch_tissue(roi_ids):
    """[N, 25] tissue ratio per patch in row-major order, aligned to roi_ids."""
    p = pd.read_csv(META / "patches.csv.gz", usecols=["roi_id", "patch_index", "tissue_ratio"])
    wide = p.pivot(index="roi_id", columns="patch_index", values="tissue_ratio")
    return wide.loc[list(roi_ids), list(range(25))].to_numpy(dtype=np.float32)


# ---------------------------------------------------------------- RQ3 outputs
def rq3_config(rq3_root):
    return load_json(require(Path(rq3_root) / "config/experiment.json",
                             "Point --rq3-output at the RQ3 output folder (outputs/rq3 or the restored archive)."))


def feature_folder(rq3_root, encoder):
    return Path(rq3_root) / "features" / encoder


def feature_record(rq3_root, encoder):
    folder = feature_folder(rq3_root, encoder)
    record = load_json(require(folder / "complete.json",
                               f"Features for {encoder} are missing. Restore them from the RQ3 archive or run "
                               f"'python scripts/run_experiment.py rq3 --action encode' (see README)."))
    assert record["complete"] and not record["benchmark"] and record["roi"] == 14401
    assert record["config_sha256"] == sha256(folder / "config.json"), "Feature config changed"
    return record


def iter_feature_shards(rq3_root, encoder, check_hashes=True):
    """Yield (roi_ids, features[n,25,D]) shard by shard in RQ3 order."""
    import h5py
    folder = feature_folder(rq3_root, encoder)
    record = feature_record(rq3_root, encoder)
    for filename, digest in sorted(record["shards_sha256"].items()):
        path = folder / filename
        if check_hashes:
            assert sha256(path) == digest, f"Shard changed: {path}"
        with h5py.File(path, "r") as h:
            assert h["mask"][:].all()
            yield list(h["roi_id"].asstr()[:]), h["features"][:]


def load_features(rq3_root, encoder, splits=("val", "test"), check_hashes=True):
    """Return {split: (features[n,25,D] float32, DataFrame)} with rows in RQ3 order."""
    meta = rows().set_index("roi_id")
    dim = rq3_config(rq3_root)["encoders"][encoder]["dim"]
    chunks = {s: [] for s in splits}
    ids = {s: [] for s in splits}
    seen = 0
    for roi_ids, x in iter_feature_shards(rq3_root, encoder, check_hashes):
        assert x.shape[1:] == (25, dim) and np.isfinite(x).all()
        split = meta.loc[roi_ids, "split"].to_numpy()
        seen += len(roi_ids)
        for s in splits:
            keep = split == s
            if keep.any():
                chunks[s].append(x[keep].astype(np.float32))
                ids[s].extend(np.asarray(roi_ids)[keep].tolist())
    assert seen == 14401, seen
    out = {}
    for s in splits:
        df = meta.loc[ids[s]].reset_index()
        out[s] = (np.concatenate(chunks[s]), df)
    return out


def run_folder(rq3_root, encoder, seed):
    return Path(rq3_root) / "runs" / f"{encoder}_s{seed}"


# ---------------------------------------------------------------- model
def set_deterministic(seed=42):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def import_transmil():
    if str(RQ3_CODE) not in sys.path:
        sys.path.insert(0, str(RQ3_CODE))
    from transmil_adapted import TransMIL  # noqa: E402  (RQ3 corrected TransMIL, per-bag Nystrom)
    return TransMIL


def load_transmil(rq3_root, encoder, seed, dim, device):
    import torch
    TransMIL = import_transmil()
    path = require(run_folder(rq3_root, encoder, seed) / "best.pt",
                   f"Checkpoint for {encoder} seed {seed} is missing (see README, step 1).")
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = TransMIL(2, input_dim=dim)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, path, state


def logit_difference(model, x, device, batch=256):
    """Adenoma logit minus normal logit, exactly as RQ3 turns TransMIL output into a probability."""
    import torch
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            chunk = torch.from_numpy(np.ascontiguousarray(x[start:start + batch])).to(device)
            logits = model(data=chunk)["logits"].float()
            out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def device_from(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def predictions_path(output, split):
    return Path(output) / "predictions" / f"{split}.csv"


def read_predictions(output, split, need=()):
    path = require(predictions_path(output, split), "Run step 1 first.")
    df = pd.read_csv(path, dtype={"wsi_id": str})
    for column in need:
        assert column in df.columns, f"{path} has no '{column}'; run the earlier steps first."
    return df
