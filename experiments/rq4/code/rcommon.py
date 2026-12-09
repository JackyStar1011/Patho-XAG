"""Shared helpers for RQ4: config, paths, ROI lists, cached features, per-ROI result files, logging.

Paths come from experiments/final/local_paths.json (same file as Phần B): rq3_output (RQ3 features), data
(CAMEL_dedup images). Phần B results are read from docs/reports/final. Outputs go to outputs/rq4/<run>/.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments/final/code"))
import fcommon as C  # noqa: E402  (paths, metadata, feature shards, json helpers)

CONFIG_PATH = HERE / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
REFERENCE = REPO / "docs/reports/final"
SPLITS = ("val", "test")
VERSION = CONFIG["version"]


def config_hash():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def parse_args(doc, extra=None):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="4 ROI trial run (2 val + 2 test); writes outputs/rq4/smoke")
    p.add_argument("--run", default=None, help="run name under outputs/rq4 (default: smoke or full)")
    p.add_argument("--rq3-output", type=Path, default=C.default_path("PATHOXAG_RQ3_ROOT", "rq3_output", REPO / "outputs/rq3"))
    p.add_argument("--data", type=Path, default=C.default_path("CAMEL_ROOT", "data"))
    p.add_argument("--output-root", type=Path, default=Path(os.environ.get("PATHOXAG_RQ4_ROOT", REPO / "outputs/rq4")))
    p.add_argument("--bundle", type=Path, default=REPO / CONFIG["model"]["bundle"])
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    if extra:
        extra(p)
    args = p.parse_args()
    args.run = args.run or ("smoke" if args.smoke else "full")
    args.rq3_output, args.output_root, args.bundle = (x.resolve() for x in (args.rq3_output, args.output_root, args.bundle))
    args.data = args.data.resolve() if args.data else None
    args.run_dir = (args.output_root / args.run).resolve()
    for name in ["data", "experiments", "docs", "tests", "scripts", "src", ".git"]:
        assert not args.run_dir.is_relative_to(REPO / name), "Output overlaps versioned files"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[rq4 {VERSION}] run={args.run}  device={args.device}  out={args.run_dir}", flush=True)
    print(f"[paths] rq3={args.rq3_output}  data={args.data}  bundle={args.bundle}", flush=True)
    return args


class Log:
    """Print and append to <run>/progress.log (no secrets are ever passed here)."""

    def __init__(self, run_dir, stage):
        self.path, self.stage = Path(run_dir) / "progress.log", stage

    def __call__(self, message):
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [{self.stage}] {message}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class Progress:
    def __init__(self, log, total, every=10):
        self.log, self.total, self.every, self.done, self.start = log, total, every, 0, time.perf_counter()

    def step(self, skipped=False):
        self.done += 1
        if self.done % self.every == 0 or self.done == self.total:
            spent = time.perf_counter() - self.start
            rate = spent / self.done
            self.log(f"{self.done}/{self.total} ROI, {rate:.1f} s/ROI, about {rate * (self.total - self.done) / 60:.0f} min left")


# ---------------------------------------------------------------- reference data (Phần B)
def decisions(split):
    """Phần B decisions as RQ4 rq4-v1 used them: the decision rule without the evidence gate.

    From Phần G on, docs/reports/final/decisions has the evidence gate on. The gate is the last check and only
    turns accepted adenoma predictions into abstain (no_verified_evidence), so those rows are put back to
    accept here: ROI lists, groups and tables of RQ4 stay exactly those of the GPU run."""
    d = pd.read_csv(C.require(REFERENCE / "decisions" / f"{split}.csv", "Phan B results (docs/reports/final) missing."),
                    dtype={"wsi_id": str})
    gated = d.reason == "no_verified_evidence"
    d.loc[gated, "decision"] = "accept"
    d.loc[gated, "reason"] = np.nan
    return d.drop(columns=["n_verified"], errors="ignore")


def predictions(split):
    return pd.read_csv(C.require(REFERENCE / "predictions" / f"{split}.csv", "Phan B results missing."),
                       dtype={"wsi_id": str})


def manifest():
    return C.rows().set_index("roi_id")


def tissue_of(roi_ids):
    return dict(zip(roi_ids, C.patch_tissue(roi_ids)))


GROUPS = {
    "accept_adenoma_correct": lambda d: (d.decision == "accept") & (d.pred_label == "adenoma") & (d.label == 1),
    "accept_normal_correct": lambda d: (d.decision == "accept") & (d.pred_label == "normal") & (d.label == 0),
    "uncertain": lambda d: d.reason == "uncertain",
    "accepted_error": lambda d: (d.decision == "accept") & ((d.pred_label == "adenoma") != (d.label == 1)),
    "insufficient_tissue": lambda d: d.reason == "insufficient_tissue",
}


def pick_groups(dec, groups, seed):
    """Deterministic choice of ROIs per decision group (no ROI twice)."""
    rng = np.random.default_rng(seed)
    chosen, used = {}, set()
    for name, count in groups.items():
        pool = sorted(set(dec[GROUPS[name](dec)].roi_id) - used)
        take = [str(r) for r in rng.choice(pool, size=min(count, len(pool)), replace=False)] if pool else []
        chosen[name] = take
        used.update(take)
    return chosen


def illustrative_cases():
    cfg = CONFIG["illustrative_cases"]
    return pick_groups(decisions(cfg["split"]), cfg["groups"], cfg["seed"])


def roi_lists(smoke):
    """ROIs of the main run per split (sorted), plus the pixel Grad-CAM, sigma and encode-check subsets."""
    illus = illustrative_cases()
    illus_flat = [r for rois in illus.values() for r in rois]
    if smoke:
        s = CONFIG["smoke"]
        val = [r for rois in pick_groups(decisions("val"), {"accept_adenoma_correct": 1, "accept_normal_correct": 1},
                                         CONFIG["illustrative_cases"]["seed"]).values() for r in rois][:s["val"]]
        test = (illus["accept_adenoma_correct"][:1] + illus["accept_normal_correct"][:1])[:s["test"]]
        return dict(val=val, test=test, pixel=test[:s["pixel_gradcam_rois"]], sigma=val[:s["sigma_rois"]],
                    encode_check=test[:s["encode_check_rois"]], illustrative=test[:s["pixel_gradcam_rois"]])
    val, test = sorted(decisions("val").roi_id), sorted(decisions("test").roi_id)
    dec = decisions("test")
    ok = sorted(set(dec.roi_id[dec.reason != "insufficient_tissue"]) - set(illus_flat))
    rng = np.random.default_rng(CONFIG["pixel_gradcam"]["seed"])
    sample = sorted(rng.choice(ok, size=min(CONFIG["pixel_gradcam"]["sample_test_rois"], len(ok)), replace=False))
    sv = decisions("val")
    sv_ok = sorted(sv.roi_id[sv.reason != "insufficient_tissue"])
    rng = np.random.default_rng(CONFIG["sigma_sensitivity"]["seed"])
    sigma = sorted(rng.choice(sv_ok, size=min(CONFIG["sigma_sensitivity"]["n_rois"], len(sv_ok)), replace=False))
    n_check = CONFIG["reproduction_check"]["encode_check_rois"]
    return dict(val=val, test=test, pixel=illus_flat + [str(r) for r in sample], sigma=[str(r) for r in sigma],
                encode_check=test[:: max(1, len(test) // n_check)][:n_check], illustrative=illus_flat)


# ---------------------------------------------------------------- RQ3 feature cache
class FeatureCache:
    """Reads the RQ3 Virchow2 features of single ROIs (index of roi -> shard, row kept in <output-root>)."""

    def __init__(self, rq3_root, index_path):
        import h5py
        self.h5py = h5py
        self.folder = C.feature_folder(rq3_root, "virchow2")
        record = C.feature_record(rq3_root, "virchow2")
        index_path = Path(index_path)
        if index_path.exists() and C.load_json(index_path).get("shards") == record["shards_sha256"]:
            self.index = C.load_json(index_path)["rois"]
        else:
            self.index = {}
            for filename in sorted(record["shards_sha256"]):
                with h5py.File(self.folder / filename, "r") as h:
                    for row, roi in enumerate(h["roi_id"].asstr()[:]):
                        self.index[roi] = [filename, row]
            C.save_json(index_path, dict(shards=record["shards_sha256"], rois=self.index))
        self._open = {}

    def get(self, roi):
        filename, row = self.index[roi]
        if filename not in self._open:
            if len(self._open) > 8:
                for h in self._open.values():
                    h.close()
                self._open = {}
            self._open[filename] = self.h5py.File(self.folder / filename, "r")
        return self._open[filename]["features"][row].astype(np.float32)


# ---------------------------------------------------------------- per-ROI result files
def result_path(run_dir, kind, split, roi):
    return Path(run_dir) / kind / split / f"{roi}.npz"


def save_npz(path, **arrays):
    """Atomic write, so an interrupted run never leaves a half file that resume would trust."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, config_hash=np.array(config_hash()), **arrays)
    os.replace(tmp, path)


def is_done(path):
    if not Path(path).exists():
        return False
    try:
        with np.load(path) as z:
            return str(z["config_hash"]) == config_hash()
    except Exception:
        return False


def pack_result(result):
    """evidence.explain() output -> flat arrays for np.savez."""
    out = dict(roi_id=np.array(result["roi_id"]), z_seed=result["z_seed"],
               prob_calibrated=np.array(result["prob_calibrated"]), predicted_adenoma=np.array(result["predicted_adenoma"]),
               p_predicted=np.array(result["p_predicted"]), p_all_blurred=np.array(result["p_all_blurred"]),
               delta_p=result["delta_p"], delta_p_seed=result["delta_p_seed"], random_orders=result["random_orders"],
               random_deletion=result["random_curves"]["deletion"], random_insertion=result["random_curves"]["insertion"])
    for m in result["scores"]:
        out[f"score_{m}"] = result["scores"][m]
        out[f"seed_{m}"] = result["per_seed"][m]
        out[f"deletion_{m}"] = result["curves"][m]["deletion"]
        out[f"insertion_{m}"] = result["curves"][m]["insertion"]
    return out


def unpack_result(path):
    """Result of one ROI without the stored blurred features (read those with np.load(path)["blurred"])."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files if k != "blurred"}
    methods = sorted(k[len("score_"):] for k in d if k.startswith("score_"))
    return dict(roi_id=str(d["roi_id"]), z_seed=d["z_seed"], prob_calibrated=float(d["prob_calibrated"]),
                predicted_adenoma=bool(d["predicted_adenoma"]), p_predicted=float(d["p_predicted"]),
                p_all_blurred=float(d["p_all_blurred"]), delta_p=d["delta_p"], delta_p_seed=d["delta_p_seed"],
                scores={m: d[f"score_{m}"] for m in methods}, per_seed={m: d[f"seed_{m}"] for m in methods},
                curves={m: {"deletion": d[f"deletion_{m}"], "insertion": d[f"insertion_{m}"]} for m in methods},
                random_curves={"deletion": d["random_deletion"], "insertion": d["random_insertion"]},
                random_orders=d["random_orders"], extra={k: d[k] for k in d if k in
                                                         ("split", "label", "wsi_id", "tissue", "sigma", "seconds")})


# ---------------------------------------------------------------- provenance
def provenance(args, bundle=None, device_name=None):
    import torch
    import pathoxag
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = None
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return dict(rq4_version=VERSION, config_sha256=config_hash(), git_commit=commit, package_version=pathoxag.__version__,
                bundle_sha256=bundle.sha256 if bundle else None, encoder_revision=bundle.encoder["revision"] if bundle else None,
                python=platform.python_version(), torch=torch.__version__, device=args.device, gpu=gpu,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
