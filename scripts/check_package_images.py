"""End-to-end check of the package on real CAMEL images (việc 18), on the laptop CPU.

From the image file only, with the model bundle and Virchow2 (downloaded at the pinned revision):
tissue survey -> 25 patches -> Virchow2 features -> 5 TransMIL seeds -> decision -> contract.
Each result is compared with what RQ3 and Phần B stored for the same test ROI:
  tissue ratios      vs data/metadata/v2/patches.csv.gz         identical (Otsu threshold equal, |diff| <= 1e-9)
  features           vs RQ3 features/virchow2 (GPU, float32)    cosine >= 0.9999 for every patch
  logits             vs docs/reports/final/predictions/test.csv |diff| <= 0.01
  P(adenoma) cal.    vs docs/reports/final/decisions/test.csv   |diff| <= 0.001
  decision + reason  vs docs/reports/final/decisions/test.csv   identical (the contracts here are prediction
                     only, so a ROI that Phần G abstained for no_verified_evidence is expected as accept)
and the contract must pass validate(). One ROI per decision path (accept adenoma, accept normal,
uncertain, insufficient tissue), chosen with seed 42; or pass --rois.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments/final/code"))

import fcommon as C  # noqa: E402
import pathoxag  # noqa: E402
from pathoxag import bundle as B  # noqa: E402
from pathoxag.ensemble import sha256_file  # noqa: E402
from pathoxag.predictor import Predictor  # noqa: E402

TOL = dict(tissue=1e-9, cosine=0.9999, logit=0.01, prob=1e-3)
GROUPS = {
    "accept_adenoma": lambda d: (d.decision == "accept") & (d.pred_label == "adenoma"),
    "accept_normal": lambda d: (d.decision == "accept") & (d.pred_label == "normal"),
    "uncertain": lambda d: d.reason == "uncertain",
    "insufficient_tissue": lambda d: d.reason == "insufficient_tissue",
}


def stored_features(rq3_root, roi_ids):
    """Read only the requested ROIs from the RQ3 feature shards."""
    import h5py
    folder = C.feature_folder(rq3_root, "virchow2")
    record = C.feature_record(rq3_root, "virchow2")
    found = {}
    for filename in sorted(record["shards_sha256"]):
        with h5py.File(folder / filename, "r") as h:
            ids = list(h["roi_id"].asstr()[:])
            for i, roi in enumerate(ids):
                if roi in roi_ids:
                    found[roi] = h["features"][i].astype(np.float32)
        if len(found) == len(roi_ids):
            break
    return found


def main():
    args = C.parse_args(__doc__, lambda p: (
        p.add_argument("--bundle", type=Path, default=REPO / "models" / "pathoxag-v1"),
        p.add_argument("--reference", type=Path, default=REPO / "docs/reports/final"),
        p.add_argument("--rois", nargs="*", default=None, help="test ROI ids (default: one per decision path)"),
        p.add_argument("--device", default="cpu"),
        p.add_argument("--batch", type=int, default=8)))
    if args.data is None:
        raise SystemExit("CAMEL_dedup image folder unknown: set \"data\" in experiments/final/local_paths.json")
    print(f"pathoxag {pathoxag.__version__} from {Path(pathoxag.__file__).parent}", flush=True)
    dec = pd.read_csv(C.require(args.reference / "decisions/test.csv", "Phần B results missing."), dtype={"wsi_id": str})
    if args.rois:
        chosen = {f"roi_{i + 1}": roi for i, roi in enumerate(args.rois)}
    else:
        rng = np.random.default_rng(42)
        chosen = {}
        for name, rule in GROUPS.items():
            pool = dec[rule(dec)].sort_values("roi_id").roi_id.to_numpy()
            if len(pool):
                chosen[name] = str(pool[rng.integers(len(pool))])
            else:
                print(f"no test ROI with decision path {name}; skipped", flush=True)
    dec = dec.set_index("roi_id")
    pred = pd.read_csv(args.reference / "predictions/test.csv", dtype={"wsi_id": str}).set_index("roi_id")
    manifest = C.rows().set_index("roi_id")
    patches = pd.read_csv(C.META / "patches.csv.gz")
    patches = patches[patches.roi_id.isin(list(chosen.values()))]

    bundle = B.load(args.bundle)
    print(f"Bundle {bundle.name} {bundle.version} OK (bundle.json sha256 {bundle.sha256[:12]}...)", flush=True)
    t0 = time.perf_counter()
    print("Loading Virchow2 (checks SHA256, state dict and transform) ...", flush=True)
    predictor = Predictor(bundle, device=args.device, batch=args.batch)
    print(f"Virchow2 ready in {time.perf_counter() - t0:.0f} s", flush=True)
    stored = stored_features(args.rq3_output, set(chosen.values()))
    seeds = [str(s) for s in bundle.seeds]
    target = args.output / "package_check"
    (target / "contracts").mkdir(parents=True, exist_ok=True)
    rows, problems = [], []
    for group, roi in chosen.items():
        meta = manifest.loc[roi]
        path = args.data / meta.path
        data = path.read_bytes()
        if sha256_file(path) != meta.file_sha256:
            problems.append(f"{roi}: image file differs from the manifest")
        started = time.perf_counter()
        contract, features = predictor.analyze_bytes(data, roi, source_name=path.name)
        seconds = time.perf_counter() - started
        survey = patches[patches.roi_id == roi].sort_values("patch_index")
        tissue_diff = float(np.max(np.abs(np.asarray(contract["quality"]["patch_tissue"]) - survey.tissue_ratio.to_numpy())))
        otsu_same = contract["quality"]["otsu_threshold"] == int(survey.otsu_threshold.iloc[0])
        ref = stored[roi]
        cos = np.sum(features * ref, 1) / (np.linalg.norm(features, axis=1) * np.linalg.norm(ref, axis=1))
        feature_diff = float(np.max(np.abs(features - ref)))
        p = contract["prediction"]
        logit_diff = max(abs(p["logits_per_seed"][s] - float(pred.loc[roi, f"logit_s{s}"])) for s in seeds)
        prob_diff = abs(p["prob_calibrated"] - float(dec.loc[roi, "prob_calibrated"]))
        reason = dec.loc[roi, "reason"] if isinstance(dec.loc[roi, "reason"], str) else None
        expected_decision = dec.loc[roi, "decision"]
        if reason == "no_verified_evidence":  # prediction-only contracts never apply the evidence gate
            expected_decision, reason = "accept", None
        same_decision = (p["decision"], p["abstain_reason"], p["label"]) == (expected_decision, reason,
                                                                            dec.loc[roi, "pred_label"])
        row = dict(group=group, roi_id=roi, seconds=round(seconds, 1), tissue=contract["quality"]["tissue_fraction"],
                   max_tissue_diff=tissue_diff, otsu_same=bool(otsu_same), min_feature_cosine=float(cos.min()),
                   max_feature_diff=feature_diff, max_logit_diff=logit_diff, prob_calibrated=p["prob_calibrated"],
                   prob_diff=prob_diff, decision=p["decision"], reason=p["abstain_reason"],
                   expected_decision=expected_decision, expected_reason=reason, same_decision=bool(same_decision))
        rows.append(row)
        for ok, text in [(tissue_diff <= TOL["tissue"] and otsu_same, "tissue survey differs"),
                         (cos.min() >= TOL["cosine"], f"feature cosine {cos.min():.6f} < {TOL['cosine']}"),
                         (logit_diff <= TOL["logit"], f"logit differs by {logit_diff:.2e}"),
                         (prob_diff <= TOL["prob"], f"calibrated probability differs by {prob_diff:.2e}"),
                         (same_decision, "decision differs from Phần B")]:
            if not ok:
                problems.append(f"{roi} ({group}): {text}")
        (target / "contracts" / f"{roi}.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n",
                                                          encoding="utf-8")
        print(f"{group:20s} {roi}: {p['decision']}{' (' + p['abstain_reason'] + ')' if p['abstain_reason'] else ''}"
              f" P={p['prob_calibrated']:.4f} | tissue diff {tissue_diff:.0e} | feature cos min {cos.min():.6f}"
              f" max diff {feature_diff:.1e} | logit diff {logit_diff:.1e} | {seconds:.0f} s", flush=True)
    summary = dict(package_version=pathoxag.__version__, bundle_sha256=bundle.sha256, device=args.device,
                   tolerances=TOL, rois=rows, seconds_per_roi_mean=float(np.mean([r["seconds"] for r in rows])),
                   problems=problems, passed=not problems)
    C.save_json(target / "images.json", summary)
    if problems:
        print("\nPACKAGE DIFFERS ON IMAGES:\n  " + "\n  ".join(problems))
        print(f"Saved {target / 'images.json'} and contracts/")
        raise SystemExit(1)
    print(f"\nPACKAGE MATCHES RQ3 FROM THE IMAGE ({len(rows)} ROI, {summary['seconds_per_roi_mean']:.0f} s/ROI on "
          f"{args.device}); {len(rows)} contracts valid")
    print(f"Saved {target / 'images.json'} and {target / 'contracts'}")


if __name__ == "__main__":
    main()
