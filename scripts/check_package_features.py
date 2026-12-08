"""Check that the pathoxag package reproduces RQ3 and the final model from the cached features.

Same checkpoints (RQ3 runs/virchow2_s*/best.pt, SHA256 as recorded in final_model.json), same
Virchow2 features (RQ3 features/virchow2), but every number is recomputed with src/pathoxag:
  1. per-seed logit vs predictions/{val,test}.csv of step 1 (experiments code)  -> |diff| <= 1e-4
  2. per-seed probability vs RQ3's runs/virchow2_s*/{val,test}.csv               -> |diff| <= 1e-4
  3. 5-seed mean logit and the decision rule vs decisions/{val,test}.csv          -> identical decisions
Reference files are read from docs/reports/final (committed in Phần B); paths to RQ3 come from
experiments/final/local_paths.json like every step of experiments/final.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments/final/code"))

import fcommon as C  # noqa: E402
import pathoxag  # noqa: E402  (installed with "pip install -e ." in việc 16)
from pathoxag import decision as D  # noqa: E402
from pathoxag.ensemble import Ensemble  # noqa: E402

LOGIT_TOL = 1e-4  # float32 network: different BLAS paths give ~1e-6..1e-5
PROB_TOL = C.CONFIG["reproduction_tolerance"]  # 1e-4, as in step 1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def main():
    args = C.parse_args(__doc__, lambda p: (
        p.add_argument("--reference", type=Path, default=REPO / "docs/reports/final",
                       help="Folder with final_model.json, decision_rule.json, predictions/, decisions/"),
        p.add_argument("--device", default="cpu"),
        p.add_argument("--batch", type=int, default=256),
        p.add_argument("--skip-shard-hash", action="store_true", help="Skip re-hashing feature shards (faster)")))
    from sklearn.metrics import roc_auc_score
    print(f"pathoxag {pathoxag.__version__} from {Path(pathoxag.__file__).parent}", flush=True)
    ref = args.reference
    final = C.load_json(C.require(ref / "final_model.json", "Run Phần B (step 1) and commit docs/reports/final."))
    rule_file = C.load_json(C.require(ref / "decision_rule.json", "Run Phần B (step 5)."))
    enc, seeds, dim = final["encoder"], final["seeds"], final["feature_dim"]
    paths = {s: C.run_folder(args.rq3_output, enc, s) / "best.pt" for s in seeds}
    for path in paths.values():
        C.require(path, "Check rq3_output in experiments/final/local_paths.json (Phần A).")
    expected = {str(s): final["checkpoints"][str(s)]["sha256"] for s in seeds}
    model = Ensemble.from_checkpoints(paths, dim, args.device, expected)  # stops if a checkpoint changed
    print(f"Loaded {len(seeds)} checkpoints with the recorded SHA256", flush=True)

    print(f"Loading {enc} features (val, test) from {args.rq3_output} ...", flush=True)
    data = C.load_features(args.rq3_output, enc, ("val", "test"), check_hashes=not args.skip_shard_hash)
    tissue = C.tissue_table().set_index("roi_id").tissue
    report, problems = dict(package_version=pathoxag.__version__, seeds={}, ensemble={}, decisions={}), []
    outputs = {}
    for split, (x, df) in data.items():
        outputs[split] = model.logits(x, args.batch)
    for seed in seeds:
        row = {}
        for split, (x, df) in data.items():
            z = outputs[split]["per_seed"][seed]
            step1 = C.read_predictions(ref, split, [f"logit_s{seed}"]).set_index("roi_id").loc[df.roi_id, f"logit_s{seed}"]
            rq3 = pd.read_csv(C.run_folder(args.rq3_output, enc, seed) / f"{split}.csv").set_index("roi_id")
            logit_diff = float(np.max(np.abs(z - step1.to_numpy())))
            prob_diff = float(np.max(np.abs(sigmoid(z) - rq3.loc[df.roi_id, "probability"].to_numpy())))
            row[split] = dict(max_abs_logit_diff_vs_step1=logit_diff, max_abs_prob_diff_vs_rq3=prob_diff,
                              auroc=float(roc_auc_score(df.label, z)))
            if logit_diff > LOGIT_TOL:
                problems.append(f"seed {seed} {split}: max |logit - step 1| = {logit_diff:.2e} > {LOGIT_TOL}")
            if prob_diff > PROB_TOL:
                problems.append(f"seed {seed} {split}: max |p - RQ3| = {prob_diff:.2e} > {PROB_TOL}")
        recorded = final["reproduction"][str(seed)]["test"]["auroc"]  # step 1, which matched the RQ3 report
        row["test"]["step1_auroc"] = recorded
        if abs(row["test"]["auroc"] - recorded) > PROB_TOL:
            problems.append(f"seed {seed}: test AUROC {row['test']['auroc']:.5f} vs step 1 {recorded:.5f}")
        report["seeds"][str(seed)] = row
        print(f"seed {seed}: test AUROC {row['test']['auroc']:.4f} | max |logit - step1| val "
              f"{row['val']['max_abs_logit_diff_vs_step1']:.1e} test {row['test']['max_abs_logit_diff_vs_step1']:.1e}"
              f" | max |p - RQ3| val {row['val']['max_abs_prob_diff_vs_rq3']:.1e} "
              f"test {row['test']['max_abs_prob_diff_vs_rq3']:.1e}", flush=True)

    for split, (x, df) in data.items():
        z = outputs[split]["ensemble"]
        step1 = C.read_predictions(ref, split, ["logit_ens"]).set_index("roi_id").loc[df.roi_id, "logit_ens"].to_numpy()
        auroc = float(roc_auc_score(df.label, z))
        diff = float(np.max(np.abs(z - step1)))
        report["ensemble"][split] = dict(max_abs_logit_diff_vs_step1=diff, auroc=auroc,
                                         step1_auroc=final["ensemble_auroc"][split]["auroc"])
        if diff > LOGIT_TOL:
            problems.append(f"ensemble {split}: max |logit_ens - step 1| = {diff:.2e}")
        if abs(auroc - final["ensemble_auroc"][split]["auroc"]) > PROB_TOL:
            problems.append(f"ensemble {split}: AUROC {auroc:.5f} vs final_model.json")
        out = D.decide_many(z, tissue.loc[df.roi_id].to_numpy(), rule_file["rule"])
        dec = pd.read_csv(C.require(ref / "decisions" / f"{split}.csv", "Run Phần B (step 5)."), dtype={"wsi_id": str})
        dec = dec.set_index("roi_id").loc[df.roi_id]
        reason = pd.Series(out["reason"]).fillna("").to_numpy()
        same = ((out["decision"] == dec.decision.to_numpy()) & (out["label"] == dec.pred_label.to_numpy())
                & (reason == dec.reason.fillna("").to_numpy()))
        prob_diff = float(np.max(np.abs(out["prob_calibrated"] - dec.prob_calibrated.to_numpy())))
        report["decisions"][split] = dict(n=int(len(same)), identical=int(same.sum()), max_abs_prob_cal_diff=prob_diff,
                                          coverage=float((out["decision"] == "accept").mean()))
        if not same.all():
            problems.append(f"decisions {split}: {int((~same).sum())} ROI differ from decisions/{split}.csv")
        print(f"ensemble {split}: AUROC {auroc:.4f}, max |logit - step1| {diff:.1e} | decisions identical "
              f"{int(same.sum())}/{len(same)}, coverage {report['decisions'][split]['coverage']:.3f}", flush=True)

    report.update(rule_version=D.VERSION, rule=rule_file["rule"], tolerances=dict(logit=LOGIT_TOL, probability=PROB_TOL),
                  problems=problems, passed=not problems)
    path = args.output / "package_check" / "features.json"
    C.save_json(path, report)
    if problems:
        print("\nPACKAGE DIFFERS FROM RQ3:\n  " + "\n  ".join(problems))
        print(f"Saved {path}")
        raise SystemExit(1)
    print(f"\nPACKAGE MATCHES RQ3 (logit tolerance {LOGIT_TOL:.0e}, probability tolerance {PROB_TOL:.0e})")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
