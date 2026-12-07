"""Step 1: lock the final model (Virchow2 + corrected TransMIL, 5 seeds, mean-logit ensemble).

- re-predicts val/test from the cached Virchow2 features with each RQ3 checkpoint
- checks the predictions match the saved RQ3 val.csv/test.csv and the published test AUROC
- writes per-seed and ensemble logits, checkpoint SHA256 and the ensemble's test AUROC
"""
import pandas as pd
import numpy as np

import fcommon as C
import fstats as S


def main():
    args = C.parse_args(__doc__, lambda p: (
        p.add_argument("--device", default="auto"),
        p.add_argument("--batch", type=int, default=256),
        p.add_argument("--skip-shard-hash", action="store_true", help="Skip re-hashing feature shards (faster)"),
        p.add_argument("--allow-mismatch", action="store_true",
                       help="Continue when predictions differ from RQ3 by more than the tolerance")))
    C.verify_metadata()
    C.set_deterministic(42)
    enc, seeds = C.CONFIG["encoder"], C.CONFIG["seeds"]
    rq3 = C.rq3_config(args.rq3_output)
    dim = rq3["encoders"][enc]["dim"]
    device = C.device_from(args.device)
    print(f"Loading {enc} features (val, test) from {args.rq3_output} ...", flush=True)
    data = C.load_features(args.rq3_output, enc, ("val", "test"), check_hashes=not args.skip_shard_hash)

    published = pd.read_csv(C.REPO / "docs/reports/rq3/metrics/metrics_per_seed.csv")
    published = published[published.encoder == enc].set_index("seed")

    frames = {s: data[s][1][["roi_id", "wsi_id", "label", "path"]].copy() for s in data}
    checkpoints, reproduction, problems = {}, {}, []
    tol = C.CONFIG["reproduction_tolerance"]
    for seed in seeds:
        model, path, state = C.load_transmil(args.rq3_output, enc, seed, dim, device)
        checkpoints[str(seed)] = dict(path=str(path.relative_to(args.rq3_output)), sha256=C.sha256(path),
                                      epoch=int(state.get("epoch", -1)), best_val_auroc=float(state.get("val_auroc", np.nan)))
        report = {}
        for split, (x, df) in data.items():
            z = C.logit_difference(model, x, device, args.batch)
            frames[split][f"logit_s{seed}"] = z
            saved = pd.read_csv(C.run_folder(args.rq3_output, enc, seed) / f"{split}.csv").set_index("roi_id")
            diff = float(np.max(np.abs(S.sigmoid(z) - saved.loc[df.roi_id, "probability"].to_numpy())))
            auroc = float(S.classification(df.label, S.sigmoid(z), 0.5)["auroc"])
            report[split] = dict(max_abs_probability_diff=diff, auroc=auroc)
            if diff > tol:
                problems.append(f"seed {seed} {split}: max |p - RQ3 p| = {diff:.2e} > {tol}")
        if seed in published.index:
            report["test"]["published_auroc"] = float(published.loc[seed, "AUROC"])
            report["test"]["published_val_auroc"] = float(published.loc[seed, "val_AUROC"])
            gap = abs(report["test"]["auroc"] - report["test"]["published_auroc"])
            if gap > tol:
                problems.append(f"seed {seed}: test AUROC {report['test']['auroc']:.5f} vs published "
                                f"{report['test']['published_auroc']:.5f}")
        reproduction[str(seed)] = report
        print(f"seed {seed}: test AUROC {report['test']['auroc']:.4f}, "
              f"max diff val {report['val']['max_abs_probability_diff']:.1e} "
              f"test {report['test']['max_abs_probability_diff']:.1e}", flush=True)

    if problems:
        print("\nREPRODUCTION PROBLEMS:\n  " + "\n  ".join(problems))
        if not args.allow_mismatch:
            raise SystemExit("Stop: fix the mismatch (wrong checkpoint/features/library?) or rerun with --allow-mismatch "
                             "and explain the difference in the report.")

    ensemble = {}
    for split, df in frames.items():
        df["logit_ens"] = df[[f"logit_s{s}" for s in seeds]].mean(axis=1)
        df["prob_raw"] = S.sigmoid(df.logit_ens)
        out = C.predictions_path(args.output, split)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        ensemble[split] = S.auroc_with_ci(df.label, df.prob_raw, df.wsi_id,
                                          C.CONFIG["bootstrap_samples"], C.CONFIG["bootstrap_seed"])
        print(f"ensemble {split}: AUROC {ensemble[split]['auroc']:.4f} "
              f"CI95 [{ensemble[split]['ci95'][0]:.4f}, {ensemble[split]['ci95'][1]:.4f}]")
    per_seed_test = [reproduction[str(s)]["test"]["auroc"] for s in seeds]

    feature_dir = C.feature_folder(args.rq3_output, enc)
    feature_identity = C.load_json(feature_dir / "config.json")
    C.save_json(args.output / "final_model.json", dict(
        version=C.CONFIG["version"], encoder=enc, aggregator=C.CONFIG["aggregator"], seeds=seeds,
        ensemble=C.CONFIG["ensemble"], feature_dim=dim, device=device,
        checkpoints=checkpoints,
        features=dict(config_sha256=C.sha256(feature_dir / "config.json"),
                      encoder_provenance=feature_identity.get("provenance"),
                      weights_state_sha256=feature_identity.get("weights_state_sha256")),
        manifest_sha256=rq3["manifest_sha256"], split_sha256=rq3["split_sha256"],
        reproduction=reproduction, reproduction_problems=problems,
        test_auroc_per_seed=dict(mean=float(np.mean(per_seed_test)), sd=float(np.std(per_seed_test, ddof=1))),
        ensemble_auroc=ensemble))
    print(f"\nSaved {args.output / 'final_model.json'} and predictions/val.csv, predictions/test.csv")


if __name__ == "__main__":
    main()
