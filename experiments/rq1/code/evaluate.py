import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score, roc_curve)

from common import ROOT, SETTINGS, save_json

METRICS = ["AUROC", "AUPRC", "F1", "Sensitivity", "Specificity", "Accuracy"]


def threshold(val):
    fpr, tpr, cut = roc_curve(val.label, val.probability)
    valid = np.isfinite(cut) & (cut >= 0) & (cut <= 1)
    candidates = np.flatnonzero(valid)
    # First maximum gives the highest threshold among ties.
    return float(cut[candidates[np.argmax((tpr - fpr)[candidates])]])


def metrics(y, p, cut):
    pred = p >= cut
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(AUROC=roc_auc_score(y, p), AUPRC=average_precision_score(y, p),
                F1=f1_score(y, pred, zero_division=0), Sensitivity=tp / max(tp + fn, 1),
                Specificity=tn / max(tn + fp, 1), Accuracy=accuracy_score(y, pred))


def cluster_indices(df, rng):
    groups = [np.flatnonzero(df.wsi_id.to_numpy() == w) for w in sorted(df.wsi_id.unique())]
    accepted = 0
    while accepted < SETTINGS["bootstrap_samples"]:
        selected = rng.integers(0, len(groups), len(groups))
        indices = np.concatenate([groups[i] for i in selected])
        if df.label.iloc[indices].nunique() == 2:
            accepted += 1
            yield indices


def bootstrap(df, cut):
    rng = np.random.default_rng(20261117)
    y, p = df.label.to_numpy(), df.probability.to_numpy()
    samples = [metrics(y[idx], p[idx], cut) for idx in cluster_indices(df, rng)]
    return {key: np.percentile([s[key] for s in samples], [2.5, 97.5]).tolist() for key in METRICS}


def delong(y, a, b):
    # Standard paired DeLong; ROI independence is assumed.
    order = np.argsort(-y)
    matrix = np.stack([a[order], b[order]])
    m = int(np.sum(y))
    n = len(y) - m
    tx = np.stack([rankdata(row[:m]) for row in matrix])
    ty = np.stack([rankdata(row[m:]) for row in matrix])
    tz = np.stack([rankdata(row) for row in matrix])
    auc = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    variance = float(np.array([1., -1.]) @ cov @ np.array([1., -1.]))
    difference = float(auc[0] - auc[1])
    if variance <= 1e-15:
        return 1. if abs(difference) < 1e-12 else 0.
    return float(2 * norm.sf(abs(difference) / np.sqrt(variance)))


def paired_compare(a, b):
    b = b.set_index("roi_id").loc[a.roi_id].reset_index()
    assert np.array_equal(a.label, b.label)
    y, p, q = a.label.to_numpy(), a.probability.to_numpy(), b.probability.to_numpy()
    samples = [roc_auc_score(y[idx], p[idx]) - roc_auc_score(y[idx], q[idx])
               for idx in cluster_indices(a, np.random.default_rng(20261117))]
    return dict(AUROC_difference=float(roc_auc_score(y, p) - roc_auc_score(y, q)),
                WSI_bootstrap_CI95=np.percentile(samples, [2.5, 97.5]).tolist(),
                paired_DeLong_p=delong(y, p, q),
                DeLong_limitation="ROIs within WSI are correlated; use WSI bootstrap CI as primary uncertainty")


def report():
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    all_rows, predictions, configs = [], {}, {}
    completed = sorted((ROOT / "runs").glob("*/complete.json"))
    for done in completed:
        folder = done.parent
        config = json.loads((folder / "config.json").read_text())
        val = pd.read_csv(folder / "val.csv", dtype={"wsi_id": str})
        test = pd.read_csv(folder / "test.csv", dtype={"wsi_id": str})
        cut = threshold(val)
        score = metrics(test.label.to_numpy(), test.probability.to_numpy(), cut)
        ci_path = folder / "metrics.json"
        if ci_path.exists():
            ci = json.loads(ci_path.read_text())["CI95_WSI_bootstrap"]
        else:
            ci = bootstrap(test, cut)
        result = dict(threshold=cut, test=score, CI95_WSI_bootstrap=ci)
        save_json(ci_path, result)
        tracking = json.loads(done.read_text())
        if (ROOT / "mlruns").exists() and tracking.get("mlflow_run_id"):
            mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
            with mlflow.start_run(run_id=tracking["mlflow_run_id"]):
                mlflow.log_metrics({"test_" + k: v for k, v in score.items()})
                mlflow.log_metric("decision_threshold", cut)
                mlflow.log_artifact(str(ci_path))
        config_name = f"{config['experiment']}_{config['branch']}_{config['size']}"
        row = dict(run=folder.name, config=config_name, seed=config["seed"],
                   val_AUROC=roc_auc_score(val.label, val.probability), threshold=cut, **score,
                   **{k: v for k, v in json.loads(done.read_text()).items() if isinstance(v, (int, float))})
        for k in METRICS:
            row[k + "_CI_low"], row[k + "_CI_high"] = ci[k]
        all_rows.append(row)
        predictions[folder.name] = test
        configs[folder.name] = config_name
        test["prediction"] = (test.probability >= cut).astype(int)
        test["confidence"] = np.maximum(test.probability, 1 - test.probability)
        test[test.prediction != test.label].sort_values("confidence", ascending=False).to_csv(folder / "errors.csv", index=False)
        cm = confusion_matrix(test.label, test.prediction, labels=[0, 1])
        pd.DataFrame(cm, index=["true_normal", "true_adenoma"], columns=["pred_normal", "pred_adenoma"]).to_csv(folder / "confusion.csv")
        history = pd.read_csv(folder / "history.csv")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(history.epoch, history.val_auroc, label="Validation AUROC")
        ax.set(xlabel="Epoch", ylabel="AUROC")
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / "learning.png", dpi=140)
        plt.close(fig)
    if not all_rows:
        return
    table = pd.DataFrame(all_rows)
    table.to_csv(out / "metrics_per_seed.csv", index=False)
    summary = table.groupby("config")[["val_AUROC"] + METRICS].agg(["mean", "std"])
    summary.to_csv(out / "metrics_summary.csv")
    comparisons = {}
    for seed in [42, 43, 44]:
        whole, mil = f"E1_whole_1280_s{seed}", f"E1_mil_1280_s{seed}"
        if whole in predictions and mil in predictions:
            comparisons[f"E1_mil_minus_whole_s{seed}"] = paired_compare(predictions[mil], predictions[whole])
    # Leading configurations are ranked on validation only.
    ranked = summary[("val_AUROC", "mean")].sort_values(ascending=False).index.tolist()
    if len(ranked) >= 2:
        for seed in [42, 43, 44]:
            a, b = f"{ranked[0]}_s{seed}", f"{ranked[1]}_s{seed}"
            if a in predictions and b in predictions:
                comparisons[f"leading_s{seed}"] = dict(config_a=ranked[0], config_b=ranked[1], **paired_compare(predictions[a], predictions[b]))
    save_json(out / "comparisons.json", comparisons)
    for curve in ["roc", "pr"]:
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = plt.get_cmap("tab10")
        for k, config in enumerate(sorted(set(configs.values()))):
            names = [name for name in predictions if configs[name] == config]
            for i, name in enumerate(names):
                test = predictions[name]
                if curve == "roc":
                    x, y, _ = roc_curve(test.label, test.probability)
                else:
                    y, x, _ = precision_recall_curve(test.label, test.probability)
                ax.plot(x, y, color=colors(k), alpha=0.6, label=config if i == 0 else None)
        ax.set(xlabel="False positive rate" if curve == "roc" else "Recall",
               ylabel="True positive rate" if curve == "roc" else "Precision")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / (curve + ".png"), dpi=160)
        plt.close(fig)
    lines = ["# RQ1 results", "", "## Design", "",
             "E1: frozen ResNet-50, whole ROI 1280 versus 25 patches + gated ABMIL.",
             "E3: frozen whole ROI 640 and 320; 1280 is reused from E1.",
             "E2: both branches fine-tune layer4 with frozen BatchNorm statistics.",
             "No augmentation, stain normalization, or tissue filtering. All 25 patches are retained.",
             "E1 changes representation and pooling jointly; ABMIL also adds attention parameters.",
             "The split is unchanged from preprocessing v2. Model selection and thresholds use validation only.",
             "", "## Test metrics", "",
             "Values are mean +/- sample standard deviation across completed seeds.", "",
             "| Configuration | Seeds | AUROC | AUPRC | F1 | Sensitivity | Specificity | Accuracy |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for config in summary.index:
        n = len(table[table.config == config])
        values = [f"{summary.loc[config,(k,'mean')]:.4f} +/- {summary.loc[config,(k,'std')]:.4f}" for k in METRICS]
        lines.append("| " + " | ".join([config, str(n)] + values) + " |")
    lines += ["", "## Comparisons", "", "The planned E1 comparison reports ABMIL minus whole ROI for each seed.",
              "95% confidence intervals resample whole WSIs, retaining all ROIs in each sampled WSI.",
              "Paired DeLong p-values are supplementary because ROI independence is not guaranteed.",
              "The two leading configurations are selected by mean validation AUROC.", ""]
    for name, comp in comparisons.items():
        low, high = comp["WSI_bootstrap_CI95"]
        lines.append(f"- {name}: AUROC difference {comp['AUROC_difference']:.4f}; WSI CI95 [{low:.4f}, {high:.4f}]; DeLong p={comp['paired_DeLong_p']:.5g}.")
    main = [comparisons[k] for k in comparisons if k.startswith("E1_")]
    if len(main) == 3:
        delta = np.mean([r["AUROC_difference"] for r in main])
        lines += ["", "## E1 interpretation", "",
                  f"Mean AUROC difference (ABMIL minus whole ROI): {delta:.4f}.",
                  "A confidence interval crossing zero does not establish superiority for that seed."]
    lines += ["", "## Files", "", "- metrics_per_seed.csv: thresholds, metrics, confidence intervals, runtime, and memory.",
              "- metrics_summary.csv: mean and standard deviation across seeds.",
              "- comparisons.json: paired tests and WSI bootstrap differences.",
              "- roc.png and pr.png: test curves for all completed seeds.",
              "- runs/: checkpoints, learning curves, predictions, errors, and confusion matrices.",
              "- artifacts/encode/: HDF5 feature shards and configuration.",
              "- inference_benchmark.json: encoder-plus-head latency and peak VRAM.",
              "- mlruns/: local MLflow tracking.", "", "## Limitations", "",
              "WSI IDs are inferred from CAMEL filenames; patient IDs are unavailable.",
              "Exact duplicates are removed before splitting; physical source files are preserved.",
              "Fine-tuning is optional and computationally expensive. Incomplete runs are excluded.",
              "This report covers RQ1; it does not evaluate RQ2-RQ4 or clinical validity."]
    (out / "RQ1_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    save_json(out / "status.json", dict(completed_runs=len(table), expected_runs=18,
                                        complete=len(table) == 18, configurations=ranked))


if __name__ == "__main__":
    report()
