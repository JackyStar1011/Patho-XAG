import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
