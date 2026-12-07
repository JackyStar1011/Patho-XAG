"""Metrics used by the final-model steps.

The WSI-cluster bootstrap and DeLong test follow experiments/rq3/code/metrics.py
(same rejection rule and seed) so numbers stay comparable with the RQ1-RQ3 reports.
"""
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

EPS = 1e-12


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


# ---------------------------------------------------------------- thresholds
def youden_threshold(y, p):
    """Same rule as RQ1-RQ3: first maximum of TPR-FPR, i.e. the highest threshold among ties."""
    fpr, tpr, cut = roc_curve(y, p)
    valid = np.isfinite(cut) & (cut >= 0) & (cut <= 1)
    candidates = np.flatnonzero(valid)
    return float(cut[candidates[np.argmax((tpr - fpr)[candidates])]])


def sensitivity_threshold(y, p, target):
    """Highest threshold t with sensitivity(p >= t) >= target."""
    y = np.asarray(y).astype(int)
    positives = np.sort(np.asarray(p)[y == 1])[::-1]
    k = int(np.ceil(target * len(positives)))  # need at least k positives at or above t
    k = min(max(k, 1), len(positives))
    return float(positives[k - 1])


def confusion(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def classification(y, p, t):
    """Threshold metrics plus ranking metrics (AUROC/AUPRC need both classes)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    tp, tn, fp, fn = confusion(y, p >= t)
    out = dict(n=int(len(y)), sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
               accuracy=(tp + tn) / max(len(y), 1), ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1),
               f1=2 * tp / max(2 * tp + fp + fn, 1), tp=tp, tn=tn, fp=fp, fn=fn)
    if len(np.unique(y)) == 2:
        out.update(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)))
    return out


# ---------------------------------------------------------------- bootstrap
def cluster_indices(wsi, y, samples, seed):
    wsi = np.asarray(wsi)
    y = np.asarray(y)
    groups = [np.flatnonzero(wsi == w) for w in sorted(np.unique(wsi))]
    rng = np.random.default_rng(seed)
    accepted = 0
    while accepted < samples:
        selected = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in selected])
        if len(np.unique(y[idx])) == 2:
            accepted += 1
            yield idx


def bootstrap_ci(fn, wsi, y, samples=2000, seed=20261117):
    """95% percentile CI of fn(idx) over WSI-cluster resamples; fn returns a float or a dict of floats."""
    values = [fn(idx) for idx in cluster_indices(wsi, y, samples, seed)]
    if isinstance(values[0], dict):
        return {k: np.percentile([v[k] for v in values], [2.5, 97.5]).tolist() for k in values[0]}
    return np.percentile(values, [2.5, 97.5]).tolist()


def auroc_with_ci(y, p, wsi, samples=2000, seed=20261117):
    y, p = np.asarray(y), np.asarray(p)
    return dict(auroc=float(roc_auc_score(y, p)),
                ci95=bootstrap_ci(lambda i: roc_auc_score(y[i], p[i]), wsi, y, samples, seed))


def delong(y, a, b):
    """Paired DeLong p-value; ROI independence is assumed, so it is exploratory only."""
    y = np.asarray(y)
    order = np.argsort(-y)
    matrix = np.stack([np.asarray(a)[order], np.asarray(b)[order]])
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


def paired_auroc(y, p, q, wsi, samples=2000, seed=20261117):
    """AUROC(p) - AUROC(q) on the same ROIs, WSI-cluster bootstrap CI (primary) and DeLong p (exploratory)."""
    y, p, q = np.asarray(y), np.asarray(p), np.asarray(q)
    ci = bootstrap_ci(lambda i: roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], q[i]), wsi, y, samples, seed)
    return dict(auroc_a=float(roc_auc_score(y, p)), auroc_b=float(roc_auc_score(y, q)),
                difference=float(roc_auc_score(y, p) - roc_auc_score(y, q)), ci95=ci,
                delong_p=delong(y, p, q))


# ---------------------------------------------------------------- calibration
def brier(y, p):
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y)) ** 2))


def reliability(y, p, bins=15, mode="top"):
    """Equal-width bins. mode='top': confidence max(p,1-p) vs accuracy of the 0.5 decision (Guo et al.).
    mode='positive': mean P(adenoma) vs observed adenoma rate."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    if mode == "top":
        conf = np.maximum(p, 1 - p)
        hit = ((p >= 0.5).astype(int) == y).astype(float)
        edges = np.linspace(0.5, 1.0, bins + 1)
    else:
        conf, hit = p, y.astype(float)
        edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    table = []
    for b in range(bins):
        sel = index == b
        table.append(dict(low=float(edges[b]), high=float(edges[b + 1]), n=int(sel.sum()),
                          confidence=float(conf[sel].mean()) if sel.any() else None,
                          observed=float(hit[sel].mean()) if sel.any() else None))
    return table


def ece(y, p, bins=15, mode="top"):
    table = reliability(y, p, bins, mode)
    n = sum(b["n"] for b in table)
    return float(sum(b["n"] / n * abs(b["confidence"] - b["observed"]) for b in table if b["n"]))


def nll(y, z):
    """Binary cross-entropy with logits, numerically stable."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_temperature(y, z):
    from scipy.optimize import minimize_scalar
    result = minimize_scalar(lambda log_t: nll(y, np.asarray(z) / np.exp(log_t)),
                             bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                             options=dict(xatol=1e-8))
    return float(np.exp(result.x))


# ---------------------------------------------------------------- selective prediction
def risk_coverage(y, p, t, margin):
    """Accept the most confident ROIs first (largest margin). Returns coverage, risk (error rate on accepted)."""
    y = np.asarray(y).astype(int)
    wrong = ((np.asarray(p) >= t).astype(int) != y).astype(float)
    order = np.argsort(-np.asarray(margin), kind="stable")
    cum = np.cumsum(wrong[order])
    k = np.arange(1, len(y) + 1)
    coverage = k / len(y)
    risk = cum / k
    return coverage, risk, float(np.trapezoid(risk, coverage) if hasattr(np, "trapezoid") else np.trapz(risk, coverage))
