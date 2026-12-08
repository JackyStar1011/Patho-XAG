"""RQ4 summary (CPU, minutes): tau on val, winning method on val, faithfulness on test, verification gate,
evidence_summary_{val,test}.csv for the decision rule (Phần G), stability between seeds, shortcut check,
sigma sensitivity. Reads outputs/rq4/<run>/rois, sigma, pixel; writes outputs/rq4/<run>/summary/.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import rcommon as R
from rcommon import C

METHODS = ["X1", "X2", "X3", "X4"]


def load_split(run_dir, kind, split):
    folder = run_dir / kind / split
    paths = sorted(folder.glob("*.npz")) if folder.exists() else []
    out = [R.unpack_result(p) for p in paths if R.is_done(p)]
    return {r["roi_id"]: r for r in out}


def per_roi_table(results, split, dec, methods=METHODS):
    from pathoxag import evidence as E
    cfg = R.CONFIG["faithfulness"]
    dec = dec.set_index("roi_id")
    rows = []
    for roi, r in results.items():
        base = dict(split=split, roi_id=roi, wsi_id=str(r["extra"]["wsi_id"]), label=int(r["extra"]["label"]),
                    predicted_adenoma=r["predicted_adenoma"], prob_calibrated=r["prob_calibrated"],
                    p_predicted=r["p_predicted"], p_all_blurred=r["p_all_blurred"],
                    tissue=float(np.mean(r["extra"]["tissue"])), decision=dec.loc[roi, "decision"],
                    reason=dec.loc[roi, "reason"] if isinstance(dec.loc[roi, "reason"], str) else "")
        for m in methods:
            f = E.faithfulness(r, m, cfg["aopc_steps"])
            rows.append(dict(base, method=m, **f, deletion_gain=f["random_deletion_auc"] - f["deletion_auc"],
                             insertion_gain=f["insertion_auc"] - f["random_insertion_auc"], aopc_gain=f["aopc"] - f["random_aopc"]))
    return pd.DataFrame(rows)


def wsi_bootstrap(values, wsi, samples, seed):
    """Mean and 95% CI of the mean, resampling WSIs (every ROI of a drawn WSI comes with it)."""
    values, wsi = np.asarray(values, dtype=np.float64), np.asarray(wsi)
    names, inverse = np.unique(wsi, return_inverse=True)
    sums, counts = np.bincount(inverse, values), np.bincount(inverse).astype(np.float64)
    draws = np.random.default_rng(seed).integers(0, len(names), (samples, len(names)))
    times = np.zeros((samples, len(names)))
    np.add.at(times, (np.repeat(np.arange(samples), len(names)), draws.ravel()), 1)  # how often each WSI is drawn
    means = (times @ sums) / (times @ counts)
    return float(values.mean()), [float(x) for x in np.percentile(means, [2.5, 97.5])]


def metric_table(df, samples, seed):
    rows = []
    for (split, m), g in df.groupby(["split", "method"]):
        row = dict(split=split, method=m, name=R.CONFIG["methods"][m]["name"], n=len(g), n_wsi=g.wsi_id.nunique())
        for col in ["deletion_auc", "insertion_auc", "aopc", "random_deletion_auc", "random_insertion_auc", "random_aopc",
                    "deletion_gain", "insertion_gain", "aopc_gain"]:
            mean, ci = wsi_bootstrap(g[col], g.wsi_id, samples, seed)
            row[col], row[f"{col}_ci"] = mean, ci
        rows.append(row)
    return pd.DataFrame(rows)


def choose_winner(table):
    cfg = R.CONFIG["winner"]
    val = table[table.split == cfg["split"]].set_index("method")[cfg["metric"]]
    best = float(val.min())
    tied = [m for m in cfg["cost_order"] if m in val.index and val[m] <= best + cfg["tie_margin"]]
    return tied[0], dict(best_method=str(val.idxmin()), best_value=best, tied=tied,
                         values={m: float(v) for m, v in val.items()}, rule=cfg["rule"])


def gate_rows(results, method, tau, split):
    from pathoxag import evidence as E
    g = R.CONFIG["gate"]
    rows, details = [], []
    for roi, r in results.items():
        tissue = r["extra"]["tissue"]
        top, verified, n = E.verify(r["scores"][method], r["delta_p"], tissue, tau, g["top_k"], g["min_patch_tissue"])
        rows.append(dict(roi_id=roi, n_verified=n, n_candidates=len(top), predicted_adenoma=r["predicted_adenoma"]))
        for rank, (i, ok) in enumerate(zip(top, verified), 1):
            details.append(dict(split=split, roi_id=roi, rank=rank, patch_index=int(i), score=float(r["scores"][method][i]),
                                delta_p=float(r["delta_p"][i]), verified=ok, tissue_ratio=float(tissue[i])))
    return pd.DataFrame(rows), pd.DataFrame(details)


def topk_pass_rate(results, tau, rois):
    """Share of the top-k tissue patches whose delta_p >= tau, for every method."""
    from pathoxag import evidence as E
    g = R.CONFIG["gate"]
    out = {}
    for m in METHODS:
        hits = total = 0
        for roi in rois:
            r = results[roi]
            top, verified, n = E.verify(r["scores"][m], r["delta_p"], r["extra"]["tissue"], tau, g["top_k"], g["min_patch_tissue"])
            hits, total = hits + n, total + len(top)
        out[m] = hits / total if total else float("nan")
    return out


def stability(results, rois, k):
    rows = []
    for roi in rois:
        r = results[roi]
        for m in METHODS:
            seeds = r["per_seed"][m]
            rho, iou = [], []
            for a, b in combinations(range(len(seeds)), 2):
                if np.ptp(seeds[a]) > 0 and np.ptp(seeds[b]) > 0:
                    rho.append(spearmanr(seeds[a], seeds[b]).statistic)
                ta, tb = set(np.argsort(-seeds[a], kind="stable")[:k]), set(np.argsort(-seeds[b], kind="stable")[:k])
                iou.append(len(ta & tb) / len(ta | tb))
            rows.append(dict(roi_id=roi, method=m, spearman=float(np.mean(rho)) if rho else np.nan, topk_iou=float(np.mean(iou))))
    return pd.DataFrame(rows)


def shortcut(results, rois, k, below):
    """Share of each method's (unfiltered) top-k patches that are background, against the ROI's own share."""
    rows = []
    for m in METHODS:
        top_bg, roi_bg = [], []
        for roi in rois:
            r = results[roi]
            tissue = np.asarray(r["extra"]["tissue"])
            order = np.argsort(-np.asarray(r["scores"][m]), kind="stable")[:k]
            top_bg.append(float(np.mean(tissue[order] < below)))
            roi_bg.append(float(np.mean(tissue < below)))
        rows.append(dict(method=m, topk_background_share=float(np.mean(top_bg)), roi_background_share=float(np.mean(roi_bg))))
    return pd.DataFrame(rows)


def main():
    args = R.parse_args(__doc__)
    from pathoxag import evidence as E
    log = R.Log(args.run_dir, "summarize")
    out = args.run_dir / "summary"
    out.mkdir(exist_ok=True)
    cfg = R.CONFIG
    samples = cfg["smoke"]["bootstrap_samples"] if args.smoke else cfg["bootstrap"]["samples"]
    seed = cfg["bootstrap"]["seed"]
    results = {s: load_split(args.run_dir, "rois", s) for s in R.SPLITS}
    lists = C.load_json(C.require(args.run_dir / "roi_lists.json", "Run compute.py first."))
    for s in R.SPLITS:
        missing = sorted(set(lists[s]) - set(results[s]))
        if missing:
            raise SystemExit(f"Stop: {len(missing)} {s} ROI not computed yet (e.g. {missing[0]}); run compute.py again.")
    log(f"loaded val {len(results['val'])} ROI, test {len(results['test'])} ROI")

    # tau: random tissue patch on val
    g = cfg["gate"]
    tau, n_draws = E.tau_from([r["delta_p"] for r in results["val"].values()],
                              [r["extra"]["tissue"] for r in results["val"].values()], g["tau"]["percentile"],
                              g["tau"]["draws_per_roi"], g["min_patch_tissue"], g["tau"]["seed"])
    log(f"tau = {tau:.4f} (P{g['tau']['percentile']} of {n_draws} random tissue-patch blurs on val)")

    per_roi = pd.concat([per_roi_table(results[s], s, R.decisions(s)) for s in R.SPLITS], ignore_index=True)
    per_roi.to_csv(out / "per_roi_faithfulness.csv", index=False)
    metric_set = per_roi[per_roi.reason != "insufficient_tissue"] if cfg["data"]["metrics_exclude_insufficient_tissue"] else per_roi
    table = metric_table(metric_set, samples, seed)
    by_class = metric_table(metric_set.assign(split=metric_set.split + np.where(metric_set.predicted_adenoma, "_adenoma", "_normal")),
                            samples, seed)
    table.to_csv(out / "faithfulness.csv", index=False)
    by_class.to_csv(out / "faithfulness_by_predicted_class.csv", index=False)
    winner, winner_info = choose_winner(table)
    log(f"winner on val: {winner} ({cfg['methods'][winner]['name']}); val deletion AUC "
        + ", ".join(f"{m} {v:.4f}" for m, v in winner_info["values"].items()))

    summaries, details = {}, []
    for s in R.SPLITS:
        summary, detail = gate_rows(results[s], winner, tau, s)
        summary[["roi_id", "n_verified"]].sort_values("roi_id").to_csv(out / f"evidence_summary_{s}.csv", index=False)
        summaries[s] = summary
        details.append(detail)
    pd.concat(details).to_csv(out / "evidence_details.csv", index=False)
    metric_rois = {s: sorted(set(metric_set[metric_set.split == s].roi_id)) for s in R.SPLITS}
    gate = {}
    min_verified = C.CONFIG["evidence_gate"]["min_verified"]  # same value as the decision rule (Phần B config)
    for s in R.SPLITS:
        sm = summaries[s][summaries[s].roi_id.isin(metric_rois[s])]
        ad = sm[sm.predicted_adenoma]
        gate[s] = dict(topk_pass_rate=topk_pass_rate(results[s], tau, metric_rois[s]),
                       mean_n_verified=float(sm.n_verified.mean()) if len(sm) else np.nan,
                       adenoma_predictions=int(len(ad)),
                       adenoma_with_verified=float((ad.n_verified >= min_verified).mean()) if len(ad) else np.nan)
    stab = pd.concat([stability(results[s], metric_rois[s], cfg["stability"]["topk_iou"]).assign(split=s) for s in R.SPLITS])
    stab.to_csv(out / "stability_per_roi.csv", index=False)
    stab_table = stab.groupby(["split", "method"])[["spearman", "topk_iou"]].mean().reset_index()
    sc = pd.concat([shortcut(results[s], metric_rois[s], g["top_k"], cfg["shortcut_check"]["background_patch_below"]).assign(split=s)
                    for s in R.SPLITS])

    pixel = load_pixel(args.run_dir)
    pixel_bg = None
    if pixel:
        frac = []
        for roi, (cams, bg) in pixel.items():
            if roi in results["test"]:
                top = E.top_tissue_patches(results["test"][roi]["scores"][winner], results["test"][roi]["extra"]["tissue"],
                                           g["top_k"], g["min_patch_tissue"])
                frac.extend(bg[top])
        frac = np.asarray(frac, dtype=np.float64)
        pixel_bg = dict(n_rois=len(pixel), n_patches=int(np.isfinite(frac).sum()),
                        mean_background_cam_fraction=float(np.nanmean(frac)) if np.isfinite(frac).any() else None)

    sigma_rows = []
    base = {roi: results["val"][roi] for roi in lists["sigma"] if roi in results["val"]}
    for s_value, res in [(cfg["blur"]["sigma_px"], base)] + [(s, load_split(args.run_dir, f"sigma/{s:g}", "val"))
                                                            for s in cfg["sigma_sensitivity"]["sigmas_px"]]:
        if not res:
            continue
        t = per_roi_table(res, "val", R.decisions("val")).groupby("method")[["deletion_auc", "random_deletion_auc"]].mean()
        tau_s, _ = E.tau_from([r["delta_p"] for r in res.values()], [r["extra"]["tissue"] for r in res.values()],
                              g["tau"]["percentile"], g["tau"]["draws_per_roi"], g["min_patch_tissue"], g["tau"]["seed"])
        sigma_rows.append(dict(sigma_px=s_value, n_rois=len(res), tau=tau_s,
                               p_all_blurred=float(np.mean([r["p_all_blurred"] for r in res.values()])),
                               **{f"deletion_auc_{m}": float(t.loc[m, "deletion_auc"]) for m in METHODS},
                               random_deletion_auc=float(t["random_deletion_auc"].mean())))
    pd.DataFrame(sigma_rows).to_csv(out / "sigma_sensitivity.csv", index=False)

    test_row = table[(table.split == "test") & (table.method == winner)].iloc[0]
    flags = []
    if test_row["deletion_gain_ci"][0] <= 0:
        flags.append("winner_not_better_than_random_on_test")
    if tau < 0.005:
        flags.append("tau_near_zero")
    encode = C.load_json(args.run_dir / "encode_check.json") if (args.run_dir / "encode_check.json").exists() else None
    results_json = dict(
        version=R.VERSION, config_sha256=R.config_hash(), run=args.run, smoke=bool(args.smoke),
        n_rois={s: len(results[s]) for s in R.SPLITS}, n_metric_rois={s: len(metric_rois[s]) for s in R.SPLITS},
        sigma_px=cfg["blur"]["sigma_px"], tau=tau, tau_draws=n_draws, winner=winner,
        winner_name=cfg["methods"][winner]["name"], winner_selection=winner_info,
        faithfulness=table.to_dict(orient="records"), gate=gate,
        stability=stab_table.to_dict(orient="records"), shortcut=sc.to_dict(orient="records"),
        pixel_gradcam=pixel_bg, sigma_sensitivity=sigma_rows, encode_check=encode, flags=flags,
        bootstrap_samples=samples)
    C.save_json(out / "rq4_results.json", results_json)
    C.save_json(out / "tau.json", dict(tau=tau, percentile=g["tau"]["percentile"], draws=n_draws, sigma_px=cfg["blur"]["sigma_px"],
                                      winner=winner, top_k=g["top_k"], min_patch_tissue=g["min_patch_tissue"]))
    log(f"test: winner deletion AUC {test_row['deletion_auc']:.4f} vs random {test_row['random_deletion_auc']:.4f}; "
        f"top-{g['top_k']} pass rate {gate['test']['topk_pass_rate'][winner]:.3f}; "
        f"adenoma predictions with >=1 verified {gate['test']['adenoma_with_verified']:.3f}")
    log(f"flags: {flags or 'none'}")
    log(f"saved {out}")


def load_pixel(run_dir):
    folder = run_dir / "pixel" / "test"
    out = {}
    for path in sorted(folder.glob("*.npz")) if folder.exists() else []:
        if R.is_done(path):
            with np.load(path) as z:
                out[str(z["roi_id"])] = (z["cams"], z["cam_background_fraction"])
    return out


if __name__ == "__main__":
    main()
