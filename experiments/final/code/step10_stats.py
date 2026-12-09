"""Viec 14 (Phan C): WSI-cluster confidence intervals for the main comparisons of RQ1, RQ2 and RQ3.

  python experiments/final/code/step10_stats.py --rq1-runs D:/TLCN/rq12/rq1 --rq2-runs D:/TLCN/rq12/rq2
  python experiments/final/code/step10_stats.py --only rq3      # fallback while the RQ1/RQ2 files are missing

Inputs: every run folder holds val.csv and test.csv (roi_id, wsi_id, label, probability), as written by
experiments/rq1|rq2|rq3 train.py. RQ1/RQ2 run folders are found under --rq1-runs / --rq2-runs (the "runs"
folder itself or its parent; default: keys rq1_runs, rq2_runs in experiments/final/local_paths.json); RQ3 run
folders under <rq3_output>/runs. A run is identified by its config.json (RQ1: experiment, branch, size, seed;
RQ2: branch, seed) or, failing that, by its folder name (E1_mil_1280_s42, transmil_s42, virchow2_s42).

Before any statistic the AUROC of every run is recomputed and compared with
docs/reports/rq*/metrics/metrics_per_seed.csv; any mismatch stops the step (the files are not the published runs).

Per comparison (experiments/final/stats_config.json): AUROC(a) - AUROC(b) on the same ROIs, for the seed
ensemble (mean logit over seeds) and for every seed. The ensemble gets a 95% CI by WSI-cluster bootstrap with
BCa correction (acceleration from a leave-one-WSI-out jackknife) next to the plain percentile CI; E3 also gets a
90% BCa CI and the TOST equivalence verdict. Every configuration also gets its ensemble AUROC with a BCa CI.
Writes <output>/stats/: ci_main.json, ci_main.md, auroc_ensembles.csv, check_published.csv.
"""
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

import fcommon as C
import fstats as S

STATS_CONFIG = C.HERE / "stats_config.json"
PUBLISHED = {"rq1": ("docs/reports/rq1/metrics/metrics_per_seed.csv", "config"),
             "rq2": ("docs/reports/rq2/metrics/metrics_per_seed.csv", "model"),
             "rq3": ("docs/reports/rq3/metrics/metrics_per_seed.csv", "encoder")}
FOLDER_NAME = {"rq1": re.compile(r"^(E\d_(?:mil|whole)_\d+)_s(\d+)$"),
               "rq2": re.compile(r"^([a-z0-9]+)_s(\d+)$"),
               "rq3": re.compile(r"^([a-z0-9]+)_s(\d+)$")}
NAMES = {"E1_whole_1280": "E1 whole 1280", "E1_mil_1280": "E1 25 patch + ABMIL", "E2_whole_1280": "E2 whole (mở layer4)",
         "E2_mil_1280": "E2 ABMIL (mở layer4)", "E3_whole_640": "E3 whole 640", "E3_whole_320": "E3 whole 320",
         "virchow2": "Virchow2", "phikonv2": "Phikon-v2", "uni": "UNI", "mean": "Mean", "max": "Max",
         "abmil": "ABMIL", "clam": "CLAM-SB", "transmil": "TransMIL"}


def vn(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- loading
def run_key(folder, rq):
    """(configuration, seed) of one run folder, from config.json if it says so, else from the folder name."""
    cfg_path = Path(folder) / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if rq == "rq1" and {"experiment", "branch", "size", "seed"} <= set(cfg):
            return f"{cfg['experiment']}_{cfg['branch']}_{cfg['size']}", int(cfg["seed"])
        if rq == "rq2" and {"branch", "seed"} <= set(cfg):
            return str(cfg["branch"]), int(cfg["seed"])
    match = FOLDER_NAME[rq].match(Path(folder).name)
    return (match.group(1), int(match.group(2))) if match else None


def runs_root(path):
    path = Path(path)
    return path / "runs" if (path / "runs").is_dir() else path


def read_split(folder, split):
    path = Path(folder) / f"{split}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"wsi_id": str, "roi_id": str})
    missing = {"roi_id", "wsi_id", "label", "probability"} - set(df.columns)
    if missing:
        raise SystemExit(f"Stop: {path} lacks columns {sorted(missing)}")
    return df.set_index("roi_id")[["wsi_id", "label", "probability"]]


def load_runs(root, rq, configs, seeds):
    """{(config, seed): {"val": df or None, "test": df}} for the wanted configurations and seeds."""
    root = runs_root(root)
    if not root.is_dir():
        raise SystemExit(f"Stop: {rq} run folder not found: {root}")
    runs = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        key = run_key(folder, rq)
        if key is None or key[0] not in configs or key[1] not in seeds:
            continue
        if key in runs:
            raise SystemExit(f"Stop: two folders for {key} under {root}")
        test = read_split(folder, "test")
        if test is None:
            raise SystemExit(f"Stop: {folder} has no test.csv")
        runs[key] = {"val": read_split(folder, "val"), "test": test, "folder": folder.name}
    missing = [f"{c}_s{s}" for c in configs for s in seeds if (c, s) not in runs]
    if missing:
        raise SystemExit(f"Stop: {rq} runs missing under {root}: {', '.join(missing)}")
    return runs


def check_published(runs, rq, tolerance):
    """Recomputed AUROC of every run vs the published per-seed table; returns rows, stops on mismatch."""
    rel, key_col = PUBLISHED[rq]
    table = pd.read_csv(C.REPO / rel)
    rows, bad = [], []
    for (config, seed), run in sorted(runs.items()):
        ref = table[(table[key_col] == config) & (table.seed == seed)]
        if len(ref) != 1:
            raise SystemExit(f"Stop: {config} seed {seed} not found once in {rel}")
        for split, column in [("test", "AUROC"), ("val", "val_AUROC")]:
            df = run[split]
            if df is None:
                continue
            ours = float(roc_auc_score(df.label, df.probability))
            published = float(ref.iloc[0][column])
            ok = abs(ours - published) <= tolerance
            rows.append(dict(rq=rq, config=config, seed=seed, split=split, rois=len(df), auroc=ours,
                             published=published, difference=ours - published, match=ok, folder=run["folder"]))
            if not ok:
                bad.append(f"{config} s{seed} {split}: {ours:.6f} vs {published:.6f}")
    if bad:
        raise SystemExit(f"Stop: {rq} files differ from the published results ({rel}):\n  " + "\n  ".join(bad))
    return rows


def aligned(runs, config, seeds, split, ids=None):
    """Probabilities of one configuration (rows: ROIs in `ids` order, columns: seeds) plus labels and WSI ids."""
    frames = [runs[(config, s)][split] for s in seeds]
    if any(f is None for f in frames):
        raise SystemExit(f"Stop: {config} has no {split}.csv for every seed")
    ids = list(frames[0].index) if ids is None else ids
    for s, f in zip(seeds, frames):
        if set(f.index) != set(ids):
            raise SystemExit(f"Stop: {config} seed {s} {split}.csv covers other ROIs than the reference")
    ref = frames[0].loc[ids]
    for s, f in zip(seeds, frames):
        if not np.array_equal(f.loc[ids, "label"].to_numpy(), ref.label.to_numpy()):
            raise SystemExit(f"Stop: {config} seed {s} {split}.csv has other labels than the reference")
    probs = np.stack([f.loc[ids, "probability"].to_numpy(dtype=np.float64) for f in frames], axis=1)
    return ids, ref.label.to_numpy().astype(int), ref.wsi_id.astype(str).to_numpy(), probs


def ensemble(probs):
    return S.sigmoid(np.mean(S.logit(probs), axis=1))


# ---------------------------------------------------------------- statistics
def auroc(y, score):
    """Mann-Whitney AUROC with average ranks for ties: equal to sklearn's roc_auc_score, about 10x faster."""
    y = np.asarray(y)
    ranks = rankdata(score)
    positives = int(y.sum())
    negatives = len(y) - positives
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def wsi_groups(wsi):
    return [np.flatnonzero(wsi == w) for w in sorted(np.unique(wsi))]


def bootstrap_values(stat, wsi, y, samples, seed):
    return np.array([stat(idx) for idx in S.cluster_indices(wsi, y, samples, seed)])


def jackknife_values(stat, wsi, y):
    """stat with one WSI left out at a time (WSIs whose removal leaves one class are skipped)."""
    everything = np.arange(len(y))
    out = []
    for group in wsi_groups(wsi):
        keep = np.setdiff1d(everything, group)
        if len(np.unique(y[keep])) == 2:
            out.append(stat(keep))
    return np.array(out)


def bca_interval(theta, boots, jack, level):
    """BCa interval (Efron 1987) from bootstrap values and leave-one-cluster-out jackknife values."""
    boots = np.asarray(boots, dtype=np.float64)
    n = len(boots)
    prop = (np.sum(boots < theta) + 0.5 * np.sum(boots == theta)) / n
    z0 = float(norm.ppf(np.clip(prop, 0.5 / n, 1 - 0.5 / n)))
    d = np.mean(jack) - np.asarray(jack, dtype=np.float64)
    denominator = 6.0 * np.sum(d ** 2) ** 1.5
    accel = float(np.sum(d ** 3) / denominator) if denominator > 0 else 0.0
    alpha = (1 - level) / 2
    bounds = []
    for z in (norm.ppf(alpha), norm.ppf(1 - alpha)):
        adjusted = norm.cdf(z0 + (z0 + z) / (1 - accel * (z0 + z)))
        bounds.append(float(np.percentile(boots, 100 * adjusted)))
    return bounds, z0, accel


def percentile_interval(boots, level):
    alpha = (1 - level) / 2
    return [float(v) for v in np.percentile(boots, [100 * alpha, 100 * (1 - alpha)])]


def auroc_ci(y, p, wsi, samples, seed):
    stat = lambda i: auroc(y[i], p[i])  # noqa: E731
    theta = float(stat(np.arange(len(y))))
    boots = bootstrap_values(stat, wsi, y, samples, seed)
    bca, _, _ = bca_interval(theta, boots, jackknife_values(stat, wsi, y), 0.95)
    return dict(auroc=theta, ci95_bca=bca, ci95_percentile=percentile_interval(boots, 0.95))


def difference_ci(y, p, q, wsi, samples, seed, bca=True, levels=(0.95,)):
    stat = lambda i: auroc(y[i], p[i]) - auroc(y[i], q[i])  # noqa: E731
    everything = np.arange(len(y))
    theta = float(stat(everything))
    boots = bootstrap_values(stat, wsi, y, samples, seed)
    out = dict(auroc_a=auroc(y, p), auroc_b=auroc(y, q), difference=theta,
               ci95_percentile=percentile_interval(boots, 0.95))
    if bca:
        jack = jackknife_values(stat, wsi, y)
        for level in levels:
            interval, z0, accel = bca_interval(theta, boots, jack, level)
            out[f"ci{int(round(level * 100))}_bca"] = interval
        out.update(bca_z0=z0, bca_acceleration=accel, jackknife_wsi=len(jack))
    return out


def equivalence(interval90, margin):
    low, high = interval90
    return dict(margin=margin, ci90_bca=interval90, equivalent=bool(low > -margin and high < margin))


# ---------------------------------------------------------------- one research question
def analyse(rq, runs, spec, samples, seed, margin, log):
    seeds = spec["seeds"]
    configs, comparisons = [], []
    for config in spec["configs"]:
        for split in ["test", "val"]:
            if any(runs[(config, s)][split] is None for s in seeds):
                continue
            _, y, wsi, probs = aligned(runs, config, seeds, split)
            per_seed = [auroc(y, probs[:, k]) for k in range(len(seeds))]
            row = dict(rq=rq, config=config, split=split, seeds=len(seeds), rois=len(y), wsi=len(np.unique(wsi)),
                       seed_auroc_mean=float(np.mean(per_seed)), seed_auroc_sd=float(np.std(per_seed, ddof=1)),
                       **auroc_ci(y, ensemble(probs), wsi, samples, seed))
            configs.append(row)
            log(f"{rq} {config} {split}: ensemble AUROC {row['auroc']:.4f} [{row['ci95_bca'][0]:.4f}; {row['ci95_bca'][1]:.4f}]")
    for comp in spec["comparisons"]:
        split, a, b = comp["split"], comp["a"], comp["b"]
        ids, y, wsi, pa = aligned(runs, a, seeds, split)
        _, yb, _, pb = aligned(runs, b, seeds, split, ids)
        if not np.array_equal(y, yb):
            raise SystemExit(f"Stop: {a} and {b} disagree on {split} labels")
        is_equivalence = bool(comp.get("equivalence"))
        levels = (0.95, 0.90) if is_equivalence else (0.95,)
        ens = difference_ci(y, ensemble(pa), ensemble(pb), wsi, samples, seed, True, levels)
        per_seed = {}
        for k, s in enumerate(seeds):
            per_seed[str(s)] = difference_ci(y, pa[:, k], pb[:, k], wsi, samples, seed, bca=False)
        result = dict(id=comp["id"], rq=rq, label=comp["label"], a=a, b=b, split=split, seeds=seeds,
                      rois=len(y), wsi=len(np.unique(wsi)), ensemble=ens, per_seed=per_seed,
                      seeds_positive=sum(v["difference"] > 0 for v in per_seed.values()),
                      seeds_ci_above_zero=sum(v["ci95_percentile"][0] > 0 for v in per_seed.values()),
                      seeds_ci_below_zero=sum(v["ci95_percentile"][1] < 0 for v in per_seed.values()))
        if is_equivalence:
            result["equivalence"] = equivalence(ens["ci90_bca"], margin)
        comparisons.append(result)
        log(f"{comp['id']}: diff {ens['difference']:+.4f}, BCa 95% [{ens['ci95_bca'][0]:+.4f}; {ens['ci95_bca'][1]:+.4f}]"
            + (f", 90% [{ens['ci90_bca'][0]:+.4f}; {ens['ci90_bca'][1]:+.4f}] -> "
               f"{'equivalent' if result['equivalence']['equivalent'] else 'not shown equivalent'} at +/-{margin}"
               if is_equivalence else ""))
    return configs, comparisons


# ---------------------------------------------------------------- report
def name(x):
    return NAMES.get(x, x)


def interval_text(ci, signed=True):
    fmt = (lambda v: ("+" if v >= 0 else "") + vn(v)) if signed else vn
    return f"[{fmt(ci[0])}; {fmt(ci[1])}]"


def markdown(cfg, configs, comparisons, checks, rqs):
    lines = ["# Khoảng tin cậy theo WSI cho các so sánh chính (việc 14)", "",
             f"Cấu hình `experiments/final/stats_config.json` ({cfg['version']}). Mỗi cấu hình gộp các seed bằng trung "
             "bình logit trên từng ROI. Khoảng tin cậy 95% bằng bootstrap theo cụm WSI "
             f"({cfg['bootstrap_samples']} mẫu, seed {cfg['bootstrap_seed']}), hiệu chỉnh BCa với hệ số gia tốc từ "
             "jackknife bỏ từng WSI; khoảng phân vị thường ghi kèm trong JSON. Các so sánh chưa hiệu chỉnh đa so sánh.",
             "",
             f"Trước khi tính, AUROC của {len({(c['rq'], c['config'], c['seed']) for c in checks})} lần chạy được tính lại "
             f"và khớp bảng đã công bố (lệch tối đa {max(abs(c['difference']) for c in checks):.1e}).", "",
             "## 1. AUROC gộp seed của từng cấu hình", "",
             "| RQ | Cấu hình | Tập | Seed | ROI / WSI | AUROC gộp | CI95 BCa | Trung bình ± SD từng seed |",
             "|---|---|---|---|---|---|---|---|"]
    for r in configs:
        lines.append(f"| {r['rq'].upper()} | {name(r['config'])} | {r['split']} | {r['seeds']} | {r['rois']} / {r['wsi']} | "
                     f"{vn(r['auroc'])} | {interval_text(r['ci95_bca'], False)} | "
                     f"{vn(r['seed_auroc_mean'])} ± {vn(r['seed_auroc_sd'])} |")
    lines += ["", "## 2. So sánh chính", "",
              "| RQ | So sánh | Tập | ΔAUROC gộp seed | CI95 BCa | Seed Δ>0 | Seed CI>0 | Seed CI<0 |",
              "|---|---|---|---|---|---|---|---|"]
    for c in comparisons:  # seed columns: how many seeds have a positive difference / a 95% percentile CI above or below 0
        e, n = c["ensemble"], len(c["seeds"])
        lines.append(f"| {c['rq'].upper()} | {name(c['a'])} − {name(c['b'])} | {c['split']} | "
                     f"{('+' if e['difference'] >= 0 else '') + vn(e['difference'])} | {interval_text(e['ci95_bca'])} | "
                     f"{c['seeds_positive']}/{n} | {c['seeds_ci_above_zero']}/{n} | {c['seeds_ci_below_zero']}/{n} |")
    lines += ["", "Cột Seed: số seed có chênh lệch dương, và số seed mà khoảng phân vị 95% của riêng seed đó nằm hẳn "
              "trên 0 hoặc hẳn dưới 0."]
    eq = [c for c in comparisons if "equivalence" in c]
    if eq:
        margin = eq[0]["equivalence"]["margin"]
        lines += ["", "## 3. Kiểm định tương đương E3 (TOST)", "",
                  f"Tương đương khi khoảng tin cậy BCa 90% của ΔAUROC nằm trọn trong (−{vn(margin, 2)}; +{vn(margin, 2)}). "
                  f"Lý do chọn biên: {cfg['equivalence']['margin_reason']}.", "",
                  "| So sánh | ΔAUROC gộp seed | CI90 BCa | Kết luận |", "|---|---|---|---|"]
        for c in eq:
            q = c["equivalence"]
            verdict = "tương đương trong biên" if q["equivalent"] else "chưa chứng minh được tương đương"
            lines.append(f"| {name(c['a'])} − {name(c['b'])} | {('+' if c['ensemble']['difference'] >= 0 else '') + vn(c['ensemble']['difference'])} | "
                         f"{interval_text(q['ci90_bca'])} | {verdict} |")
    skipped = [rq for rq in ["rq1", "rq2", "rq3"] if rq not in rqs]
    if skipped:
        lines += ["", f"Chưa tính: {', '.join(s.upper() for s in skipped)} (thiếu file dự đoán theo từng ROI)."]
    return "\n".join(lines) + "\n"


def main():
    def extra(p):
        p.add_argument("--rq1-runs", type=Path, default=C.default_path("PATHOXAG_RQ1_RUNS", "rq1_runs"))
        p.add_argument("--rq2-runs", type=Path, default=C.default_path("PATHOXAG_RQ2_RUNS", "rq2_runs"))
        p.add_argument("--only", nargs="+", choices=["rq1", "rq2", "rq3"], default=["rq1", "rq2", "rq3"])
        p.add_argument("--samples", type=int, default=None, help="bootstrap samples (default: stats_config.json)")
    args = C.parse_args(__doc__, extra)
    cfg = C.load_json(STATS_CONFIG)
    samples = args.samples or cfg["bootstrap_samples"]
    seed, margin = cfg["bootstrap_seed"], cfg["equivalence"]["margin_auroc"]
    out = args.output / "stats"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def log(message):
        print(f"[{time.perf_counter() - started:6.0f} s] {message}", flush=True)

    roots = {"rq1": args.rq1_runs, "rq2": args.rq2_runs, "rq3": args.rq3_output}
    all_configs, all_comparisons, checks = [], [], []
    for rq in args.only:
        if roots[rq] is None:
            raise SystemExit(f"Stop: give --{rq}-runs (or save it: python -c \"import sys; sys.path.insert(0, "
                             f"'experiments/final/code'); import fcommon as C; C.save_local_path('{rq}_runs', 'PATH')\")")
        spec = cfg[rq]
        runs = load_runs(roots[rq], rq, set(spec["configs"]), set(spec["seeds"]))
        rows = check_published(runs, rq, cfg["published_tolerance"])
        checks += rows
        log(f"{rq}: {len(runs)} runs from {runs_root(roots[rq])}, AUROC of every run matches the published table "
            f"({len(rows)} values, max |diff| {max(abs(r['difference']) for r in rows):.1e})")
        configs, comparisons = analyse(rq, runs, spec, samples, seed, margin, log)
        all_configs += configs
        all_comparisons += comparisons
    pd.DataFrame(checks).to_csv(out / "check_published.csv", index=False)
    flat = pd.DataFrame([{**{k: v for k, v in r.items() if not isinstance(v, list)},
                          "ci95_bca_low": r["ci95_bca"][0], "ci95_bca_high": r["ci95_bca"][1],
                          "ci95_pct_low": r["ci95_percentile"][0], "ci95_pct_high": r["ci95_percentile"][1]}
                         for r in all_configs])
    flat.to_csv(out / "auroc_ensembles.csv", index=False)
    runs_used = {rq: sorted({c["folder"] for c in checks if c["rq"] == rq}) for rq in args.only}  # names only, no local paths
    C.save_json(out / "ci_main.json", dict(config=cfg, samples=samples, rqs=args.only, runs=runs_used,
                                           configs=all_configs, comparisons=all_comparisons))
    (out / "ci_main.md").write_text(markdown(cfg | {"bootstrap_samples": samples}, all_configs, all_comparisons,
                                             checks, args.only), encoding="utf-8")
    log(f"saved {out} (ci_main.md, ci_main.json, auroc_ensembles.csv, check_published.csv)")


if __name__ == "__main__":
    main()
