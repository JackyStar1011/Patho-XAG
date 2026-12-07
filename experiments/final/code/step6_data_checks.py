"""Step 6: extra data analyses for the data chapter.

a) tissue-only baseline: AUROC of the mean tissue ratio alone
b) ensemble AUROC on test after removing near-blank ROIs
c) blank ROIs (all 25 patches < 10% tissue): counts by split/label, list, contact sheets (--data)
d) near-duplicate check between val/test and train: cosine similarity of ROI embeddings
   (mean of the 25 Virchow2 patch features), contact sheet of the most similar pairs (--data)
"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import fcommon as C
import fstats as S


def sheet(items, path, data_root, cols=6, cell=200):
    """items: list of (relative_path, caption) or ((path_a, path_b), caption) for pairs."""
    pairs = isinstance(items[0][0], tuple)
    width = cell * (2 if pairs else 1)
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * width, rows * (cell + 30)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (rel, caption) in enumerate(items):
        x, y = (i % cols) * width, (i // cols) * (cell + 30)
        for j, r in enumerate(rel if pairs else (rel,)):
            with Image.open(data_root / r) as im:
                canvas.paste(im.convert("RGB").resize((cell - 4, cell - 4)), (x + j * cell + 2, y + 2))
        draw.text((x + 4, y + cell + 2), caption[:60], fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=88)
    return str(path)


def counts(df):
    """split x label counts as a JSON-friendly nested dict."""
    table = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    return {str(split): {str(label): int(n) for label, n in row.items()} for split, row in table.iterrows()}


def roi_embeddings(rq3_root, encoder):
    ids, emb = [], []
    for roi_ids, x in C.iter_feature_shards(rq3_root, encoder, check_hashes=False):
        ids.extend(roi_ids)
        m = x.mean(axis=1).astype(np.float32)
        emb.append(m / np.linalg.norm(m, axis=1, keepdims=True))
    return ids, np.concatenate(emb)


def main():
    args = C.parse_args(__doc__)
    cfg = C.CONFIG["data_checks"]
    n_boot, seed = C.CONFIG["bootstrap_samples"], C.CONFIG["bootstrap_seed"]
    meta = C.rows().merge(C.tissue_table(), on="roi_id", validate="one_to_one")
    out_dir = args.output / "data_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}

    # a) tissue-only baseline
    result["tissue_only_auroc"] = {}
    for split in ["val", "test"]:
        d = meta[meta.split == split]
        result["tissue_only_auroc"][split] = S.auroc_with_ci(d.label, d.tissue, d.wsi_id, n_boot, seed)
        r = result["tissue_only_auroc"][split]
        print(f"tissue-only AUROC {split}: {r['auroc']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")

    # b) model AUROC without near-blank ROIs
    test = C.read_predictions(args.output, "test", ["prob_raw"]).merge(meta[["roi_id", "tissue"]], on="roi_id")
    result["test_auroc_by_min_tissue"] = {"all": S.auroc_with_ci(test.label, test.prob_raw, test.wsi_id, n_boot, seed)
                                          | {"n": int(len(test))}}
    for level in cfg["near_blank_levels"]:
        d = test[test.tissue >= level]
        result["test_auroc_by_min_tissue"][f">={level}"] = S.auroc_with_ci(d.label, d.prob_raw, d.wsi_id, n_boot, seed) | {
            "n": int(len(d)), "removed": int(len(test) - len(d)),
            "removed_adenoma": int(((test.tissue < level) & (test.label == 1)).sum())}
    for k, v in result["test_auroc_by_min_tissue"].items():
        print(f"ensemble test AUROC tissue {k:>6}: {v['auroc']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] n={v['n']}")

    # c) blank ROIs
    blank = meta[meta.background_patches == 25].copy()
    near = {str(level): counts(meta[meta.tissue < level]) for level in cfg["near_blank_levels"]}
    result["blank_rois"] = dict(definition="all 25 patches below 10% tissue", count=int(len(blank)),
                                by_split_label=counts(blank),
                                near_blank_by_mean_tissue=near)
    preds = pd.concat([C.read_predictions(args.output, s, ["prob_cal"])[["roi_id", "prob_cal"]] for s in ["val", "test"]])
    blank = blank.merge(preds, on="roi_id", how="left")
    blank[["roi_id", "wsi_id", "split", "label", "path", "tissue", "otsu_threshold", "prob_cal"]].to_csv(
        out_dir / "blank_rois.csv", index=False)
    print(f"blank ROIs: {len(blank)} ({int(blank.label.sum())} labelled adenoma) -> data_checks/blank_rois.csv")

    # d) near duplicates
    ids, emb = roi_embeddings(args.rq3_output, C.CONFIG["encoder"])
    emb_df = pd.DataFrame({"roi_id": ids}).merge(meta[["roi_id", "split", "label", "path", "tissue"]], on="roi_id",
                                                 validate="one_to_one")
    usable = (emb_df.tissue >= cfg["near_duplicate_exclude_tissue_below"]).to_numpy()
    train = np.flatnonzero(usable & (emb_df.split == "train").to_numpy())
    pairs, dup = [], {}
    for split in ["val", "test"]:
        query = np.flatnonzero(usable & (emb_df.split == split).to_numpy())
        best, arg = np.empty(len(query)), np.empty(len(query), dtype=int)
        for start in range(0, len(query), 512):
            sim = emb[query[start:start + 512]] @ emb[train].T
            arg[start:start + 512] = train[sim.argmax(1)]
            best[start:start + 512] = sim.max(1)
        dup[split] = dict(n=int(len(query)), quantiles={q: float(np.quantile(best, q)) for q in [0.5, 0.9, 0.99, 1.0]},
                          **{f"above_{c}": int((best >= c).sum()) for c in cfg["near_duplicate_flag_cosine"]})
        pairs += [dict(split=split, roi_id=emb_df.roi_id[q], train_roi_id=emb_df.roi_id[a], cosine=float(s),
                       label=int(emb_df.label[q]), train_label=int(emb_df.label[a]),
                       path=emb_df.path[q], train_path=emb_df.path[a]) for q, a, s in zip(query, arg, best)]
        print(f"near-duplicate {split}: max cosine to train median {dup[split]['quantiles'][0.5]:.4f}, "
              f"max {dup[split]['quantiles'][1.0]:.4f}, flagged {[dup[split][f'above_{c}'] for c in cfg['near_duplicate_flag_cosine']]}")
    pairs = pd.DataFrame(pairs).sort_values("cosine", ascending=False)
    pairs.head(500).to_csv(out_dir / "nearest_train_pairs.csv", index=False)
    result["near_duplicates"] = dict(embedding="mean of 25 Virchow2 patch features, L2-normalised",
                                     excluded_below_tissue=cfg["near_duplicate_exclude_tissue_below"], **dup,
                                     note="Cosine thresholds are heuristic; decide by looking at the pair sheet.")

    if args.data:
        ad = blank[blank.label == 1]
        if len(ad):
            result["sheets"] = dict(blank_adenoma=sheet(
                [(r.path, f"{r.split} L1 tissue={r.tissue:.3f} p={r.prob_cal if pd.notna(r.prob_cal) else float('nan'):.2f}")
                 for r in ad.itertuples()], out_dir / "blank_adenoma.jpg", args.data))
        top = pairs.head(cfg["near_duplicate_top_pairs"])
        result.setdefault("sheets", {})["nearest_pairs"] = sheet(
            [((r.path, r.train_path), f"{r.split} cos={r.cosine:.4f} L{r.label}/L{r.train_label}") for r in top.itertuples()],
            out_dir / "nearest_pairs.jpg", args.data, cols=3)
        print("contact sheets:", result["sheets"])
    else:
        result["sheets"] = "skipped (pass --data to draw contact sheets)"

    C.save_json(args.output / "data_checks.json", result)
    print(f"Saved data_checks.json and data_checks/")


if __name__ == "__main__":
    main()
