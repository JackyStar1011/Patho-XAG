"""RQ4 figures: mean deletion/insertion curves, seed stability, illustrative cases (hierarchical heatmap, 25-patch
grid, top-5 crops with delta_p, deletion curve) and a contact sheet of 50 evidence patches to label by eye (Phần G).
Needs the summary (summarize.py) and the CAMEL_dedup images.
"""
import numpy as np
import pandas as pd

import rcommon as R
from rcommon import C
from summarize import METHODS, load_pixel, load_split


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


COLOURS = {"X1": "#1f77b4", "X2": "#ff7f0e", "X3": "#2ca02c", "X4": "#d62728", "random": "#7f7f7f"}


def curves_figure(plt, results, rois, split, path):
    x = np.linspace(0, 1, 26)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, kind, title in [(axes[0], "deletion", "Deletion (thấp hơn = trung thực hơn)"),
                            (axes[1], "insertion", "Insertion (cao hơn = trung thực hơn)")]:
        for m in METHODS:
            curve = np.mean([results[r]["curves"][m][kind] for r in rois], axis=0)
            ax.plot(x, curve, color=COLOURS[m], label=f"{m} {R.CONFIG['methods'][m]['name']}")
        rand = np.mean([np.mean(results[r]["random_curves"][kind], axis=0) for r in rois], axis=0)
        ax.plot(x, rand, color=COLOURS["random"], linestyle="--", label="ngẫu nhiên")
        ax.set_xlabel("tỉ lệ patch đã làm mờ" if kind == "deletion" else "tỉ lệ patch đã trả lại")
        ax.set_ylabel("P(lớp dự đoán), đã hiệu chỉnh")
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"RQ4 – {split}: trung bình {len(rois)} ROI")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def stability_figure(plt, stab, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    t = stab[stab.split == "test"].set_index("method")
    pos = np.arange(len(METHODS))
    ax.bar(pos - 0.2, [t.loc[m, "spearman"] for m in METHODS], 0.4, label="Spearman giữa seed")
    ax.bar(pos + 0.2, [t.loc[m, "topk_iou"] for m in METHODS], 0.4, label="IoU top-5 giữa seed")
    ax.set_xticks(pos, [f"{m}\n{R.CONFIG['methods'][m]['name']}" for m in METHODS], fontsize=8)
    ax.set_ylim(-0.1, 1)
    ax.legend(fontsize=8)
    ax.set_title("Độ ổn định giữa 5 seed (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def case_figure(plt, args, roi, result, cams, winner, tau, decision, path):
    from pathoxag import evidence as E, grid
    meta = R.manifest().loc[roi]
    image = grid.load_roi(args.data / meta["path"])
    scores = result["scores"][winner]
    heat = E.hierarchical_map(scores, cams)
    g = R.CONFIG["gate"]
    top, verified, n = E.verify(scores, result["delta_p"], result["extra"]["tissue"], tau, g["top_k"], g["min_patch_tissue"])
    fig = plt.figure(figsize=(14, 7.5))
    ax = fig.add_subplot(2, 4, (1, 6))
    ax.imshow(E.overlay(image, heat))
    for i, ok in zip(top, verified):
        x1, y1, x2, y2 = grid.patch_box(i)
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2.5, ec="lime" if ok else "white"))
    label = "adenoma" if result["extra"]["label"] == 1 else "normal"
    ax.set_title(f"{roi}\nnhãn thật {label}; P(adenoma) = {result['prob_calibrated']:.3f}; quyết định Phần B: {decision}\n"
                 f"bản đồ phân cấp {winner} × Grad-CAM trong patch; khung xanh = đã kiểm chứng (Δp ≥ τ = {tau:.3f})",
                 fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(2, 4, 3)
    ax.imshow(np.asarray(scores).reshape(5, 5), cmap="viridis")
    for i in range(25):
        r, c = divmod(i, 5)
        ax.text(c, r, f"{result['delta_p'][i]:+.2f}", ha="center", va="center", fontsize=6, color="white")
    ax.set_title(f"điểm {winner} theo patch (số = Δp)", fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(2, 4, 4)
    x = np.linspace(0, 1, 26)
    ax.plot(x, result["curves"][winner]["deletion"], color=COLOURS[winner], label=f"deletion {winner}")
    ax.plot(x, np.mean(result["random_curves"]["deletion"], axis=0), "--", color=COLOURS["random"], label="ngẫu nhiên")
    ax.set_ylim(0, 1)
    ax.set_title("đường deletion của ca này", fontsize=9)
    ax.legend(fontsize=7)
    patches = grid.crop_patches(image)
    for j, (i, ok) in enumerate(zip(top[:2], verified[:2])):
        ax = fig.add_subplot(2, 4, 7 + j)
        ax.imshow(patches[i])
        ax.set_title(f"E{j + 1}: patch {i}, Δp {result['delta_p'][i]:+.3f} {'✓' if ok else '✗'}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def contact_sheet(args, details, out_jpg, out_csv):
    from PIL import Image, ImageDraw
    from pathoxag import grid
    cfg = R.CONFIG["shortcut_check"]
    test = details[details.split == "test"].reset_index(drop=True)
    n = min(cfg["contact_sheet_patches"], len(test))
    pick = test.iloc[np.sort(np.random.default_rng(cfg["seed"]).choice(len(test), n, replace=False))].reset_index(drop=True)
    meta = R.manifest()
    cols, size = 10, 160
    sheet = Image.new("RGB", (cols * size, ((n + cols - 1) // cols) * (size + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, row in pick.iterrows():
        image = grid.load_roi(args.data / meta.loc[row.roi_id, "path"])
        patch = image.crop(tuple(grid.patch_box(int(row.patch_index)))).resize((size, size))
        x, y = (k % cols) * size, (k // cols) * (size + 18)
        sheet.paste(patch, (x, y + 18))
        draw.text((x + 4, y + 2), f"{k + 1}  dp {row.delta_p:+.2f}{' V' if row.verified else ''}", fill="black")
    sheet.save(out_jpg, quality=90)
    labels = pick[["roi_id", "patch_index", "rank", "tissue_ratio", "delta_p", "verified"]].copy()
    labels.insert(0, "stt", range(1, n + 1))
    labels["nhan"] = ""  # Phần G: one of shortcut_check.labels
    labels.to_csv(out_csv, index=False)


def main():
    args = R.parse_args(__doc__)
    log = R.Log(args.run_dir, "figures")
    plt = plt_setup()
    summary = args.run_dir / "summary"
    res = C.load_json(C.require(summary / "rq4_results.json", "Run summarize.py first."))
    winner, tau = res["winner"], res["tau"]
    out = args.run_dir / "figures"
    (out / "cases").mkdir(parents=True, exist_ok=True)
    results = {s: load_split(args.run_dir, "rois", s) for s in R.SPLITS}
    per_roi = pd.read_csv(summary / "per_roi_faithfulness.csv")
    metric = per_roi[per_roi.reason.fillna("") != "insufficient_tissue"] if R.CONFIG["data"]["metrics_exclude_insufficient_tissue"] else per_roi
    for s in R.SPLITS:
        rois = sorted(set(metric[metric.split == s].roi_id))
        if rois:
            curves_figure(plt, results[s], rois, s, out / f"deletion_insertion_{s}.png")
    stability_figure(plt, pd.read_csv(summary / "stability_per_roi.csv").groupby(["split", "method"]).mean(numeric_only=True)
                     .reset_index(), out / "stability.png")
    lists = C.load_json(args.run_dir / "roi_lists.json")
    pixel = load_pixel(args.run_dir)
    dec = R.decisions("test").set_index("roi_id")
    made = 0
    for roi in lists["illustrative"]:
        if roi in pixel and roi in results["test"]:
            d = dec.loc[roi]
            decision = d.decision + (f" ({d.reason})" if isinstance(d.reason, str) else "")
            case_figure(plt, args, roi, results["test"][roi], pixel[roi][0], winner, tau, decision, out / "cases" / f"{roi}.png")
            made += 1
    details = pd.read_csv(summary / "evidence_details.csv")
    contact_sheet(args, details, out / "contact_sheet_evidence.jpg", out / "contact_sheet_labels.csv")
    log(f"saved curves, stability, {made} case figures, contact sheet in {out}")


if __name__ == "__main__":
    main()
