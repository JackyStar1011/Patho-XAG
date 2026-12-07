"""Step 4: tissue quality gate, threshold chosen on validation.

Uses the frozen Otsu survey (data/metadata/v2/patches.csv.gz). Candidates are visited from
low to high; the gate is extended to the next candidate only while the ROIs it would newly add
(the band between two candidates) still have an error rate (at the step-3 threshold) at least
min_error_ratio times the error rate of tissue-rich ROIs (tissue >= largest candidate), and
while the total gated fraction of val stays <= max_gated_fraction. With --data it also checks
that tissue.py reproduces the survey from the images.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import fcommon as C
import fstats as S
from tissue import tissue_ratios


def verify_survey(data_root, sample=30):
    survey = C.tissue_table().set_index("roi_id")
    meta = C.rows().sample(sample, random_state=0)
    patches = __import__("pandas").read_csv(C.META / "patches.csv.gz")
    worst, threshold_mismatch, unreadable = 0.0, [], []
    for row in meta.itertuples():
        try:
            with Image.open(data_root / row.path) as image:
                ratios, threshold = tissue_ratios(image.convert("RGB"))
        except OSError:
            unreadable.append(row.roi_id)
            continue
        expected = patches[patches.roi_id == row.roi_id].sort_values("patch_index").tissue_ratio.to_numpy()
        worst = max(worst, float(np.max(np.abs(np.asarray(ratios) - expected))))
        if threshold != int(survey.loc[row.roi_id, "otsu_threshold"]):
            threshold_mismatch.append(row.roi_id)
    ok = not threshold_mismatch and not unreadable and worst < 1e-6
    if not ok:
        print("WARNING: tissue.py does not reproduce the survey on these images "
              f"(max diff {worst:.3g}, threshold mismatches {len(threshold_mismatch)}, unreadable {len(unreadable)}). "
              "Check that --data points at CAMEL_dedup (1280x1280 PNG) before trusting the gate in the engine.")
    return dict(sampled=sample, max_abs_ratio_diff=worst, otsu_threshold_mismatches=threshold_mismatch,
                unreadable=unreadable, reproduced=ok)


def main():
    args = C.parse_args(__doc__)
    cfg = C.CONFIG["tissue_gate"]
    t = C.load_json(C.require(args.output / "thresholds.json", "Run step 3 first."))["threshold"]
    tissue = C.tissue_table()[["roi_id", "tissue", "background_patches"]]
    frames = {s: C.read_predictions(args.output, s, ["prob_cal"]).merge(tissue, on="roi_id", validate="one_to_one")
              for s in ["val", "test"]}

    tables = {}
    for split, df in frames.items():
        wrong = ((df.prob_cal >= t).astype(int) != df.label).to_numpy()
        reference = float(wrong[(df.tissue >= max(cfg["candidates"])).to_numpy()].mean())
        rows, previous = [], 0.0
        for c in cfg["candidates"]:
            gated = (df.tissue < c).to_numpy()
            band = gated & (df.tissue >= previous).to_numpy()
            rest = ~gated
            rows.append(dict(threshold=c, gated=int(gated.sum()), gated_fraction=float(gated.mean()),
                             gated_normal=int((gated & (df.label == 0)).sum()),
                             gated_adenoma=int((gated & (df.label == 1)).sum()),
                             error_gated=float(wrong[gated].mean()) if gated.any() else float("nan"),
                             error_rest=float(wrong[rest].mean()),
                             band=[previous, c], band_n=int(band.sum()),
                             error_band=float(wrong[band].mean()) if band.any() else float("nan"),
                             error_reference=reference,
                             band_ratio=float(wrong[band].mean()) / reference if band.any() and reference > 0 else float("nan"),
                             auroc_rest=S.classification(df.label[rest], df.prob_cal[rest], t).get("auroc")))
            previous = c
        tables[split] = rows

    chosen = None
    for r in tables["val"]:
        if r["band_n"] and r["band_ratio"] >= cfg["min_error_ratio"] and r["gated_fraction"] <= cfg["max_gated_fraction"]:
            chosen = r["threshold"]
        else:
            break
    rule_text = (f"extend while the newly gated band has val error >= {cfg['min_error_ratio']}x the error of ROIs with "
                 f"tissue >= {max(cfg['candidates'])} and total gated fraction <= {cfg['max_gated_fraction']}")
    if chosen is None:
        chosen, rule_text = cfg["fallback"], f"no band met the rule; fallback {cfg['fallback']}"
    print(f"val error on tissue-rich ROIs (>= {max(cfg['candidates'])}): {tables['val'][0]['error_reference']:.3f}")
    print("val bands (band, n, band error, ratio | cumulative gated):")
    for r in tables["val"]:
        print(f"  [{r['band'][0]:.3f}, {r['band'][1]:.3f})  n={r['band_n']:4d}  {r['error_band']:.3f}  "
              f"x{r['band_ratio']:.2f} | {r['gated']:5d} ({r['gated_fraction']:.1%})")
    print(f"Chosen tissue_min = {chosen} ({rule_text})")

    val = frames["val"]
    wrong = ((val.prob_cal >= t).astype(int) != val.label)
    edges = [0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 1.01]
    bins = np.digitize(val.tissue, edges[1:-1])
    err = [wrong[bins == b].mean() if (bins == b).any() else np.nan for b in range(len(edges) - 1)]
    cnt = [(bins == b).sum() for b in range(len(edges) - 1)]
    labels = [f"{edges[b]:.2f}-{min(edges[b + 1], 1):.2f}" for b in range(len(edges) - 1)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, err, color="#D85A30")
    for i, (e, n) in enumerate(zip(err, cnt)):
        ax.text(i, (e if np.isfinite(e) else 0) + 0.005, f"n={n}", ha="center", fontsize=8)
    ax.axhline(wrong.mean(), color="#888780", ls="--", lw=1, label="overall val error")
    ax.set(xlabel="Mean ROI tissue ratio (Otsu survey)", ylabel="Error rate at threshold",
           title=f"Val error by tissue amount (chosen tissue_min = {chosen})")
    ax.legend()
    fig.tight_layout()
    figure = args.output / "figures/tissue_error.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)

    result = dict(tissue_min=chosen, rule=rule_text, abstain_reason="insufficient_tissue",
                  survey=cfg["survey"], tables=tables)
    if args.data:
        result["survey_check"] = verify_survey(args.data)
        check = result["survey_check"]
        print(f"Survey check on {check['sampled']} images: reproduced={check['reproduced']}, "
              f"max diff {check['max_abs_ratio_diff']:.3g}, threshold mismatches {len(check['otsu_threshold_mismatches'])}, "
              f"unreadable {len(check['unreadable'])}")
    else:
        result["survey_check"] = "skipped (pass --data to check tissue.py against the images)"
    C.save_json(args.output / "tissue_gate.json", result)
    print(f"Saved tissue_gate.json and {figure}")


if __name__ == "__main__":
    main()
