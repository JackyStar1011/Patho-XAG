"""Step 2: temperature scaling of the ensemble logit, fitted on validation only.

Reports NLL, ECE (15 equal-width bins; top-label and positive-class) and Brier score before
and after, on val and test, plus reliability diagrams. Adds prob_cal to the prediction files.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fcommon as C
import fstats as S


def summary(y, z, bins):
    p = S.sigmoid(z)
    return dict(nll=S.nll(y, z), brier=S.brier(y, p),
                ece_top=S.ece(y, p, bins, "top"), ece_positive=S.ece(y, p, bins, "positive"))


def diagram(ax, y, p, bins, title):
    table = S.reliability(y, p, bins, "positive")
    centres = [(b["low"] + b["high"]) / 2 for b in table]
    observed = [b["observed"] if b["n"] else np.nan for b in table]
    counts = [b["n"] for b in table]
    ax.bar(centres, observed, width=1 / bins * 0.9, color="#7F77DD", alpha=0.85, label="Observed adenoma rate")
    ax.plot([0, 1], [0, 1], "--", color="#888780", lw=1, label="Perfect calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted P(adenoma)", ylabel="Observed rate", title=title)
    twin = ax.twinx()
    twin.plot(centres, counts, ".", color="#D85A30", ms=4)
    twin.set_ylabel("ROI per bin", color="#D85A30")
    ax.legend(loc="upper left", fontsize=8)


def main():
    args = C.parse_args(__doc__)
    bins = C.CONFIG["calibration"]["ece_bins"]
    frames = {s: C.read_predictions(args.output, s, ["logit_ens"]) for s in ["val", "test"]}
    val = frames["val"]
    temperature = S.fit_temperature(val.label, val.logit_ens)
    print(f"Temperature fitted on val: T = {temperature:.4f}")

    result = dict(method="temperature_scaling", fit_split="val", temperature=temperature, ece_bins=bins,
                  note="Temperature scaling divides the ensemble logit by T; it does not change AUROC or ranking.")
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for row, (split, df) in enumerate(frames.items()):
        before = summary(df.label, df.logit_ens, bins)
        after = summary(df.label, df.logit_ens / temperature, bins)
        result[split] = dict(before=before, after=after, n=int(len(df)))
        print(f"{split}: ECE(top) {before['ece_top']:.4f} -> {after['ece_top']:.4f}, "
              f"Brier {before['brier']:.4f} -> {after['brier']:.4f}")
        df["prob_cal"] = S.sigmoid(df.logit_ens / temperature)
        df.to_csv(C.predictions_path(args.output, split), index=False)
        diagram(axes[row, 0], df.label, df.prob_raw, bins, f"{split}: before (ECE {before['ece_positive']:.3f})")
        diagram(axes[row, 1], df.label, df.prob_cal, bins, f"{split}: after T={temperature:.2f} (ECE {after['ece_positive']:.3f})")
    fig.tight_layout()
    figure = args.output / "figures/reliability.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    C.save_json(args.output / "calibration.json", result)
    print(f"Saved calibration.json and {figure}")


if __name__ == "__main__":
    main()
