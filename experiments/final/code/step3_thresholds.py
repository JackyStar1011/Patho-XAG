"""Step 3: decision threshold and uncertainty band, chosen on validation.

- threshold for sensitivity >= target (screening), plus the Youden threshold for comparison
- uncertainty band = calibrated logits within delta of the threshold; delta gives the target
  coverage on val (e.g. 90% accepted)
- risk-coverage curves on val and test, and test metrics on the accepted ROIs
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fcommon as C
import fstats as S


def with_ci(df, t):
    y, p, w = df.label.to_numpy(), df.prob_cal.to_numpy(), df.wsi_id.to_numpy()
    point = S.classification(y, p, t)
    ci = S.bootstrap_ci(lambda i: {k: S.classification(y[i], p[i], t)[k]
                                   for k in ["sensitivity", "specificity", "accuracy", "ppv", "npv"]},
                        w, y, C.CONFIG["bootstrap_samples"], C.CONFIG["bootstrap_seed"])
    point["ci95"] = ci
    return point


def main():
    args = C.parse_args(__doc__)
    cfg = C.CONFIG
    val, test = (C.read_predictions(args.output, s, ["prob_cal"]) for s in ["val", "test"])
    target = cfg["threshold"]["target_sensitivity"]
    t_sens = S.sensitivity_threshold(val.label, val.prob_cal, target)
    t_youden = S.youden_threshold(val.label, val.prob_cal)
    print(f"Threshold for val sensitivity >= {target}: {t_sens:.4f}   (Youden: {t_youden:.4f})")

    thresholds = {}
    for name, t in [("sensitivity_target", t_sens), ("youden", t_youden)]:
        thresholds[name] = dict(threshold=t, val=S.classification(val.label, val.prob_cal, t), test=with_ci(test, t))
        m = thresholds[name]["test"]
        print(f"  {name:18s} test: sens {m['sensitivity']:.4f} spec {m['specificity']:.4f} acc {m['accuracy']:.4f}")

    centre = float(S.logit(t_sens))
    margins = {s: np.abs(S.logit(df.prob_cal) - centre) for s, df in [("val", val), ("test", test)]}
    coverage_target = cfg["uncertainty"]["target_coverage"]
    delta = float(np.quantile(margins["val"], 1 - coverage_target))
    band = (float(S.sigmoid(centre - delta)), float(S.sigmoid(centre + delta)))
    print(f"Uncertainty band (val coverage {coverage_target:.0%}): delta_logit {delta:.4f}, "
          f"P(adenoma) in [{band[0]:.4f}, {band[1]:.4f}) -> abstain")

    selective, curves = {}, {}
    for split, df in [("val", val), ("test", test)]:
        keep = margins[split] >= delta
        cov, risk, aurc = S.risk_coverage(df.label, df.prob_cal, t_sens, margins[split])
        curves[split] = (cov, risk)
        accepted = S.classification(df.label[keep], df.prob_cal[keep], t_sens)
        selective[split] = dict(coverage=float(keep.mean()), aurc=aurc, accepted=accepted,
                                abstained_by_class={"normal": float((~keep[df.label == 0]).mean()),
                                                    "adenoma": float((~keep[df.label == 1]).mean())},
                                all_cases=S.classification(df.label, df.prob_cal, t_sens))
        print(f"  {split}: coverage {keep.mean():.3f}, risk on accepted {1 - accepted['accuracy']:.4f} "
              f"(all {1 - selective[split]['all_cases']['accuracy']:.4f}), sensitivity on accepted "
              f"{accepted['sensitivity']:.4f}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for split, colour in [("val", "#534AB7"), ("test", "#D85A30")]:
        cov, risk = curves[split]
        ax.plot(cov, risk, color=colour, label=f"{split} (AURC {selective[split]['aurc']:.4f})")
    ax.axvline(coverage_target, color="#888780", ls="--", lw=1, label=f"target coverage {coverage_target:.0%}")
    ax.set(xlabel="Coverage (fraction accepted)", ylabel="Risk (error rate on accepted)",
           title="Risk-coverage, threshold for sensitivity target")
    ax.legend()
    fig.tight_layout()
    figure = args.output / "figures/risk_coverage.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=160)
    plt.close(fig)

    C.save_json(args.output / "thresholds.json", dict(
        chosen="sensitivity_target", target_sensitivity=target, threshold=t_sens, youden_threshold=t_youden,
        thresholds=thresholds,
        uncertainty=dict(space=cfg["uncertainty"]["space"], target_coverage=coverage_target,
                         centre_logit=centre, delta_logit=delta, band_probability=band),
        selective=selective))
    print(f"Saved thresholds.json and {figure}")


if __name__ == "__main__":
    main()
