"""Step 5: final accept/abstain rule and its evaluation on val and test.

Order of checks (decision.py): insufficient tissue -> uncertain -> (adenoma without verified
evidence, once TV2's RQ4 summaries exist). Rerun this step after TV2 delivers
evidence_summary_val.csv and evidence_summary_test.csv (columns: roi_id, n_verified).

Evidence mode (config evidence_gate.mode, or --evidence-mode):
  gate      adenoma predictions without verified evidence abstain (no_verified_evidence), as in the proposal
  advisory  RQ4 evidence is read and reported, and accepted adenoma predictions without verified evidence get
            evidence_flag = no_verified_evidence in decisions/*.csv, but nobody abstains for it (rule.evidence.enabled
            stays false). The evaluation also reports what the hard gate would have done (hard_gate_counterfactual).
"""
import numpy as np
import pandas as pd

import decision as D
import fcommon as C
import fstats as S


def evaluate(df, out):
    accepted = out["decision"] == "accept"
    y = df.label.to_numpy()
    pred = (out["label"] == "adenoma").astype(int)
    report = dict(n=int(len(df)), coverage=float(accepted.mean()))
    report["abstain_by_reason"] = {r: int((out["reason"] == r).sum()) for r in D.REASONS}
    report["abstain_rate_by_class"] = {"normal": float((~accepted[y == 0]).mean()),
                                       "adenoma": float((~accepted[y == 1]).mean())}
    tp, tn, fp, fn = S.confusion(y[accepted], pred[accepted])
    report["accepted"] = dict(n=int(accepted.sum()), sensitivity=tp / max(tp + fn, 1),
                              specificity=tn / max(tn + fp, 1), accuracy=(tp + tn) / max(accepted.sum(), 1),
                              ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1),
                              missed_adenoma=fn, false_adenoma=fp)
    tp, tn, fp, fn = S.confusion(y, pred)
    report["without_abstention"] = dict(sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                                        accuracy=(tp + tn) / len(y), missed_adenoma=fn)
    return report


def main():
    def extra(p):
        p.add_argument("--evidence-dir", type=C.Path, default=None,
                       help="Folder with TV2's evidence_summary_val.csv / evidence_summary_test.csv")
        p.add_argument("--evidence-mode", choices=["gate", "advisory"], default=None,
                       help="default: evidence_gate.mode in config.json (gate when absent)")
    args = C.parse_args(__doc__, extra)
    sources = {name: args.output / f"{name}.json" for name in ["calibration", "thresholds", "tissue_gate"]}
    for name, path in sources.items():
        C.require(path, f"Run the step that writes {name}.json first.")
    calibration, thresholds, gate = (C.load_json(sources[n]) for n in ["calibration", "thresholds", "tissue_gate"])

    evidence_files = {}
    if args.evidence_dir:
        evidence_files = {s: args.evidence_dir / f"evidence_summary_{s}.csv" for s in ["val", "test"]}
        for path in evidence_files.values():
            C.require(path, "Expected TV2's summary with columns roi_id,n_verified.")
    cfg = C.CONFIG["evidence_gate"]
    mode = (args.evidence_mode or cfg.get("mode", "gate")) if evidence_files else None
    rule = dict(temperature=calibration["temperature"], threshold=thresholds["threshold"],
                delta_logit=thresholds["uncertainty"]["delta_logit"], tissue_min=gate["tissue_min"],
                evidence=dict(enabled=mode == "gate", apply_to=cfg["apply_to"], min_verified=cfg["min_verified"]))
    hard = dict(rule, evidence=dict(rule["evidence"], enabled=True))

    tissue = C.tissue_table()[["roi_id", "tissue"]]
    reports = {}
    for split in ["val", "test"]:
        df = C.read_predictions(args.output, split, ["logit_ens"]).merge(tissue, on="roi_id", validate="one_to_one")
        n_verified = None
        if evidence_files:
            ev = pd.read_csv(evidence_files[split])
            assert {"roi_id", "n_verified"} <= set(ev.columns)
            df = df.merge(ev[["roi_id", "n_verified"]], on="roi_id", how="left", validate="one_to_one")
            assert df.n_verified.notna().all(), f"evidence summary misses ROIs of {split}"
            n_verified = df.n_verified.to_numpy()
        out = D.decide_many(df.logit_ens, df.tissue, rule, n_verified)
        reports[split] = evaluate(df, out)
        table = df[["roi_id", "wsi_id", "label", "path", "tissue", "logit_ens"]].copy()
        for key in ["prob_raw", "prob_calibrated", "uncertainty", "margin", "label", "decision", "reason"]:
            table["pred_label" if key == "label" else key] = out[key]
        if n_verified is not None:
            table["n_verified"] = n_verified
            flagged = (out["decision"] == "accept") & (out["label"] == "adenoma") & (n_verified < cfg["min_verified"])
            table["evidence_flag"] = np.where(flagged, "no_verified_evidence", "")
            accepted_adenoma = (out["decision"] == "accept") & (out["label"] == "adenoma")
            reports[split]["evidence"] = dict(
                mode=mode, accepted_adenoma=int(accepted_adenoma.sum()),
                accepted_adenoma_with_verified=int((accepted_adenoma & ~flagged).sum()),
                accepted_adenoma_without_verified=int(flagged.sum()),
                share_without_verified=float(flagged.sum() / max(accepted_adenoma.sum(), 1)))
            if mode == "advisory":
                reports[split]["hard_gate_counterfactual"] = evaluate(
                    df, D.decide_many(df.logit_ens, df.tissue, hard, n_verified))
        path = args.output / "decisions" / f"{split}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        r = reports[split]
        print(f"{split}: coverage {r['coverage']:.3f}, abstain {r['abstain_by_reason']}, accepted sens "
              f"{r['accepted']['sensitivity']:.4f} spec {r['accepted']['specificity']:.4f} acc {r['accepted']['accuracy']:.4f}")
        if "evidence" in r:
            e = r["evidence"]
            print(f"{split}: evidence {e['mode']}: {e['accepted_adenoma_without_verified']} of {e['accepted_adenoma']} accepted "
                  f"adenoma without verified evidence ({e['share_without_verified']:.3f})")
        if "hard_gate_counterfactual" in r:
            h = r["hard_gate_counterfactual"]
            print(f"{split}: a hard gate would give coverage {h['coverage']:.3f}, abstain {h['abstain_by_reason']}, accepted "
                  f"sens {h['accepted']['sensitivity']:.4f} spec {h['accepted']['specificity']:.4f}")

    status = {"gate": "enabled", "advisory": "advisory: RQ4 evidence reported and flagged, not used to abstain",
              None: "pending: rerun with --evidence-dir after TV2's RQ4"}[mode]
    C.save_json(args.output / "decision_rule.json", dict(
        version=D.VERSION, rule=rule, uncertain_band_probability=D.band(rule),
        order=["insufficient_tissue", "uncertain", "no_verified_evidence"],
        evidence_mode=mode, evidence_mode_reason=cfg.get("mode_reason") if mode == "advisory" else None,
        evidence_status=status,
        sources={n: C.sha256(p) for n, p in sources.items()},
        evidence_sources={s: C.sha256(p) for s, p in evidence_files.items()},
        evaluation=reports))
    print(f"Saved decision_rule.json and decisions/val.csv, decisions/test.csv")
    if not evidence_files:
        print("NOTE: evidence gate pending; rerun this step (and steps 7-8) after TV2 delivers the summaries.")


if __name__ == "__main__":
    main()
