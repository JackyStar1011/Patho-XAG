"""Step 7: regression set and batch inference with the engine.

  select  (default) pick ~20 fixed test ROIs covering every decision path and save their
          expected outputs to <output>/regression/expected_final.json. Copy that file to
          tests/regression/expected_final.json in the repo (tests/test_final.py reads it).
  engine  once TV3's engine exists (src/pathoxag/engine.py with analyze(image_path, case_id)),
          run it on every test ROI, save the contracts and check they agree with step 5.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import decision as D
import fcommon as C


def select(args):
    cfg = C.CONFIG["regression"]
    rule_file = C.require(args.output / "decision_rule.json", "Run step 5 first.")
    rule = C.load_json(rule_file)
    dec = pd.read_csv(C.require(args.output / "decisions/test.csv", "Run step 5 first."), dtype={"wsi_id": str})
    pred = C.read_predictions(args.output, "test", ["logit_ens"])
    dec = dec.merge(pred[["roi_id"] + [f"logit_s{s}" for s in C.CONFIG["seeds"]]], on="roi_id")
    correct = (dec.pred_label == "adenoma").astype(int) == dec.label
    flag = dec["evidence_flag"].fillna("") if "evidence_flag" in dec else pd.Series("", index=dec.index)
    groups = {
        "accept_adenoma_correct": (dec.decision == "accept") & (dec.pred_label == "adenoma") & correct,
        "accept_normal_correct": (dec.decision == "accept") & (dec.pred_label == "normal") & correct,
        "insufficient_tissue": dec.reason == "insufficient_tissue",
        "uncertain": dec.reason == "uncertain",
        "accepted_error": (dec.decision == "accept") & ~correct,
        "no_verified_evidence": dec.reason == "no_verified_evidence",
        "accept_adenoma_without_verified": (dec.decision == "accept") & (flag == "no_verified_evidence"),
    }
    counts = dict(cfg["groups"])
    if rule.get("evidence_mode") == "advisory":  # nobody abstains for evidence: test the advisory flag instead
        counts["accept_adenoma_without_verified"] = counts.pop("no_verified_evidence")
    groups = {name: mask for name, mask in groups.items() if name in counts}
    rng = np.random.default_rng(cfg["seed"])
    chosen, shortfall = [], 0
    for name, mask in groups.items():
        want = counts[name] + (shortfall if name == "accept_adenoma_correct" else 0)
        pool = dec[mask & ~dec.roi_id.isin([c["roi_id"] for c in chosen])]
        take = pool.iloc[np.sort(rng.choice(len(pool), min(want, len(pool)), replace=False))] if len(pool) else pool
        shortfall += want - len(take)
        chosen += [dict(group=name, **row) for row in take.to_dict("records")]
    if shortfall:
        extra = dec[(dec.decision == "accept") & correct & ~dec.roi_id.isin([c["roi_id"] for c in chosen])]
        chosen += [dict(group="accept_correct_extra", **row) for row in extra.head(shortfall).to_dict("records")]
    manifest = C.rows().set_index("roi_id")
    cases = []
    for c in chosen:
        cases.append(dict(
            roi_id=c["roi_id"], group=c["group"], path=c["path"], file_sha256=manifest.loc[c["roi_id"], "file_sha256"],
            label=int(c["label"]), tissue=float(c["tissue"]),
            logits={str(s): float(c[f"logit_s{s}"]) for s in C.CONFIG["seeds"]}, logit_ens=float(c["logit_ens"]),
            n_verified=None if "n_verified" not in c or pd.isna(c.get("n_verified")) else int(c["n_verified"]),
            expected=dict(label=c["pred_label"], prob_raw=float(c["prob_raw"]),
                          prob_calibrated=float(c["prob_calibrated"]), decision=c["decision"],
                          abstain_reason=None if pd.isna(c["reason"]) else c["reason"],
                          evidence_flag=None if pd.isna(c.get("evidence_flag", None)) or not c.get("evidence_flag")
                          else c["evidence_flag"])))
    out = dict(version=C.CONFIG["version"], decision_version=D.VERSION, rule=rule["rule"],
               decision_rule_sha256=C.sha256(rule_file), prob_tolerance=cfg["prob_tolerance"],
               evidence_status=rule["evidence_status"], evidence_mode=rule.get("evidence_mode"), cases=cases)
    path = args.output / "regression/expected_final.json"
    C.save_json(path, out)
    pd.DataFrame([{k: v for k, v in c.items() if k not in ("logits", "expected")} | c["expected"] for c in cases]).to_csv(
        args.output / "regression/regression_set.csv", index=False)
    print(f"{len(cases)} cases by group:", pd.Series([c['group'] for c in cases]).value_counts().to_dict())
    print(f"Saved {path}\n-> copy it to tests/regression/expected_final.json in the repo and commit it.")


def engine(args):
    if args.data is None:
        raise SystemExit("--data (CAMEL_dedup image root) is required for engine mode")
    sys.path.insert(0, str(C.REPO / "src"))
    try:
        from pathoxag.engine import analyze  # provided by TV3
    except ImportError as error:
        raise SystemExit(f"Engine not available yet ({error}). Run this mode after TV3 adds src/pathoxag/engine.py.")
    try:
        from pathoxag.contract import validate  # optional JSON Schema check from TV3
    except ImportError:
        validate = None
    dec = pd.read_csv(C.require(args.output / "decisions/test.csv", "Run step 5 first."))
    tol = C.CONFIG["regression"]["prob_tolerance"]
    target = args.output / "contracts/test"
    target.mkdir(parents=True, exist_ok=True)
    rows, started = [], time.time()
    for i, r in enumerate(dec.itertuples(), 1):
        t0 = time.time()
        contract = analyze(args.data / r.path, case_id=r.roi_id)
        elapsed = time.time() - t0
        if validate:
            validate(contract)
        (target / f"{r.roi_id}.json").write_text(json.dumps(contract, ensure_ascii=False, indent=1), encoding="utf-8")
        p = contract["prediction"]
        rows.append(dict(roi_id=r.roi_id, seconds=elapsed, prob_engine=p["prob_calibrated"], prob_offline=r.prob_calibrated,
                         decision_engine=p["decision"], decision_offline=r.decision,
                         prob_ok=abs(p["prob_calibrated"] - r.prob_calibrated) <= tol, decision_ok=p["decision"] == r.decision))
        if i % 100 == 0:
            print(f"{i}/{len(dec)} ROI, {np.mean([x['seconds'] for x in rows]):.2f} s/ROI", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output / "contracts/agreement_test.csv", index=False)
    summary = dict(n=int(len(table)), seconds_per_roi=dict(mean=float(table.seconds.mean()), median=float(table.seconds.median())),
                   total_seconds=time.time() - started, prob_agreement=float(table.prob_ok.mean()),
                   decision_agreement=float(table.decision_ok.mean()), schema_validated=bool(validate))
    C.save_json(args.output / "contracts/summary.json", summary)
    print(summary)
    if summary["decision_agreement"] < 1.0:
        print("WARNING: engine and offline decisions differ; see contracts/agreement_test.csv")


def main():
    args = C.parse_args(__doc__, lambda p: p.add_argument("mode", nargs="?", default="select", choices=["select", "engine"]))
    (select if args.mode == "select" else engine)(args)


if __name__ == "__main__":
    main()
