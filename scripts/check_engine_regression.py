"""Regression check of the full Evidence Engine against tests/regression/expected_final.json (việc 29, 35).

Runs the Engine from the image files of the 20 regression ROIs (or a subset) and compares each contract with
the expected values written in Phần G:
  image file           sha256 equals file_sha256 of the case
  tissue fraction      |diff| <= 1e-6
  logits per seed      |diff| <= 0.01        (CPU vs GPU float32)
  P(adenoma) cal.      |diff| <= prob_tolerance of the file (0.001)
  label, decision, abstain_reason   identical
  advisory flag        warnings has "no_verified_evidence:" <=> expected evidence_flag == "no_verified_evidence"
  n_verified           reported; a difference is a warning only (delta_p close to tau can flip on another device)
Every contract must pass validate(). Exit code 1 when any case differs.

Laptop (CPU, 1-2 ROI, ~5 min each):
  python scripts/check_engine_regression.py --data D:/TLCN/camel_regression --limit 2
GPU machine (Phần I, all 20):
  python scripts/check_engine_regression.py --data /workspace/CAMEL_dedup --device cuda
--data is the CAMEL_dedup root (patches-0 ... patches-5) or any folder holding the case paths.
List the files to fetch with --print-paths (for rclone --files-from).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
try:
    import pathoxag  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO / "src"))
from pathoxag.engine import ADVISORY_PREFIX, EvidenceEngine  # noqa: E402

TOL = dict(tissue=1e-6, logit=0.01)


def compare(case, contract, prob_tol):
    """(problems, notes) of one contract against its expected case."""
    exp, p = case["expected"], contract["prediction"]
    problems, notes = [], []
    if abs(contract["quality"]["tissue_fraction"] - case["tissue"]) > TOL["tissue"]:
        problems.append(f"tissue {contract['quality']['tissue_fraction']:.6f} != {case['tissue']:.6f}")
    logit_diff = max(abs(p["logits_per_seed"][s] - float(z)) for s, z in case["logits"].items())
    if logit_diff > TOL["logit"]:
        problems.append(f"logit differs by {logit_diff:.3e}")
    if abs(p["prob_calibrated"] - exp["prob_calibrated"]) > prob_tol:
        problems.append(f"P {p['prob_calibrated']:.4f} != {exp['prob_calibrated']:.4f}")
    got = (p["label"], p["decision"], p["abstain_reason"])
    want = (exp["label"], exp["decision"], exp["abstain_reason"])
    if got != want:
        problems.append(f"(label, decision, reason) {got} != {want}")
    flagged = any(w.startswith(ADVISORY_PREFIX) for w in contract.get("warnings", []))
    if flagged != (exp.get("evidence_flag") == "no_verified_evidence"):
        problems.append(f"advisory flag {flagged} != expected evidence_flag {exp.get('evidence_flag')}")
    n_verified = sum(1 for e in contract["evidence"] if e["verified"])
    if n_verified != case["n_verified"]:
        notes.append(f"n_verified {n_verified} != {case['n_verified']} (near tau?)")
    return problems, notes, logit_diff


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="CAMEL_dedup root holding the case paths")
    parser.add_argument("--expected", type=Path, default=REPO / "tests/regression/expected_final.json")
    parser.add_argument("--bundle", type=Path, default=REPO / "models/pathoxag-v1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rois", nargs="*", help="only these roi_id")
    parser.add_argument("--limit", type=int, help="first N cases, one per group first")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs/engine_regression")
    parser.add_argument("--no-heatmap", action="store_true")
    parser.add_argument("--print-paths", action="store_true", help="print the case image paths and exit")
    args = parser.parse_args(argv)

    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    cases = expected["cases"]
    if args.rois:
        cases = [c for c in cases if c["roi_id"] in set(args.rois)]
    if args.limit:
        firsts = list({c["group"]: c for c in reversed(cases)}.values())[::-1]  # first case of every group
        cases = (firsts + [c for c in cases if c not in firsts])[:args.limit]
    if args.print_paths:
        print("\n".join(c["path"] for c in cases))
        return 0
    if args.data is None:
        parser.error("--data is required")
    prob_tol = float(expected.get("prob_tolerance", 1e-3))

    t0 = time.perf_counter()
    engine = EvidenceEngine(args.bundle, device=args.device)
    rule_sha = hashlib.sha256((engine.bundle.path / "decision_rule.json").read_bytes()).hexdigest()
    print(f"Engine ready in {time.perf_counter() - t0:.0f} s; bundle {engine.bundle.version}, "
          f"{len(cases)} case(s) from {args.expected.name}", flush=True)
    failures, rows = [], []
    if expected.get("decision_rule_sha256") and expected["decision_rule_sha256"] != rule_sha:
        failures.append("decision_rule.json of the bundle differs from the one expected_final.json was made with")
    for case in cases:
        path = args.data / case["path"]
        if not path.is_file():
            failures.append(f"{case['roi_id']}: image not found at {path}")
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != case["file_sha256"]:
            failures.append(f"{case['roi_id']}: image file differs from the regression set")
            continue
        contract = engine.analyze_bytes(data, case["roi_id"], source_name=path.name, out_dir=args.out_dir,
                                        include_heatmap=not args.no_heatmap)
        problems, notes, logit_diff = compare(case, contract, prob_tol)
        p = contract["prediction"]
        status = "OK  " if not problems else "FAIL"
        print(f"{status} {case['group']:32s} {case['roi_id']}: {p['label']} P={p['prob_calibrated']:.4f} "
              f"{p['decision']}{' (' + p['abstain_reason'] + ')' if p['abstain_reason'] else ''} | logit diff "
              f"{logit_diff:.1e} | {engine.last_timings.get('total', 0):.0f} s"
              + "".join(f"\n       - {x}" for x in problems + notes), flush=True)
        failures += [f"{case['roi_id']}: {x}" for x in problems]
        rows.append(dict(roi_id=case["roi_id"], group=case["group"], passed=not problems, problems=problems,
                         notes=notes, logit_diff=logit_diff, timings=engine.last_timings))
    report = dict(bundle_version=engine.bundle.version, bundle_sha256=engine.bundle.sha256, device=args.device,
                  tolerances=dict(TOL, prob=prob_tol), cases=rows, failures=failures, passed=not failures)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "regression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failures:
        print("\nREGRESSION FAILED:\n  " + "\n  ".join(failures))
        return 1
    print(f"\nREGRESSION PASSED: {len(rows)}/{len(rows)} case(s) match {args.expected.name}; report in "
          f"{args.out_dir / 'regression_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
