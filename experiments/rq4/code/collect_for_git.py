"""Copy the RQ4 results that belong in Git into docs/reports/rq4 (Phần G, việc 25), after the visual check.

  python experiments/rq4/code/collect_for_git.py --labels-only
        check the 50 hand labels of figures/contact_sheet_labels.csv and print the shortcut table
  python experiments/rq4/code/collect_for_git.py --archive-sha256 <64 hex of rq4_full.tar>
        check the run and the labels, then copy

Reads outputs/rq4/<run> (default: full, the laptop copy of capstone_project/rq4/full from Phần F, 24.1).
Stops when the run is the smoke run, has flags, was made with another experiments/rq4/config.json, misses
ROIs, or when a hand label (column nhan: mo, nen, muc, artifact, khac) is missing or misspelt.
Writes docs/reports/rq4/:
  summary/               every file of <run>/summary (RQ4_REPORT.md, rq4_results.json, tau.json, tables)
  figures/               *.png, contact_sheet_evidence.jpg, the labelled contact_sheet_labels.csv, cases/*.png
  run/                   check.json, encode_check.json, provenance_compute.json, roi_lists.json, and the two
                         logs as progress.txt, run_all_console.txt (*.log is ignored by Git)
  shortcut_labels.json   counts of the hand labels; share of shortcut patches (nen, muc, artifact) with a
                         Wilson 95% interval; the same split by verified
  SOURCE.json            run, RQ4 version, config hash, SHA256 of rq4_full.tar, list of copied files
Never copies rois/, sigma/, pixel/ (npz) or a file over --max-mb. Stops when docs/reports/rq4/summary
already exists: results are committed once (--force replaces them, e.g. after a new versioned run).
"""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import shutil
import sys

import pandas as pd

import rcommon as R
from rcommon import C

SHORTCUT = ("nen", "muc", "artifact")
RUN_FILES = {"check.json": "check.json", "encode_check.json": "encode_check.json",
             "provenance_compute.json": "provenance_compute.json", "roi_lists.json": "roi_lists.json",
             "progress.log": "progress.txt", "run_all_console.log": "run_all_console.txt"}
NEEDED = ["summary/RQ4_REPORT.md", "summary/rq4_results.json", "summary/tau.json", "summary/evidence_summary_val.csv",
          "summary/evidence_summary_test.csv", "figures/contact_sheet_evidence.jpg", "figures/contact_sheet_labels.csv",
          "roi_lists.json"]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)]


def label_table(path):
    """Shortcut table from the hand-labelled contact sheet; SystemExit listing every problem."""
    cfg = R.CONFIG["shortcut_check"]
    allowed, expected = list(cfg["labels"]), cfg["contact_sheet_patches"]
    df = pd.read_csv(path, dtype={"nhan": str, "roi_id": str}, keep_default_na=False)
    problems = []
    if "nhan" not in df.columns:
        raise SystemExit(f"Stop: {path} has no column nhan")
    if len(df) != expected:
        problems.append(f"{len(df)} rows, expected {expected}")
    labels = df.nhan.astype(str).str.strip()
    empty = df.stt[labels == ""].tolist()
    if empty:
        problems.append(f"no label on rows stt {empty}")
    wrong = sorted({x for x in labels if x and x not in allowed})
    if wrong:
        problems.append(f"labels not in {allowed}: {wrong} (rows stt {df.stt[labels.isin(wrong)].tolist()})")
    if problems:
        raise SystemExit(f"Stop: hand labels in {path} are not complete:\n  " + "\n  ".join(problems))
    verified = df.verified.astype(str).str.strip().str.lower() == "true"
    counts = {label: int((labels == label).sum()) for label in allowed}
    k = sum(counts[x] for x in SHORTCUT)
    by_verified = {}
    for name, mask in (("verified", verified), ("not_verified", ~verified)):
        n = int(mask.sum())
        kk = int(labels[mask].isin(SHORTCUT).sum())
        by_verified[name] = dict(n=n, labels={label: int((labels[mask] == label).sum()) for label in allowed},
                                 shortcut=kk, shortcut_rate=kk / n if n else None)
    return dict(n=int(len(df)), labels=counts, shortcut_labels=list(SHORTCUT), shortcut=k, shortcut_rate=k / len(df),
                shortcut_rate_ci95_wilson=wilson(k, len(df)), by_verified=by_verified,
                source="figures/contact_sheet_labels.csv", source_sha256=C.sha256(path),
                note="50 evidence patches drawn at random (seed of shortcut_check) from the test top-5 tissue "
                     "patches of the winning method, labelled by eye before reading dp and V")


def print_table(t):
    print(f"hand labels: {t['n']} patches")
    for label, n in t["labels"].items():
        print(f"  {label:9s} {n:3d}  ({n / t['n']:.0%})")
    lo, hi = t["shortcut_rate_ci95_wilson"]
    print(f"shortcut (nen + muc + artifact): {t['shortcut']}/{t['n']} = {t['shortcut_rate']:.3f} "
          f"(Wilson 95% CI {lo:.3f}-{hi:.3f})")
    for name, v in t["by_verified"].items():
        rate = "-" if v["shortcut_rate"] is None else f"{v['shortcut_rate']:.3f}"
        print(f"  {name:12s} n={v['n']:2d} shortcut {v['shortcut']} ({rate}) {v['labels']}")


def check_run(run_dir):
    for rel in NEEDED:
        C.require(run_dir / rel, f"Copy capstone_project/rq4/full from Drive to {run_dir} first (Phần F, 24.1).")
    res = C.load_json(run_dir / "summary/rq4_results.json")
    lists = C.load_json(run_dir / "roi_lists.json")
    problems = []
    if res.get("smoke"):
        problems.append("this is the 4-ROI smoke run, not the full run")
    if res.get("flags"):
        problems.append(f"flags {res['flags']}: RQ4 is not confirmed usable (việc 25), ask before committing")
    if res.get("config_sha256") != R.config_hash():
        problems.append("experiments/rq4/config.json differs from the one this run used (config_sha256)")
    for split in R.SPLITS:
        if res["n_rois"][split] != len(lists[split]):
            problems.append(f"{split}: {res['n_rois'][split]} ROI computed, roi_lists.json has {len(lists[split])}")
    if problems:
        raise SystemExit("Stop: " + "\n  ".join(problems))
    return res


def copy_plan(run_dir, max_bytes):
    plan, skipped = [], []
    groups = [("summary", sorted(p for p in (run_dir / "summary").iterdir() if p.is_file())),
              ("figures", sorted(p for pattern in ("*.png", "*.jpg", "contact_sheet_labels.csv")
                                 for p in (run_dir / "figures").glob(pattern))),
              ("figures/cases", sorted((run_dir / "figures/cases").glob("*.png")))]
    for rel, paths in groups:
        for p in paths:
            plan.append((p, f"{rel}/{p.name}"))
    for name, target in RUN_FILES.items():
        if (run_dir / name).is_file():
            plan.append((run_dir / name, f"run/{target}"))
    kept = []
    for src, rel in plan:
        if src.suffix in (".tmp", ".npz") or src.stat().st_size > max_bytes:
            skipped.append(f"{rel} ({src.stat().st_size / 1e6:.1f} MB)")
        else:
            kept.append((src, rel))
    return kept, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="full")
    p.add_argument("--output-root", type=Path, default=R.REPO / "outputs/rq4")
    p.add_argument("--to", type=Path, default=R.REPO / "docs/reports/rq4")
    p.add_argument("--archive-sha256", default=None, help="SHA256 of rq4_full.tar on Drive (rq4_full.tar.sha256)")
    p.add_argument("--labels-only", action="store_true", help="only check the hand labels and print the table")
    p.add_argument("--max-mb", type=float, default=10.0)
    p.add_argument("--force", action="store_true", help="replace docs/reports/rq4/{summary,figures,run}")
    args = p.parse_args()
    for stream in (sys.stdout, sys.stderr):  # Windows terminals: never crash on non-ASCII text
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    run_dir = (args.output_root / args.run).resolve()
    labels_path = C.require(run_dir / "figures/contact_sheet_labels.csv",
                            f"Copy capstone_project/rq4/full from Drive to {run_dir} first (Phần F, 24.1).")
    table = label_table(labels_path)
    print_table(table)
    if args.labels_only:
        print("Labels OK.")
        return
    if not args.archive_sha256 or not re.fullmatch(r"[0-9a-f]{64}", args.archive_sha256.strip().lower()):
        raise SystemExit("Stop: --archive-sha256 needs the 64 hex characters of rq4_full.tar.sha256 on Drive")
    res = check_run(run_dir)
    dest = args.to.resolve()
    existing = [dest / d for d in ("summary", "figures", "run") if (dest / d).exists()]
    if existing and not args.force:
        raise SystemExit(f"Stop: {existing[0]} already exists; RQ4 results are committed once. "
                         f"Nothing was copied (use --force only after a new, versioned RQ4 run).")
    for folder in existing:
        shutil.rmtree(folder)
    kept, skipped = copy_plan(run_dir, args.max_mb * 1024 * 1024)
    for src, rel in kept:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
    C.save_json(dest / "shortcut_labels.json", table)
    C.save_json(dest / "SOURCE.json", dict(
        run=args.run, version=res["version"], config_sha256=res["config_sha256"],
        archive="capstone_project/rq4/rq4_full.tar", archive_sha256=args.archive_sha256.strip().lower(),
        copied_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        files=[rel for _, rel in kept] + ["shortcut_labels.json"], skipped=skipped,
        note="rois/, sigma/, pixel/ (per-ROI npz) stay in rq4_full.tar on Drive"))
    size = sum(src.stat().st_size for src, _ in kept)
    print(f"RQ4 {res['version']}: tau {res['tau']:.4f}, winner {res['winner']} ({res['winner_name']}), flags none")
    print(f"Copied {len(kept)} files ({size / 1e6:.1f} MB) into {dest}; wrote shortcut_labels.json and SOURCE.json")
    for item in skipped:
        print(f"  skipped (too large): {item}")
    print("Next: git add docs/reports/rq4, then commit (Huong dan Phan G, 25.7)")


if __name__ == "__main__":
    main()
