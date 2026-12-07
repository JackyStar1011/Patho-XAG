"""Copy the small result files that belong in Git into a folder laid out like the repo.

  python experiments/final/code/collect_for_git.py --to /path/to/for_git
  python experiments/final/code/collect_for_git.py               # local run: straight into this repo

Copies: tests/regression/expected_final.json, docs/MODEL_CARD.md and docs/reports/final/ (JSON results,
figures, contact sheets, prediction/decision tables, RQ3 addendum, S1 report). Large or private files
(checkpoints, features, contracts) are never copied.
"""
import shutil
from pathlib import Path

import fcommon as C

FILES = {
    "regression/expected_final.json": "tests/regression/expected_final.json",
    "MODEL_CARD.md": "docs/MODEL_CARD.md",
}
FOLDERS = {  # source folder in outputs/final -> repo folder, glob patterns
    ".": ("docs/reports/final", ["*.json"]),
    "figures": ("docs/reports/final/figures", ["*.png"]),
    "data_checks": ("docs/reports/final/data_checks", ["*.jpg", "*.csv"]),
    "predictions": ("docs/reports/final/predictions", ["*.csv"]),
    "decisions": ("docs/reports/final/decisions", ["*.csv"]),
    "regression": ("docs/reports/final/regression", ["*.csv"]),
    "rq3_addendum": ("docs/reports/final/rq3_addendum", ["*.md", "*.csv", "*.json"]),
    "s1": ("docs/reports/final/s1", ["s1_summary.csv", "s1_report.json"]),
    "contracts": ("docs/reports/final/contracts", ["summary.json", "agreement_test.csv"]),
}


def main():
    args = C.parse_args(__doc__, lambda p: p.add_argument("--to", type=C.Path, default=C.REPO,
                                                         help="default: the repo itself (local runs)"))
    dest = args.to.resolve()
    copied = []
    for src, rel in FILES.items():
        if (args.output / src).exists():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.output / src, dest / rel)
            copied.append(rel)
    for src, (rel, patterns) in FOLDERS.items():
        for pattern in patterns:
            for path in sorted((args.output / src).glob(pattern)):
                if path.is_file() and path.stat().st_size < 20 * 1024 * 1024:
                    (dest / rel).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, dest / rel / path.name)
                    copied.append(f"{rel}/{path.name}")
    print(f"Copied {len(copied)} files into {dest}:")
    for item in copied:
        print("  " + item)


if __name__ == "__main__":
    main()
