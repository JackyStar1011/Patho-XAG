"""List CAMEL_dedup image files (paths relative to the CAMEL_dedup folder, one per line) for
`rclone copy --files-from`: val + test by default (RQ4, việc 22), every ROI with --all (S1, việc 23).

  python experiments/rq4/code/list_images.py --out /workspace/valtest.txt
  python experiments/rq4/code/list_images.py --all --out /workspace/all.txt
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/final/code"))
import fcommon as C  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    p.add_argument("--all", action="store_true", help="every ROI of CAMEL_dedup (train + val + test)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", type=Path, default=None, help="CAMEL_dedup folder: count the listed files present there")
    args = p.parse_args()
    rows = C.rows()
    if not args.all:
        rows = rows[rows.split.isin(args.splits)]
    paths = sorted(rows.path.str.replace("\\", "/", regex=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(paths) + "\n", encoding="utf-8")
    which = "all splits" if args.all else " + ".join(args.splits)
    print(f"{len(paths)} images ({which}) listed in {args.out}")
    if args.check:
        missing = [q for q in paths if not (args.check / q).exists()]
        print(f"present in {args.check}: {len(paths) - len(missing)}/{len(paths)}"
              + (f"; missing e.g. {missing[:3]}" if missing else ""))
        sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
