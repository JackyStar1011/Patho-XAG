"""Việc 19: does the CAMEL release we have contain pixel-level masks? (laptop, a few minutes on Google Drive)

  python experiments/rq4/code/check_masks.py --camel-root "G:/My Drive/capstone_project/Dataset/CAMEL"

Walks the original CAMEL folder (file names and sizes only; a few files are opened), counts files by extension,
lists names that look like masks / annotations, image files that are not one of the 15,403 CAMEL ROIs of the
Phần A audit (data/metadata/v2: manifest.csv = 14,401 kept + dedup_map.csv = the 1,002 removed duplicates and
their representatives), and audited ROIs missing from the folder. Writes docs/reports/rq4/camel_mask_survey.json
(no absolute path is stored).
Verdict masks_found = true when an image that is not an audited ROI has a mask-like name, or an extra image is
single-channel (binary / grey masks).
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/final/code"))
import fcommon as C  # noqa: E402

MASK_WORDS = re.compile(r"(mask|ground.?truth|(^|[^a-z])gt([^a-z]|$)|annot|segment|(^|[^a-z])seg([^a-z]|$)|contour|polygon|label)",
                        re.IGNORECASE)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ANNOTATION_EXT = {".xml", ".json", ".geojson", ".csv", ".txt", ".mat", ".npy", ".npz", ".h5", ".zip", ".rar", ".7z", ".tar", ".gz"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camel-root", type=Path, required=True, help="original CAMEL folder (not CAMEL_dedup)")
    p.add_argument("--out", type=Path, default=REPO / "docs/reports/rq4/camel_mask_survey.json")
    p.add_argument("--open", type=int, default=8, help="extra images to open and read the colour mode of")
    args = p.parse_args()
    root = args.camel_root
    if not root.is_dir():
        raise SystemExit(f"Not a folder: {root}")
    meta = REPO / "data/metadata/v2"
    kept = set(pd.read_csv(meta / "manifest.csv", usecols=["filename"]).filename)  # 14,401 ROIs of CAMEL_dedup
    known = kept | set(pd.read_csv(meta / "dedup_map.csv", usecols=["filename"]).filename)  # all 15,403 source ROIs
    by_ext, folders = Counter(), Counter()
    images, mask_named, annotation_files = [], [], []
    n_files = total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        dirnames.sort()
        for name in sorted(filenames):
            n_files += 1
            ext = Path(name).suffix.lower()
            by_ext[ext or "(none)"] += 1
            rel = (rel_dir / name).as_posix()
            try:
                total_bytes += (Path(dirpath) / name).stat().st_size
            except OSError:
                pass
            folders[rel_dir.as_posix()] += 1
            mask_like = bool(MASK_WORDS.search(rel))
            if ext in IMAGE_EXT:
                images.append((rel, name, mask_like))
            if mask_like:
                mask_named.append(rel)
            if ext in ANNOTATION_EXT:
                annotation_files.append(rel)
        if n_files and n_files % 2000 == 0:
            print(f"  {n_files} files ...", flush=True)
    # one copy of each audited ROI image counts as the ROI (a copy in a mask-like folder only if there is no other);
    # every other image is "extra", e.g. mask/<roi>.png next to patches-0/<roi>.png
    roi_copy = {}
    for rel, name, mask_like in sorted(images, key=lambda t: t[2]):
        if name in known and name not in roi_copy:
            roi_copy[name] = rel
    chosen = set(roi_copy.values())
    roi_images = len(chosen)
    extra = [(rel, mask_like) for rel, name, mask_like in images if rel not in chosen]
    mask_images = [rel for rel, mask_like in extra if mask_like]
    extra_images = mask_images + [rel for rel, mask_like in extra if not mask_like]
    missing = sorted(known - set(roi_copy))
    heads = []
    for rel in annotation_files[:10]:  # first lines of small text files (e.g. an image-level label table)
        path = root / rel
        if Path(rel).suffix.lower() in {".csv", ".txt", ".json"} and path.stat().st_size < 5e6:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                lines = [next(f, "").rstrip("\n")[:200] for _ in range(3)]
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                n_lines = sum(1 for _ in f)
            heads.append(dict(file=rel, lines=n_lines, first_lines=lines))
    modes = []
    from PIL import Image
    for rel in extra_images[:args.open]:
        try:
            with Image.open(root / rel) as im:
                modes.append(dict(file=rel, mode=im.mode, size=list(im.size)))
        except Exception as e:  # unreadable or not an image
            modes.append(dict(file=rel, mode=None, error=type(e).__name__))
    single_channel = [m for m in modes if m.get("mode") in ("1", "L", "P", "I", "I;16")]
    masks_found = bool(mask_images or single_channel)
    survey = dict(
        task="viec 19: pixel-level masks in CAMEL", root_name="/".join(root.resolve().parts[-2:]),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), n_files=n_files,
        total_gb=round(total_bytes / 1e9, 2), by_extension=dict(by_ext.most_common()),
        n_folders=len(folders), largest_folders=dict(folders.most_common(12)),
        roi_images_matching_audit=roi_images, audit_roi_images=len(known),
        audit_rois_missing=len(missing), audit_rois_missing_used_in_dedup=len(set(missing) & kept),
        audit_rois_missing_examples=missing[:20], annotation_file_heads=heads,
        extra_images=len(extra_images), extra_image_examples=extra_images[:20], extra_image_modes=modes,
        mask_named=len(mask_named), mask_named_examples=mask_named[:30], mask_named_images=len(mask_images),
        annotation_files=len(annotation_files), annotation_file_examples=annotation_files[:30],
        masks_found=masks_found,
        verdict=("Co file giong mat na pixel: dung lai, gui Claude truoc khi chot viec 20" if masks_found else
                 "Khong co mat na pixel: chi co nhan muc anh; khong do pointing game / IoU, ghi vao phan han che"))
    C.save_json(args.out, survey)
    print(f"\nfiles {n_files} ({survey['total_gb']} GB) by extension: {dict(by_ext.most_common(8))}")
    print(f"ROI images matching the Phan A audit: {roi_images} of {len(known)}; missing here: {len(missing)} "
          f"({len(set(missing) & kept)} of them in CAMEL_dedup)")
    print(f"other images: {len(extra_images)}  mask-like names: {len(mask_named)} ({len(mask_images)} images)  "
          f"annotation-type files: {len(annotation_files)}")
    for name in (mask_named[:5] + annotation_files[:5] + extra_images[:5]):
        print(f"  - {name}")
    for h in heads:
        print(f"  {h['file']} ({h['lines']} lines) starts with: {' | '.join(h['first_lines'])}")
    if missing:
        print(f"  missing audit ROIs, e.g. {', '.join(missing[:5])}")
    print(f"\nmasks_found = {masks_found} -> {survey['verdict']}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
