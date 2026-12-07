"""Step 0: get the RQ3 results this work needs and check them before step 1.

  verify   --archive FILE [FILE ...] --sha-json SHA256.json
                                                   SHA256 of each downloaded archive, compared with the Drive list
  extract  --archive rq3_results.tar.gz [features_virchow2.tar ...] --to DIR
                                                   unpack only the needed RQ3 files (streaming, any top folder).
                                                   A features_<encoder>.tar is placed in <RQ3 root>/features/<encoder>/;
                                                   given alone, it goes into the RQ3 root saved in local_paths.json
  find     --search DIR                            print the RQ3 root (folder holding config/experiment.json)
           add --save to extract/find to store the RQ3 root in experiments/final/local_paths.json
  check    [--rq3-output DIR] [--data DIR]         list what is present/missing and which steps need it
  subset   --rq3-output SRC --to DEST              copy only the needed files (about 4 GB) e.g. to your own Drive

No step writes into the source folder or archive.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile

import fcommon as C

SEEDS = [42, 43, 44, 45, 46]
# paths relative to the RQ3 root that later steps read
NEEDED = [
    r"config/[^/]+",
    r"code/[^/]+\.py",
    r"artifacts/[^/]+\.(csv|json)",
    r"artifacts/splits/[^/]+",
    r"runs/virchow2_s\d+/(best\.pt|val\.csv|test\.csv|config\.json|complete\.json)",
    r"runs/(phikonv2|uni)_s\d+/(test\.csv|val\.csv)",
    r"features/virchow2/[^/]+",
    r"features/[^/]+/(config\.json|complete\.json)",
    r"benchmarks/[^/]+/batch_plan\.json",
]
PATTERN = re.compile(r"^(?:.*/)?(" + "|".join(NEEDED) + r")$")


def relative_needed(name):
    m = PATTERN.match(name.replace("\\", "/"))
    return m.group(1) if m else None


FEATURE_FILE = re.compile(r"^(part_\d+\.h5|config\.json|complete\.json)$")


def feature_encoder(archive):
    """'features_virchow2.tar' -> 'virchow2'; None for any other archive."""
    m = re.match(r"features_([A-Za-z0-9]+)\.tar", Path(archive).name)
    return m.group(1).lower() if m else None


def _copy_member(tar, member, dest):
    if dest.exists() and dest.stat().st_size == member.size:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".part")
    with tar.extractfile(member) as src, open(temp, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)
    os.replace(temp, dest)
    return True


def extract_results(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    count = size = 0
    with tarfile.open(archive, mode="r|*") as tar:
        for member in tar:
            if not member.isfile() or relative_needed(member.name) is None:
                continue
            if os.path.isabs(member.name) or ".." in Path(member.name).parts:
                raise SystemExit(f"Unsafe path in archive: {member.name}")
            if sys.version_info >= (3, 12):
                tar.extract(member, target, filter="data")
            else:
                tar.extract(member, target)
            count += 1
            size += member.size
            if count % 50 == 0:
                print(f"  {count} files, {size / 1e9:.2f} GB", flush=True)
    print(f"{Path(archive).name}: {count} files ({size / 1e9:.2f} GB) into {target}")


def extract_features(archive, root, encoder):
    """Shards keep only their file name, so any folder layout inside the tar works."""
    out = root / "features" / encoder
    keep_shards = encoder == "virchow2"          # other encoders: only config/complete (RQ3 addendum)
    count = size = 0
    with tarfile.open(archive, mode="r|*") as tar:
        for member in tar:
            name = Path(member.name.replace("\\", "/")).name
            if not member.isfile() or not FEATURE_FILE.match(name):
                continue
            if name.startswith("part_") and not keep_shards:
                continue
            if _copy_member(tar, member, out / name):
                count += 1
                size += member.size
                if count % 50 == 0:
                    print(f"  {count} files, {size / 1e9:.2f} GB", flush=True)
    print(f"{Path(archive).name}: {count} files ({size / 1e9:.2f} GB) into {out}")


def extract(archives, target, saved_root=None):
    archives = [Path(a) for a in archives]
    for a in archives:
        if not a.exists():
            raise SystemExit(f"Archive not found: {a}")
    results = [a for a in archives if feature_encoder(a) is None]
    features = [a for a in archives if feature_encoder(a) is not None]
    root = None
    for a in results:
        if target is None:
            raise SystemExit("--to is required for rq3_results.tar.gz")
        extract_results(a, target)
        root = find(target)
    if features:
        root = root or saved_root
        if root is None:
            raise SystemExit("Give rq3_results.tar.gz in the same command, or run extract --save for it first")
        for a in features:
            extract_features(a, Path(root), feature_encoder(a))
    return root


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    total, done, step = path.stat().st_size, 0, 1_000_000_000
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
            done += len(block)
            if done // step != (done - len(block)) // step:
                print(f"  {path.name}: {done / 1e9:.1f} / {total / 1e9:.1f} GB", flush=True)
    return h.hexdigest()


def verify(archives, sha_json):
    """Looks for each file's SHA256 anywhere in SHA256.json, whatever its layout."""
    listed = set(re.findall(r"[0-9a-fA-F]{64}", Path(sha_json).read_text(encoding="utf-8"))) if sha_json else set()
    listed = {x.lower() for x in listed}
    ok = True
    for a in archives:
        digest = sha256_file(Path(a))
        status = "OK  " if digest in listed else ("????" if not listed else "MISS")
        ok &= digest in listed
        print(f"{status} {Path(a).name}  sha256={digest}")
    if not listed:
        print("No --sha-json given: compare the hashes above with SHA256.json by eye.")
    elif ok:
        print("All archives match SHA256.json.")
    else:
        print("MISS: the file differs from the one listed on Drive (download again).")
    return ok


def find(search):
    hits = sorted(Path(search).rglob("config/experiment.json"), key=lambda p: len(p.parts))
    hits = [h for h in hits if '"encoders"' in h.read_text(encoding="utf-8")]
    if not hits:
        raise SystemExit(f"No RQ3 root (config/experiment.json) found under {search}")
    root = hits[0].parents[1]
    print(root)
    return root


def check(rq3, data=None):
    rows = []

    def item(name, ok, steps, detail=""):
        rows.append((name, ok, steps, detail))

    item("config/experiment.json", (rq3 / "config/experiment.json").exists(), "all")
    item("config/revisions.json", (rq3 / "config/revisions.json").exists(), "provenance, 9",
         "missing only matters for re-encoding/step 9")
    for s in SEEDS:
        run = rq3 / f"runs/virchow2_s{s}"
        missing = [f for f in ["best.pt", "val.csv", "test.csv"] if not (run / f).exists()]
        item(f"runs/virchow2_s{s}", not missing, "1-8", "missing " + ", ".join(missing) if missing else "")
    feat = rq3 / "features/virchow2"
    shards = sorted(feat.glob("part_*.h5"))
    expected = None
    if (feat / "complete.json").exists():
        import json
        expected = len(json.loads((feat / "complete.json").read_text())["shards_sha256"])
    item("features/virchow2", bool(shards) and expected == len(shards) and (feat / "config.json").exists(), "1, 6",
         f"{len(shards)} shards, {sum(p.stat().st_size for p in shards) / 1e9:.2f} GB, expected {expected}")
    for enc in ["phikonv2", "uni"]:
        n = sum((rq3 / f"runs/{enc}_s{s}/test.csv").exists() for s in SEEDS)
        item(f"runs/{enc}_s*/test.csv", n == 5, "addendum", f"{n}/5 seeds")
    n_plans = len(list(rq3.glob("benchmarks/*/batch_plan.json")))
    item("benchmarks/*/batch_plan.json", n_plans >= 7, "addendum", f"{n_plans}/7 encoders")
    n_cfg = len(list(rq3.glob("features/*/config.json")))
    lacking = ""
    if (rq3 / "config/experiment.json").exists():
        import json
        names = json.loads((rq3 / "config/experiment.json").read_text(encoding="utf-8")).get("encoders", {})
        absent = [n for n in names if not (rq3 / f"features/{n}/config.json").exists()]
        lacking = f" (missing: {', '.join(absent)})" if absent else ""
    item("features/*/config.json", n_cfg >= 7, "addendum", f"{n_cfg}/7 encoders{lacking}")
    item("code/ + artifacts/", (rq3 / "code/encode.py").exists() and (rq3 / "artifacts/splits/frozen.json").exists(),
         "re-encode/retrain only")
    if data is not None:
        import pandas as pd
        manifest = pd.read_csv(Path(__file__).resolve().parents[3] / "data/metadata/v2/manifest.csv")
        sample = manifest.sample(20, random_state=0).path
        found = sum((data / p).exists() for p in sample)
        item("CAMEL_dedup images", found == 20, "4, 6, 9", f"{found}/20 sampled files found under {data}")

    width = max(len(r[0]) for r in rows)
    print(f"RQ3 root: {rq3}\n")
    for name, ok, steps, detail in rows:
        print(f"{'OK  ' if ok else 'MISS'} {name:<{width}}  needed by: {steps:<15} {detail}")
    plan = rq3 / "benchmarks/virchow2/batch_plan.json"
    if plan.exists():
        import json
        pps = json.loads(plan.read_text(encoding="utf-8"))["selected"]["patches_per_second"]
        hours = 14401 * 25 / pps / 3600
        print(f"\nGPU time on the RQ3 GPU (Virchow2, FP32, {pps:.0f} patches/s from batch_plan.json):")
        print(f"  re-encode all 14,401 ROI (only if features/virchow2 is missing): ~{hours:.1f} h + verify_data ~0.2 h")
        print(f"  step 9 (S1), per stain variant: ~{hours:.1f} h encode + ~0.2 h training (5 seeds); two variants ~{2 * hours + 0.4:.1f} h")
    core = all(ok for name, ok, steps, _ in rows if steps in ("all", "1-8", "1, 6"))
    print("\nSteps 1-8 can run." if core else
          "\nSteps 1-8 CANNOT run yet: see README section 'Thiếu đặc trưng hoặc checkpoint'.")
    return core


def subset(rq3, dest):
    copied = size = 0
    for path in rq3.rglob("*"):
        rel = path.relative_to(rq3).as_posix()
        if path.is_file() and relative_needed(rel) == rel:
            out = dest / rel
            if out.exists() and out.stat().st_size == path.stat().st_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out)
            copied += 1
            size += path.stat().st_size
            if copied % 50 == 0:
                print(f"  {copied} files, {size / 1e9:.2f} GB", flush=True)
    print(f"Copied {copied} files ({size / 1e9:.2f} GB) to {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["verify", "extract", "find", "check", "subset"])
    p.add_argument("--archive", type=Path, nargs="+")
    p.add_argument("--sha-json", type=Path)
    p.add_argument("--to", type=Path)
    p.add_argument("--search", type=Path)
    p.add_argument("--rq3-output", type=Path, default=C.default_path("PATHOXAG_RQ3_ROOT", "rq3_output"))
    p.add_argument("--data", type=Path, default=C.default_path("CAMEL_ROOT", "data"))
    p.add_argument("--save", action="store_true", help="store the RQ3 root found in local_paths.json")
    a = p.parse_args()
    if a.action == "verify":
        sys.exit(0 if verify(a.archive, a.sha_json) else 1)
    if a.action in ("extract", "find"):
        root = extract(a.archive, a.to, a.rq3_output) if a.action == "extract" else find(a.search)
        if a.save and root is not None:
            C.save_local_path("rq3_output", root)
    elif a.action == "check":
        if a.rq3_output is None:
            raise SystemExit("--rq3-output is required (or set rq3_output in experiments/final/local_paths.json)")
        sys.exit(0 if check(a.rq3_output, a.data) else 1)
    else:
        subset(a.rq3_output, a.to)


if __name__ == "__main__":
    main()
