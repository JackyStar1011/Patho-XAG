"""RQ4 input check (about 1 minute; run before compute.py, on the laptop and again on the GPU machine).

Prints one line per item (OK / FAIL / WARN) and writes outputs/rq4/<run>/check.json. Exit code 1 when any FAIL.
Virchow2 weights are only looked up in the local Hugging Face cache (or PATHOXAG_VIRCHOW2_DIR): never downloaded here.
"""
import os
import shutil
import sys

import rcommon as R
from rcommon import C


def main():
    args = R.parse_args(__doc__)
    import torch
    import pathoxag
    from pathoxag import bundle as B
    from pathoxag.encoder import download, files_sha256
    from pathoxag.ensemble import sha256_file
    rows = []

    def item(name, ok, detail, warn=False):
        status = "OK" if ok else ("WARN" if warn else "FAIL")
        rows.append(dict(item=name, status=status, detail=str(detail)))
        print(f"  [{status:4}] {name}: {detail}", flush=True)

    print("RQ4 input check")
    item("python", sys.version_info[:2] >= (3, 10), sys.version.split()[0])
    item("pathoxag", tuple(int(x) for x in pathoxag.__version__.split(".")[:2]) >= (0, 2),
         f"{pathoxag.__version__} (need >= 0.2.0: pip install -e . again)")
    try:
        from pathoxag import evidence  # noqa: F401
        import scipy  # noqa: F401
        import matplotlib  # noqa: F401
        item("modules", True, "pathoxag.evidence, scipy, matplotlib")
    except ImportError as e:
        item("modules", False, e)
    item("config", True, f"{R.VERSION}, sha256 {R.config_hash()[:12]}")
    loc = R.CONFIG["localization"]
    survey = R.REPO / loc["survey"]
    if survey.exists():
        found = C.load_json(survey)["masks_found"]
        item("viec 19 (masks)", found == loc["enabled"], f"survey masks_found={found}, config localization.enabled="
             f"{loc['enabled']}" + ("" if found == loc["enabled"] else " -> send the survey to Claude"))
    else:
        item("viec 19 (masks)", False, f"{loc['survey']} missing: run check_masks.py (viec 19)", warn=True)

    problems, _ = B.check(args.bundle) if args.bundle.exists() else ([f"{args.bundle} not found"], None)
    item("bundle", not problems, "intact" if not problems else "; ".join(problems[:3]))
    bundle = B.load(args.bundle, verify=False) if not problems else None

    if bundle:
        snap = os.environ.get("PATHOXAG_VIRCHOW2_DIR")
        try:
            snap = snap or download(bundle.encoder["revision"], local_files_only=True)
            actual = files_sha256(snap, list(bundle.encoder["files_sha256"]))
            same = all(actual.get(k) == v for k, v in bundle.encoder["files_sha256"].items())
            item("Virchow2 weights", same, f"{snap} ({'hashes match RQ3' if same else 'HASHES DIFFER'})")
        except Exception as e:  # not in the cache
            item("Virchow2 weights", False, f"not in the local cache ({type(e).__name__}); run: python -m pathoxag fetch-encoder")

    try:
        record = C.feature_record(args.rq3_output, "virchow2")
        item("RQ3 features", True, f"{args.rq3_output} ({len(record['shards_sha256'])} shards, 14401 ROI)")
    except (SystemExit, AssertionError, KeyError) as e:
        item("RQ3 features", False, f"{args.rq3_output}: {e}")

    for s in R.SPLITS:
        try:
            d, p = R.decisions(s), R.predictions(s)
            item(f"Phan B {s}", len(d) == len(p) and set(d.roi_id) == set(p.roi_id), f"{len(d)} ROI (decisions + predictions)")
        except SystemExit as e:
            item(f"Phan B {s}", False, e)

    if args.data is None or not args.data.exists():
        item("CAMEL_dedup", False, f"{args.data}: set \"data\" in experiments/final/local_paths.json")
    else:
        lists = R.roi_lists(args.smoke)
        meta = R.manifest()
        needed = sorted(set(lists["val"]) | set(lists["test"]))
        missing = [r for r in needed if not (args.data / meta.loc[r, "path"]).exists()]
        sample = needed[:: max(1, len(needed) // 10)][:10]
        bad = [r for r in sample if r not in missing and sha256_file(args.data / meta.loc[r, "path"]) != meta.loc[r, "file_sha256"]]
        item("CAMEL_dedup", not missing and not bad,
             f"{len(needed)} images needed, {len(missing)} missing, {len(bad)} of {len(sample)} sampled differ")
        item("ROI lists", all(lists[k] for k in ["val", "test", "pixel", "sigma", "encode_check"]),
             ", ".join(f"{k} {len(v)}" for k, v in lists.items()))

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        item("GPU", props.total_memory > 20e9, f"{props.name}, {props.total_memory / 1e9:.0f} GB", warn=True)
    else:
        item("GPU", args.smoke, "none (CPU is fine for --smoke only)", warn=True)
    free = shutil.disk_usage(args.output_root).free / 1e9
    need = 0.2 if args.smoke else 5.0
    item("disk", free > need, f"{free:.0f} GB free in {args.output_root} (need about {need} GB)")
    item("device", True, args.device)

    failed = [r for r in rows if r["status"] == "FAIL"]
    C.save_json(args.run_dir / "check.json", dict(rows=rows, passed=not failed, provenance=R.provenance(args, bundle)))
    print(f"\n{len(rows)} items: {len(rows) - len(failed)} OK/WARN, {len(failed)} FAIL -> "
          f"{'READY' if not failed else 'NOT READY'}  ({args.run_dir / 'check.json'})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
