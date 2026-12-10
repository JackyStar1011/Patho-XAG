"""Command line of the pathoxag package.

  python -m pathoxag info                          versions and default paths
  python -m pathoxag verify-bundle [--bundle DIR]  check every file of the model bundle
  python -m pathoxag fetch-encoder [--bundle DIR]  download Virchow2 at the pinned revision and check it
  python -m pathoxag predict IMAGE... [--out-dir DIR]   prediction-only Evidence Contracts
  python -m pathoxag analyze IMAGE... [--out-dir DIR]   full Evidence Engine (classification + evidence + visuals)
  python -m pathoxag analyze-batch DIR --out-dir DIR    run Evidence Engine on a folder of ROIs
  python -m pathoxag validate FILE...              check Evidence Contract files
The bundle folder defaults to $PATHOXAG_BUNDLE, else models/pathoxag-v1 under the current folder.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from . import __version__


def _bundle_dir(value):
    return Path(value or os.environ.get("PATHOXAG_BUNDLE") or Path("models") / "pathoxag-v1")


def cmd_info(args):
    import platform
    import torch
    from . import contract
    print(f"pathoxag {__version__} ({Path(__file__).resolve().parent})")
    print(f"python {platform.python_version()}, torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
    print(f"contract schema: {contract.SCHEMA_FILE}")
    print(f"bundle folder: {_bundle_dir(args.bundle).resolve()}")
    print(f"HF_HOME: {os.environ.get('HF_HOME', '(not set: ~/.cache/huggingface)')}")
    return 0


def cmd_verify_bundle(args):
    from .bundle import check, load
    path = _bundle_dir(args.bundle)
    problems, extra = check(path)
    if problems:
        print(f"BUNDLE NOT OK: {path}")
        for p in problems:
            print(f"  - {p}")
        return 1
    b = load(path, verify=False)
    size = sum(r["bytes"] for r in b.manifest["files"].values())
    print(f"bundle {b.name} {b.version}: {len(b.manifest['files'])} files, {size / 1e6:.1f} MB, all SHA256 OK")
    print(f"bundle.json sha256 {b.sha256}")
    advisory = b.manifest["decision"].get("evidence_mode") == "advisory"
    print(f"seeds {b.seeds}; decision rule {b.manifest['decision']['version']}, evidence gate "
          f"{'on' if b.manifest['decision']['evidence_gate_enabled'] else 'off'}"
          f"{' (advisory: RQ4 evidence flagged, never used to abstain)' if advisory else ''}")
    ev = b.manifest.get("evidence")
    if ev:
        print(f"evidence (RQ4 {ev['protocol']}): method {ev['winner']}, tau {ev['tau']:.4f}, top-{ev['top_k']} patches "
              f"with tissue >= {ev['min_patch_tissue']:g}")
    print(f"encoder {b.encoder['repo']} @ {b.encoder['revision']} (not included; fetch-encoder downloads it)")
    for name in extra:
        print(f"  note: extra file not in bundle.json: {name}")
    return 0


def cmd_fetch_encoder(args):
    from .bundle import load
    from .encoder import Virchow2Encoder
    b = load(_bundle_dir(args.bundle))
    started = time.perf_counter()
    print(f"Virchow2 @ {b.encoder['revision']}: downloading if needed, then checking (2.5 GB) ...", flush=True)
    enc = Virchow2Encoder(b.encoder["revision"], expected=b.encoder, device=args.device)
    print(f"snapshot: {enc.snapshot_dir}")
    for name, digest in b.encoder["files_sha256"].items():
        print(f"  {name}: sha256 OK ({digest[:12]}...)")
    print(f"  state dict hash OK ({enc.weights_state_sha256[:12]}...)")
    print(f"  transform OK: {' '.join(str(enc.transform).split())}")
    print(f"Virchow2 matches RQ3 ({time.perf_counter() - started:.0f} s)")
    return 0


def cmd_predict(args):
    from .predictor import Predictor
    predictor = Predictor(_bundle_dir(args.bundle), device=args.device, batch=args.batch)
    out_dir = Path(args.out_dir) if args.out_dir else None
    for image in args.images:
        contract = predictor.analyze(image)
        p = contract["prediction"]
        print(f"{contract['case_id']}: {p['label']} P={p['prob_calibrated']:.4f} {p['decision']}"
              f"{' (' + p['abstain_reason'] + ')' if p['abstain_reason'] else ''}, "
              f"tissue {contract['quality']['tissue_fraction']:.3f}, {contract['provenance']['seconds']:.1f} s", flush=True)
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / f"{contract['case_id']}.json"
            target.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  saved {target}")
    return 0


def _print_contract_summary(contract):
    p = contract["prediction"]
    n_ver = sum(1 for item in contract.get("evidence", []) if item.get("verified"))
    print(f"{contract['case_id']}: {p['label']} P={p['prob_calibrated']:.4f} {p['decision']}"
          f"{' (' + p['abstain_reason'] + ')' if p['abstain_reason'] else ''}, "
          f"tissue {contract['quality']['tissue_fraction']:.3f}, "
          f"verified {n_ver}/{len(contract.get('evidence', []))}, "
          f"{contract['provenance']['seconds']:.1f} s", flush=True)


def cmd_analyze(args):
    from .engine import EvidenceEngine
    engine = EvidenceEngine(_bundle_dir(args.bundle), device=args.device, batch=args.batch)
    out_dir = Path(args.out_dir) if args.out_dir else None
    for image in args.images:
        contract = engine.analyze(image, out_dir=out_dir, include_heatmap=not args.no_heatmap)
        _print_contract_summary(contract)
        if out_dir:
            print(f"  saved {out_dir / (contract['case_id'] + '.json')}")
    return 0


SUMMARY_FIELDS = ["case_id", "source_name", "label", "prob_calibrated", "decision", "abstain_reason",
                  "tissue_fraction", "n_evidence", "n_verified", "advisory_flag", "seconds", "t_tissue",
                  "t_encode", "t_encode_blurred", "t_evidence", "t_assets", "error"]


def _summary_row(path, contract, error, timings):
    row = dict.fromkeys(SUMMARY_FIELDS, "")
    row.update(case_id=path.stem, source_name=path.name, error=error or "")
    if contract is not None:
        p, ev = contract["prediction"], contract["evidence"]
        row.update(case_id=contract["case_id"], label=p["label"], prob_calibrated=f"{p['prob_calibrated']:.6f}",
                   decision=p["decision"], abstain_reason=p["abstain_reason"] or "",
                   tissue_fraction=f"{contract['quality']['tissue_fraction']:.6f}", n_evidence=len(ev),
                   n_verified=sum(1 for e in ev if e["verified"]),
                   advisory_flag=int(any(w.startswith("no_verified_evidence:") for w in contract.get("warnings", []))),
                   seconds=contract["provenance"]["seconds"])
        row.update({f"t_{k}": v for k, v in timings.items() if f"t_{k}" in row})
    return row


def cmd_analyze_batch(args):
    import csv
    from .engine import EvidenceEngine, list_images
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    engine = EvidenceEngine(_bundle_dir(args.bundle), device=args.device, batch=args.batch)
    print(f"Engine ready in {time.perf_counter() - started:.1f} s on {args.device}", flush=True)
    total = len(list_images(args.input_dir, args.recursive))
    summary = out_dir / "summary.csv"
    new_file = not summary.exists() or not args.skip_existing
    done = failed = 0
    with summary.open("w" if new_file else "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new_file:
            writer.writeheader()
        for path, contract, error, timings in engine.iter_batch(
                args.input_dir, out_dir=out_dir, recursive=args.recursive, skip_existing=args.skip_existing,
                include_heatmap=not args.no_heatmap):
            done += 1
            writer.writerow(_summary_row(path, contract, error, timings))
            f.flush()
            if error:
                failed += 1
                print(f"[{done}/{total}] FAILED {path.name}: {error}", flush=True)
            else:
                print(f"[{done}/{total}] ", end="")
                _print_contract_summary(contract)
    print(f"done: {done - failed} contract(s), {failed} failed, saved to {out_dir} (summary.csv)")
    return 1 if failed else 0


def cmd_validate(args):
    from .contract import main
    return main([str(f) for f in args.files])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pathoxag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in [("info", cmd_info), ("verify-bundle", cmd_verify_bundle), ("fetch-encoder", cmd_fetch_encoder),
                       ("predict", cmd_predict), ("analyze", cmd_analyze), ("analyze-batch", cmd_analyze_batch),
                       ("validate", cmd_validate)]:
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if name != "validate":
            p.add_argument("--bundle", default=None, help="model bundle folder (default models/pathoxag-v1)")
        if name in ("fetch-encoder", "predict", "analyze", "analyze-batch"):
            p.add_argument("--device", default="cpu")
        if name in ("predict", "analyze", "analyze-batch"):
            p.add_argument("--batch", type=int, default=8)
        if name in ("predict", "analyze"):
            p.add_argument("images", nargs="+", type=Path)
            p.add_argument("--out-dir", default=None)
        if name in ("analyze", "analyze-batch"):
            p.add_argument("--no-heatmap", action="store_true", help="skip in-patch Grad-CAM heatmap generation")
        if name == "analyze-batch":
            p.add_argument("input_dir", type=Path)
            p.add_argument("--out-dir", required=True, type=Path)
            p.add_argument("--recursive", action="store_true")
            p.add_argument("--skip-existing", action="store_true",
                           help="resume: skip images whose contract already exists in --out-dir")
        if name == "validate":
            p.add_argument("files", nargs="*", type=Path)
    for stream in (sys.stdout, sys.stderr):  # Windows terminals: never crash on non-ASCII text
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
