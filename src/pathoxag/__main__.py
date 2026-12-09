"""Command line of the pathoxag package.

  python -m pathoxag info                          versions and default paths
  python -m pathoxag verify-bundle [--bundle DIR]  check every file of the model bundle
  python -m pathoxag fetch-encoder [--bundle DIR]  download Virchow2 at the pinned revision and check it
  python -m pathoxag predict IMAGE... [--out-dir DIR]   prediction-only Evidence Contracts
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


def cmd_validate(args):
    from .contract import main
    return main([str(f) for f in args.files])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pathoxag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in [("info", cmd_info), ("verify-bundle", cmd_verify_bundle), ("fetch-encoder", cmd_fetch_encoder),
                       ("predict", cmd_predict), ("validate", cmd_validate)]:
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if name != "validate":
            p.add_argument("--bundle", default=None, help="model bundle folder (default models/pathoxag-v1)")
        if name in ("fetch-encoder", "predict"):
            p.add_argument("--device", default="cpu")
        if name == "predict":
            p.add_argument("images", nargs="+", type=Path)
            p.add_argument("--out-dir", default=None)
            p.add_argument("--batch", type=int, default=8)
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
