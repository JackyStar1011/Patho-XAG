"""Build the model bundle models/pathoxag-v1 (việc 18), or pack it into one zip for Drive.

  python scripts/build_bundle.py            build (stops if the folder exists; --force rebuilds)
  python scripts/build_bundle.py pack       verify, then write outputs/bundle/pathoxag-v1.zip + .sha256

Inputs: the 5 checkpoints from the RQ3 output (runs/virchow2_s<seed>/best.pt; path from
experiments/final/local_paths.json, "rq3_output") and the final-model JSON files committed in
docs/reports/final. Every checkpoint must have the SHA256 recorded in final_model.json.
Virchow2 weights are never copied: the bundle records their revision and hashes only.
models/ and outputs/ are ignored by Git.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import sys
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments/final/code"))

import fcommon as C  # noqa: E402
import pathoxag  # noqa: E402
from pathoxag import bundle as B, grid  # noqa: E402
from pathoxag.ensemble import sha256_file  # noqa: E402
from pathoxag.transmil import VARIANT  # noqa: E402

JSON_FILES = ["final_model.json", "calibration.json", "thresholds.json", "tissue_gate.json", "decision_rule.json"]

README = """# {name} (model bundle)

Final Patho-XAG model: frozen Virchow2 + corrected TransMIL, mean logit of {n} seeds ({seeds}),
temperature scaling, decision rule {rule_version} (evidence gate {gate}).

- `checkpoints/transmil_s<seed>.pt`: RQ3 best.pt files, byte-identical (SHA256 in bundle.json and final_model.json).
- `final_model.json`, `calibration.json`, `thresholds.json`, `tissue_gate.json`, `decision_rule.json`: Phần B results.
- `bundle.json`: SHA256 and size of every file; Virchow2 revision and hashes; data hashes.

Virchow2 weights are NOT included (CC-BY-NC-ND-4.0, gated). With your own approved Hugging Face
access run `python -m pathoxag fetch-encoder --bundle <this folder>`; it downloads revision
{revision} and checks it against the hashes recorded here.

Check the bundle: `python -m pathoxag verify-bundle --bundle <this folder>`.
For research and teaching use within the Patho-XAG capstone project only; not for clinical use.
"""


def build(args):
    final_dir, out = args.final_dir, args.out
    final = C.load_json(C.require(final_dir / "final_model.json", "Commit Phần B results (docs/reports/final)."))
    for name in JSON_FILES:
        C.require(final_dir / name, "Phần B result missing.")
    rule = C.load_json(final_dir / "decision_rule.json")
    if args.rq3_output is None:
        raise SystemExit("rq3_output is not set: add it to experiments/final/local_paths.json or pass --rq3-output")
    enc_name, seeds = final["encoder"], final["seeds"]
    sources = {}
    for seed in seeds:
        src = C.require(C.run_folder(args.rq3_output, enc_name, seed) / "best.pt", "Check rq3_output (Phần A).")
        digest = sha256_file(src)
        recorded = final["checkpoints"][str(seed)]["sha256"]
        status = "OK" if digest == recorded else "DIFFERENT"
        print(f"checkpoint seed {seed}: {src.stat().st_size / 1e6:.1f} MB sha256 {digest[:12]}... {status} "
              f"(final_model.json {recorded[:12]}...)", flush=True)
        if digest != recorded:
            raise SystemExit(f"Stop: {src} is not the checkpoint recorded in final_model.json.")
        sources[seed] = src
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} already exists. Check it with 'python -m pathoxag verify-bundle', "
                             f"or rebuild with --force.")
        if not (out / B.MANIFEST).exists():
            raise SystemExit(f"{out} exists but is not a bundle; remove it by hand.")
        shutil.rmtree(out)
    tmp = out.with_name(out.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "checkpoints").mkdir(parents=True)
    for seed, src in sources.items():
        shutil.copyfile(src, tmp / "checkpoints" / f"transmil_s{seed}.pt")
    for name in JSON_FILES:
        shutil.copyfile(final_dir / name, tmp / name)
    provenance = final["features"]["encoder_provenance"]
    (tmp / "README.md").write_text(README.format(
        name=args.name, n=len(seeds), seeds=", ".join(map(str, seeds)), rule_version=rule["version"],
        gate="on" if rule["rule"]["evidence"]["enabled"] else "off (RQ4 pending)",
        revision=provenance["revision"]), encoding="utf-8")
    files = {p.relative_to(tmp).as_posix(): dict(sha256=sha256_file(p), bytes=p.stat().st_size)
             for p in sorted(tmp.rglob("*")) if p.is_file()}
    import torch
    manifest = dict(
        format=B.FORMAT, name=args.name, model_version=args.model_version,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        description="Frozen Virchow2 + corrected TransMIL, 5-seed mean-logit ensemble, temperature scaling, "
                    "decision rule with tissue and uncertainty gates",
        encoder=dict(name=enc_name, repo=provenance["repo"], revision=provenance["revision"],
                     files_sha256=provenance["files_sha256"],
                     weights_state_sha256=final["features"]["weights_state_sha256"],
                     transform=provenance["transform"], pooling=provenance["pooling"], dim=final["feature_dim"],
                     included=False, licence="CC-BY-NC-ND-4.0, gated: download with your own approved Hugging Face access"),
        aggregator=dict(name=final["aggregator"], variant=VARIANT, n_classes=2, input_dim=final["feature_dim"]),
        ensemble=dict(method=final["ensemble"], seeds=seeds),
        checkpoints={str(s): dict(file=f"checkpoints/transmil_s{s}.pt", sha256=final["checkpoints"][str(s)]["sha256"],
                                  epoch=final["checkpoints"][str(s)]["epoch"],
                                  best_val_auroc=final["checkpoints"][str(s)]["best_val_auroc"]) for s in seeds},
        decision=dict(version=rule["version"], file="decision_rule.json",
                      evidence_gate_enabled=bool(rule["rule"]["evidence"]["enabled"])),
        preprocessing=dict(version=grid.PREPROCESSING_VERSION, roi_size=grid.ROI_SIZE, grid=grid.GRID,
                           patch_size=grid.PATCH_SIZE, tissue="hsv_saturation_otsu"),
        data=dict(manifest_sha256=final["manifest_sha256"], split_sha256=final["split_sha256"]),
        metrics=dict(ensemble_auroc_val=final["ensemble_auroc"]["val"]["auroc"],
                     ensemble_auroc_test=final["ensemble_auroc"]["test"]["auroc"]),
        built_with=dict(pathoxag=pathoxag.__version__, python=platform.python_version(), torch=torch.__version__),
        files=files)
    (tmp / B.MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.rename(out)
    bundle = B.load(out)  # verifies every file
    size = sum(r["bytes"] for r in files.values())
    print(f"\nBuilt {out}: {len(files)} files + bundle.json, {size / 1e6:.1f} MB")
    print(f"bundle.json sha256 {bundle.sha256}")
    print("Verify: all files match bundle.json")


def pack(args):
    problems, extra = B.check(args.out)
    if problems or extra:
        raise SystemExit("Stop: the bundle is not intact or has extra files:\n  " + "\n  ".join(problems + extra))
    bundle = B.load(args.out)
    target = args.zip or REPO / "outputs" / "bundle" / f"{bundle.name}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    names = [B.MANIFEST] + sorted(bundle.manifest["files"])
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(args.out / name, f"{bundle.name}/{name}")
    digest = sha256_file(target)
    (target.parent / (target.name + ".sha256")).write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    print(f"Packed {len(names)} files of {args.out} into {target} ({target.stat().st_size / 1e6:.1f} MB)")
    print(f"zip sha256 {digest}  (also in {target.name}.sha256)")
    print(f"bundle.json sha256 {bundle.sha256}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", nargs="?", default="build", choices=["build", "pack"])
    p.add_argument("--rq3-output", type=Path, default=C.default_path("PATHOXAG_RQ3_ROOT", "rq3_output"))
    p.add_argument("--final-dir", type=Path, default=REPO / "docs/reports/final")
    p.add_argument("--out", type=Path, default=REPO / "models" / "pathoxag-v1")
    p.add_argument("--name", default="pathoxag-v1")
    p.add_argument("--model-version", default="1.0.0")
    p.add_argument("--force", action="store_true", help="rebuild an existing bundle folder")
    p.add_argument("--zip", type=Path, default=None, help="pack: zip file to write")
    args = p.parse_args()
    print(f"pathoxag {pathoxag.__version__}; rq3={args.rq3_output}  final={args.final_dir}  out={args.out}", flush=True)
    (build if args.action == "build" else pack)(args)


if __name__ == "__main__":
    main()
