"""Build the model bundle models/pathoxag-v1 (việc 18, việc 28), or pack it into one zip for Drive.

  python scripts/build_bundle.py            build (stops if the folder exists; --force rebuilds)
  python scripts/build_bundle.py pack       verify, then write outputs/bundle/<name>-<version>.zip + .sha256
                                            (stops if that zip exists: a zip is never overwritten)

Inputs: the 5 checkpoints from the RQ3 output (runs/virchow2_s<seed>/best.pt; path from
experiments/final/local_paths.json, "rq3_output") and the final-model JSON files committed in
docs/reports/final. Every checkpoint must have the SHA256 recorded in final_model.json.
When decision_rule.json was made with the RQ4 evidence (Phần G; evidence_mode "gate" or "advisory"),
the RQ4 results committed in docs/reports/rq4/summary are required too: tau.json goes into the bundle
as rq4_tau.json and experiments/rq4/config.json as rq4_config.json, after checking that they are the
files the decision rule and the RQ4 run used. The model version is then 1.1.0 (1.0.0 without RQ4).
Virchow2 weights are never copied: the bundle records their revision and hashes only.
models/ and outputs/ are ignored by Git.
"""
import argparse
from datetime import datetime, timezone
import hashlib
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

README = """# {name} {version} (model bundle)

Final Patho-XAG model: frozen Virchow2 + corrected TransMIL, mean logit of {n} seeds ({seeds}),
temperature scaling, decision rule {rule_version} (evidence gate {gate}).

- `checkpoints/transmil_s<seed>.pt`: RQ3 best.pt files, byte-identical (SHA256 in bundle.json and final_model.json).
- `final_model.json`, `calibration.json`, `thresholds.json`, `tissue_gate.json`, `decision_rule.json`: Phần B results{rule_note}.
{evidence_lines}- `bundle.json`: SHA256 and size of every file; Virchow2 revision and hashes; data hashes.

Virchow2 weights are NOT included (CC-BY-NC-ND-4.0, gated). With your own approved Hugging Face
access run `python -m pathoxag fetch-encoder --bundle <this folder>`; it downloads revision
{revision} and checks it against the hashes recorded here.

Check the bundle: `python -m pathoxag verify-bundle --bundle <this folder>`.
For research and teaching use within the Patho-XAG capstone project only; not for clinical use.
"""


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_file(path, recorded):
    """True when the file has the recorded SHA256, also after a Windows checkout turned LF into CRLF."""
    data = Path(path).read_bytes()
    return recorded in {hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()}


def rq4_inputs(args, rule):
    """RQ4 files for a decision rule with the evidence gate on, after checking they belong together."""
    summary, config_path = args.rq4_summary, args.rq4_config
    for name in ["tau.json", "rq4_results.json", "evidence_summary_val.csv", "evidence_summary_test.csv"]:
        C.require(summary / name, "Commit the RQ4 results first (experiments/rq4/code/collect_for_git.py).")
    tau, results = C.load_json(summary / "tau.json"), C.load_json(summary / "rq4_results.json")
    config = json.loads(C.require(config_path, "RQ4 protocol missing.").read_text(encoding="utf-8"))
    problems = []
    if results.get("smoke"):
        problems.append("rq4_results.json comes from the 4-ROI smoke run")
    if results.get("flags"):
        problems.append(f"rq4_results.json has flags {results['flags']}: settle them before building")
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != results.get("config_sha256"):
        problems.append(f"{config_path.name} is not the RQ4 protocol of this run (config_sha256 differs)")
    for key in ("tau", "winner"):
        if tau.get(key) != results.get(key):
            problems.append(f"tau.json {key} differs from rq4_results.json")
    for split in ("val", "test"):
        recorded = rule.get("evidence_sources", {}).get(split)
        if not same_file(summary / f"evidence_summary_{split}.csv", recorded):
            problems.append(f"decision_rule.json was not made from {summary / f'evidence_summary_{split}.csv'} "
                            f"(evidence_sources.{split} differs)")
    if problems:
        raise SystemExit("Stop: RQ4 inputs do not match:\n  " + "\n  ".join(problems))
    record = dict(protocol=config["version"], tau=tau["tau"], winner=tau["winner"],
                  winner_name=config["methods"][tau["winner"]]["name"], top_k=tau["top_k"],
                  min_patch_tissue=tau["min_patch_tissue"], sigma_px=tau["sigma_px"],
                  tau_file="rq4_tau.json", config_file="rq4_config.json",
                  config_sha256=results["config_sha256"], results_sha256=file_sha256(summary / "rq4_results.json"))
    print(f"RQ4 {record['protocol']}: tau {record['tau']:.4f}, method {record['winner']} ({record['winner_name']}), "
          f"top-{record['top_k']}, tissue >= {record['min_patch_tissue']:g}; inputs match the decision rule", flush=True)
    return {"rq4_tau.json": summary / "tau.json", "rq4_config.json": config_path}, record


def build(args):
    final_dir, out = args.final_dir, args.out
    final = C.load_json(C.require(final_dir / "final_model.json", "Commit Phần B results (docs/reports/final)."))
    for name in JSON_FILES:
        C.require(final_dir / name, "Phần B result missing.")
    rule = C.load_json(final_dir / "decision_rule.json")
    gate_on = bool(rule["rule"]["evidence"]["enabled"])
    mode = rule.get("evidence_mode") or ("gate" if gate_on else None)
    with_rq4 = mode in ("gate", "advisory")
    extra_files, evidence = rq4_inputs(args, rule) if with_rq4 else ({}, None)
    version = args.model_version or ("1.1.0" if with_rq4 else "1.0.0")
    gate_text = {"gate": "on", "advisory": "advisory: RQ4 evidence flagged, never used to abstain"}.get(mode, "off (RQ4 pending)")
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
    for name, src in extra_files.items():
        shutil.copyfile(src, tmp / name)
    provenance = final["features"]["encoder_provenance"]
    (tmp / "README.md").write_text(README.format(
        name=args.name, version=version, n=len(seeds), seeds=", ".join(map(str, seeds)), rule_version=rule["version"],
        gate=gate_text,
        rule_note=" (decision rule rebuilt with RQ4 evidence in Phần G)" if with_rq4 else "",
        evidence_lines=(f"- `rq4_tau.json`, `rq4_config.json`: RQ4 {evidence['protocol']} (tau {evidence['tau']:.4f}, "
                        f"method {evidence['winner']}, top-{evidence['top_k']}); the Engine verifies evidence with them.\n"
                        if evidence else ""),
        revision=provenance["revision"]), encoding="utf-8")
    files = {p.relative_to(tmp).as_posix(): dict(sha256=sha256_file(p), bytes=p.stat().st_size)
             for p in sorted(tmp.rglob("*")) if p.is_file()}
    import torch
    manifest = dict(
        format=B.FORMAT, name=args.name, model_version=version,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        description="Frozen Virchow2 + corrected TransMIL, 5-seed mean-logit ensemble, temperature scaling, "
                    "decision rule with tissue and uncertainty gates"
                    + {"gate": " and the RQ4 evidence gate", "advisory": "; RQ4 evidence advisory (flagged, no abstention)"}
                    .get(mode, ""),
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
        decision=dict(version=rule["version"], file="decision_rule.json", evidence_gate_enabled=gate_on,
                      evidence_mode=mode),
        **(dict(evidence=evidence) if evidence else {}),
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
    print(f"\nBuilt {out} ({args.name} {version}, evidence {mode or 'pending'}): "
          f"{len(files)} files + bundle.json, {size / 1e6:.1f} MB")
    print(f"bundle.json sha256 {bundle.sha256}")
    print("Verify: all files match bundle.json")


def pack(args):
    problems, extra = B.check(args.out)
    if problems or extra:
        raise SystemExit("Stop: the bundle is not intact or has extra files:\n  " + "\n  ".join(problems + extra))
    bundle = B.load(args.out)
    target = args.zip or REPO / "outputs" / "bundle" / f"{bundle.name}-{bundle.version}.zip"
    sidecar = target.parent / (target.name + ".sha256")
    for path in (target, sidecar):
        if path.exists():
            raise SystemExit(f"Stop: {path} already exists and is never overwritten. Keep it, or move it away "
                             f"yourself, or pack to another file with --zip.")
    target.parent.mkdir(parents=True, exist_ok=True)
    names = [B.MANIFEST] + sorted(bundle.manifest["files"])
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(args.out / name, f"{bundle.name}/{name}")
    digest = sha256_file(target)
    sidecar.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    print(f"Packed {len(names)} files of {args.out} ({bundle.name} {bundle.version}) into {target} "
          f"({target.stat().st_size / 1e6:.1f} MB)")
    print(f"zip sha256 {digest}  (also in {target.name}.sha256)")
    print(f"bundle.json sha256 {bundle.sha256}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", nargs="?", default="build", choices=["build", "pack"])
    p.add_argument("--rq3-output", type=Path, default=C.default_path("PATHOXAG_RQ3_ROOT", "rq3_output"))
    p.add_argument("--final-dir", type=Path, default=REPO / "docs/reports/final")
    p.add_argument("--out", type=Path, default=REPO / "models" / "pathoxag-v1")
    p.add_argument("--rq4-summary", type=Path, default=REPO / "docs/reports/rq4/summary",
                   help="committed RQ4 summary (tau.json, rq4_results.json, evidence summaries)")
    p.add_argument("--rq4-config", type=Path, default=REPO / "experiments/rq4/config.json")
    p.add_argument("--name", default="pathoxag-v1")
    p.add_argument("--model-version", default=None, help="default 1.1.0 with the evidence gate on, else 1.0.0")
    p.add_argument("--force", action="store_true", help="rebuild an existing bundle folder")
    p.add_argument("--zip", type=Path, default=None, help="pack: zip file to write")
    args = p.parse_args()
    print(f"pathoxag {pathoxag.__version__}; rq3={args.rq3_output}  final={args.final_dir}  out={args.out}", flush=True)
    (build if args.action == "build" else pack)(args)


if __name__ == "__main__":
    main()
