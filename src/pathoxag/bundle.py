"""Model bundle: the small folder that holds everything the final model needs, except Virchow2.

models/pathoxag-v1/
  bundle.json                      manifest: SHA256 and size of every file, encoder revision and hashes,
                                   seeds, decision-rule version, data hashes, RQ4 evidence settings
  checkpoints/transmil_s<seed>.pt  the 5 RQ3 best.pt files, byte for byte
  final_model.json, calibration.json, thresholds.json, tissue_gate.json, decision_rule.json
  rq4_tau.json, rq4_config.json    from model version 1.1.0 (Phần G): tau, winning method, top-k and the
                                   frozen RQ4 protocol, needed by the Engine to verify evidence
  README.md

load() checks every file against bundle.json before anything uses it. Virchow2 weights are not
in the bundle (CC-BY-NC-ND-4.0, gated); the bundle records the revision and hashes to download
and check them (pathoxag.encoder). The bundle is built by scripts/build_bundle.py.
"""
import json
from pathlib import Path

from .ensemble import Ensemble, sha256_file

FORMAT = "pathoxag-bundle-v1"
MANIFEST = "bundle.json"
DEFAULT_DIR = Path("models") / "pathoxag-v1"


class BundleError(RuntimeError):
    """The bundle is missing, incomplete or altered."""


def check(path):
    """(problems, extra files) of a bundle folder; problems is empty when the bundle is intact."""
    path = Path(path)
    manifest_path = path / MANIFEST
    if not manifest_path.exists():
        return [f"{manifest_path} not found (build it with scripts/build_bundle.py)"], []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        return [f"{manifest_path}: format {manifest.get('format')!r} is not {FORMAT!r}"], []
    problems = []
    for name, record in manifest["files"].items():
        file = path / name
        if not file.is_file():
            problems.append(f"missing file {name}")
        elif file.stat().st_size != record["bytes"]:
            problems.append(f"{name}: {file.stat().st_size} bytes, expected {record['bytes']}")
        elif sha256_file(file) != record["sha256"]:
            problems.append(f"{name}: SHA256 differs from bundle.json")
    for seed, record in manifest["checkpoints"].items():
        if manifest["files"].get(record["file"], {}).get("sha256") != record["sha256"]:
            problems.append(f"checkpoint seed {seed}: not listed in files with the same SHA256")
    if not problems:
        final = json.loads((path / "final_model.json").read_text(encoding="utf-8"))
        for seed, record in manifest["checkpoints"].items():
            if final["checkpoints"][seed]["sha256"] != record["sha256"]:
                problems.append(f"checkpoint seed {seed}: SHA256 differs from final_model.json")
        rule = json.loads((path / "decision_rule.json").read_text(encoding="utf-8"))
        if rule.get("version") != manifest["decision"]["version"]:
            problems.append("decision_rule.json version differs from bundle.json")
        problems += _evidence_problems(path, manifest, rule)
    listed = set(manifest["files"]) | {MANIFEST}
    extra = sorted(p.relative_to(path).as_posix() for p in path.rglob("*")
                   if p.is_file() and p.relative_to(path).as_posix() not in listed)
    return problems, extra


def evidence_mode(rule_file):
    """'gate' (abstain without verified evidence), 'advisory' (RQ4 evidence flagged, no abstention) or None (no RQ4)."""
    gate_on = bool(rule_file["rule"]["evidence"].get("enabled"))
    return rule_file.get("evidence_mode") or ("gate" if gate_on else None)


def _evidence_problems(path, manifest, rule):
    """The evidence mode of the decision rule and the RQ4 settings in the bundle must go together."""
    gate_on = bool(rule["rule"]["evidence"].get("enabled"))
    mode = evidence_mode(rule)
    record = manifest.get("evidence")
    if bool(manifest["decision"].get("evidence_gate_enabled")) != gate_on:
        return ["decision_rule.json evidence gate differs from bundle.json"]
    if manifest["decision"].get("evidence_mode", mode if mode != "advisory" else None) != mode:
        return ["decision_rule.json evidence_mode differs from bundle.json"]
    if mode in ("gate", "advisory") and not record:
        return [f"decision rule uses RQ4 evidence ({mode}) but bundle.json has no RQ4 evidence settings"]
    if record and mode not in ("gate", "advisory"):
        return ["bundle.json has RQ4 evidence settings but the decision rule does not use RQ4 evidence"]
    if not record:
        return []
    tau = json.loads((path / record["tau_file"]).read_text(encoding="utf-8"))
    problems = [f"{record['tau_file']}: {key} differs from bundle.json"
                for key in ("tau", "winner", "top_k", "min_patch_tissue") if tau.get(key) != record.get(key)]
    config = json.loads((path / record["config_file"]).read_text(encoding="utf-8"))
    if config.get("version") != record.get("protocol"):
        problems.append(f"{record['config_file']}: version differs from bundle.json")
    return problems


class Bundle:
    def __init__(self, path, manifest, sha256):
        self.path, self.manifest, self.sha256 = Path(path), manifest, sha256

    name = property(lambda self: self.manifest["name"])
    version = property(lambda self: self.manifest["model_version"])
    seeds = property(lambda self: [int(s) for s in self.manifest["ensemble"]["seeds"]])
    encoder = property(lambda self: self.manifest["encoder"])
    input_dim = property(lambda self: int(self.manifest["aggregator"]["input_dim"]))

    @property
    def checkpoints(self):
        return {int(seed): self.path / r["file"] for seed, r in self.manifest["checkpoints"].items()}

    @property
    def checkpoints_sha256(self):
        return {str(seed): r["sha256"] for seed, r in self.manifest["checkpoints"].items()}

    def read_json(self, name):
        return json.loads((self.path / name).read_text(encoding="utf-8"))

    @property
    def decision_rule(self):
        """decision_rule.json as written by step 5: version, rule, ..."""
        return self.read_json("decision_rule.json")

    @property
    def evidence(self):
        """RQ4 settings for verifying evidence, or None for a bundle built before RQ4 (evidence gate off):
        dict(tau, winner, top_k, min_patch_tissue, protocol, tau_file=<rq4_tau.json>, config=<rq4_config.json>)."""
        record = self.manifest.get("evidence")
        if not record:
            return None
        return dict(record, tau_file=self.read_json(record["tau_file"]), config=self.read_json(record["config_file"]))

    def ensemble(self, device="cpu"):
        return Ensemble.from_checkpoints(self.checkpoints, self.input_dim, device, self.checkpoints_sha256)


def load(path=None, verify=True):
    """Open a bundle folder; with verify (default) every file must match bundle.json."""
    path = Path(path) if path else DEFAULT_DIR
    if verify:
        problems, _ = check(path)
        if problems:
            raise BundleError(f"bundle {path} is not intact:\n  " + "\n  ".join(problems))
    manifest_path = path / MANIFEST
    if not manifest_path.exists():
        raise BundleError(f"{manifest_path} not found")
    return Bundle(path, json.loads(manifest_path.read_text(encoding="utf-8")), sha256_file(manifest_path))
