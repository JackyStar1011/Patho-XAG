"""Evidence Contract v1: the JSON document the Evidence Engine writes for every ROI.

validate() checks a contract in two layers:
  1. structure, with the JSON Schema in pathoxag/schemas/evidence_contract_v1.json;
  2. consistency between fields that a schema cannot express: probabilities recomputed from
     the logits, the decision recomputed with the decision rule (pathoxag.decision), evidence
     boxes recomputed from patch indices, verified == (delta_p_blur >= tau), and so on.
The field table and versioning rules are in docs/evidence_contract_v1.md.

Command line:  python -m pathoxag.contract FILE.json [FILE.json ...]
"""
import argparse
import glob
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

from . import grid

CONTRACT_VERSION = "1.0"
SCHEMA_FILE = Path(__file__).resolve().parent / "schemas" / "evidence_contract_v1.json"
EXAMPLES_DIR = SCHEMA_FILE.parent / "examples"
TOLERANCE = 1e-6


class ContractError(ValueError):
    """A contract does not satisfy Evidence Contract v1; .problems lists every problem found."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


def load_schema():
    return json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))


_VALIDATOR = None


def _validator():
    global _VALIDATOR
    if _VALIDATOR is None:
        from jsonschema import Draft202012Validator, FormatChecker
        schema = load_schema()
        Draft202012Validator.check_schema(schema)
        _VALIDATOR = Draft202012Validator(schema, format_checker=FormatChecker())
    return _VALIDATOR


def schema_errors(contract):
    problems = []
    for error in sorted(_validator().iter_errors(contract), key=lambda e: [str(p) for p in e.absolute_path]):
        where = ".".join(str(p) for p in error.absolute_path) or "(top level)"
        problems.append(f"{where}: {error.message}")
    return problems


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _entropy(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def _close(a, b):
    return abs(a - b) <= TOLERANCE + 1e-9 * abs(b)


def semantic_errors(c):
    """Consistency rules on a contract that already passes the schema."""
    from .decision import decide
    p = []
    pred, rule, model, quality = c["prediction"], c["decision_rule"], c["model"], c["quality"]
    seeds = sorted(model["ensemble"]["seeds"])
    if sorted(int(k) for k in model["checkpoints_sha256"]) != seeds:
        p.append("model.checkpoints_sha256: seeds differ from model.ensemble.seeds")
    if sorted(int(k) for k in pred["logits_per_seed"]) != seeds:
        p.append("prediction.logits_per_seed: seeds differ from model.ensemble.seeds")
    elif not _close(pred["logit_ensemble"], sum(pred["logits_per_seed"].values()) / len(seeds)):
        p.append("prediction.logit_ensemble is not the mean of prediction.logits_per_seed")
    z, temperature, threshold = pred["logit_ensemble"], rule["temperature"], rule["threshold"]
    if not _close(pred["prob_raw"], _sigmoid(z)):
        p.append("prediction.prob_raw != sigmoid(logit_ensemble)")
    if not _close(pred["prob_calibrated"], _sigmoid(z / temperature)):
        p.append("prediction.prob_calibrated != sigmoid(logit_ensemble / decision_rule.temperature)")
    if not _close(pred["uncertainty"], _entropy(pred["prob_calibrated"])):
        p.append("prediction.uncertainty != binary entropy (bits) of prob_calibrated")
    if not _close(pred["margin_logit"], abs(z / temperature - math.log(threshold / (1 - threshold)))):
        p.append("prediction.margin_logit != |logit_ensemble / temperature - logit(threshold)|")
    label = "adenoma" if pred["prob_calibrated"] >= threshold else "normal"
    if pred["label"] != label:
        p.append(f"prediction.label is {pred['label']!r} but prob_calibrated vs threshold gives {label!r}")
    if not _close(quality["tissue_fraction"], sum(quality["patch_tissue"]) / grid.N_PATCHES):
        p.append("quality.tissue_fraction is not the mean of quality.patch_tissue")

    gate, evidence, faith, maps = rule["evidence_gate"], c["evidence"], c["faithfulness"], c["maps"]
    n_verified = None
    if gate["enabled"]:
        if c["evidence_status"] != "computed":
            p.append("decision_rule.evidence_gate.enabled requires evidence_status 'computed'")
        n_verified = sum(1 for e in evidence if e["verified"])
    expected = decide(z, quality["tissue_fraction"],
                      dict(temperature=temperature, threshold=threshold, delta_logit=rule["delta_logit"],
                           tissue_min=rule["tissue_min"], evidence=dict(gate)), n_verified)
    if (expected["decision"], expected["abstain_reason"]) != (pred["decision"], pred["abstain_reason"]):
        p.append(f"prediction.decision/abstain_reason = ({pred['decision']}, {pred['abstain_reason']}) but the "
                 f"decision rule gives ({expected['decision']}, {expected['abstain_reason']})")

    if c["evidence_status"] == "not_computed":
        if evidence:
            p.append("evidence must be [] when evidence_status is 'not_computed'")
        if faith is not None:
            p.append("faithfulness must be null when evidence_status is 'not_computed'")
        if maps["patch_scores"] is not None or maps["heatmap_uri"] is not None:
            p.append("maps.patch_scores and maps.heatmap_uri must be null when evidence_status is 'not_computed'")
    elif evidence and faith is None:
        p.append("faithfulness (with tau) is required when evidence is listed")
    seen = set()
    for i, e in enumerate(evidence, 1):
        where = f"evidence[{i - 1}]"
        if e["rank"] != i or e["evidence_id"] != f"E{i}":
            p.append(f"{where}: rank must be {i} and evidence_id 'E{i}' (list sorted by rank)")
        if i > 1 and e["importance"] > evidence[i - 2]["importance"]:
            p.append(f"{where}: importance is higher than the item ranked before it")
        if e["patch_index"] in seen:
            p.append(f"{where}: patch_index {e['patch_index']} listed twice")
        seen.add(e["patch_index"])
        if e["grid"] != list(grid.grid_position(e["patch_index"])):
            p.append(f"{where}.grid != [row, col] of patch_index {e['patch_index']}")
        if e["bbox"] != grid.patch_box(e["patch_index"]):
            p.append(f"{where}.bbox != {grid.patch_box(e['patch_index'])} (box of patch_index {e['patch_index']})")
        if faith is not None and e["verified"] != (e["delta_p_blur"] >= faith["tau"]):
            p.append(f"{where}.verified must equal delta_p_blur >= faithfulness.tau")
        if maps["method"] is not None and e["method"] != maps["method"]:
            p.append(f"{where}.method differs from maps.method")
        if maps["patch_scores"] is not None and maps["method"] == e["method"] \
                and not _close(maps["patch_scores"][e["patch_index"]], e["importance"]):
            p.append(f"{where}.importance differs from maps.patch_scores[{e['patch_index']}]")
    return p


def errors(contract):
    """All problems of a contract (schema first; consistency only once the structure is right)."""
    problems = schema_errors(contract)
    return problems or semantic_errors(contract)


def validate(contract):
    """Raise ContractError unless the contract is a valid Evidence Contract v1."""
    problems = errors(contract)
    if problems:
        raise ContractError(problems)
    return contract


def validate_file(path):
    return validate(json.loads(Path(path).read_text(encoding="utf-8-sig")))  # tolerate a BOM (Windows tools)


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def assemble(case_id, image, model, quality, prediction, decision_rule, provenance,
             evidence=None, maps=None, faithfulness=None, warnings=None):
    """Put the blocks together; evidence=None means the explanation step did not run."""
    contract = dict(contract_version=CONTRACT_VERSION, case_id=case_id, image=image, model=model, quality=quality,
                    prediction=prediction, decision_rule=decision_rule,
                    evidence_status="not_computed" if evidence is None else "computed",
                    evidence=[] if evidence is None else evidence,
                    maps=maps or dict(method=None, patch_scores=None, heatmap_uri=None),
                    faithfulness=faithfulness, provenance=provenance)
    if warnings:
        contract["warnings"] = list(warnings)
    return contract


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate Evidence Contract v1 JSON files.")
    parser.add_argument("files", nargs="*", type=Path, help="contract files (default: the packaged examples)")
    args = parser.parse_args(argv)
    files = []
    for f in args.files:  # PowerShell passes *.json unexpanded: expand it here
        matches = sorted(glob.glob(str(f))) if any(ch in str(f) for ch in "*?[") else []
        files.extend(Path(m) for m in matches) if matches else files.append(f)
    files = files or sorted(EXAMPLES_DIR.glob("*.json"))
    print(f"schema: {SCHEMA_FILE}")
    bad = 0
    for path in files:
        try:
            validate_file(path)
            print(f"OK       {path}")
        except ContractError as error:
            bad += 1
            print(f"INVALID  {path}")
            for problem in error.problems[:20]:
                print(f"    - {problem}")
        except (OSError, json.JSONDecodeError) as error:
            bad += 1
            print(f"INVALID  {path}\n    - cannot read JSON: {error}")
    print(f"{len(files) - bad}/{len(files)} valid")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
