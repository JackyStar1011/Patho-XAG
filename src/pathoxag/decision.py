"""Decision rule of Evidence Engine v1: calibration, threshold, uncertainty band, tissue gate, evidence gate.

Pure numpy, no I/O. Same code as experiments/final/code/decision.py (step 5 evaluates the rule
with that copy); tests/test_package.py checks both copies give identical decisions, so the
offline evaluation and the deployed engine apply exactly the same rule. Edit both or neither.

The rule dictionary is the 'rule' field of outputs/final/decision_rule.json:
    temperature   float  logit_ens / temperature -> calibrated logit
    threshold     float  calibrated P(adenoma) >= threshold -> adenoma
    delta_logit   float  |calibrated logit - logit(threshold)| < delta_logit -> abstain (uncertain)
    tissue_min    float  mean ROI tissue ratio < tissue_min -> abstain (insufficient_tissue)
    evidence      dict   {"enabled": bool, "apply_to": "adenoma_predictions", "min_verified": int}
"""
import math

import numpy as np

VERSION = "decision-v1"
REASONS = ("insufficient_tissue", "uncertain", "no_verified_evidence")


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def binary_entropy(p):
    """Uncertainty reported in the contract: entropy of the calibrated probability, in bits (0..1)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def decide_many(logit_ens, tissue, rule, n_verified=None):
    """Vectorised rule. Returns a dict of numpy arrays."""
    z = np.asarray(logit_ens, dtype=np.float64)
    tissue = np.asarray(tissue, dtype=np.float64)
    z_cal = z / rule["temperature"]
    prob_raw = _sigmoid(z)
    prob_cal = _sigmoid(z_cal)
    positive = prob_cal >= rule["threshold"]
    margin = np.abs(z_cal - float(_logit(rule["threshold"])))
    reason = np.full(len(z), "", dtype=object)
    low_tissue = tissue < rule["tissue_min"]
    uncertain = ~low_tissue & (margin < rule["delta_logit"])
    reason[low_tissue] = "insufficient_tissue"
    reason[uncertain] = "uncertain"
    evidence = rule.get("evidence", {})
    if evidence.get("enabled"):
        if n_verified is None:
            raise ValueError("Evidence gate is enabled but n_verified was not given")
        n_verified = np.asarray(n_verified)
        lacking = (reason == "") & positive & (n_verified < evidence.get("min_verified", 1))
        reason[lacking] = "no_verified_evidence"
    decision = np.where(reason == "", "accept", "abstain")
    return dict(label=np.where(positive, "adenoma", "normal"), prob_raw=prob_raw, prob_calibrated=prob_cal,
                uncertainty=binary_entropy(prob_cal), margin=margin, decision=decision,
                reason=np.where(reason == "", None, reason))


def decide(logit_ens, tissue, rule, n_verified=None):
    """Single ROI version, returning plain Python values for the contract's 'prediction' block."""
    out = decide_many([logit_ens], [tissue], rule, None if n_verified is None else [n_verified])
    return dict(label=str(out["label"][0]), prob_raw=float(out["prob_raw"][0]),
                prob_calibrated=float(out["prob_calibrated"][0]), uncertainty=float(out["uncertainty"][0]),
                decision=str(out["decision"][0]), abstain_reason=out["reason"][0],
                margin_logit=float(out["margin"][0]))


def band(rule):
    """Calibrated-probability interval treated as uncertain (for reports and the demo)."""
    centre = math.log(rule["threshold"] / (1 - rule["threshold"]))
    return (float(_sigmoid(centre - rule["delta_logit"])), float(_sigmoid(centre + rule["delta_logit"])))
