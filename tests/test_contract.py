"""Tests for Evidence Contract v1 (việc 17): schema, packaged examples and consistency rules."""
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
try:
    import pathoxag
except ImportError:  # not installed yet: use the source folder directly
    sys.path.insert(0, str(ROOT / "src"))
    import pathoxag
from pathoxag import contract as K


def example(name):
    return json.loads((K.EXAMPLES_DIR / f"{name}.json").read_text(encoding="utf-8"))


class ContractSchemaTests(unittest.TestCase):
    def test_schema_is_valid_and_packaged(self):
        from jsonschema import Draft202012Validator
        Draft202012Validator.check_schema(K.load_schema())
        self.assertEqual(K.SCHEMA_FILE.parent.parent, Path(pathoxag.__file__).resolve().parent)
        self.assertEqual(K.CONTRACT_VERSION, "1.0")

    def test_examples_are_valid(self):
        names = sorted(p.stem for p in K.EXAMPLES_DIR.glob("*.json"))
        self.assertEqual(names, ["abstain_insufficient_tissue", "abstain_uncertain", "accept_adenoma"])
        for name in names:
            K.validate(example(name))
        self.assertEqual(example("abstain_uncertain")["prediction"]["abstain_reason"], "uncertain")
        self.assertEqual(example("abstain_insufficient_tissue")["prediction"]["abstain_reason"], "insufficient_tissue")

    def test_structure_errors_are_rejected(self):
        def changed(edit):
            c = example("accept_adenoma")
            edit(c)
            return c
        cases = {
            "unknown decision": lambda c: c["prediction"].update(decision="maybe"),
            "missing case_id": lambda c: c.pop("case_id"),
            "unknown top-level field": lambda c: c.update(foo=1),
            "major version 2": lambda c: c.update(contract_version="2.0"),
            "short sha256": lambda c: c["image"].update(sha256="abc"),
            "accept with a reason": lambda c: c["prediction"].update(abstain_reason="uncertain"),
            "24 patch ratios": lambda c: c["quality"]["patch_tissue"].pop(),
            "windows path": lambda c: c["evidence"][0].update(crop_uri="C:\\TLCN\\E1.png"),
            "absolute path": lambda c: c["evidence"][0].update(crop_uri="/home/user/E1.png"),
            "other image size": lambda c: c["image"].update(width=1024),
            "probability above 1": lambda c: c["prediction"].update(prob_raw=1.2),
            "unknown method": lambda c: c["maps"].update(method="lime"),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.assertTrue(K.schema_errors(changed(edit)), name)
        self.assertEqual(K.schema_errors(changed(lambda c: c.update(contract_version="1.3"))), [])

    def test_consistency_errors_are_rejected(self):
        def changed(edit, name="accept_adenoma"):
            c = example(name)
            edit(c)
            self.assertEqual(K.schema_errors(c), [], "edit must keep the structure valid")
            return c
        cases = {
            "calibrated probability": lambda c: c["prediction"].update(prob_calibrated=c["prediction"]["prob_calibrated"] - 0.01),
            "label": lambda c: c["prediction"].update(label="normal"),
            "decision": lambda c: c["prediction"].update(decision="abstain", abstain_reason="uncertain"),
            "seed logit": lambda c: c["prediction"]["logits_per_seed"].update({"42": 0.0}),
            "missing seed": lambda c: c["prediction"]["logits_per_seed"].pop("46"),
            "tissue mean": lambda c: c["quality"].update(tissue_fraction=0.5),
            "box": lambda c: c["evidence"][0].update(bbox=[0, 0, 256, 256]),
            "grid": lambda c: c["evidence"][0].update(grid=[0, 0]),
            "verified below tau": lambda c: c["evidence"][2].update(verified=True),
            "rank order": lambda c: c["evidence"].reverse(),
            "duplicate patch": lambda c: c["evidence"][1].update(patch_index=c["evidence"][0]["patch_index"],
                                                                grid=c["evidence"][0]["grid"], bbox=c["evidence"][0]["bbox"]),
            "importance vs map": lambda c: c["maps"]["patch_scores"].__setitem__(c["evidence"][0]["patch_index"], 0.99),
            "evidence without tau": lambda c: c.update(faithfulness=None),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.assertTrue(K.semantic_errors(changed(edit)), name)
        not_computed = {
            "evidence listed": lambda c: c["evidence"].append(copy.deepcopy(example("accept_adenoma")["evidence"][0])),
            "gate needs evidence": lambda c: c["decision_rule"]["evidence_gate"].update(enabled=True),
            "map scores": lambda c: c["maps"].update(patch_scores=[0.0] * 25),
        }
        for name, edit in not_computed.items():
            with self.subTest(name):
                self.assertTrue(K.errors(changed(edit, "abstain_uncertain")), name)

    def test_evidence_gate_changes_the_decision(self):
        c = example("accept_adenoma")
        c["decision_rule"]["evidence_gate"]["enabled"] = True
        K.validate(c)  # 3 verified patches: still accept
        for e in c["evidence"]:
            e["delta_p_blur"], e["verified"] = 0.0, False
        self.assertTrue(K.semantic_errors(c))
        c["prediction"].update(decision="abstain", abstain_reason="no_verified_evidence")
        K.validate(c)

    def test_assemble_and_command_line(self):
        blocks = {k: v for k, v in example("abstain_uncertain").items()
                  if k in ["case_id", "image", "model", "quality", "prediction", "decision_rule", "provenance"]}
        c = K.assemble(**blocks)
        self.assertEqual(c["evidence_status"], "not_computed")
        K.validate(c)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            good, bad = Path(d) / "good.json", Path(d) / "bad.json"
            good.write_text(json.dumps(c), encoding="utf-8")
            c["prediction"]["decision"] = "accept"
            c["prediction"]["abstain_reason"] = None
            bad.write_text(json.dumps(c), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(K.main([str(good)]), 0)
                self.assertEqual(K.main([str(good), str(bad)]), 1)
                self.assertEqual(K.main([str(Path(d) / "go*.json")]), 0)  # wildcard expanded (PowerShell does not)
            self.assertIn("INVALID", out.getvalue())
            self.assertIn("decision rule gives (abstain, uncertain)", out.getvalue())


if __name__ == "__main__":
    unittest.main()
