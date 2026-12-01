import evaluate
from common import ROOT

out = ROOT / "smoke_report"
(out / "runs").mkdir(parents=True, exist_ok=True)
for name in ["E1_whole_1280_s42", "E1_mil_1280_s42"]:
    path = out / "runs" / name
    if not path.exists():
        path.symlink_to(ROOT / "smoke" / name, target_is_directory=True)
evaluate.ROOT = out
evaluate.report()
print((out / "reports/status.json").read_text())
