"""Whole RQ4 chain in one command: check -> compute -> summarize -> figures -> report.

  python experiments/rq4/code/run_all.py --smoke --device cpu      4-ROI trial on the laptop (about 10 min)
  python experiments/rq4/code/run_all.py --device cuda             full run on the GPU machine (about 1-3 h)

Every stage is resumable: run the same command again after an interruption. --stages picks some stages only;
other options (--run, --rq3-output, --data, --output-root, --bundle, --device) are passed to every stage.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ["check", "compute", "summarize", "figures", "report"]


def main():
    argv = sys.argv[1:]
    stages = STAGES
    if "--stages" in argv:
        i = argv.index("--stages")
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--"):
            j += 1
        stages = argv[i + 1:j]
        argv = argv[:i] + argv[j:]
        unknown = set(stages) - set(STAGES)
        if unknown or not stages:
            raise SystemExit(f"--stages takes some of {STAGES}")
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return
    started = time.perf_counter()
    for stage in STAGES:
        if stage not in stages:
            continue
        print(f"\n===== RQ4 stage: {stage} =====", flush=True)
        t0 = time.perf_counter()
        code = subprocess.call([sys.executable, str(HERE / f"{stage}.py"), *argv])
        if code != 0:
            raise SystemExit(f"\nStage {stage} stopped (exit code {code}). Fix the message above, then run the same "
                             f"command again: finished ROIs are kept.")
        print(f"===== {stage} done in {(time.perf_counter() - t0) / 60:.1f} min =====", flush=True)
    print(f"\nRQ4 chain finished in {(time.perf_counter() - started) / 60:.1f} min.")


if __name__ == "__main__":
    main()
