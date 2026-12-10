# Patho-XAG

Colorectal histopathology ROI classification on CAMEL. RQ1–RQ3 are complete; RQ4 is planned.

| Question | Completed runs | Decision |
|---|---|---|
| RQ1 Input representation | 18 runs, 3 seeds | Whole ROI vs patches; partial layer4 fine-tuning and frozen resolutions |
| RQ2 Aggregation | 25 runs, 5 seeds | Corrected TransMIL selected by mean validation AUROC |
| RQ3 Encoders | 7 encoders × 5 seeds | Virchow2 selected by mean validation AUROC |

## Structure

- experiments/rq1..rq3: published experiment code and configs.
- experiments/final: final model, calibration, abstention rule, data checks and model card (TV1); see its README.
- src/pathoxag: shared package (ROI patching, tissue gate, Virchow2 features, TransMIL ensemble, decision rule) used by RQ4 and the Evidence Engine; see [package](docs/package.md).
- data/metadata/v2: canonical dedup manifest and frozen split.
- notebooks: standalone Colab/Kaggle tools.
- scripts/run_experiment.py: portable preparation and execution.
- requirements: pinned environments per RQ.
- tests: metadata, notebook and numerical checks.
- docs: proposal, decisions, reproduction guide and reports.
- third_party: upstream references and license notices.
- outputs and codex_workspace: generated/private files, ignored.

## Setup

Use Python 3.10–3.12 in a separate virtual environment:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/rq3.txt
```

For CUDA 12.1, install matching wheels before the requirements:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
```

## Run

Obtain CAMEL images separately. The image root contains patches-0 through patches-5. Only the 14,401 canonical manifest rows are used.

```bash
python scripts/run_experiment.py rq3 --action prepare
python scripts/run_experiment.py rq3 --action full --data /path/to/CAMEL_dedup --gpu 0
```

The prepare action is CPU-only and downloads no weights. Full training needs GPU and individually approved UNI/Virchow2 access. Never store tokens in Git. Read [reproduction](docs/reproduction.md) before running.

## Reports and tests

[RQ1](docs/reports/rq1/RQ1_REPORT.md) · [RQ2](docs/reports/rq2/RQ2_REPORT.md) · [RQ3](docs/reports/rq3/RQ3_REPORT.md)

```bash
python -m pip install -r requirements/dev.txt
python -m unittest discover -s tests -v
```

See [decisions](docs/decisions.md) and [third-party notices](third_party/README.md). experiments/provenance.json records pre-portability source hashes. Raw images, features, model checkpoints and credentials are not distributed.

## Evidence Engine, API, Demo & Docker

Requires `models/pathoxag-v1` (bundle `1.1.0`) and Virchow2 access (`HF_HOME` or `HF_TOKEN`).

### One-command Docker Compose

```bash
# Windows PowerShell (with pre-fetched Virchow2 cache in D:\TLCN\hf_cache):
$env:HF_CACHE_DIR = "D:\TLCN\hf_cache"
docker compose up --build

# GPU (Linux / VM with NVIDIA Container Toolkit):
HF_CACHE_DIR=/path/to/hf_cache docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

- FastAPI REST API: `http://localhost:8000` (`GET /health`, `GET /v1/models`, `POST /v1/analyze`, `POST /v1/analyze/batch`)
- Gradio Web Demo: `http://localhost:7860`

### CLI

```bash
python -m pathoxag analyze path/to/roi.png --out-dir outputs/engine
python -m pathoxag analyze-batch path/to/rois --out-dir outputs/batch
python -m pathoxag validate outputs/engine/*.json
```
