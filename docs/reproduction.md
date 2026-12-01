# Reproduction

## Outputs and environments

The runner prepares outputs/<rq>/ containing code, config and canonical metadata, then executes there. Override with --output PATH. Use a fresh output root after changing config/code of an existing training run. Scientific model/loss implementations are preserved; source hashes before filesystem edits are in experiments/provenance.json. One explicitly selected GPU is used, without school-server assumptions.

Install requirements/rq1.txt, rq2.txt or rq3.txt in an isolated environment as appropriate. No full GPU rerun was performed during repository preparation. Hardware/library variation may prevent bit-identical results.

## RQ1

```bash
python scripts/run_experiment.py rq1 --action full --data /path/to/CAMEL --gpu 0
```

Actions encode, train and report can run separately. Both original encode partitions run sequentially. Training covers E1 frozen whole/ABMIL, E3 frozen whole 640/320 and E2 partial layer4 fine-tuning, seeds 42–44. E2 is not full fine-tuning.

## RQ2

```bash
python scripts/run_experiment.py rq2 --action full --rq1-output /path/to/rq1_output --gpu 0
```

RQ2 requires complete RQ1 HDF5 caches under artifacts/encode. It reads them without duplicating the HDF5 files and creates its own contiguous training cache.

This reproduction trains all 25 runs fresh. Published RQ2 reused three equivalent ABMIL runs from RQ1 and trained 22 new runs. No old checkpoints are silently imported. Architecture/loss/seed protocol is preserved, but exact historical predictions are not promised.

## RQ3 and access

Obtain UNI and Virchow2 approval on your own Hugging Face account, then:

```bash
python -c "from huggingface_hub import login; login(add_to_git_credential=False)"
python scripts/run_experiment.py rq3 --action full --data /path/to/CAMEL_dedup --gpu 0
```

The runner verifies image hashes, runs numerical checks, benchmarks FP32 batches, extracts seven caches, trains 35 runs and generates reports. Provision images on local disk first. Shared code does not mount Drive or use SSH/cloud credentials.

HF commits are locked in each output's config/revisions.json on first use. To supply a known lock, put it in experiments/rq3/revisions.json before preparation. The historical server lock is not available in the local publication sources: retrieve rq3/config/revisions.json from the existing Drive archive capstone_project/rq3/archives/rq3_results.tar.gz for exact historical checkpoint provenance. A newly resolved lock is not automatically the old commit. No placeholder commit is invented.

RQ3 used RTX 3090; RQ1–RQ2 used T4. Do not compare raw runtimes across these devices as controlled architecture benchmarks.

## Metadata and resume

data/metadata/v2 is the single canonical source. checksums.json verifies byte identity. patches.csv.gz losslessly stores the original 27 MB coordinate/survey CSV; preparation expands it only under ignored outputs.

Train/val/test contain 10,051/2,165/2,185 ROI. Labels: 0 Normal, 1 Adenoma. WSI/pixel hashes are disjoint; patient IDs are unavailable. Never replace the frozen split using notebook preview output.

Repeat the same command to reuse verified shards and resume epoch checkpoints. Completed runs are skipped. Reports use 2,000 WSI-cluster bootstrap samples and can take time on CPU. Runtime Word reports still need visual pagination QA. Versioned reports under docs/reports are independent of generated runtime reports.
