# Standalone notebooks

Upload directly to Colab/Kaggle, without cloning the repository. Outputs are cleared. Smoke/preview mode is not a full production run.

| Notebook | Purpose |
|---|---|
| 01_preprocessing_colab.ipynb | Original v1 audit/preprocessing utility |
| 01_preprocessing_kaggle.ipynb | v2 dedup/split/survey/cache tools; requires full v1 audit |
| 02_deduplicate_colab.ipynb | Copy the frozen 14,401 retained images to CAMEL_dedup on Drive and verify SHA256 |

The v1 notebook provides the audit required by v2, but its split is not the current experimental split. Shared experiments always use data/metadata/v2. Do not replace frozen metadata with regenerated notebook output.

The dedup-copy notebook embeds the canonical manifest, retains patches-0..5, needs about 29 GiB extra on Drive and never deletes source images. Use scripts/run_experiment.py for training. RQ1–RQ2 ResNet caches cannot replace native-preprocessing features in RQ3.
