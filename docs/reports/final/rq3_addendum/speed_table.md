Encoder forward only, FP32, no AMP, RTX 3090, measured by tune.py on repeated copies of one patch; excludes image reading and TransMIL.

| Encoder | Batch | Patch/giây | ms/ROI (25 patch) | VRAM đỉnh (MiB) |
|---|---|---|---|---|
| ResNet-50 | 256 | 1141,9 | 21,9 | 2786 |
| Swin-T | 128 | 733,0 | 34,1 | 1956 |
| EfficientNetV2-S | 128 | 367,9 | 67,9 | 2671 |
| ConvNeXt-V2 Base | 128 | 313,7 | 79,7 | 3357 |
| UNI | 256 | 126,6 | 197,4 | 3682 |
| Phikon-v2 | 256 | 126,1 | 198,3 | 4110 |
| Virchow2 | 256 | 46,1 | 542,6 | 7373 |
