# Experiment decisions

- Dedup v2 retains 14,401 ROI and 173 WSI representatives. Raw data stay separate.
- Frozen WSI split targets 70/15/15. Disconnected tissue fragments are not split into new groups; patient independence cannot be verified.
- Each ROI yields 25 non-overlapping 256 patches, row-major order. Masks are all True.
- Tissue Otsu survey exists; no 10% filtering, image augmentation or stain normalization in main RQ1–RQ3.
- RQ1–RQ2 use ResNet-50 IMAGENET1K_V2 with no patch resize/crop. E2 opens layer4 only and freezes BatchNorm running statistics.
- RQ2 uses Mean, Max, gated ABMIL, CLAM-SB and corrected TransMIL with seeds 42–46. Nyström initialization is per bag.
- RQ3 uses seven frozen encoders with native eval transforms and corrected TransMIL, FP32 without AMP. ResNet features are recomputed.
- Checkpoints, thresholds and model choice use validation, not test.
- WSI bootstrap is primary uncertainty. DeLong/p-values are exploratory and not multiplicity-adjusted. Seed SD is not a WSI confidence interval.
- RQ4 has not been implemented. Attention weights are not validated localization.
