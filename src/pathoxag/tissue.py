"""Tissue survey used for the quality gate.

Same code as experiments/final/code/tissue.py, which copies tissue_ratios() verbatim from
notebooks/01_preprocessing_kaggle.ipynb (cell 'tissue_ratios'): per-ROI Otsu threshold on
the HSV saturation channel, no morphology. data/metadata/v2/patches.csv.gz was produced with
it; tests/test_package.py checks that both copies give identical results. Do not edit one
copy without the other.
"""
import numpy as np

METHOD = "hsv_saturation_otsu"


def tissue_ratios(image):
    saturation = np.asarray(image.convert("HSV"))[:, :, 1]
    hist = np.bincount(saturation.ravel(), minlength=256).astype(float)
    weight = np.cumsum(hist)
    moment = np.cumsum(hist * np.arange(256))
    denominator = weight * (weight[-1] - weight)
    score = np.zeros(256)
    np.divide((moment[-1] * weight - moment * weight[-1]) ** 2,
              denominator, out=score, where=denominator > 0)
    threshold = int(np.argmax(score))
    tissue = saturation > threshold
    ratios = [float(tissue[r*256:(r+1)*256, c*256:(c+1)*256].mean())
              for r in range(5) for c in range(5)]
    return ratios, threshold


def roi_tissue(image):
    """Mean of the 25 patch tissue ratios: the value compared with tissue_min in the decision rule."""
    ratios, threshold = tissue_ratios(image)
    return float(np.mean(ratios)), ratios, threshold
