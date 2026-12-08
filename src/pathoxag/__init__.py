"""Patho-XAG shared package.

One implementation, used by RQ4, the Evidence Engine, the API and the demo, of:
cutting a 1280 px ROI into 25 patches with coordinates (grid), the Otsu tissue survey
(tissue), Virchow2 patch features (encoder), the corrected TransMIL (transmil, nystrom),
the 5-seed mean-logit ensemble (ensemble), the decision rule (decision) and the patch evidence
of RQ4: X1-X4 scores, deletion/insertion, verification gate, in-patch Grad-CAM (evidence).

Importing the package does not import torch; each module imports what it needs.
"""

__version__ = "0.2.0"
