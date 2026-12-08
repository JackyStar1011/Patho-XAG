"""ROI geometry: a 1280x1280 RGB ROI is cut into a 5x5 grid of 256x256 patches.

Patches are numbered row-major (patch_index = row * 5 + col), exactly as RQ1-RQ3 encoded
them (experiments/rq3/code/encode.py) and as data/metadata/v2/patches.csv.gz lists them.
Boxes are [x1, y1, x2, y2] in pixels of the ROI, right and bottom edges excluded
(the PIL crop convention), so patch 12 is [512, 512, 768, 768].
"""
from pathlib import Path

ROI_SIZE = 1280
PATCH_SIZE = 256
GRID = 5
N_PATCHES = GRID * GRID
PREPROCESSING_VERSION = "1.0.0"  # 1280 RGB ROI, 5x5 grid of 256 px, Virchow2 transform, HSV-S Otsu tissue


def patch_index(row, col):
    if not (0 <= row < GRID and 0 <= col < GRID):
        raise ValueError(f"grid position out of range: {(row, col)}")
    return row * GRID + col


def grid_position(index):
    """(row, col) of a patch index."""
    if not 0 <= index < N_PATCHES:
        raise ValueError(f"patch index out of range: {index}")
    return divmod(index, GRID)


def patch_box(index):
    """[x1, y1, x2, y2] of a patch in ROI pixels."""
    row, col = grid_position(index)
    return [col * PATCH_SIZE, row * PATCH_SIZE, (col + 1) * PATCH_SIZE, (row + 1) * PATCH_SIZE]


def patch_boxes():
    """All 25 patches in row-major order: dicts with patch_index, grid [row, col] and bbox."""
    return [dict(patch_index=i, grid=list(grid_position(i)), bbox=patch_box(i)) for i in range(N_PATCHES)]


def check_roi(image):
    """Return the ROI as RGB; reject anything that is not 1280x1280 (Engine v1 accepts CAMEL-size ROIs only)."""
    if image.size != (ROI_SIZE, ROI_SIZE):
        raise ValueError(f"ROI must be {ROI_SIZE}x{ROI_SIZE} pixels, got {image.size[0]}x{image.size[1]}")
    return image if image.mode == "RGB" else image.convert("RGB")


def load_roi(path):
    """Open an image file as an RGB ROI (fully loaded, file closed)."""
    from PIL import Image
    with Image.open(Path(path)) as image:
        image.load()
        return check_roi(image.convert("RGB"))


def crop_patches(image):
    """The 25 patches as PIL images, row-major, identical to the RQ3 encoder input."""
    image = check_roi(image)
    return [image.crop(tuple(patch_box(i))) for i in range(N_PATCHES)]
