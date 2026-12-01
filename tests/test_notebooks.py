import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ["MPLBACKEND"] = "Agg"
import nbformat
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def notebook(name):
    path = ROOT / "notebooks" / "01_preprocessing_colab.ipynb"
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    sections = {"01_audit": [], "02_split": [], "03_patches": [], "04_features": []}
    current = None
    names = iter(sections)
    for cell in nb.cells:
        if cell.cell_type == "markdown" and cell.source.startswith("# "):
            current = next(names)
        elif cell.cell_type == "code":
            sections[current].append(cell.source)
    if name == "all":
        return [cell.source for cell in nb.cells if cell.cell_type == "code"]
    if name == "01_audit":
        return sections[name]
    return sections["01_audit"][:2] + sections[name]


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        (self.source / "patches-0").mkdir(parents=True)
        labels = []
        for i, wsi in enumerate(["000001", "000006", "000009"]):
            name = f"image_{wsi}_0_0.png"
            pixels = np.full((1280, 1280, 3), 255, dtype=np.uint8)
            pixels[200:1000, 200:1000] = [130 + i*20, 65, 120]
            Image.fromarray(pixels).save(self.source / "patches-0" / name)
            labels.append(f"{name},{i % 2}")
        (self.source / "label.csv").write_text("\n".join(labels))

    def tearDown(self):
        self.temp.cleanup()

    def run_nb(self, name, random_encoder=False, full=False, confirmed=False):
        cells = notebook(name)
        namespace = {"display": lambda *args: None}
        exec(cells[0], namespace)
        namespace.update(ENV="local", SOURCE=str(self.source), OUTPUT_ROOT=str(self.base / "output"),
                         WORK_ROOT=str(self.base / "work"), STAGE_LOCAL=False,
                         SMOKE_TEST=not full, WSI_CONFIRMED=confirmed, SHARD_SIZE=2)
        for source in cells[1:]:
            if random_encoder:
                source = source.replace("model = resnet50(weights=weights)", "model = resnet50(weights=None)")
            exec(compile(source, name, "exec"), namespace)
        return namespace

    def test_pipeline_and_resume(self):
        self.run_nb("01_audit")
        self.run_nb("02_split")
        self.run_nb("03_patches")
        n = self.run_nb("04_features", random_encoder=True)
        hashes = {p.name: n["digest"](p) for p in n["output"].glob("*.h5")}
        self.run_nb("04_features", random_encoder=True)
        self.assertEqual(hashes, {p.name: n["digest"](p) for p in n["output"].glob("*.h5")})
        import h5py
        with h5py.File(n["output"] / "train_000000.h5") as f:
            coords = f["coords"][0]
            self.assertEqual(coords[0].tolist(), [0, 0, 256, 256])
            self.assertEqual(coords[-1].tolist(), [1024, 1024, 1280, 1280])
        self.run_nb("01_audit")

    def test_combined_run(self):
        n = self.run_nb("all", random_encoder=True)
        self.assertTrue((n["output"] / "complete.json").exists())
        self.assertEqual(len(n["cache_index"]), 3)

    def test_duplicate_leakage(self):
        import shutil
        files = sorted((self.source / "patches-0").glob("*.png"))
        shutil.copyfile(files[0], files[1])
        self.run_nb("01_audit")
        with self.assertRaisesRegex(AssertionError, "duplicate"):
            self.run_nb("02_split")

    def test_corrupt_image(self):
        next((self.source / "patches-0").glob("*.png")).write_bytes(b"broken")
        n = self.run_nb("01_audit")
        self.assertEqual(int(n["manifest"].status.eq("error").sum()), 1)
        with self.assertRaisesRegex(AssertionError, "audit"):
            self.run_nb("02_split")

    def test_full_split_requires_verification(self):
        self.run_nb("01_audit", full=True)
        with self.assertRaisesRegex(AssertionError, "WSI_CONFIRMED"):
            self.run_nb("02_split", full=True)
        self.run_nb("02_split", full=True, confirmed=True)

    def test_changed_image_rejected(self):
        self.run_nb("01_audit")
        self.run_nb("02_split")
        image = next((self.source / "patches-0").glob("*.png"))
        Image.new("RGB", (1280, 1280), "red").save(image)
        with self.assertRaisesRegex(AssertionError, "changed"):
            self.run_nb("03_patches")


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
