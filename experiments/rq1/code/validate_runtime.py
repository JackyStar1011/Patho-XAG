from common import DATA_ROOT
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import h5py
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet50, ResNet50_Weights

from common import ROOT, coordinates, image_tensor, rows, save_json, set_seed, tiles


def validate(pid):
    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    assert str(ROOT / "code/encode.py") in command and "--worker 0" in command
    os.kill(pid, signal.SIGSTOP)
    results = {}
    try:
        set_seed(42)
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()
        model.eval().requires_grad_(False).cuda()
        path = sorted((ROOT / "artifacts/encode").glob("part_*.h5"))[0]
        with h5py.File(path, "r") as h:
            assert h.attrs["complete"] and h.attrs["file_hashes_verified"]
            np.testing.assert_array_equal(h["coords"][0], coordinates())
            assert h["mask"][:].all()
            roi = h["roi_id"].asstr()[0]
            row = rows().set_index("roi_id").loc[roi]
            assert int(h["label"][0]) == int(row.label)
            with Image.open(DATA_ROOT / row.path) as f:
                image = f.convert("RGB")
            with torch.inference_mode():
                for size in [1280, 640, 320]:
                    im = image if size == 1280 else image.resize((size, size), Image.Resampling.BILINEAR)
                    actual = model(image_tensor(im).unsqueeze(0).cuda()).cpu().numpy()[0]
                    np.testing.assert_allclose(actual, h[f"whole{size}"][0], rtol=1e-4, atol=1e-4)
                patches = torch.stack([image_tensor(im) for im in tiles(image)])
                actual = torch.cat([model(x.cuda()) for x in patches.split(16)]).cpu().numpy()
                np.testing.assert_allclose(actual, h["patches"][0], rtol=1e-4, atol=1e-4)
        results["cache_vs_direct_encoder"] = "passed"
        del model
        torch.cuda.empty_cache()
        for experiment in ["E1", "E2"]:
            for branch in ["whole", "mil"]:
                name = f"{experiment}_{branch}"
                start = time.time()
                with open(ROOT / "logs" / ("smoke_" + name + ".log"), "w") as log:
                    subprocess.run([sys.executable, str(ROOT / "code/train.py"), "--experiment", experiment,
                                    "--branch", branch, "--seed", "42", "--smoke"], check=True,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=240)
                results[name] = dict(state="passed", seconds=time.time() - start)
                print(name, "PASSED", flush=True)
        save_json(ROOT / "runs/runtime_validation.json", results)
        print(results, flush=True)
    finally:
        os.kill(pid, signal.SIGCONT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pause-pid", type=int, required=True)
    validate(p.parse_args().pause_pid)
