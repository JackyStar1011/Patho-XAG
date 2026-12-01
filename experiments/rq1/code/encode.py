from common import DATA_ROOT
import argparse
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet50, ResNet50_Weights

from common import ROOT, SETTINGS, coordinates, digest, image_tensor, rows, save_json, set_seed, status, tiles


def encode(worker, workers=2):
    set_seed(42)
    device = torch.device("cuda:0")
    df = rows()
    out = ROOT / "artifacts/encode"
    out.mkdir(exist_ok=True)
    config = json.loads((out / "config.json").read_text())
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model.eval().requires_grad_(False).to(device)
    all_jobs = [(i, df.iloc[start:start + 32]) for i, start in enumerate(range(0, len(df), 32))]
    jobs = [(i, part) for i, part in all_jobs if i % workers == worker]
    total = sum(len(part) for _, part in jobs)
    done, started = 0, time.time()
    for shard, part in jobs:
        target = out / f"part_{shard:05d}.h5"
        if target.exists():
            with h5py.File(target, "r") as h:
                assert h.attrs["config_sha256"] == digest(out / "config.json")
                assert h["roi_id"].asstr()[:].tolist() == part.roi_id.tolist()
                assert h["patches"].shape == (len(part), 25, 2048)
            done += len(part)
            continue
        result = {"patches": [], "whole1280": [], "whole640": [], "whole320": []}
        verified = []
        for row in part.itertuples():
            path = DATA_ROOT / row.path
            wait_start = time.time()
            while not path.exists():
                status(f"encode_{worker}", state="waiting_upload", completed=done, total=total,
                       roi_id=row.roi_id, elapsed_s=time.time() - started)
                if time.time() - wait_start > 12 * 3600:
                    raise TimeoutError(f"Upload timeout: {row.path}")
                time.sleep(3)
            assert digest(path) == row.file_sha256, f"File hash mismatch: {path}"
            with Image.open(path) as source:
                image = source.convert("RGB")
                assert image.size == (1280, 1280)
                verified.append(row.roi_id)
                with torch.inference_mode():
                    for size in [1280, 640, 320]:
                        view = image if size == 1280 else image.resize((size, size), Image.Resampling.BILINEAR)
                        z = model(image_tensor(view).unsqueeze(0).to(device)).cpu().numpy()[0]
                        result[f"whole{size}"].append(z)
                    patches = torch.stack([image_tensor(im) for im in tiles(image)])
                    features = [model(chunk.to(device)).cpu().numpy() for chunk in patches.split(16)]
                    result["patches"].append(np.concatenate(features))
            done += 1
            status(f"encode_{worker}", state="encoding", completed=done, total=total,
                   roi_id=row.roi_id, elapsed_s=time.time() - started,
                   peak_vram_mib=torch.cuda.max_memory_allocated() / 1024 ** 2)
            print(f"ENCODE worker={worker} {done}/{total} {100*done/total:.1f}%", flush=True)
        temp = target.with_suffix(".tmp")
        with h5py.File(temp, "w") as h:
            h.attrs["config_sha256"] = digest(out / "config.json")
            h.attrs["file_hashes_verified"] = True
            h.attrs["complete"] = True
            for key, values in result.items():
                h.create_dataset(key, data=np.stack(values), compression="lzf")
            string_type = h5py.string_dtype("utf-8")
            for key in ["roi_id", "wsi_id", "path", "split"]:
                h.create_dataset(key, data=part[key].astype(str).tolist(), dtype=string_type)
            h.create_dataset("label", data=part.label.to_numpy(dtype=np.int64))
            h.create_dataset("mask", data=np.ones((len(part), 25), dtype=bool))
            h.create_dataset("coords", data=np.tile(coordinates(), (len(part), 1, 1)))
        os.replace(temp, target)
    status(f"encode_{worker}", state="complete", completed=done, total=total,
           elapsed_s=time.time() - started, peak_vram_mib=torch.cuda.max_memory_allocated() / 1024 ** 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, required=True)
    args = p.parse_args()
    encode(args.worker)
