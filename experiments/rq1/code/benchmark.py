from common import DATA_ROOT
import time

import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet50, ResNet50_Weights

from common import ROOT, image_tensor, rows, save_json, set_seed, tiles
from models import Head


def benchmark():
    set_seed(42)
    device = torch.device("cuda:0")
    encoder = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    encoder.fc = torch.nn.Identity()
    encoder.eval().requires_grad_(False).to(device)
    samples = rows().sample(10, random_state=42)
    values = {}
    with torch.inference_mode():
        for branch, size in [("whole", 1280), ("mil", 256), ("whole", 640), ("whole", 320)]:
            name = f"{branch}_{size}"
            head = Head(branch == "mil").eval().to(device)
            times, io_times = [], []
            torch.cuda.reset_peak_memory_stats()
            for row in samples.itertuples():
                io_start = time.perf_counter()
                with Image.open(DATA_ROOT / row.path) as source:
                    im = source.convert("RGB")
                    if branch == "mil":
                        x = torch.stack([image_tensor(t) for t in tiles(im)])
                    else:
                        if size != 1280:
                            im = im.resize((size, size), Image.Resampling.BILINEAR)
                        x = image_tensor(im).unsqueeze(0)
                torch.cuda.synchronize()
                start = time.perf_counter()
                z = torch.cat([encoder(b.to(device)) for b in x.split(16)])
                head(z.unsqueeze(0) if branch == "mil" else z)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
                io_times.append(time.perf_counter() - io_start)
            values[name] = dict(encoder_head_s_per_roi=float(np.median(times[1:])),
                                io_encoder_head_s_per_roi=float(np.median(io_times[1:])),
                                peak_vram_mib=torch.cuda.max_memory_allocated() / 1024 ** 2,
                                samples=9, device=torch.cuda.get_device_name(), amp=False)
    save_json(ROOT / "reports/inference_benchmark.json", values)


if __name__ == "__main__":
    benchmark()
