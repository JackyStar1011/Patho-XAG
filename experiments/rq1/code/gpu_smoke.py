from common import DATA_ROOT
import time

from PIL import Image
import torch

from common import ROOT, image_tensor, rows, save_json, set_seed, tiles
from models import Finetune


def main():
    set_seed(42)
    row = rows().iloc[0]
    while not (DATA_ROOT / row.path).exists():
        time.sleep(2)
    with Image.open(DATA_ROOT / row.path) as f:
        image = f.convert("RGB")
    results = {}
    for mil in [False, True]:
        model = Finetune(mil).cuda().train()
        x = torch.stack([image_tensor(p) for p in tiles(image)]) if mil else image_tensor(image)
        x = torch.stack([x, x]).cuda()
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        with torch.autocast("cuda"):
            output = model(x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(output, torch.tensor([0., 1.], device="cuda"))
        loss.backward()
        torch.cuda.synchronize()
        assert torch.isfinite(loss)
        assert all(p.grad is None for p in model.stem.parameters())
        assert any(p.grad is not None for p in model.layer4.parameters())
        results["mil" if mil else "whole"] = dict(seconds=time.time() - started,
               peak_vram_mib=torch.cuda.max_memory_allocated() / 1024 ** 2,
               layer4_gradient=True, stem_frozen=True)
        del model, x, output, loss
        torch.cuda.empty_cache()
    save_json(ROOT / "runs/gpu_smoke.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
