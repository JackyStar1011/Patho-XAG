from common import FEATURE_ROOT
from common import DATA_ROOT
import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import h5py
import mlflow
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

from common import ROOT, SETTINGS, digest, image_tensor, rows, save_json, set_seed, status, tiles
from rq1_models import Finetune
from aggregators import build


def cache(key, partial=False):
    if (ROOT / "cache/patches.npy").exists():
        import json
        assert json.loads((ROOT / "cache/features.json").read_text())["source_config_sha256"] == digest(FEATURE_ROOT / "config.json")
        x = np.load(ROOT / "cache/patches.npy", mmap_mode="r")
        df = pd.read_csv(ROOT / "cache/feature_meta.csv", dtype={"wsi_id": str})
        assert len(df) == 14401 and x.shape == (14401, 25, 2048)
        return x, df
    features, labels, ids = [], [], []
    for path in sorted((FEATURE_ROOT).glob("part_*.h5")):
        with h5py.File(path, "r") as h:
            features.append(h[key][:])
            labels.extend(h["label"][:])
            ids.extend(h["roi_id"].asstr()[:])
    x = np.concatenate(features)
    df = rows().set_index("roi_id").loc[ids].reset_index()
    assert len(df) == len(set(ids))
    if not partial:
        assert len(df) == 14401
    assert np.array_equal(df.label.to_numpy(), labels)
    return x, df


class Images(Dataset):
    def __init__(self, df, mil):
        self.df, self.mil = df.reset_index(drop=True), mil

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(DATA_ROOT / row.path) as source:
            image = source.convert("RGB")
            x = torch.stack([image_tensor(im) for im in tiles(image)]) if self.mil else image_tensor(image)
        return x, torch.tensor(float(row.label))


def predict(model, loader, device, amp):
    model.eval()
    output, labels = [], []
    with torch.inference_mode():
        for x, y in loader:
            with torch.autocast("cuda", enabled=amp):
                logits = model(x.to(device, non_blocking=True))
            output.extend(logits.float().sigmoid().cpu().numpy())
            labels.extend(y.numpy())
    return np.asarray(output), np.asarray(labels)


def run(experiment, branch, size, seed, smoke=False):
    set_seed(seed)
    name = f"{experiment}_{branch}_{size}_s{seed}"
    out = ROOT / ("smoke" if smoke else "runs") / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        old = json.loads((out / "config.json").read_text())
        assert old["settings"] == SETTINGS, "Training configuration changed"
        if not smoke:
            assert old["feature_config_sha256"] == digest(FEATURE_ROOT / "config.json")
        print(f"SKIP {name}", flush=True)
        return
    fine = experiment == "E2"
    mil = True
    device = torch.device("cuda:0")
    if fine:
        df = rows()
        if smoke:
            df = df.groupby(["split", "label"]).head(2).reset_index(drop=True)
        data = {s: Images(df[df.split == s], mil) for s in ["train", "val", "test"]}
        model = Finetune(mil).to(device)
        batch = 2
    else:
        x, df = cache("patches" if mil else f"whole{size}", partial=smoke)
        if smoke:
            selected = df.groupby(["split", "label"]).head(4).index
            x, df = x[selected], df.loc[selected].reset_index(drop=True)
        data = {s: TensorDataset(torch.from_numpy(x[df.split == s]),
                                torch.tensor(df[df.split == s].label.to_numpy(), dtype=torch.float32))
                for s in ["train", "val", "test"]}
        model = build(branch).to(device)
        batch = 64
    loaders = {s: DataLoader(data[s], batch_size=batch, shuffle=(s == "train"),
                            num_workers=4 if fine else 0, pin_memory=True,
                            persistent_workers=fine) for s in data}
    groups = ([{"params": model.layer4.parameters(), "lr": SETTINGS["lr_layer4"]},
               {"params": model.head.parameters(), "lr": SETTINGS["lr_head"]}]
              if fine else model.parameters())
    optimizer = torch.optim.AdamW(groups, lr=SETTINGS["lr_head"], weight_decay=SETTINGS["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    scaler = torch.cuda.amp.GradScaler(enabled=fine)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    config = dict(experiment=experiment, branch=branch, size=size, seed=seed,
                  settings=SETTINGS, rq2_settings=dict(seeds=[42,43,44,45,46], clam_k=3, clam_bag_weight=0.7, transmil_landmarks=16, effective_batch=64), smoke_test=smoke, device=torch.cuda.get_device_name(),
                  feature_config_sha256=digest(FEATURE_ROOT / "config.json"),
                  frozen_split_sha256=digest(ROOT / "artifacts/splits/frozen.json"),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  test_policy="Evaluate once after selecting checkpoint and threshold on validation")
    if branch == "transmil":
        config["nystrom_pinv_scaling"] = "per_bag_native_single_equivalent"
    if (out / "config.json").exists():
        assert json.loads((out / "config.json").read_text()) == config, "Training configuration changed"
    else:
        save_json(out / "config.json", config)
    mlflow.set_tracking_uri((ROOT / ("smoke/mlruns" if smoke else "mlruns")).as_uri())
    mlflow.set_experiment("Patho-XAG-RQ2")
    last_path = out / "last.pt"
    start, best, bad, history, ml_id = 0, -1., 0, [], None
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best, bad, history, ml_id = state["epoch"] + 1, state["best"], state["bad"], state["history"], state["mlflow_id"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
    started = time.time()
    with mlflow.start_run(run_id=ml_id, run_name=name) as tracking:
        mlflow.log_params({"experiment": experiment, "branch": branch, "size": size, "seed": seed,
                           "max_epochs": 1 if smoke else 50, "patience": 10, "augmentation": False,
                           "tissue_filter": False, "fine_tune": fine, "batch_size": batch})
        for epoch in range(start, 1 if smoke else 50):
            if bad >= 10:
                break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss, seen = 0., 0
            begin = time.time()
            for step, (x, y) in enumerate(loaders["train"]):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast("cuda", enabled=fine):
                    logits = model(x, y)
                    loss = loss_fn(logits, y)
                    if branch == "clam":
                        loss = 0.7 * loss + 0.3 * model.aux
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss: {name}, epoch={epoch+1}, step={step}")
                if fine:
                    group_start = (step // 4) * 8
                    group_size = min(8, len(data["train"]) - group_start)
                    backward_loss = loss * len(y) / group_size
                else:
                    backward_loss = loss
                scaler.scale(backward_loss).backward()
                if not fine or (step + 1) % 4 == 0 or step + 1 == len(loaders["train"]):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                total_loss += float(loss.detach()) * len(y)
                seen += len(y)
                if step % 25 == 0:
                    status(("smoke_" if smoke else "") + name, state="training", epoch=epoch + 1, max_epochs=50,
                           batch=step + 1, batches=len(loaders["train"]),
                           best_val_auroc=best, elapsed_s=time.time() - started)
            prediction, truth = predict(model, loaders["val"], device, fine)
            score = float(roc_auc_score(truth, prediction))
            scheduler.step()
            row = dict(epoch=epoch + 1, train_loss=total_loss / seen, val_auroc=score,
                       epoch_s=time.time() - begin)
            history.append(row)
            mlflow.log_metrics(row, step=epoch + 1)
            if score > best + 0.0001:
                best, bad = score, 0
                torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_auroc": best}, out / "best.pt.tmp")
                os.replace(out / "best.pt.tmp", out / "best.pt")
            else:
                bad += 1
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                            best=best, bad=bad, history=history, mlflow_id=tracking.info.run_id,
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                            numpy_rng=np.random.get_state()), out / "last.pt.tmp")
            os.replace(out / "last.pt.tmp", last_path)
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            print(f"{name} epoch={epoch+1}/50 loss={row['train_loss']:.4f} val_AUROC={score:.4f} best={best:.4f} patience={bad}/10", flush=True)
        model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["model"])
        prediction_start = time.time()
        for split in ["val", "test"]:
            p, y = predict(model, loaders[split], device, fine)
            result = df[df.split == split][["roi_id", "wsi_id", "label", "path"]].copy()
            assert np.array_equal(result.label.to_numpy(), y)
            result["probability"] = p
            result.to_csv(out / (split + ".csv"), index=False)
        report = dict(best_val_auroc=best, epochs=len(history), training_s=sum(r["epoch_s"] for r in history),
                      val_test_prediction_s=time.time() - prediction_start,
                      peak_vram_mib=torch.cuda.max_memory_allocated() / 1024 ** 2,
                      trainable_parameters=config["trainable_parameters"], mlflow_run_id=tracking.info.run_id)
        mlflow.log_metrics({k: v for k, v in report.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(out / "config.json"))
        mlflow.log_artifact(str(out / "history.csv"))
        save_json(out / "complete.json", report)
        status(("smoke_" if smoke else "") + name, state="complete", **report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=["RQ2"])
    p.add_argument("--branch", required=True, choices=["mean", "max", "abmil", "clam", "transmil"])
    p.add_argument("--size", type=int, default=1280)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.experiment, args.branch, args.size, args.seed, args.smoke)
