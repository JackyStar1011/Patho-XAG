"""Step 9 (optional ablation S1): does stain normalisation change the final configuration?

Variants: Macenko and Reinhard (torchstain). torchstain has no Vahadane; staintools' Vahadane
needs SPAMS, so Reinhard is used as the second method and the change is reported.

  prepare  make an isolated RQ3-style output root per variant (via scripts/run_experiment.py),
           lock the same Hugging Face revisions as the main RQ3 run, pick a reference ROI from
           TRAIN only and fit the normaliser on it
  encode   re-encode all 14,401 ROIs with Virchow2 after normalising the whole 1280 ROI (GPU, hours)
  train    train corrected TransMIL with the RQ3 protocol, 5 seeds, using the RQ3 training code
  report   compare each variant with the un-normalised baseline (same seeds, same test ROIs)
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

import fcommon as C
import fstats as S


# ---------------------------------------------------------------- normalisers
def make_normalizer(variant, params=None):
    import torchstain
    if variant == "macenko":
        n = torchstain.normalizers.MacenkoNormalizer(backend="numpy")
        if params:
            n.HERef, n.maxCRef = np.asarray(params["HERef"]), np.asarray(params["maxCRef"])
        return n
    if variant == "reinhard":
        n = torchstain.normalizers.ReinhardNormalizer(backend="numpy")
        if params:
            n.target_means, n.target_stds = np.asarray(params["target_means"]), np.asarray(params["target_stds"])
        return n
    raise ValueError(variant)


def normalizer_params(variant, n):
    if variant == "macenko":
        return dict(HERef=n.HERef.tolist(), maxCRef=np.asarray(n.maxCRef).tolist())
    return dict(target_means=np.asarray(n.target_means).tolist(), target_stds=np.asarray(n.target_stds).tolist())


def normalise(image, variant, n):
    """Normalise a whole RGB ROI; returns (PIL image, used_fallback)."""
    array = np.asarray(image.convert("RGB"))
    try:
        if variant == "macenko":
            out, _, _ = n.normalize(I=array, stains=False)
        else:
            out = n.normalize(array)
        out = np.asarray(out)
        if out.shape != array.shape or not np.isfinite(out.astype(float)).all():
            raise ValueError("bad output")
        return Image.fromarray(out.astype(np.uint8)), False
    except Exception:  # e.g. almost no stained pixels: keep the original ROI and count it
        return image.convert("RGB"), True


# ---------------------------------------------------------------- prepare
def choose_reference(data_root, candidates, seed=42):
    from tissue import tissue_ratios
    meta = C.rows().merge(C.tissue_table(), on="roi_id")
    pool = meta[(meta.split == "train") & (meta.tissue >= 0.6)].sort_values("roi_id")
    pool = pool.sample(min(candidates, len(pool)), random_state=seed)
    colours = []
    for r in pool.itertuples():
        with Image.open(data_root / r.path) as im:
            im = im.convert("RGB")
            _, threshold = tissue_ratios(im)
            rgb = np.asarray(im).reshape(-1, 3).astype(float)
            sat = np.asarray(im.convert("HSV"))[:, :, 1].ravel()
            colours.append(rgb[sat > threshold].mean(0))
    colours = np.asarray(colours)
    best = int(np.argmin(np.linalg.norm(colours - np.median(colours, 0), axis=1)))
    return pool.iloc[best], dict(candidates=int(len(pool)), median_tissue_rgb=np.median(colours, 0).tolist())


def prepare(args):
    if args.data is None:
        raise SystemExit("--data is required (reference ROI is read from the images)")
    cfg = C.CONFIG["stain_ablation"]
    reference, info = choose_reference(args.data, cfg["reference_candidates"])
    print(f"Reference ROI (train): {reference.roi_id}  tissue={reference.tissue:.2f}")
    with Image.open(args.data / reference.path) as im:
        ref_array = np.asarray(im.convert("RGB"))
    for variant in cfg["variants"]:
        root = args.output / "s1" / variant
        subprocess.run([sys.executable, str(C.REPO / "scripts/run_experiment.py"), "rq3", "--action", "prepare",
                        "--output", str(root)], check=True)
        lock = args.rq3_output / "config/revisions.json"
        if lock.exists():
            (root / "config/revisions.json").write_bytes(lock.read_bytes())
        else:
            print("WARNING: RQ3 revisions.json not found; Hugging Face revisions will be locked fresh.")
        n = make_normalizer(variant)
        n.fit(ref_array)
        import torchstain
        C.save_json(root / "config/stain.json", dict(variant=variant, reference_roi_id=reference.roi_id,
                                                     reference_path=reference.path, fit_on="train", selection=info,
                                                     params=normalizer_params(variant, n),
                                                     torchstain=getattr(torchstain, "__version__", "?"),
                                                     applied_to="whole 1280 ROI before tiling"))
        print(f"Prepared {root}")


# ---------------------------------------------------------------- encode
def load_rq3_encoder(root):
    """Import the RQ3 encoder code copied into the variant root (so ROOT/config point there)."""
    os.environ["PATHOXAG_ROOT"] = str(root)
    sys.path.insert(0, str(root / "code"))
    import encoders  # noqa: E402  (experiments/rq3/code/encoders.py)
    return encoders


def _prepare_roi(task):
    """Worker: read one ROI, normalise the whole 1280 image, cut the 25 patches (row-major)."""
    path, variant, params = task
    n = make_normalizer(variant, params)
    with Image.open(path) as image:
        image, used = normalise(image.convert("RGB"), variant, n)
    patches = np.stack([np.asarray(image.crop((c * 256, r * 256, (c + 1) * 256, (r + 1) * 256)))
                        for r in range(5) for c in range(5)])  # same tiling as RQ3 encode.py
    return patches, used


def encode_variant(root, data_root, name, bundle, batch, limit=None, workers=None):
    """bundle = (model, transform, processor, provenance, forward, preprocess); model already on its device.

    CPU workers normalise the next shard while the GPU encodes the current one, so the GPU does not wait.
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    import h5py
    import torch
    model, transform, processor, provenance, forward, preprocess = bundle
    device = next(model.parameters()).device
    stain = C.load_json(root / "config/stain.json")
    variant = stain["variant"]
    df = C.rows()
    if limit:
        df = df.head(limit)
    dim = C.load_json(root / "config/experiment.json")["encoders"][name]["dim"]
    out = root / "features" / name
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(encoder=name, provenance=provenance, stain=dict(variant=variant, reference_roi_id=stain["reference_roi_id"],
                                                                     params=stain["params"]),
                    manifest_sha256=C.load_json(root / "config/experiment.json")["manifest_sha256"],
                    split_sha256=C.load_json(root / "config/experiment.json")["split_sha256"],
                    shard_rois=32, patches=25, patch_size=256, mask="all_true", dtype="float32")
    if (out / "config.json").exists():
        assert C.load_json(out / "config.json") == json.loads(json.dumps(identity, default=str)), "Cache configuration changed"
    C.save_json(out / "config.json", identity)
    fallbacks, started = 0, time.time()
    todo = [start for start in range(0, len(df), 32) if not (out / f"part_{start // 32:05d}.h5").exists()]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"{variant}: {len(todo)} shards to encode, {workers} CPU workers, batch {batch}", flush=True)
    # one BLAS thread per worker, otherwise 8 workers x N BLAS threads fight over the CPU
    threads = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: "1" for k in threads})
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))

    def submit(start):
        chunk = df.iloc[start:start + 32]
        return [pool.submit(_prepare_roi, (str(data_root / p), variant, stain["params"])) for p in chunk.path]

    pending = submit(todo[0]) if todo else []
    for i, start in enumerate(todo):
        chunk = df.iloc[start:start + 32]
        path = out / f"part_{start // 32:05d}.h5"
        prepared = [f.result() for f in pending]
        pending = submit(todo[i + 1]) if i + 1 < len(todo) else []
        images, shard_fallbacks = [], 0
        for patches, used in prepared:
            shard_fallbacks += used
            images.extend(Image.fromarray(patch) for patch in patches)
        fallbacks += shard_fallbacks
        parts = []
        with torch.inference_mode():
            for offset in range(0, len(images), batch):
                x = preprocess(images[offset:offset + batch], transform, processor).to(device)
                y = forward(model, x, name).float()
                assert y.ndim == 2 and y.shape[1] == dim and torch.isfinite(y).all()
                parts.append(y.cpu().numpy())
        values = np.concatenate(parts).reshape(len(chunk), 25, dim)
        temp = path.with_suffix(".h5.part")
        with h5py.File(temp, "w") as h:
            h.attrs["config_sha256"] = C.sha256(out / "config.json")
            h.attrs["normalisation_fallbacks"] = shard_fallbacks
            h.create_dataset("features", data=values.astype("float32"))
            h.create_dataset("roi_id", data=chunk.roi_id.tolist(), dtype=h5py.string_dtype())
            h.create_dataset("mask", data=np.ones((len(chunk), 25), dtype=bool))
            h.create_dataset("coords", data=np.array([[r, c, c * 256, r * 256] for r in range(5) for c in range(5)], dtype="int32"))
            h.create_dataset("label", data=chunk.label.to_numpy())
        os.replace(temp, path)
        if i % 20 == 0 or i + 1 == len(todo):
            rate = (i + 1) * 32 / max(time.time() - started, 1e-9)
            left = (len(todo) - i - 1) * 32 / max(rate, 1e-9)
            print(f"{variant}: shard {i + 1}/{len(todo)}, {rate:.1f} ROI/s, ~{left / 60:.0f} min left, "
                  f"fallbacks {fallbacks}", flush=True)
    pool.shutdown()
    for k, v in threads.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    shards = sorted(out.glob("part_*.h5"))
    total_fallbacks = 0
    for shard in shards:
        with h5py.File(shard, "r") as h:
            total_fallbacks += int(h.attrs.get("normalisation_fallbacks", 0))
    C.save_json(out / "complete.json", dict(
        complete=True, benchmark=False, roi=len(df), batch=batch, elapsed_s=time.time() - started,
        normalisation_fallbacks=total_fallbacks, config_sha256=C.sha256(out / "config.json"),
        shards_sha256={p.name: C.sha256(p) for p in shards}))
    return total_fallbacks


def encode(args):
    if args.data is None:
        raise SystemExit("--data is required")
    import torch
    root = C.require(args.output / "s1" / args.variant / "config/stain.json", "Run 'prepare' first.").parents[1]
    encoders = load_rq3_encoder(root)
    model, transform, processor, provenance = encoders.create(C.CONFIG["encoder"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    batch = args.batch
    plan = args.rq3_output / f"benchmarks/{C.CONFIG['encoder']}/batch_plan.json"
    if batch is None:
        batch = C.load_json(plan)["selected"]["batch"] if plan.exists() else 32
    fallbacks = encode_variant(root, args.data, C.CONFIG["encoder"],
                               (model, transform, processor, provenance, encoders.forward, encoders.preprocess),
                               batch, workers=args.workers)
    print(f"Encoded {args.variant}; normalisation fallbacks: {fallbacks}")


# ---------------------------------------------------------------- train / report
def train(args):
    root = C.require(args.output / "s1" / args.variant / f"features/{C.CONFIG['encoder']}/complete.json",
                     "Run 'encode' first.").parents[2]
    env = dict(os.environ, PATHOXAG_ROOT=str(root))
    for seed in C.CONFIG["seeds"]:
        subprocess.run([sys.executable, "-u", str(root / "code/train.py"), C.CONFIG["encoder"], "--seed", str(seed)],
                       cwd=root / "code", env=env, check=True)


def report(args):
    enc = C.CONFIG["encoder"]
    rows, comparisons = [], {}
    base = {s: pd.read_csv(C.run_folder(args.rq3_output, enc, s) / "test.csv", dtype={"wsi_id": str}) for s in C.CONFIG["seeds"]}
    base_val = {s: pd.read_csv(C.run_folder(args.rq3_output, enc, s) / "val.csv") for s in C.CONFIG["seeds"]}
    variants = {"none": (base, base_val)}
    for variant in C.CONFIG["stain_ablation"]["variants"]:
        root = args.output / "s1" / variant
        if not all((root / f"runs/{enc}_s{s}/test.csv").exists() for s in C.CONFIG["seeds"]):
            print(f"skip {variant}: not trained for all seeds")
            continue
        variants[variant] = ({s: pd.read_csv(root / f"runs/{enc}_s{s}/test.csv", dtype={"wsi_id": str}) for s in C.CONFIG["seeds"]},
                             {s: pd.read_csv(root / f"runs/{enc}_s{s}/val.csv") for s in C.CONFIG["seeds"]})
    for name, (test, val) in variants.items():
        auc = [S.classification(test[s].label, test[s].probability, 0.5)["auroc"] for s in C.CONFIG["seeds"]]
        vauc = [S.classification(val[s].label, val[s].probability, 0.5)["auroc"] for s in C.CONFIG["seeds"]]
        rows.append(dict(stain=name, val_auroc_mean=np.mean(vauc), val_auroc_sd=np.std(vauc, ddof=1),
                         test_auroc_mean=np.mean(auc), test_auroc_sd=np.std(auc, ddof=1)))
        if name == "none":
            continue
        per_seed = {}
        for s in C.CONFIG["seeds"]:
            a = test[s].set_index("roi_id")
            b = base[s].set_index("roi_id").loc[a.index]
            per_seed[str(s)] = S.paired_auroc(a.label, a.probability, b.probability, a.wsi_id,
                                              C.CONFIG["bootstrap_samples"], C.CONFIG["bootstrap_seed"])
        ids = test[C.CONFIG["seeds"][0]].roi_id
        ens_a = np.mean([S.logit(test[s].set_index("roi_id").loc[ids, "probability"]) for s in C.CONFIG["seeds"]], 0)
        ens_b = np.mean([S.logit(base[s].set_index("roi_id").loc[ids, "probability"]) for s in C.CONFIG["seeds"]], 0)
        ref = test[C.CONFIG["seeds"][0]].set_index("roi_id").loc[ids]
        comparisons[name] = dict(per_seed=per_seed, ensemble=S.paired_auroc(ref.label, S.sigmoid(ens_a), S.sigmoid(ens_b), ref.wsi_id,
                                                                            C.CONFIG["bootstrap_samples"], C.CONFIG["bootstrap_seed"]))
        e = comparisons[name]["ensemble"]
        print(f"{name} - none (ensemble): {e['difference']:+.4f} CI95 [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]")
    table = pd.DataFrame(rows)
    out = args.output / "s1"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "s1_summary.csv", index=False)
    C.save_json(out / "s1_report.json", dict(summary=table.to_dict("records"), comparisons_vs_none=comparisons,
                                             note="Selection stays on validation; test differences are reported, not used to choose."))
    print(table.to_string(index=False))


def main():
    args = C.parse_args(__doc__, lambda p: (
        p.add_argument("action", choices=["prepare", "encode", "train", "report"]),
        p.add_argument("--variant", choices=C.CONFIG["stain_ablation"]["variants"]),
        p.add_argument("--batch", type=int, default=None, help="default: the batch RQ3 benchmarked for Virchow2"),
        p.add_argument("--workers", type=int, default=None, help="CPU processes for stain normalisation")))
    if args.action in ("encode", "train") and not args.variant:
        raise SystemExit("--variant is required for encode/train")
    dict(prepare=prepare, encode=encode, train=train, report=report)[args.action](args)


if __name__ == "__main__":
    main()
